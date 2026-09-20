#include "session.h"

#include "baseline.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	/* Entries a rolling rate keeps: more than a window's ticks, even at the clock's slack. */
	rate_entries = 256
};

static const double rate_window_seconds = 10.0;

/* Frames rarely land exactly on a tick; this much slack keeps a 30 fps camera on an even 15 Hz instead of slipping to
   every third frame. */
static const double clock_slack_seconds = 0.008;

static const double tick_seconds = 1.0 / LB_PACKET_HZ;
static const double bucket_bytes_per_tick = LB_CALL_KBIT_PER_SECOND * 1000.0 / 8.0 / LB_PACKET_HZ;

typedef struct rate_entry
{
	double seconds;
	int64_t bits;
} rate_entry;

/* Bits over a trailing window, in a ring. */
typedef struct rolling_rate
{
	rate_entry entries[rate_entries];
	size_t first;
	size_t count;
} rolling_rate;

typedef struct tick_clock
{
	double next;
	bool started;
} tick_clock;

struct lb_call_session
{
	const dd_allocator* alloc;
	int32_t frame_width;
	int32_t frame_height;
	bool face_offset_option;

	tick_clock clock;
	lb_landmark_filter smoother;

	/* Low-ban: one wire object holds both ends, as in-process encoder and decoder. */
	lb_wire* lowban;
	lb_packet packet;
	bool lowban_started;
	double lowban_tokens; /* bytes the bucket holds */
	int32_t lowban_quality;
	lb_plane lowban_shown;
	int32_t lowban_updated_blocks;
	bool lowban_keyframe;
	bool lowban_warped;
	rolling_rate lowban_rate;
	rolling_rate lowban_geometry_rate;
	rolling_rate lowban_header_rate;

	lb_h264_wire* baseline;
	bool baseline_tried;
	char baseline_status[256];
	lb_bytes baseline_bytes;
	lb_plane baseline_decoded;
	lb_plane baseline_shown;
	rolling_rate baseline_rate;
	rolling_rate baseline_header_rate;

	lb_session_totals sums;

	/* Each frame's scratch, kept so a frame allocates nothing once the sizes settle. */
	lb_plane importance;
	lb_plane coded;
	lb_plane coded_importance;
	lb_geometry points;
	lb_geometry smoothed;
	lb_geometry coded_points;
};

static int32_t floor_div(int32_t value, int32_t divisor)
{
	const int32_t quotient = value / divisor;
	return quotient * divisor > value ? quotient - 1 : quotient;
}

static lb_point_f eye_centre(const lb_point* points)
{
	lb_point_f c = {(float)(points[LB_EYE_LEFT].x + points[LB_EYE_RIGHT].x) / 2.0f,
	                (float)(points[LB_EYE_LEFT].y + points[LB_EYE_RIGHT].y) / 2.0f};
	return c;
}

double lb_audio_link_kbit_per_second(void)
{
	return lb_speech_kbit_per_second + LB_PACKET_HEADER_BYTES * 8.0 / lb_speech_packet_seconds / 1000.0;
}

lb_rect lb_coded_box(lb_rect box)
{
	lb_rect r = {floor_div(box.left, LB_CODED_SCALE), floor_div(box.top, LB_CODED_SCALE),
	             floor_div(box.right, LB_CODED_SCALE), floor_div(box.bottom, LB_CODED_SCALE)};
	return r;
}

void lb_coded_geometry(const lb_geometry* faces, lb_geometry* coded)
{
	if (coded != faces)
	{
		*coded = *faces;
	}
	for (int32_t f = 0; f < coded->count; ++f)
	{
		lb_face_points* face = &coded->faces[f];
		for (int32_t i = 0; i < face->count; ++i)
		{
			face->p[i].x = (int32_t)lround(face->p[i].x / (double)LB_CODED_SCALE);
			face->p[i].y = (int32_t)lround(face->p[i].y / (double)LB_CODED_SCALE);
		}
	}
}

dd_status lb_analyse_faces(lb_face_detector* detector, const lb_plane* luma, lb_face_analysis* out, dd_error* error)
{
	lb_face_analysis found;
	memset(&found, 0, sizeof found);
	const dd_status status = lb_face_detect(detector, luma, found.faces, &found.count, error);
	if (status != DD_OK)
	{
		return status;
	}
	for (int32_t i = 0; i < found.count; ++i)
	{
		found.confidence = lb_max(found.confidence, found.faces[i].confidence);
	}
	*out = found;
	return DD_OK;
}

static void face_points_of(const lb_point* points, int32_t count, lb_face_points* out)
{
	out->count = count;
	memcpy(out->p, points, (size_t)count * sizeof(lb_point));
}

dd_status lb_measure_expression(lb_face_detector* detector, const lb_plane* picture, const lb_face_analysis* faces,
                                lb_landmark_error* expression, bool* measured, dd_error* error)
{
	*measured = false;
	if (lb_plane_empty(picture) || faces->count == 0)
	{
		return DD_OK;
	}
	lb_detected_face found[LB_MAX_DETECTED];
	int32_t found_count = 0;
	const dd_status status = lb_face_detect(detector, picture, found, &found_count, error);
	if (status != DD_OK)
	{
		return status;
	}
	lb_landmark_error total = {0.0, 0.0};
	int32_t counted = 0;
	for (int32_t s = 0; s < faces->count; ++s)
	{
		const lb_detected_face* source = &faces->faces[s];
		if (source->point_count != LB_FACE_POINT_COUNT)
		{
			continue;
		}
		const double spacing = hypot((double)(source->points[LB_EYE_RIGHT].x - source->points[LB_EYE_LEFT].x),
		                             (double)(source->points[LB_EYE_RIGHT].y - source->points[LB_EYE_LEFT].y));
		if (spacing < lb_min_scored_eye_spacing)
		{
			continue;
		}

		/* The received face whose eyes are nearest the source's, within half their spacing. */
		const lb_point_f centre = eye_centre(source->points);
		const lb_detected_face* nearest = NULL;
		double nearest_distance = spacing / 2.0;
		for (int32_t f = 0; f < found_count; ++f)
		{
			if (found[f].point_count != LB_FACE_POINT_COUNT)
			{
				continue;
			}
			const lb_point_f other = eye_centre(found[f].points);
			const double distance = (double)hypotf(other.x - centre.x, other.y - centre.y);
			if (distance <= nearest_distance)
			{
				nearest_distance = distance;
				nearest = &found[f];
			}
		}

		lb_landmark_error face_error = {1.0, 1.0};
		if (nearest != NULL)
		{
			lb_face_points reference;
			lb_face_points measured_points;
			face_points_of(source->points, source->point_count, &reference);
			face_points_of(nearest->points, nearest->point_count, &measured_points);
			lb_compare_landmarks(&reference, &measured_points, &face_error);
		}
		total.overall += face_error.overall;
		total.mouth += face_error.mouth;
		++counted;
	}
	if (counted == 0)
	{
		return DD_OK;
	}
	expression->overall = total.overall / counted;
	expression->mouth = total.mouth / counted;
	*measured = true;
	return DD_OK;
}

static void receiver_init(lb_receiver_view* v, const dd_allocator* alloc)
{
	memset(v, 0, sizeof *v);
	lb_plane_init(&v->picture, alloc);
}

/* src into dst, whose picture already has the room for src's. */
static void receiver_copy_reserved(lb_receiver_view* dst, const lb_receiver_view* src)
{
	lb_plane picture = dst->picture;
	(void)lb_plane_copy(&picture, &src->picture);
	*dst = *src;
	dst->picture = picture;
}

static size_t picture_room(const lb_plane* picture)
{
	return picture->width > 0 && picture->height > 0 ? lb_plane_size(picture) : 0;
}

void lb_render_state_init(lb_render_state* s, const dd_allocator* alloc)
{
	memset(s, 0, sizeof *s);
	lb_bytes_init(&s->source_bgra, alloc);
	receiver_init(&s->lowban, alloc);
	receiver_init(&s->baseline, alloc);
}

lb_render_room lb_render_state_room(const lb_render_state* s)
{
	lb_render_room room;
	room.source_bgra = s->source_bgra.len;
	room.lowban = picture_room(&s->lowban.picture);
	room.baseline = picture_room(&s->baseline.picture);
	return room;
}

bool lb_render_state_reserve(lb_render_state* s, lb_render_room room)
{
	return lb_bytes_reserve(&s->source_bgra, room.source_bgra) && lb_plane_reserve(&s->lowban.picture, room.lowban) &&
	       lb_plane_reserve(&s->baseline.picture, room.baseline);
}

bool lb_render_state_copy_reserved(lb_render_state* dst, const lb_render_state* src)
{
	if (dst == src)
	{
		return true;
	}
	const lb_render_room room = lb_render_state_room(src);
	if (dst->source_bgra.cap < room.source_bgra || dst->lowban.picture.cap < room.lowban ||
	    dst->baseline.picture.cap < room.baseline)
	{
		return false;
	}
	/* With the room there, these copies allocate nothing and cannot fail. */
	lb_bytes bgra = dst->source_bgra;
	lb_receiver_view lowban = dst->lowban;
	lb_receiver_view baseline = dst->baseline;
	(void)lb_bytes_assign(&bgra, lb_bytes_view(&src->source_bgra));
	receiver_copy_reserved(&lowban, &src->lowban);
	receiver_copy_reserved(&baseline, &src->baseline);
	*dst = *src;
	dst->source_bgra = bgra;
	dst->lowban = lowban;
	dst->baseline = baseline;
	return true;
}

void lb_render_state_free(lb_render_state* s)
{
	lb_bytes_free(&s->source_bgra);
	lb_plane_free(&s->lowban.picture);
	lb_plane_free(&s->baseline.picture);
}

static void rate_reset(rolling_rate* r)
{
	r->first = 0;
	r->count = 0;
}

static void rate_add(rolling_rate* r, double seconds, int64_t bits)
{
	if (bits <= 0)
	{
		return;
	}
	if (r->count == rate_entries)
	{
		r->first = (r->first + 1) % rate_entries;
		--r->count;
	}
	rate_entry* e = &r->entries[(r->first + r->count) % rate_entries];
	e->seconds = seconds;
	e->bits = bits;
	++r->count;
}

/* tick is the clock's interval, the shortest span a rate can sensibly be averaged over. */
static double rate_bits_per_second(rolling_rate* r, double seconds, double tick)
{
	while (r->count > 0 && seconds - r->entries[r->first].seconds > rate_window_seconds)
	{
		r->first = (r->first + 1) % rate_entries;
		--r->count;
	}
	if (r->count == 0)
	{
		return 0.0;
	}
	int64_t total = 0;
	for (size_t i = 0; i < r->count; ++i)
	{
		total += r->entries[(r->first + i) % rate_entries].bits;
	}
	const double span = seconds - r->entries[r->first].seconds + tick;
	return (double)total / (span > tick ? span : tick);
}

static bool due(tick_clock* schedule, double seconds, double interval)
{
	if (!schedule->started)
	{
		schedule->started = true;
		schedule->next = seconds + interval;
		return true;
	}
	if (seconds + clock_slack_seconds < schedule->next)
	{
		return false;
	}

	/* After a stall, start again from now rather than bursting through the missed ticks. */
	schedule->next += interval;
	if (schedule->next <= seconds)
	{
		schedule->next = seconds + interval;
	}
	return true;
}

dd_status lb_call_session_create(const dd_allocator* alloc, lb_call_session** out, dd_error* error)
{
	*out = NULL;
	lb_call_session* s = (lb_call_session*)dd_alloc(alloc, sizeof(lb_call_session));
	if (s == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for the call session"));
	}
	memset(s, 0, sizeof *s);
	s->alloc = alloc;
	s->face_offset_option = true;
	s->lowban_quality = LB_STARTUP_QUALITY;
	lb_packet_init(&s->packet, alloc);
	lb_plane_init(&s->lowban_shown, alloc);
	lb_bytes_init(&s->baseline_bytes, alloc);
	lb_plane_init(&s->baseline_decoded, alloc);
	lb_plane_init(&s->baseline_shown, alloc);
	lb_plane_init(&s->importance, alloc);
	lb_plane_init(&s->coded, alloc);
	lb_plane_init(&s->coded_importance, alloc);
	const dd_status status = lb_wire_create(alloc, &s->lowban, error);
	if (status != DD_OK)
	{
		lb_call_session_destroy(s);
		return status;
	}
	*out = s;
	return DD_OK;
}

void lb_call_session_destroy(lb_call_session* s)
{
	if (s == NULL)
	{
		return;
	}
	lb_wire_destroy(s->lowban);
	lb_h264_close(s->baseline);
	lb_packet_free(&s->packet);
	lb_plane_free(&s->lowban_shown);
	lb_bytes_free(&s->baseline_bytes);
	lb_plane_free(&s->baseline_decoded);
	lb_plane_free(&s->baseline_shown);
	lb_plane_free(&s->importance);
	lb_plane_free(&s->coded);
	lb_plane_free(&s->coded_importance);
	dd_free(s->alloc, s, sizeof *s);
}

void lb_call_session_reset(lb_call_session* s)
{
	memset(&s->clock, 0, sizeof s->clock);
	lb_landmark_filter_reset(&s->smoother);

	lb_wire_reset(s->lowban);
	s->lowban_started = false;
	s->lowban_tokens = 0.0;
	s->lowban_quality = LB_STARTUP_QUALITY;
	lb_plane_resize(&s->lowban_shown, 0, 0);
	s->lowban_updated_blocks = 0;
	s->lowban_keyframe = false;
	s->lowban_warped = false;
	rate_reset(&s->lowban_rate);
	rate_reset(&s->lowban_geometry_rate);
	rate_reset(&s->lowban_header_rate);

	lb_h264_close(s->baseline);
	s->baseline = NULL;
	s->baseline_tried = false;
	s->baseline_status[0] = '\0';
	lb_plane_resize(&s->baseline_decoded, 0, 0);
	lb_plane_resize(&s->baseline_shown, 0, 0);
	rate_reset(&s->baseline_rate);
	rate_reset(&s->baseline_header_rate);

	memset(&s->sums, 0, sizeof s->sums);
}

static dd_status send_lowban(lb_call_session* s, double seconds, dd_error* error)
{
	/* The startup keyframe is the whole scene, whatever it costs. After it, every tick adds the call rate's share to a
	   bucket that can save up one capped packet, and a packet spends what the bucket holds: a still scene sends little
	   or nothing and banks the rest for the next movement. */
	const bool startup = !s->lowban_started;
	if (!startup)
	{
		s->lowban_tokens = fmin(s->lowban_tokens + bucket_bytes_per_tick, (double)LB_PACKET_CAP_BYTES);
	}
	size_t budget = 0;
	if (!startup)
	{
		const size_t held = (size_t)fmax(0.0, s->lowban_tokens);
		budget = held > 1 ? held : 1;
	}
	lb_packet* packet = &s->packet;
	const dd_status coded = lb_wire_encode(s->lowban, &s->coded, &s->coded_importance, &s->coded_points, startup,
	                                       budget, s->lowban_quality, packet, error);
	if (coded != DD_OK)
	{
		return coded;
	}

	/* The quality follows the bucket a step a tick: coarser while macroblocks worth sending are left for want of bytes
	   and the bucket is all but dry, finer while nothing is left and it fills. */
	const double spent = (double)packet->bytes.len;
	if (!startup)
	{
		if (packet->limited && s->lowban_tokens - spent < bucket_bytes_per_tick)
		{
			s->lowban_quality = lb_min(LB_COARSEST_QUALITY, s->lowban_quality + 1);
		}
		else if (!packet->limited && s->lowban_tokens - spent > LB_PACKET_CAP_BYTES / 2.0)
		{
			s->lowban_quality = lb_max(LB_FINEST_QUALITY, s->lowban_quality - 1);
		}
	}
	if (packet->bytes.len == 0)
	{
		return DD_OK;
	}

	if (!lb_wire_decode(s->lowban, lb_bytes_view(&packet->bytes), NULL))
	{
		/* The sender has moved on without the receiver, so both start over from a keyframe on the next tick. */
		s->lowban_started = false;
		return dd_fail(error, DD_NO_MEMORY,
		               dd_string_cstr("out of memory: a low-ban packet was refused, so both ends start over"));
	}
	s->lowban_started = true;
	s->lowban_updated_blocks = packet->updated_blocks;
	s->lowban_keyframe = packet->keyframe;
	s->lowban_warped = packet->warped;

	const int64_t size = (int64_t)packet->bytes.len;
	rate_add(&s->lowban_rate, seconds, size * 8);
	rate_add(&s->lowban_geometry_rate, seconds, (int64_t)packet->geometry_bytes * 8);
	rate_add(&s->lowban_header_rate, seconds, LB_PACKET_HEADER_BYTES * 8);
	if (startup)
	{
		s->sums.lowban_startup_bytes += size;
	}
	else
	{
		s->lowban_tokens -= (double)size;
		s->sums.lowban_bytes += size;
		s->sums.lowban_geometry_bytes += (int64_t)packet->geometry_bytes;
		if (packet->bytes.len > s->sums.lowban_largest_packet)
		{
			s->sums.lowban_largest_packet = packet->bytes.len;
		}
		++s->sums.lowban_packets;
		if (packet->warped)
		{
			++s->sums.lowban_warped_packets;
		}
	}

	/* The packet has landed and is counted whether or not its picture can be scaled for display. */
	const lb_plane* coded_shown = lb_wire_shown(s->lowban);
	if (coded_shown == NULL)
	{
		return DD_OK;
	}
	if (!lb_plane_resize(&s->lowban_shown, s->frame_width, s->frame_height) ||
	    !lb_resize_bicubic(coded_shown, &s->lowban_shown))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the low-ban picture could not be scaled"));
	}
	return DD_OK;
}

static dd_status send_baseline(lb_call_session* s, const lb_face_analysis* faces, double seconds,
                               const lb_session_options* options, dd_error* error)
{
	dd_error baseline_error = {DD_OK, ""};
	if (!s->baseline_tried)
	{
		s->baseline_tried = true;
		lb_h264_settings settings = lb_h264_default_settings();
		settings.width = s->coded.width;
		settings.height = s->coded.height;
		settings.frames_per_second = LB_PACKET_HZ;
		settings.kbit_per_second = LB_CALL_KBIT_PER_SECOND;
		settings.face_offset = options->baseline_face_offset ? LB_BASELINE_FACE_OFFSET : 0;
		const dd_status opened = lb_h264_open(&settings, s->alloc, &s->baseline, &baseline_error);
		if (opened == DD_TIMEOUT)
		{
			/* Windows' encoder is still being tested, and the baseline is tried again on each tick until it is
			   answered. */
			snprintf(s->baseline_status, sizeof s->baseline_status, "H.264 baseline waits: %.230s",
			         baseline_error.text);
			s->baseline_tried = false;
			return DD_OK;
		}
		if (opened != DD_OK)
		{
			snprintf(s->baseline_status, sizeof s->baseline_status, "H.264 baseline unavailable: %.227s",
			         baseline_error.text);
			/* Memory running out is reported, and the baseline is tried again on the next tick. */
			s->baseline_tried = opened != DD_NO_MEMORY;
			return opened == DD_NO_MEMORY
			           ? dd_fail(error, DD_NO_MEMORY,
			                     dd_string_cstr("out of memory: the H.264 baseline could not be opened"))
			           : DD_OK;
		}
		s->baseline_status[0] = '\0';
	}
	if (s->baseline == NULL)
	{
		return DD_OK;
	}

	/* The same faces the importance map is built from, at the coded size. */
	lb_rect boxes[LB_MAX_DETECTED];
	for (int32_t i = 0; i < faces->count; ++i)
	{
		boxes[i] = lb_coded_box(faces->faces[i].box);
	}

	lb_bytes* bytes = &s->baseline_bytes;
	dd_status status = lb_h264_encode(s->baseline, &s->coded, boxes, faces->count, bytes, &baseline_error);
	if (status == DD_OK)
	{
		status = lb_h264_decode(s->baseline, lb_bytes_view(bytes), &s->baseline_decoded, &baseline_error);
	}
	if (status != DD_OK)
	{
		/* A frame one side lost leaves the decoder behind the encoder, so the baseline closes. When memory ran out it
		   is reported, and the baseline opens again on the next tick and starts over from a keyframe. */
		snprintf(s->baseline_status, sizeof s->baseline_status, "H.264 baseline stopped: %.231s", baseline_error.text);
		lb_h264_close(s->baseline);
		s->baseline = NULL;
		s->baseline_tried = status != DD_NO_MEMORY;
		return status == DD_NO_MEMORY
		           ? dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: an H.264 frame could not be coded"))
		           : DD_OK;
	}
	if (bytes->len == 0)
	{
		return DD_OK;
	}

	const int64_t size = (int64_t)bytes->len;
	rate_add(&s->baseline_rate, seconds, size * 8);
	rate_add(&s->baseline_header_rate, seconds, LB_PACKET_HEADER_BYTES * 8);
	if (s->sums.baseline_frames == 0)
	{
		s->sums.baseline_first_frame_bytes = size;
	}
	else
	{
		s->sums.baseline_bytes += size;
	}
	++s->sums.baseline_frames;

	if (!lb_plane_empty(&s->baseline_decoded))
	{
		if (!lb_plane_resize(&s->baseline_shown, s->frame_width, s->frame_height) ||
		    !lb_resize_bicubic(&s->baseline_decoded, &s->baseline_shown))
		{
			return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the H.264 picture could not be scaled"));
		}
	}
	return DD_OK;
}

static dd_status receive(const lb_plane* source, const lb_plane* importance, const lb_plane* shown,
                         const lb_face_analysis* faces, lb_face_detector* measure, lb_receiver_view* view,
                         dd_error* error)
{
	if (!lb_plane_copy(&view->picture, shown))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: a received picture could not be copied"));
	}
	view->quality = lb_measure_quality(source, shown, importance);
	bool measured = false;
	dd_status status = DD_OK;
	if (measure != NULL)
	{
		status = lb_measure_expression(measure, shown, faces, &view->expression, &measured, error);
	}
	view->expression_measured = status == DD_OK && measured;
	if (!view->expression_measured)
	{
		memset(&view->expression, 0, sizeof view->expression);
	}
	return status;
}

dd_status lb_call_session_process(lb_call_session* s, const lb_frame* frame, double seconds,
                                  const lb_face_analysis* faces, lb_face_detector* measure,
                                  const lb_session_options* options, lb_render_state* state, dd_error* error)
{
	const int32_t width = lb_frame_width(frame);
	const int32_t height = lb_frame_height(frame);
	if (width != s->frame_width || height != s->frame_height || options->baseline_face_offset != s->face_offset_option)
	{
		lb_call_session_reset(s);
		s->frame_width = width;
		s->frame_height = height;
		s->face_offset_option = options->baseline_face_offset;
	}

	/* The sender's view: face importance from the landmarks, then everything at the coded size. */
	if (!lb_plane_resize(&s->importance, width, height) ||
	    !lb_plane_resize(&s->coded, width / LB_CODED_SCALE, height / LB_CODED_SCALE) ||
	    !lb_plane_resize(&s->coded_importance, width / LB_CODED_SCALE, height / LB_CODED_SCALE))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the sender's planes could not be sized"));
	}
	lb_plane_fill(&s->importance, LB_BACKGROUND_IMPORTANCE);
	s->points.count = 0;
	for (int32_t i = 0; i < faces->count; ++i)
	{
		const lb_detected_face* face = &faces->faces[i];
		lb_add_face_importance(&s->importance, face->box, face->points, face->point_count);
		lb_geometry_add(&s->points, face->points, face->point_count);
	}
	lb_resize_bilinear(&frame->luma, &s->coded);
	lb_resize_bilinear(&s->importance, &s->coded_importance);
	lb_landmark_filter_apply(&s->smoother, &s->points, seconds, &s->smoothed);

	if (due(&s->clock, seconds, tick_seconds))
	{
		++s->sums.ticks;
		lb_coded_geometry(&s->smoothed, &s->coded_points);
		const dd_status sent = send_lowban(s, seconds, error);
		if (sent != DD_OK)
		{
			return sent;
		}
		const dd_status baseline = send_baseline(s, faces, seconds, options, error);
		if (baseline != DD_OK)
		{
			return baseline;
		}
	}

	state->width = width;
	state->height = height;
	state->face_count = faces->count;
	for (int32_t i = 0; i < faces->count; ++i)
	{
		state->faces[i] = faces->faces[i].box;
	}
	state->confidence = faces->confidence;

	dd_status received = receive(&frame->luma, &s->importance, &s->lowban_shown, faces, measure, &state->lowban, error);
	if (received == DD_OK)
	{
		received = receive(&frame->luma, &s->importance, &s->baseline_shown, faces, measure, &state->baseline, error);
	}
	if (received != DD_OK)
	{
		return received;
	}

	const double audio = lb_audio_link_kbit_per_second();
	state->lowban.payload_kbit_per_second = rate_bits_per_second(&s->lowban_rate, seconds, tick_seconds) / 1000.0;
	state->lowban.link_kbit_per_second = state->lowban.payload_kbit_per_second +
	                                     rate_bits_per_second(&s->lowban_header_rate, seconds, tick_seconds) / 1000.0 +
	                                     audio;
	state->lowban_geometry_kbit_per_second = rate_bits_per_second(&s->lowban_geometry_rate, seconds, tick_seconds) /
	                                         1000.0;
	state->lowban_updated_blocks = s->lowban_updated_blocks;
	state->lowban_quality = s->lowban_quality;
	state->lowban_keyframe = s->lowban_keyframe;
	state->lowban_warped = s->lowban_warped;

	state->baseline.payload_kbit_per_second = rate_bits_per_second(&s->baseline_rate, seconds, tick_seconds) / 1000.0;
	state->baseline.link_kbit_per_second = state->baseline.payload_kbit_per_second +
	                                       rate_bits_per_second(&s->baseline_header_rate, seconds, tick_seconds) /
	                                           1000.0 +
	                                       audio;
	state->baseline_face_offset = lb_h264_face_offset_active(s->baseline);
	memcpy(state->baseline_status, s->baseline_status, sizeof state->baseline_status);
	return DD_OK;
}

const lb_session_totals* lb_call_session_totals(const lb_call_session* s)
{
	return &s->sums;
}

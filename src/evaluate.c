/* Offline evaluation, with no camera. The PNG stills in ../samples are scored as startup pictures against H.264 at the
   same byte count, and any clips there - recorded ones (.mp4) or YUV4MPEG2 test sequences (.y4m) in ../samples/ - are
   played through the full call session, both wires, exactly as the window runs them. Where H.264 is unavailable, as on
   Linux, its columns are left unscored and the output says why. */
#include "app.h"

#include "baseline.h"
#include "capture.h"
#include "codec.h"
#include "face.h"
#include "landmarks.h"
#include "samples.h"
#include "session.h"

#include <stdio.h>
#include <string.h>

enum
{
	FRAME_WIDTH = 640,
	FRAME_HEIGHT = 480,
	LINE_CAP = 1024
};

/* Sums of what a receiver showed, scored the way the window scores it. */
typedef struct tally
{
	double psnr;
	double face_psnr;
	double expression;
	double mouth;
	int32_t pictures;
	int32_t expressions;
} tally;

static void tally_add(tally* t, lb_reconstruction_quality quality, const lb_landmark_error* error)
{
	t->psnr += quality.psnr;
	t->face_psnr += quality.weighted_psnr;
	++t->pictures;
	if (error == NULL)
	{
		return;
	}
	t->expression += error->overall;
	t->mouth += error->mouth;
	++t->expressions;
}

static void tally_add_view(tally* t, const lb_receiver_view* view)
{
	if (!lb_plane_empty(&view->picture))
	{
		tally_add(t, view->quality, view->expression_measured ? &view->expression : NULL);
	}
}

static void tally_add_tally(tally* t, const tally* other)
{
	t->psnr += other->psnr;
	t->face_psnr += other->face_psnr;
	t->expression += other->expression;
	t->mouth += other->mouth;
	t->pictures += other->pictures;
	t->expressions += other->expressions;
}

static double mean_psnr(const tally* t)
{
	return t->pictures > 0 ? t->psnr / t->pictures : 0.0;
}

static double mean_face_psnr(const tally* t)
{
	return t->pictures > 0 ? t->face_psnr / t->pictures : 0.0;
}

/* Percentages of the eye spacing; -1 when nothing could be measured. */
static double mean_expression(const tally* t)
{
	return t->expressions > 0 ? t->expression / t->expressions * 100.0 : -1.0;
}

static double mean_mouth(const tally* t)
{
	return t->expressions > 0 ? t->mouth / t->expressions * 100.0 : -1.0;
}

static void print_line(const char* text)
{
	lb_print_c(text);
}

static void print_scores(const tally* scores)
{
	char line[128];
	(void)snprintf(line, sizeof line, ",%.2f,%.2f,%.2f", mean_psnr(scores), mean_face_psnr(scores),
	               mean_expression(scores));
	print_line(line);
}

/* The evaluation's working state: the pictures it reuses from sample to sample, from the allocator. */
typedef struct evaluation
{
	const dd_allocator* alloc;
	lb_face_detector* detector;
	lb_samples stills;
	lb_frame frame;
	lb_plane importance;
	lb_plane coded;
	lb_plane coded_importance;
	lb_plane shown;
	lb_plane decoded;
	lb_plane lowban_picture;
	lb_plane h264_picture;
	lb_plane offset_picture;
	lb_plane try_picture;
	lb_bytes h264_bytes;
	lb_bytes offset_bytes;
	lb_bytes try_bytes;
	lb_packet packet;
	lb_geometry* points;
	lb_geometry* coded_points;
	lb_rect boxes[LB_MAX_DETECTED];
	lb_face_analysis faces;
	char path[LB_PATH_CAP];
} evaluation;

/* Scores a picture decoded at the coded size: upscaled as the window shows it, then PSNR, face-weighted PSNR and the
   error of the landmarks found in it. */
static bool score_still(evaluation* ev, const lb_plane* coded_picture, tally* scores)
{
	lb_landmark_error error;
	bool measured;
	memset(scores, 0, sizeof *scores);
	if (!lb_plane_resize(&ev->shown, lb_frame_width(&ev->frame), lb_frame_height(&ev->frame)) ||
	    !lb_resize_bicubic(coded_picture, &ev->shown))
	{
		return false;
	}
	memset(&error, 0, sizeof error);
	measured = lb_measure_expression(ev->detector, &ev->shown, &ev->faces, &error);
	tally_add(scores, lb_measure_quality(&ev->frame.luma, &ev->shown, &ev->importance), measured ? &error : NULL);
	return true;
}

static void swap_bytes(lb_bytes* a, lb_bytes* b)
{
	const lb_bytes t = *a;
	*a = *b;
	*b = t;
}

static void swap_planes(lb_plane* a, lb_plane* b)
{
	const lb_plane t = *a;
	*a = *b;
	*b = t;
}

/* One frame through a fresh encoder at a fixed quantiser, and decoded again. */
static bool h264_try(evaluation* ev, int32_t quantizer, int32_t face_offset, lb_bytes* bytes, lb_plane* picture,
                     dd_error* error)
{
	lb_h264_settings settings = lb_h264_default_settings();
	lb_h264_wire* wire = NULL;
	bool ok;
	settings.width = ev->coded.width;
	settings.height = ev->coded.height;
	settings.frames_per_second = LB_PACKET_HZ;
	settings.quantizer = quantizer;
	settings.face_offset = face_offset;
	ok = lb_h264_open(&settings, ev->alloc, &wire, error) == DD_OK &&
	     lb_h264_encode(wire, &ev->coded, ev->boxes, ev->faces.count, bytes, error) == DD_OK &&
	     lb_h264_decode(wire, lb_bytes_view(bytes), picture, error) == DD_OK;
	lb_h264_close(wire);
	if (!ok)
	{
		return false;
	}
	if (lb_plane_empty(picture))
	{
		(void)dd_fail(error, DD_MALFORMED, dd_string_cstr("the H.264 decoder returned no picture for a single frame"));
	}
	return !lb_plane_empty(picture);
}

/* The finest H.264 picture that fits budget bytes, by binary search over the fixed quantiser. When even the coarsest
   overshoots, that one is returned as it is. */
static bool h264_still(evaluation* ev, int32_t face_offset, size_t budget, lb_bytes* best_bytes, lb_plane* best_picture,
                       dd_error* error)
{
	bool found = false;
	int32_t low = 0;
	int32_t high = 51;
	lb_bytes_clear(best_bytes);
	(void)lb_plane_resize(best_picture, 0, 0);
	while (low <= high)
	{
		const int32_t quantizer = (low + high) / 2;
		lb_bytes_clear(&ev->try_bytes);
		if (!h264_try(ev, quantizer, face_offset, &ev->try_bytes, &ev->try_picture, error))
		{
			return false;
		}
		if (ev->try_bytes.len <= budget)
		{
			found = true;
			swap_bytes(best_bytes, &ev->try_bytes);
			swap_planes(best_picture, &ev->try_picture);
			high = quantizer - 1;
		}
		else
		{
			low = quantizer + 1;
		}
	}
	return found || h264_try(ev, 51, face_offset, best_bytes, best_picture, error);
}

static dd_string sample_path(evaluation* ev, const lb_samples* list, size_t i)
{
	return lb_samples_path(list, i, dd_slice_u8_make((uint8_t*)ev->path, sizeof ev->path));
}

/* The detected faces as the coded picture's boxes and landmarks, and the importance map the quality is weighed by. */
static bool prepare_faces(evaluation* ev)
{
	const int32_t width = lb_frame_width(&ev->frame);
	const int32_t height = lb_frame_height(&ev->frame);
	lb_analyse_faces(ev->detector, &ev->frame.luma, &ev->faces);
	if (!lb_plane_resize(&ev->importance, width, height) ||
	    !lb_plane_resize(&ev->coded, width / LB_CODED_SCALE, height / LB_CODED_SCALE) ||
	    !lb_plane_resize(&ev->coded_importance, width / LB_CODED_SCALE, height / LB_CODED_SCALE))
	{
		return false;
	}
	lb_plane_fill(&ev->importance, LB_BACKGROUND_IMPORTANCE);
	memset(ev->points, 0, sizeof *ev->points);
	for (int32_t i = 0; i < ev->faces.count; ++i)
	{
		const lb_detected_face* face = &ev->faces.faces[i];
		lb_add_face_importance(&ev->importance, face->box, face->points, face->point_count);
		(void)lb_geometry_add(ev->points, face->points, face->point_count);
		ev->boxes[i] = lb_coded_box(face->box);
	}
	lb_resize_bilinear(&ev->frame.luma, &ev->coded);
	lb_resize_bilinear(&ev->importance, &ev->coded_importance);
	lb_coded_geometry(ev->points, ev->coded_points);
	return true;
}

static int32_t evaluate_stills(evaluation* ev)
{
	static const dd_string png[] = {DD_STR(".png")};
	tally lowban_total;
	tally h264_total;
	tally offset_total;
	double lowban_kbit = 0.0;
	double h264_kbit = 0.0;
	double offset_kbit = 0.0;
	int32_t scored = 0;
	bool header_printed = false;
	bool h264_working = true;
	char line[LINE_CAP];
	lb_wire* wire = NULL;
	dd_error h264_error;
	memset(&lowban_total, 0, sizeof lowban_total);
	memset(&h264_total, 0, sizeof h264_total);
	memset(&offset_total, 0, sizeof offset_total);
	memset(&h264_error, 0, sizeof h264_error);

	if (lb_samples_find_own(ev->alloc, dd_view_string_make(png, 1), &ev->stills) != DD_OK || ev->stills.count == 0)
	{
		print_line("no PNG samples found\n");
		return 1;
	}
	if (lb_wire_create(ev->alloc, &wire, NULL) != DD_OK)
	{
		print_line("no PNG samples scored: out of memory\n");
		return 1;
	}

	for (size_t s = 0; s < ev->stills.count; ++s)
	{
		const char* name = ev->stills.items[s].name;
		dd_error still_error;
		lb_still_result loaded;
		tally lowban_scores;
		tally h264_scores;
		tally offset_scores;
		size_t lowban_bytes;
		const lb_plane* shown;
		memset(&still_error, 0, sizeof still_error);
		memset(&h264_scores, 0, sizeof h264_scores);
		memset(&offset_scores, 0, sizeof offset_scores);
		loaded = lb_load_still(sample_path(ev, &ev->stills, s), FRAME_WIDTH, FRAME_HEIGHT, &ev->frame, &still_error);
		/* A platform that cannot decode pictures at all scores no still, which is no failure of the samples'. */
		if (loaded == LB_STILL_UNSUPPORTED)
		{
			(void)snprintf(line, sizeof line, "stills not scored: %s\n", still_error.text);
			print_line(line);
			lb_wire_destroy(wire);
			return 0;
		}
		if (loaded != LB_STILL_LOADED)
		{
			(void)snprintf(line, sizeof line, "could not decode %s: %s\n", name, still_error.text);
			print_line(line);
			continue;
		}
		if (!header_printed)
		{
			header_printed = true;
			print_line("still,faces,lowban_kbit,lowban_psnr,lowban_face_psnr,lowban_landmark_error_pct,"
			           "h264_kbit,h264_psnr,h264_face_psnr,h264_landmark_error_pct,"
			           "h264_face_offset_kbit,h264_face_offset_psnr,h264_face_offset_face_psnr,"
			           "h264_face_offset_landmark_error_pct\n");
		}
		if (!prepare_faces(ev))
		{
			(void)snprintf(line, sizeof line, "could not decode the low-ban startup for %s\n", name);
			print_line(line);
			continue;
		}

		/* Low-ban's startup: one keyframe packet, the landmarks and the complete picture. */
		lb_wire_reset(wire);
		lb_packet_reset(&ev->packet);
		shown = NULL;
		if (lb_wire_encode(wire, &ev->coded, &ev->coded_importance, ev->coded_points, true, 0, LB_STARTUP_QUALITY,
		                   &ev->packet) &&
		    lb_wire_decode(wire, lb_bytes_view(&ev->packet.bytes), &ev->decoded))
		{
			shown = lb_wire_shown(wire);
		}
		if (shown == NULL || !lb_plane_copy(&ev->lowban_picture, shown))
		{
			(void)snprintf(line, sizeof line, "could not decode the low-ban startup for %s\n", name);
			print_line(line);
			continue;
		}
		lowban_bytes = ev->packet.bytes.len;
		if (!score_still(ev, &ev->lowban_picture, &lowban_scores))
		{
			(void)snprintf(line, sizeof line, "could not decode the low-ban startup for %s\n", name);
			print_line(line);
			continue;
		}

		/* H.264 gets the same total, landmarks included, since it has no landmarks to send. */
		lb_bytes_clear(&ev->h264_bytes);
		lb_bytes_clear(&ev->offset_bytes);
		if (h264_working)
		{
			if (h264_still(ev, 0, lowban_bytes, &ev->h264_bytes, &ev->h264_picture, &h264_error) &&
			    h264_still(ev, LB_BASELINE_FACE_OFFSET, lowban_bytes, &ev->offset_bytes, &ev->offset_picture,
			               &h264_error))
			{
				(void)score_still(ev, &ev->h264_picture, &h264_scores);
				(void)score_still(ev, &ev->offset_picture, &offset_scores);
			}
			else
			{
				h264_working = false;
				lb_bytes_clear(&ev->h264_bytes);
				lb_bytes_clear(&ev->offset_bytes);
				(void)snprintf(line, sizeof line,
				               "H.264 baseline unavailable, so its columns are not scored from here on: %s\n",
				               h264_error.text);
				print_line(line);
			}
		}

		(void)snprintf(line, sizeof line, "%s,%zu,%.1f", name, (size_t)ev->faces.count,
		               (double)lowban_bytes * 8.0 / 1000.0);
		print_line(line);
		print_scores(&lowban_scores);
		(void)snprintf(line, sizeof line, ",%.1f", (double)ev->h264_bytes.len * 8.0 / 1000.0);
		print_line(line);
		print_scores(&h264_scores);
		(void)snprintf(line, sizeof line, ",%.1f", (double)ev->offset_bytes.len * 8.0 / 1000.0);
		print_line(line);
		print_scores(&offset_scores);
		print_line("\n");

		lowban_kbit += (double)lowban_bytes * 8.0 / 1000.0;
		h264_kbit += (double)ev->h264_bytes.len * 8.0 / 1000.0;
		offset_kbit += (double)ev->offset_bytes.len * 8.0 / 1000.0;
		tally_add_tally(&lowban_total, &lowban_scores);
		tally_add_tally(&h264_total, &h264_scores);
		tally_add_tally(&offset_total, &offset_scores);
		++scored;
	}
	lb_wire_destroy(wire);

	if (scored == 0)
	{
		return 1;
	}
	(void)snprintf(line, sizeof line, "mean,%d,%.1f", (int)scored, lowban_kbit / scored);
	print_line(line);
	print_scores(&lowban_total);
	(void)snprintf(line, sizeof line, ",%.1f", h264_kbit / scored);
	print_line(line);
	print_scores(&h264_total);
	(void)snprintf(line, sizeof line, ",%.1f", offset_kbit / scored);
	print_line(line);
	print_scores(&offset_total);
	print_line("\n");
	return 0;
}

/* Rate over a clip, excluding the startup picture, which is reported on its own. */
static double kbit_per_second(int64_t bytes, double seconds)
{
	return seconds > 0.0 ? (double)bytes * 8.0 / seconds / 1000.0 : 0.0;
}

/* The sessions and states one clip plays through. */
typedef struct clip_run
{
	lb_call_session* with_offset;
	lb_call_session* uniform;
	lb_render_state offset_state;
	lb_render_state uniform_state;
} clip_run;

static void evaluate_clip(evaluation* ev, clip_run* run, const char* name, dd_string path)
{
	lb_clip_reader* reader = NULL;
	dd_error error;
	lb_session_options offset_options;
	lb_session_options uniform_options;
	tally lowban_scores;
	tally h264_scores;
	tally uniform_scores;
	char h264_status[256];
	char line[LINE_CAP];
	double first = -1.0;
	double last = 0.0;
	int32_t frames = 0;
	memset(&error, 0, sizeof error);
	memset(&lowban_scores, 0, sizeof lowban_scores);
	memset(&h264_scores, 0, sizeof h264_scores);
	memset(&uniform_scores, 0, sizeof uniform_scores);
	h264_status[0] = 0;
	if (lb_clip_reader_open(path, FRAME_WIDTH, FRAME_HEIGHT, ev->alloc, &reader, &error) != DD_OK)
	{
		(void)snprintf(line, sizeof line, "could not open %s: %s\n", name, error.text);
		print_line(line);
		return;
	}

	/* Two sessions see the same frames and the same analysis; they differ only in whether H.264 is given the face
	   boxes. Low-ban runs identically in both. */
	lb_call_session_reset(run->with_offset);
	lb_call_session_reset(run->uniform);
	offset_options.baseline_face_offset = true;
	uniform_options.baseline_face_offset = false;
	error.text[0] = 0;
	for (;;)
	{
		double seconds = 0.0;
		bool ended = false;
		if (lb_clip_reader_read(reader, &ev->frame, &seconds, &ended, &error) != DD_OK || ended)
		{
			break;
		}
		if (first < 0.0)
		{
			first = seconds;
		}
		last = seconds - first;
		lb_analyse_faces(ev->detector, &ev->frame.luma, &ev->faces);
		const bool offset_coded = lb_call_session_process(run->with_offset, &ev->frame, last, &ev->faces, ev->detector,
		                                                  &offset_options, &run->offset_state);
		const bool uniform_coded = lb_call_session_process(run->uniform, &ev->frame, last, &ev->faces, ev->detector,
		                                                   &uniform_options, &run->uniform_state);
		if (!offset_coded || !uniform_coded)
		{
			/* A frame's figures would be missing from the clip's. */
			(void)dd_fail(&error, DD_NO_MEMORY, dd_string_cstr("out of memory: a frame could not be coded"));
			break;
		}
		tally_add_view(&lowban_scores, &run->offset_state.lowban);
		tally_add_view(&h264_scores, &run->offset_state.baseline);
		tally_add_view(&uniform_scores, &run->uniform_state.baseline);
		(void)snprintf(h264_status, sizeof h264_status, "%s", run->offset_state.baseline_status);
		++frames;
	}
	lb_clip_reader_close(reader);
	if (error.text[0] != 0)
	{
		(void)snprintf(line, sizeof line, "%s stopped early: %s\n", name, error.text);
		print_line(line);
	}
	if (frames == 0)
	{
		return;
	}
	if (h264_status[0] != 0)
	{
		(void)snprintf(line, sizeof line, "%s: %s\n", name, h264_status);
		print_line(line);
	}

	{
		/* Steady rates leave out each wire's startup picture, which is reported on its own. */
		const double duration = last + 1.0 / LB_PACKET_HZ;
		const lb_session_totals* sums = lb_call_session_totals(run->with_offset);
		const lb_session_totals* uniform_sums = lb_call_session_totals(run->uniform);
		const double audio = lb_audio_link_kbit_per_second();
		const double lowban_headers = kbit_per_second((int64_t)sums->lowban_packets * LB_PACKET_HEADER_BYTES, duration);
		const double h264_headers = kbit_per_second((int64_t)lb_max(0, sums->baseline_frames - 1) *
		                                                LB_PACKET_HEADER_BYTES,
		                                            duration);

		(void)snprintf(line, sizeof line, "%s,%d,%.2f", name, (int)frames, duration);
		print_line(line);
		(void)snprintf(line, sizeof line, ",%.1f,%.1f,%.1f,%.1f,%.1f",
		               (double)sums->lowban_startup_bytes * 8.0 / 1000.0, kbit_per_second(sums->lowban_bytes, duration),
		               kbit_per_second(sums->lowban_geometry_bytes, duration), sums->lowban_packets / duration,
		               kbit_per_second(sums->lowban_bytes, duration) + lowban_headers + audio);
		print_line(line);
		print_scores(&lowban_scores);
		(void)snprintf(line, sizeof line, ",%.2f,%d", mean_mouth(&lowban_scores), (int)sums->lowban_warped_packets);
		print_line(line);
		(void)snprintf(line, sizeof line, ",%.1f,%.1f,%.1f", (double)sums->baseline_first_frame_bytes * 8.0 / 1000.0,
		               kbit_per_second(sums->baseline_bytes, duration),
		               kbit_per_second(sums->baseline_bytes, duration) + h264_headers + audio);
		print_line(line);
		print_scores(&h264_scores);
		(void)snprintf(line, sizeof line, ",%.2f", mean_mouth(&h264_scores));
		print_line(line);
		(void)snprintf(line, sizeof line, ",%.1f", kbit_per_second(uniform_sums->baseline_bytes, duration));
		print_line(line);
		print_scores(&uniform_scores);
		(void)snprintf(line, sizeof line, ",%.2f\n", mean_mouth(&uniform_scores));
		print_line(line);
	}
}

static void evaluate_clips(evaluation* ev)
{
	static const dd_string mp4[] = {DD_STR(".mp4")};
	static const dd_string y4m[] = {DD_STR(".y4m")};
	lb_samples recorded;
	lb_samples streams;
	clip_run run;
	memset(&run, 0, sizeof run);
	(void)lb_samples_find_own(ev->alloc, dd_view_string_make(mp4, 1), &recorded);
	(void)lb_samples_find_own(ev->alloc, dd_view_string_make(y4m, 1), &streams);
	if (recorded.count == 0 && streams.count == 0)
	{
		print_line("no clips in samples/ - record one with the Record clip button, or add a .y4m sequence, "
		           "to measure motion\n");
		lb_samples_free(&recorded);
		lb_samples_free(&streams);
		return;
	}

	print_line("clip,frames,seconds,"
	           "lowban_startup_kbit,lowban_kbit_per_second,lowban_landmark_kbit_per_second,"
	           "lowban_packets_per_second,lowban_link_kbit_per_second,lowban_psnr,lowban_face_psnr,"
	           "lowban_landmark_error_pct,lowban_mouth_error_pct,lowban_warped_packets,"
	           "h264_startup_kbit,h264_kbit_per_second,h264_link_kbit_per_second,h264_psnr,h264_face_psnr,"
	           "h264_landmark_error_pct,h264_mouth_error_pct,"
	           "h264_uniform_kbit_per_second,h264_uniform_psnr,h264_uniform_face_psnr,"
	           "h264_uniform_landmark_error_pct,h264_uniform_mouth_error_pct\n");

	lb_render_state_init(&run.offset_state, ev->alloc);
	lb_render_state_init(&run.uniform_state, ev->alloc);
	if (lb_call_session_create(ev->alloc, &run.with_offset, NULL) == DD_OK &&
	    lb_call_session_create(ev->alloc, &run.uniform, NULL) == DD_OK)
	{
		for (size_t i = 0; i < recorded.count; ++i)
		{
			evaluate_clip(ev, &run, recorded.items[i].name, sample_path(ev, &recorded, i));
		}
		for (size_t i = 0; i < streams.count; ++i)
		{
			evaluate_clip(ev, &run, streams.items[i].name, sample_path(ev, &streams, i));
		}
	}
	lb_call_session_destroy(run.with_offset);
	lb_call_session_destroy(run.uniform);
	lb_render_state_free(&run.offset_state);
	lb_render_state_free(&run.uniform_state);
	lb_samples_free(&recorded);
	lb_samples_free(&streams);
}

static void evaluation_init(evaluation* ev, const dd_allocator* alloc)
{
	memset(ev, 0, sizeof *ev);
	ev->alloc = alloc;
	lb_frame_init(&ev->frame, alloc);
	lb_plane_init(&ev->importance, alloc);
	lb_plane_init(&ev->coded, alloc);
	lb_plane_init(&ev->coded_importance, alloc);
	lb_plane_init(&ev->shown, alloc);
	lb_plane_init(&ev->decoded, alloc);
	lb_plane_init(&ev->lowban_picture, alloc);
	lb_plane_init(&ev->h264_picture, alloc);
	lb_plane_init(&ev->offset_picture, alloc);
	lb_plane_init(&ev->try_picture, alloc);
	lb_bytes_init(&ev->h264_bytes, alloc);
	lb_bytes_init(&ev->offset_bytes, alloc);
	lb_bytes_init(&ev->try_bytes, alloc);
	lb_packet_init(&ev->packet, alloc);
	ev->points = (lb_geometry*)dd_alloc(alloc, sizeof *ev->points);
	ev->coded_points = (lb_geometry*)dd_alloc(alloc, sizeof *ev->coded_points);
}

static void evaluation_free(evaluation* ev)
{
	lb_face_detector_destroy(ev->detector);
	lb_samples_free(&ev->stills);
	lb_frame_free(&ev->frame);
	lb_plane_free(&ev->importance);
	lb_plane_free(&ev->coded);
	lb_plane_free(&ev->coded_importance);
	lb_plane_free(&ev->shown);
	lb_plane_free(&ev->decoded);
	lb_plane_free(&ev->lowban_picture);
	lb_plane_free(&ev->h264_picture);
	lb_plane_free(&ev->offset_picture);
	lb_plane_free(&ev->try_picture);
	lb_bytes_free(&ev->h264_bytes);
	lb_bytes_free(&ev->offset_bytes);
	lb_bytes_free(&ev->try_bytes);
	lb_packet_free(&ev->packet);
	if (ev->points != NULL)
	{
		dd_free(ev->alloc, ev->points, sizeof *ev->points);
	}
	if (ev->coded_points != NULL)
	{
		dd_free(ev->alloc, ev->coded_points, sizeof *ev->coded_points);
	}
}

/* Called on lb_run_on_mta's thread, in the apartment Media Foundation needs. */
int lb_run_sample_evaluation(const dd_allocator* alloc)
{
	static evaluation ev;
	const bool media = lb_media_start();
	dd_error error;
	char line[320];
	int32_t result = 1;
	lb_h264_settings probe = lb_h264_default_settings();
	lb_h264_wire* wire = NULL;
	bool active;
	memset(&error, 0, sizeof error);
	lb_codec_init();
	/* The scores need the baseline from the first frame, so an evaluation waits for Windows' encoder to be tested where
	   a call goes on without it. */
	(void)lb_h264_check(true, NULL);
	evaluation_init(&ev, alloc);
	if (ev.points == NULL || ev.coded_points == NULL)
	{
		print_line("evaluation not run: out of memory\n");
	}
	else if (lb_face_detector_create(alloc, &ev.detector, &error) != DD_OK)
	{
		(void)snprintf(line, sizeof line, "evaluation not run: %s\n", error.text);
		print_line(line);
	}
	else
	{
		result = evaluate_stills(&ev);
		evaluate_clips(&ev);
	}
	evaluation_free(&ev);

	(void)snprintf(line, sizeof line, "packet_hz,%d\n", (int)LB_PACKET_HZ);
	print_line(line);
	(void)snprintf(line, sizeof line, "packet_cap_bytes,%zu\n", (size_t)LB_PACKET_CAP_BYTES);
	print_line(line);
	(void)snprintf(line, sizeof line, "call_kbit_per_second,%d\n", (int)LB_CALL_KBIT_PER_SECOND);
	print_line(line);

	/* An encoder that refuses region of interest offsets codes the face-offset columns exactly like the uniform ones;
	   this says which happened. */
	probe.width = FRAME_WIDTH / LB_CODED_SCALE;
	probe.height = FRAME_HEIGHT / LB_CODED_SCALE;
	probe.frames_per_second = LB_PACKET_HZ;
	probe.kbit_per_second = LB_CALL_KBIT_PER_SECOND;
	probe.face_offset = LB_BASELINE_FACE_OFFSET;
	active = lb_h264_open(&probe, alloc, &wire, &error) == DD_OK && lb_h264_face_offset_active(wire);
	lb_h264_close(wire);
	(void)snprintf(line, sizeof line, "h264_face_offset_active,%d\n", active ? 1 : 0);
	print_line(line);
	(void)snprintf(line, sizeof line, "audio_link_allowance_kbit_per_second,%.1f\n", lb_audio_link_kbit_per_second());
	print_line(line);

	lb_media_stop(media);
	return (int)result;
}

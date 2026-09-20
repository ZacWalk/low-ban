/* low-ban's media suite: the H.264 baseline wire, MP4 clip recording and replay, YUV4MPEG2 replay, stills, and the
   full call session. */

#include "low_ban_test.h"

#include "baseline.h"
#include "capture.h"
#include "codec.h"
#include "session.h"
#include "warp.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- H.264 baseline ---------------------------------------------------------------------------------------------- */

static void scan_annex_b(const dd_view_u8 bytes, bool* has_sps, bool* no_extra_units)
{
	for (size_t i = 0; i + 3 < bytes.len; ++i)
	{
		if (bytes.p[i] == 0 && bytes.p[i + 1] == 0 && bytes.p[i + 2] == 1)
		{
			const int32_t unit = (int32_t)(bytes.p[i + 3] & 0x1f);
			if (unit == 7)
			{
				*has_sps = true;
			}
			if (unit == 6 || unit == 9)
			{
				*no_extra_units = false;
			}
		}
	}
}

static bool run_still_h264(const dd_allocator* alloc, const lb_h264_settings* base, const lb_plane* scene,
                           const lb_rect box, const int32_t offset, lb_plane* decoded, size_t* size, dd_error* error)
{
	lb_h264_settings fixed = *base;
	lb_h264_wire* one = NULL;
	lb_bytes bytes;
	bool ok = false;
	fixed.kbit_per_second = 0;
	fixed.quantizer = 36;
	fixed.face_offset = offset;
	lb_bytes_init(&bytes, alloc);
	if (lb_h264_open(&fixed, alloc, &one, error) == DD_OK &&
	    lb_h264_encode(one, scene, &box, 1, &bytes, error) == DD_OK &&
	    lb_h264_decode(one, lb_bytes_view(&bytes), decoded, error) == DD_OK && !lb_plane_empty(decoded))
	{
		ok = offset == 0 || lb_h264_face_offset_active(one);
	}
	*size = bytes.len;
	lb_h264_close(one);
	lb_bytes_free(&bytes);
	return ok;
}

static double box_mse(const lb_plane* scene, const lb_plane* decoded, const lb_rect box)
{
	double total = 0.0;
	for (int32_t y = box.top; y <= box.bottom; ++y)
	{
		for (int32_t x = box.left; x <= box.right; ++x)
		{
			const double d = (double)lb_plane_at(decoded, x, y) - (double)lb_plane_at(scene, x, y);
			total += d * d;
		}
	}
	return total / (double)(lb_rect_width(box) * lb_rect_height(box));
}

/* Asking whether H.264 is safe never waits: the first ask in a process starts Windows' test of the encoder and answers
   long before its child can have coded a frame, and only a caller that waits meets the answer. It runs first in the
   first suite that opens the encoder, so its ask is the process's first. */
static void h264_check(dd_test* t)
{
	dd_error asked_error;
	dd_error answer_error;
	memset(&asked_error, 0, sizeof asked_error);
	memset(&answer_error, 0, sizeof answer_error);
	const dd_status asked = lb_h264_check(false, &asked_error);
	const dd_status answer = lb_h264_check(true, &answer_error);
	/* the first ask has no answer yet, or there is no encoder to test, and says which */
	DD_EXPECT(t, (asked == DD_TIMEOUT || asked == DD_UNSUPPORTED) && asked_error.text[0] != '\0');
	/* waiting meets the answer, a no with its reason */
	DD_EXPECT(t, answer == DD_OK || (answer == DD_UNSUPPORTED && answer_error.text[0] != '\0'));
	/* and the answer stands, without waiting */
	DD_EXPECT(t, lb_h264_check(false, NULL) == answer);
}

/* True when this thread entered the media apartment and must leave it; a thread that could not is skipped. */
static bool enter_media(void)
{
	bool entered = false;
	dd_error error;
	memset(&error, 0, sizeof error);
	return lb_media_thread_enter(&entered, &error) == DD_OK && entered;
}

static void baseline(dd_test* t)
{
	const bool media = enter_media();
	bool started;
	lb_h264_settings settings;
	lb_h264_wire* wire = NULL;
	dd_error error;
	lb_plane scene;
	lb_plane frame;
	lb_plane picture;
	lb_plane plain_picture;
	lb_plane offset_picture;
	lb_bytes bytes;
	lb_geometry* rest_g;
	lb_geometry* step_g;

	if (!media)
	{
		dd_test_skip(t, "could not enter media thread");
		return;
	}
	started = lb_media_start();
	settings = lb_h264_default_settings();
	settings.width = 320;
	settings.height = 240;
	settings.frames_per_second = LB_PACKET_HZ;
	settings.kbit_per_second = LB_CALL_KBIT_PER_SECOND;
	settings.face_offset = LB_BASELINE_FACE_OFFSET;
	memset(&error, 0, sizeof error);

	/* Opening never waits for Windows' encoder to be tested; a test waits, so that it meets the answer. */
	(void)lb_h264_check(true, NULL);
	if (lb_h264_open(&settings, t->alloc, &wire, &error) != DD_OK)
	{
		dd_test_skip(t, error.text[0] != '\0' ? error.text : "H.264 baseline unavailable");
		lb_media_stop(started);
		lb_media_thread_leave();
		return;
	}

	lb_plane_init(&scene, t->alloc);
	lb_plane_init(&frame, t->alloc);
	lb_plane_init(&picture, t->alloc);
	lb_plane_init(&plain_picture, t->alloc);
	lb_plane_init(&offset_picture, t->alloc);
	lb_bytes_init(&bytes, t->alloc);
	rest_g = lbt_geometry(t);
	step_g = lbt_geometry(t);

	if (rest_g != NULL && step_g != NULL && DD_EXPECT(t, lbt_textured_scene(&scene, 320, 240)))
	{
		lb_point rest[LB_FACE_POINT_COUNT];
		bool round_trips = true;
		bool first_has_parameter_sets = false;
		bool only_needed_units = true;
		int64_t bytes_after_first = 0;
		double rate;
		lb_reconstruction_quality quality;
		char note[160];
		const lb_rect box = lb_rect_from_size(100, 60, 120, 120);
		size_t plain_size = 0;
		size_t offset_size = 0;

		lbt_synthetic_face(160, 120, 120, 0, rest);
		(void)lb_geometry_add(rest_g, rest, LB_FACE_POINT_COUNT);

		for (int32_t i = 0; i < 45; ++i)
		{
			lb_point moved[LB_FACE_POINT_COUNT];
			const lb_rect face_box = lb_rect_from_size(100 + i, 60, 120, 120);
			bool has_sps = false;
			lbt_synthetic_face(160 + i, 120, 120, i % 10, moved);
			memset(step_g, 0, sizeof *step_g);
			(void)lb_geometry_add(step_g, moved, LB_FACE_POINT_COUNT);
			bool warped = false;
			(void)lb_warp_faces(&scene, rest_g, step_g, &frame, &warped);
			round_trips = round_trips && !lb_plane_empty(&frame) &&
			              lb_h264_encode(wire, &frame, &face_box, 1, &bytes, &error) == DD_OK && bytes.len > 0 &&
			              lb_h264_decode(wire, lb_bytes_view(&bytes), &picture, &error) == DD_OK;
			scan_annex_b(lb_bytes_view(&bytes), &has_sps, &only_needed_units);
			if (i == 0)
			{
				first_has_parameter_sets = has_sps;
			}
			else
			{
				bytes_after_first += (int64_t)bytes.len;
			}
		}
		rate = (double)bytes_after_first * 8.0 / (44.0 / (double)LB_PACKET_HZ) / 1000.0;
		quality = lb_measure_quality(&frame, &picture, NULL);
		(void)snprintf(note, sizeof note, "%.1f kbit/s after the first frame, last frame %.1f dB", rate, quality.psnr);
		dd_test_note(t, note);
		/* every frame crosses the H.264 wire and decodes */
		DD_EXPECT(t, round_trips);
		/* the H.264 wire carries the parameter sets but no delimiters or SEI */
		DD_EXPECT(t, first_has_parameter_sets && only_needed_units);
		/* the H.264 wire holds near its constant rate */
		DD_EXPECT(t, rate < (double)LB_CALL_KBIT_PER_SECOND * 1.5);
		/* the H.264 receiver gets a usable picture */
		DD_EXPECT(t, quality.psnr > 24.0);

		/* At a fixed quantiser the face offset can only spend more bytes inside the box. */
		lb_h264_close(wire);
		wire = NULL;
		memset(&error, 0, sizeof error);
		if (!run_still_h264(t->alloc, &settings, &scene, box, 0, &plain_picture, &plain_size, &error) ||
		    !run_still_h264(t->alloc, &settings, &scene, box, -12, &offset_picture, &offset_size, &error))
		{
			dd_test_skip(t,
			             error.text[0] != '\0' ? error.text : "the encoder does not accept region of interest offsets");
		}
		else
		{
			const double plain_err = box_mse(&scene, &plain_picture, box);
			const double offset_err = box_mse(&scene, &offset_picture, box);
			(void)snprintf(note, sizeof note, "face box error %.1f without the offset, %.1f with it", plain_err,
			               offset_err);
			dd_test_note(t, note);
			/* the face offset buys a finer face */
			DD_EXPECT(t, offset_err < plain_err && offset_size > plain_size);
		}
	}

	lbt_geometry_free(t, step_g);
	lbt_geometry_free(t, rest_g);
	lb_bytes_free(&bytes);
	lb_plane_free(&offset_picture);
	lb_plane_free(&plain_picture);
	lb_plane_free(&picture);
	lb_plane_free(&frame);
	lb_plane_free(&scene);
	lb_h264_close(wire);
	lb_media_stop(started);
	lb_media_thread_leave();
}

/* ---- Clip recording and replay ----------------------------------------------------------------------------------- */

static void clip(dd_test* t)
{
	const bool media = enter_media();
	bool started;
	uint8_t path_storage[4096];
	dd_string path;
	dd_error error;
	lb_clip_writer* writer = NULL;
	lb_plane scene;
	lb_frame written[10];

	if (!media)
	{
		dd_test_skip(t, "could not enter media thread");
		return;
	}
	started = lb_media_start();
	memset(&error, 0, sizeof error);
	path = lbt_temp_path(t, "clip.mp4", dd_slice_u8_make(path_storage, sizeof path_storage));
	if (path.len == 0 || lb_clip_writer_open(path, 640, 480, LB_PACKET_HZ, t->alloc, &writer, &error) != DD_OK)
	{
		dd_test_skip(t, error.text[0] != '\0' ? error.text : "clip recording unavailable");
		lb_media_stop(started);
		lb_media_thread_leave();
		return;
	}

	lb_plane_init(&scene, t->alloc);
	for (int32_t i = 0; i < 10; ++i)
	{
		lb_frame_init(&written[i], t->alloc);
	}

	{
		bool writes = true;
		int32_t written_frames;
		dd_status close_status;
		lb_clip_reader* reader = NULL;
		lb_frame frame;

		for (int32_t i = 0; i < 10; ++i)
		{
			writes = writes && lbt_textured_scene(&scene, 640, 480) && lbt_grey_frame(&written[i], &scene);
			if (writes)
			{
				for (int32_t y = 0; y < 480; ++y)
				{
					uint8_t* row = lb_plane_row(&written[i].luma, y);
					for (int32_t x = 0; x < 640; ++x)
					{
						row[x] = lb_clamp_u8((int32_t)row[x] + (x + i * 8 < 320 ? -30 : 30));
					}
				}
				writes = lb_clip_writer_write(writer, &written[i], &error) == DD_OK;
			}
		}
		written_frames = lb_clip_writer_frames(writer);
		close_status = lb_clip_writer_close(writer, &error);
		writer = NULL;
		/* a clip records and finishes */
		DD_EXPECT(t, writes && written_frames == 10 && close_status == DD_OK);

		lb_frame_init(&frame, t->alloc);
		/* a recorded clip opens for replay */
		if (DD_EXPECT_OK(t, lb_clip_reader_open(path, 640, 480, t->alloc, &reader, &error)))
		{
			double seconds = 0.0;
			double previous = -1.0;
			int32_t frames = 0;
			bool ordered = true;
			bool ended = false;
			double worst = 1000.0;
			dd_status read_status;
			char note[128];

			memset(&error, 0, sizeof error);
			while ((read_status = lb_clip_reader_read(reader, &frame, &seconds, &ended, &error)) == DD_OK && !ended)
			{
				ordered = ordered && seconds > previous;
				previous = seconds;
				if (frames < 10)
				{
					const double psnr = lb_measure_quality(&written[frames].luma, &frame.luma, NULL).psnr;
					if (psnr < worst)
					{
						worst = psnr;
					}
				}
				++frames;
			}
			lb_clip_reader_close(reader);
			(void)snprintf(note, sizeof note, "%d frames replayed, worst %.1f dB", (int)frames, worst);
			dd_test_note(t, note);
			/* every frame replays in order */
			DD_EXPECT(t, read_status == DD_OK && error.text[0] == '\0' && frames == 10 && ordered);
			/* a recorded clip is a faithful source */
			DD_EXPECT(t, worst > 30.0);
		}
		lb_frame_free(&frame);
	}

	for (int32_t i = 0; i < 10; ++i)
	{
		lb_frame_free(&written[i]);
	}
	lb_plane_free(&scene);
	lb_media_stop(started);
	lb_media_thread_leave();
}

/* ---- YUV4MPEG2 replay -------------------------------------------------------------------------------------------- */

static bool write_y4m_fixture(const dd_string path)
{
	static const char header[] = "YUV4MPEG2 W64 H36 F30:1 Ip A1:1 C420jpeg\n";
	static const char frame_tag[] = "FRAME\n";
	FILE* f = dd_test_open((const char*)path.p, "wb");
	bool ok;
	if (f == NULL)
	{
		return false;
	}
	ok = fwrite(header, 1, sizeof header - 1, f) == sizeof header - 1;
	for (int32_t frame = 0; ok && frame < 3; ++frame)
	{
		uint8_t row_luma[64];
		uint8_t chroma_cb[32 * 18];
		uint8_t chroma_cr[32 * 18];
		ok = fwrite(frame_tag, 1, sizeof frame_tag - 1, f) == sizeof frame_tag - 1;
		for (int32_t x = 0; x < 64; ++x)
		{
			row_luma[x] = (uint8_t)(x < 8 ? 16 : x >= 56 ? 235 : 100 + frame * 20);
		}
		for (int32_t y = 0; ok && y < 36; ++y)
		{
			ok = fwrite(row_luma, 1, sizeof row_luma, f) == sizeof row_luma;
		}
		memset(chroma_cb, 128, sizeof chroma_cb);
		memset(chroma_cr, 90, sizeof chroma_cr);
		ok = ok && fwrite(chroma_cb, 1, sizeof chroma_cb, f) == sizeof chroma_cb &&
		     fwrite(chroma_cr, 1, sizeof chroma_cr, f) == sizeof chroma_cr;
	}
	return fclose(f) == 0 && ok;
}

/* A wide YUV4MPEG2 stream is cropped about its centre to the capture's shape - the outer bands here never reach the
   frame - and scaled, and its frames keep the stream's rate. */
static void y4m(dd_test* t)
{
	uint8_t path_storage[4096];
	const dd_string path = lbt_temp_path(t, "stream.y4m", dd_slice_u8_make(path_storage, sizeof path_storage));
	lb_clip_reader* reader = NULL;
	dd_error error;
	lb_frame frame;

	if (path.len == 0 || !DD_EXPECT(t, write_y4m_fixture(path)))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	lb_frame_init(&frame, t->alloc);
	if (DD_EXPECT_OK(t, lb_clip_reader_open(path, 32, 24, t->alloc, &reader, &error)))
	{
		double seconds = 0.0;
		int32_t frames = 0;
		bool exact = true;
		bool ended = false;
		dd_status status;
		while ((status = lb_clip_reader_read(reader, &frame, &seconds, &ended, &error)) == DD_OK && !ended)
		{
			const uint8_t expected = (uint8_t)(100 + frames * 20);
			exact = exact && lb_frame_width(&frame) == 32 && lb_frame_height(&frame) == 24 &&
			        lb_plane_at(&frame.luma, 0, 0) == expected && lb_plane_at(&frame.luma, 31, 23) == expected &&
			        lb_plane_at(&frame.luma, 16, 12) == expected && lb_plane_at(&frame.cb, 8, 20) == 128 &&
			        lb_plane_at(&frame.cr, 15, 0) == 90 && fabs(seconds - (double)frames / 30.0) < 1e-9;
			++frames;
		}
		lb_clip_reader_close(reader);
		/* a y4m stream replays cropped to the capture's shape at its own frame rate */
		DD_EXPECT(t, status == DD_OK && exact && frames == 3 && error.text[0] == '\0');
	}
	lb_frame_free(&frame);
}

/* A stream two pixels wide has no middle at 4:3 - its crop would be no rows tall - so it is refused as it opens,
   before any frame is scaled from outside the picture. */
static void y4m_too_small(dd_test* t)
{
	static const char header[] = "YUV4MPEG2 W2 H64 F15:1 C420\nFRAME\n";
	uint8_t samples[2 * 64 + 2 * 32];
	uint8_t path_storage[4096];
	const dd_string path = lbt_temp_path(t, "narrow.y4m", dd_slice_u8_make(path_storage, sizeof path_storage));
	lb_clip_reader* reader = NULL;
	dd_error error;
	FILE* f;
	bool written;
	dd_status status;

	if (path.len == 0)
	{
		return;
	}
	memset(samples, 128, sizeof samples);
	f = dd_test_open((const char*)path.p, "wb");
	written = f != NULL && fwrite(header, 1, sizeof header - 1, f) == sizeof header - 1 &&
	          fwrite(samples, 1, sizeof samples, f) == sizeof samples;
	written = f != NULL && fclose(f) == 0 && written;
	if (!DD_EXPECT(t, written))
	{
		return;
	}
	memset(&error, 0, sizeof error);
	status = lb_clip_reader_open(path, 32, 24, t->alloc, &reader, &error);
	lb_clip_reader_close(reader);
	/* the clip is refused, with the reason, and no reader is left open */
	DD_EXPECT(t, status == DD_UNSUPPORTED && reader == NULL && error.text[0] != '\0');
}

/* Writes bytes as a YUV4MPEG2 stream, opens it and reads it to its end or to the first status that is not DD_OK: that
   status, the frames read before it, and whether the stream ended cleanly at its end. */
typedef struct y4m_outcome
{
	dd_status status;
	int32_t frames;
	bool ended;
} y4m_outcome;

static y4m_outcome read_stream(dd_test* t, const char* name, const uint8_t* bytes, size_t len)
{
	y4m_outcome out = {DD_OK, 0, false};
	uint8_t path_storage[4096];
	const dd_string path = lbt_temp_path(t, name, dd_slice_u8_make(path_storage, sizeof path_storage));
	lb_clip_reader* reader = NULL;
	dd_error error;
	lb_frame frame;
	FILE* f = path.len != 0 ? dd_test_open((const char*)path.p, "wb") : NULL;
	memset(&error, 0, sizeof error);
	lb_frame_init(&frame, t->alloc);
	if (f == NULL || fwrite(bytes, 1, len, f) != len || fclose(f) != 0)
	{
		out.status = DD_IO;
	}
	else
	{
		out.status = lb_clip_reader_open(path, 32, 24, t->alloc, &reader, &error);
	}
	while (out.status == DD_OK && reader != NULL)
	{
		double seconds = 0.0;
		bool ended = false;
		out.status = lb_clip_reader_read(reader, &frame, &seconds, &ended, &error);
		if (out.status == DD_OK && ended)
		{
			out.ended = true;
			break;
		}
		if (out.status == DD_OK)
		{
			++out.frames;
		}
	}
	lb_clip_reader_close(reader);
	lb_frame_free(&frame);
	return out;
}

/* A clip line that is not a frame, a frame line too long to be one, a frame cut short and a header too long are damage:
   each is refused with its own status and never mistaken for the clip's end. A FRAME line may carry parameters after a
   space, and a stream that stops between frames ends cleanly. */
static void y4m_damaged(dd_test* t)
{
	static const char header[] = "YUV4MPEG2 W64 H36 F30:1 C420\n";
	enum
	{
		frame_bytes = 64 * 36 + 2 * (32 * 18)
	};
	static uint8_t stream[8192];
	size_t n;
	y4m_outcome out;

	memcpy(stream, header, sizeof header - 1);
	n = sizeof header - 1;
	memcpy(stream + n, "FRAMEX\n", 7);
	out = read_stream(t, "framex.y4m", stream, n + 7);
	DD_EXPECT(t, out.status == DD_MALFORMED && !out.ended && out.frames == 0);

	n = sizeof header - 1;
	memcpy(stream + n, "FRAME ", 6);
	memset(stream + n + 6, 'a', 1100);
	stream[n + 6 + 1100] = '\n';
	out = read_stream(t, "long_frame.y4m", stream, n + 6 + 1100 + 1);
	DD_EXPECT(t, out.status == DD_MALFORMED && !out.ended && out.frames == 0);

	n = sizeof header - 1;
	memcpy(stream + n, "FRAME\n", 6);
	memset(stream + n + 6, 128, 100);
	out = read_stream(t, "short_frame.y4m", stream, n + 6 + 100);
	DD_EXPECT(t, out.status == DD_TRUNCATED && !out.ended && out.frames == 0);

	n = sizeof header - 1;
	memcpy(stream + n, "FRAME Ixyz\n", 11);
	memset(stream + n + 11, 128, frame_bytes);
	memcpy(stream + n + 11 + frame_bytes, "FRAME\n", 6);
	memset(stream + n + 17 + frame_bytes, 128, frame_bytes);
	out = read_stream(t, "parameters.y4m", stream, n + 17 + 2 * frame_bytes);
	DD_EXPECT(t, out.status == DD_OK && out.ended && out.frames == 2);

	memcpy(stream, "YUV4MPEG2 ", 10);
	memset(stream + 10, 'a', 1100);
	stream[10 + 1100] = '\n';
	out = read_stream(t, "long_header.y4m", stream, 10 + 1100 + 1);
	DD_EXPECT(t, out.status == DD_MALFORMED);
}

/* ---- Stills ------------------------------------------------------------------------------------------------------ */

static void put_u32_be(uint8_t* p, uint32_t v)
{
	p[0] = (uint8_t)(v >> 24);
	p[1] = (uint8_t)(v >> 16);
	p[2] = (uint8_t)(v >> 8);
	p[3] = (uint8_t)v;
}

/* PNG's CRC-32, over a chunk's type and data. */
static uint32_t png_crc(const uint8_t* p, size_t n)
{
	uint32_t c = 0xFFFFFFFFu;
	for (size_t i = 0; i < n; ++i)
	{
		c ^= p[i];
		for (int bit = 0; bit < 8; ++bit)
		{
			c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
		}
	}
	return c ^ 0xFFFFFFFFu;
}

/* One chunk at out: its length, type, data and CRC. The bytes written. */
static size_t png_chunk(uint8_t* out, const char* type, const uint8_t* data, uint32_t len)
{
	put_u32_be(out, len);
	memcpy(out + 4, type, 4);
	if (len != 0)
	{
		memcpy(out + 8, data, len);
	}
	put_u32_be(out + 8 + len, png_crc(out + 4, (size_t)len + 4));
	return (size_t)len + 12;
}

/* A PNG whose header says 8200 x 8200, past the 8192 x 8192 a still may have, is refused from its header: the decoder
   never makes room for its 67 million pixels. Its pixels are an empty stream, so a decode that went on would fail
   for a different reason. */
static void still_too_large(dd_test* t)
{
	static const uint8_t signature[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
	static const uint8_t empty_stream[] = {0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01};
	const uint32_t side = 8200;
	uint8_t header[13];
	uint8_t png[128];
	uint8_t path_storage[4096];
	const dd_string path = lbt_temp_path(t, "huge.png", dd_slice_u8_make(path_storage, sizeof path_storage));
	lb_frame frame;
	dd_error error;
	size_t n = 0;
	FILE* f;
	bool written;

	if (path.len == 0)
	{
		return;
	}
	put_u32_be(header, side);
	put_u32_be(header + 4, side);
	header[8] = 8;  /* bit depth */
	header[9] = 0;  /* greyscale */
	header[10] = 0; /* deflate */
	header[11] = 0; /* adaptive filtering */
	header[12] = 0; /* not interlaced */
	memcpy(png, signature, sizeof signature);
	n += sizeof signature;
	n += png_chunk(png + n, "IHDR", header, sizeof header);
	n += png_chunk(png + n, "IDAT", empty_stream, sizeof empty_stream);
	n += png_chunk(png + n, "IEND", NULL, 0);
	f = dd_test_open((const char*)path.p, "wb");
	written = f != NULL && fwrite(png, 1, n, f) == n;
	written = f != NULL && fclose(f) == 0 && written;
	if (!DD_EXPECT(t, written))
	{
		return;
	}

	memset(&error, 0, sizeof error);
	lb_frame_init(&frame, t->alloc);
	const lb_still_result result = lb_load_still(path, 64, 48, &frame, &error);
	lb_frame_free(&frame);
	if (result == LB_STILL_UNSUPPORTED)
	{
		dd_test_skip(t, "this system decodes no pictures");
		return;
	}
	/* the still is refused for its size, and says so */
	DD_EXPECT(t, result == LB_STILL_FAILED && error.status == DD_LIMIT && error.text[0] != '\0');
	/* nothing near its pixels' size was ever allocated */
	DD_EXPECT(t, t->tally.peak_bytes < (uint64_t)side * side);
}

/* ---- Call session ------------------------------------------------------------------------------------------------ */

/* The call session on synthetic frames and landmarks at a camera's 30 frames a second. */
static void session(dd_test* t)
{
	const bool media = enter_media();
	const bool started = media ? lb_media_start() : false;
	lb_plane scene;
	lb_plane luma;
	lb_frame frame;
	lb_geometry* rest_g = lbt_geometry(t);
	lb_geometry* step_g = lbt_geometry(t);
	lb_call_session* call = NULL;
	lb_render_state state;
	dd_error error;

	lb_plane_init(&scene, t->alloc);
	lb_plane_init(&luma, t->alloc);
	lb_frame_init(&frame, t->alloc);
	lb_render_state_init(&state, t->alloc);
	memset(&error, 0, sizeof error);
	/* A call's baseline waits a tick at a time for Windows' encoder to be tested; this one opens on its first. */
	(void)lb_h264_check(true, NULL);

	if (rest_g != NULL && step_g != NULL && DD_EXPECT(t, lbt_textured_scene(&scene, 640, 480)) &&
	    DD_EXPECT_OK(t, lb_call_session_create(t->alloc, &call, &error)))
	{
		lb_point rest[LB_FACE_POINT_COUNT];
		const lb_session_options options = {.baseline_face_offset = true};
		const lb_session_totals* sums;
		double share;
		char note[192];

		lbt_synthetic_face(320, 240, 220, 0, rest);
		(void)lb_geometry_add(rest_g, rest, LB_FACE_POINT_COUNT);

		for (int32_t i = 0; i < 90; ++i)
		{
			lb_face_analysis faces;
			memset(&faces, 0, sizeof faces);
			faces.count = 1;
			faces.confidence = 90;
			faces.faces[0].point_count = LB_FACE_POINT_COUNT;
			lbt_synthetic_face(320 + i, 240, 220, (i / 3) % 12, faces.faces[0].points);
			faces.faces[0].box = lb_rect_from_size(200 + i, 150, 240, 240);
			faces.faces[0].confidence = 90;

			memset(step_g, 0, sizeof *step_g);
			(void)lb_geometry_add(step_g, faces.faces[0].points, LB_FACE_POINT_COUNT);
			bool warped = false;
			(void)lb_warp_faces(&scene, rest_g, step_g, &luma, &warped);
			if (DD_EXPECT(t, !lb_plane_empty(&luma) && lbt_grey_frame(&frame, &luma)))
			{
				(void)DD_EXPECT_OK(t, lb_call_session_process(call, &frame, (double)i / 30.0, &faces, NULL, &options,
				                                              &state, NULL));
			}
		}

		sums = lb_call_session_totals(call);
		share = (double)LB_CALL_KBIT_PER_SECOND * 1000.0 / 8.0 / (double)LB_PACKET_HZ;
		(void)snprintf(note, sizeof note,
		               "%d ticks, %d packets after startup (%d warped), largest %zu bytes, %" PRId64
		               " of %.0f bytes, %.1f dB",
		               (int)sums->ticks, (int)sums->lowban_packets, (int)sums->lowban_warped_packets,
		               sums->lowban_largest_packet, sums->lowban_bytes, share * (double)(sums->ticks - 1),
		               state.lowban.quality.psnr);
		dd_test_note(t, note);

		/* the call's clock runs at 15 Hz */
		DD_EXPECT(t, sums->ticks >= 44 && sums->ticks <= 46);
		/* low-ban sends at most one packet a tick */
		DD_EXPECT(t, sums->lowban_packets <= sums->ticks - 1);
		/* every packet after startup fits its cap */
		DD_EXPECT(t, sums->lowban_largest_packet <= LB_PACKET_CAP_BYTES);
		/* low-ban spends no more than the call rate, landmarks included */
		DD_EXPECT(t, (double)sums->lowban_bytes <=
		                 share * (double)(sums->ticks - 1) + 16.0 * (double)sums->lowban_packets);
		/* moving landmarks warp the held face */
		DD_EXPECT(t, sums->lowban_warped_packets > 0);
		/* the low-ban receiver keeps a usable picture */
		DD_EXPECT(t, state.lowban.quality.psnr > 24.0);
		/* the link estimate adds audio and headers to the payload */
		DD_EXPECT(t, state.lowban.link_kbit_per_second >
		                 state.lowban.payload_kbit_per_second + lb_audio_link_kbit_per_second());

		if (state.baseline_status[0] != '\0')
		{
			dd_test_skip(t, state.baseline_status);
		}
		else
		{
			(void)snprintf(note, sizeof note, "%d H.264 frames, %.1f dB", (int)sums->baseline_frames,
			               state.baseline.quality.psnr);
			dd_test_note(t, note);
			/* H.264 runs at 15 frames a second */
			DD_EXPECT(t, sums->baseline_frames >= 40 && sums->baseline_frames <= 46);
			/* the H.264 receiver keeps a usable picture */
			DD_EXPECT(t, state.baseline.quality.psnr > 20.0);
		}
	}

	lb_call_session_destroy(call);
	lb_render_state_free(&state);
	lbt_geometry_free(t, step_g);
	lbt_geometry_free(t, rest_g);
	lb_frame_free(&frame);
	lb_plane_free(&luma);
	lb_plane_free(&scene);
	lb_media_stop(started);
	if (media)
	{
		lb_media_thread_leave();
	}
}

typedef struct refused_call
{
	lb_frame first;  /* the startup keyframe's picture */
	lb_frame second; /* every picture after it, unlike the first everywhere */
	int32_t ticks;   /* the call's length */
	int32_t runs;
	double psnr;   /* low-ban's receiver against the second at the end of the first run, never refused */
	bool baseline; /* the H.264 baseline is open */
} refused_call;

/* A call that opens on one picture and turns to another, so that its first packet after startup carries a change, then
   holds still. Fails, once the call is over, when any tick reported that memory ran out. */
static dd_status refused_call_run(dd_test* t, const dd_allocator* alloc, void* ctx)
{
	refused_call* call = (refused_call*)ctx;
	const lb_session_options options = {.baseline_face_offset = true};
	lb_face_analysis faces;
	lb_render_state state;
	lb_call_session* session = NULL;
	dd_error error;
	int32_t refused_tick = -1;
	memset(&faces, 0, sizeof faces);
	memset(&error, 0, sizeof error);
	lb_render_state_init(&state, alloc);
	const dd_status status = lb_call_session_create(alloc, &session, &error);
	for (int32_t tick = 0; status == DD_OK && tick < call->ticks; ++tick)
	{
		const lb_frame* frame = tick == 0 ? &call->first : &call->second;
		if (lb_call_session_process(session, frame, (double)tick / LB_PACKET_HZ, &faces, NULL, &options, &state,
		                            &error) != DD_OK)
		{
			refused_tick = tick;
		}
	}
	if (status == DD_OK && call->runs++ == 0)
	{
		call->psnr = state.lowban.quality.psnr;
	}
	else if (status == DD_OK && !call->baseline)
	{
		/* the receiver caught up with the still scene however the call's start went */
		DD_EXPECT(t, state.lowban.quality.psnr >= call->psnr - 1.0);
	}
	if (status == DD_OK && call->baseline)
	{
		/* a baseline that ran out of memory opens again on the next tick */
		DD_EXPECT(t, state.baseline_status[0] == '\0' || refused_tick == call->ticks - 1);
	}
	lb_call_session_destroy(session);
	lb_render_state_free(&state);
	return status != DD_OK ? status : refused_tick >= 0 ? DD_NO_MEMORY : DD_OK;
}

/* Refuses each allocation of a call, at a frame size of width by height, ticks long. */
static void refuse_call(dd_test* t, int32_t width, int32_t height, int32_t ticks, bool baseline)
{
	refused_call call;
	lb_plane scene;
	lb_plane_init(&scene, t->alloc);
	lb_frame_init(&call.first, t->alloc);
	lb_frame_init(&call.second, t->alloc);
	call.ticks = ticks;
	call.runs = 0;
	call.psnr = 0.0;
	call.baseline = baseline;
	if (DD_EXPECT(t, lbt_textured_scene(&scene, width, height) && lbt_grey_frame(&call.first, &scene)))
	{
		for (int32_t y = 0; y < scene.height; ++y)
		{
			uint8_t* row = lb_plane_row(&scene, y);
			for (int32_t x = 0; x < scene.width; ++x)
			{
				row[x] = (uint8_t)(255 - row[x]);
			}
		}
		if (DD_EXPECT(t, lbt_grey_frame(&call.second, &scene)))
		{
			dd_test_refuse_each(t, refused_call_run, &call);
			/* the receiver shows the still scene */
			DD_EXPECT(t, baseline || call.psnr > 30.0);
		}
	}
	lb_frame_free(&call.second);
	lb_frame_free(&call.first);
	lb_plane_free(&scene);
}

/* #116: any allocation of a call's opening ticks refused, the startup keyframe's or the first packet after it, is
   reported, and the receiver is not left behind the sender: a packet it could not take restarts both ends. Coded at
   81x61, a size H.264 cannot take, the baseline stays closed and every allocation is low-ban's; low-ban allocates
   nothing once its sizes settle, so the call's last ten ticks are a still scene for the receiver to catch up in. */
static void session_refused(dd_test* t)
{
	refuse_call(t, 162, 122, 12, false);
}

/* Any allocation of the H.264 baseline's refused is reported, and the baseline opens again rather than stopping for
   the rest of the call. It allocates every frame, so the call is short, and a refusal on its last tick leaves no tick
   to open again in. */
static void session_baseline_refused(dd_test* t)
{
	const bool media = enter_media();
	const bool started = media ? lb_media_start() : false;
	lb_h264_settings settings = lb_h264_default_settings();
	settings.width = 160;
	settings.height = 120;
	settings.frames_per_second = LB_PACKET_HZ;
	settings.kbit_per_second = LB_CALL_KBIT_PER_SECOND;
	lb_h264_wire* wire = NULL;
	dd_error error;
	memset(&error, 0, sizeof error);
	if (!media)
	{
		dd_test_skip(t, "could not enter media thread");
		return;
	}
	(void)lb_h264_check(true, NULL);
	if (lb_h264_open(&settings, t->alloc, &wire, &error) != DD_OK)
	{
		dd_test_skip(t, error.text[0] != '\0' ? error.text : "H.264 baseline unavailable");
	}
	else
	{
		lb_h264_close(wire);
		refuse_call(t, settings.width * LB_CODED_SCALE, settings.height * LB_CODED_SCALE, 3, true);
	}
	lb_media_stop(started);
	lb_media_thread_leave();
}

/* A state of w by h with every picture and value set, as the analysis thread leaves one. */
static bool filled_state(lb_render_state* s, int32_t w, int32_t h, uint8_t seed)
{
	if (!lb_bytes_resize(&s->source_bgra, (size_t)w * (size_t)h * 4u) || !lb_plane_resize(&s->lowban.picture, w, h) ||
	    !lb_plane_resize(&s->baseline.picture, w / 2, h / 2))
	{
		return false;
	}
	memset(s->source_bgra.p, seed, s->source_bgra.len);
	lb_plane_fill(&s->lowban.picture, (uint8_t)(seed + 1));
	lb_plane_fill(&s->baseline.picture, (uint8_t)(seed + 2));
	s->width = w;
	s->height = h;
	s->face_count = 1;
	s->faces[0] = lb_rect_from_size(1, 2, 3, 4);
	s->lowban.quality.psnr = 30.0 + seed;
	(void)snprintf(s->baseline_status, sizeof s->baseline_status, "status %u", (unsigned)seed);
	return true;
}

static bool same_state(const lb_render_state* a, const lb_render_state* b)
{
	return a->width == b->width && a->height == b->height && a->face_count == b->face_count &&
	       memcmp(&a->faces[0], &b->faces[0], sizeof a->faces[0]) == 0 &&
	       a->lowban.quality.psnr == b->lowban.quality.psnr && strcmp(a->baseline_status, b->baseline_status) == 0 &&
	       a->source_bgra.len == b->source_bgra.len &&
	       memcmp(a->source_bgra.p, b->source_bgra.p, a->source_bgra.len) == 0 &&
	       lb_plane_eq(&a->lowban.picture, &b->lowban.picture) &&
	       lb_plane_eq(&a->baseline.picture, &b->baseline.picture);
}

/* #121: the window copies the engine's result while holding its lock, so the copy allocates nothing: the room is
   reserved first, outside the lock, and a copy short of room refuses whole. */
static void render_state_reserved(dd_test* t)
{
	lb_render_state small;
	lb_render_state large;
	lb_render_state shown;
	lb_render_state_init(&small, t->alloc);
	lb_render_state_init(&large, t->alloc);
	lb_render_state_init(&shown, t->alloc);
	if (DD_EXPECT(t, filled_state(&small, 32, 16, 10) && filled_state(&large, 64, 48, 20)))
	{
		/* with no room yet, the copy refuses and changes nothing */
		DD_EXPECT(t, !lb_render_state_copy_reserved(&shown, &small) && shown.width == 0 && shown.source_bgra.len == 0);

		/* the room is reserved */
		DD_EXPECT(t, lb_render_state_reserve(&shown, lb_render_state_room(&small)));
		const uint64_t asked = t->tally.asked;
		/* with the room reserved, the copy takes everything */
		DD_EXPECT(t, lb_render_state_copy_reserved(&shown, &small) && same_state(&shown, &small));
		/* and allocates nothing */
		DD_EXPECT_EQ_U64(t, asked, t->tally.asked);

		/* a larger result than the room refuses whole, leaving the copy before it */
		DD_EXPECT(t, !lb_render_state_copy_reserved(&shown, &large) && same_state(&shown, &small));

		/* a refused reservation fails */
		dd_tally_refuse_nth(&t->tally, 2);
		DD_EXPECT(t, !lb_render_state_reserve(&shown, lb_render_state_room(&large)));
		t->tally.refuse_at = 0;
		/* and keeps what the state holds */
		DD_EXPECT(t, same_state(&shown, &small));

		/* reserved again, the larger result copies */
		DD_EXPECT(t, lb_render_state_reserve(&shown, lb_render_state_room(&large)) &&
		                 lb_render_state_copy_reserved(&shown, &large) && same_state(&shown, &large));
	}
	lb_render_state_free(&shown);
	lb_render_state_free(&large);
	lb_render_state_free(&small);
}

static const dd_test_case media_cases[] = {
	{"h264_check", h264_check},
	{"baseline", baseline},
	{"clip", clip},
	{"y4m", y4m},
	{"y4m_too_small", y4m_too_small},
	{"y4m_damaged", y4m_damaged},
	{"still_too_large", still_too_large},
	{"session", session},
	{"session_refused", session_refused},
	{"session_baseline_refused", session_baseline_refused},
	{"render_state_reserved", render_state_reserved},
};

const dd_test_suite lbt_media_suite = {"media", media_cases, sizeof media_cases / sizeof media_cases[0]};

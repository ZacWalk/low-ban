/* low-ban's codec suite: the range coder, the wire's packets - their budgets, their damage, what they settle to and how
   they follow motion - the quality metrics and the loop filter. */

#include "low_ban_test.h"

#include "codec.h"
#include "entropy.h"
#include "session.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- The range coder --------------------------------------------------------------------------------------------- */

enum
{
	DECISIONS = 4000,
	RAW_EVERY = 50,
	RAW_COUNT = DECISIONS / RAW_EVERY,
	VALUE_COUNT = 7
};

static const uint32_t coded_values[VALUE_COUNT] = {0, 1, 2, 5, 17, 300, 70000};

typedef struct entropy_source
{
	uint8_t bits[DECISIONS];
	uint32_t raw[RAW_COUNT];
} entropy_source;

static uint32_t next_random(uint32_t* seed)
{
	*seed = *seed * 1664525u + 1013904223u;
	return *seed >> 8;
}

static bool replay(const entropy_source* source, const dd_view_u8 input)
{
	lb_range_decoder in;
	lb_bit_model models[2];
	lb_bit_model prefix[4];
	lb_signed_models numbers;
	bool same = true;
	size_t raw_index = 0;
	lb_range_decoder_init(&in, input);
	lb_bit_models_init(models, 2);
	lb_bit_models_init(prefix, 4);
	lb_signed_models_init(&numbers);
	for (int32_t i = 0; i < DECISIONS; ++i)
	{
		same = same && lb_decode_bit(&in, &models[i & 1]) == (int32_t)source->bits[i];
		if (i % RAW_EVERY == 0)
		{
			same = same && lb_decode_bypass(&in, 12) == source->raw[raw_index];
			raw_index += 1;
		}
	}
	for (size_t v = 0; v < VALUE_COUNT; ++v)
	{
		same = same && lb_decode_golomb(&in, prefix, 4) == coded_values[v];
		same = same && lb_decode_signed(&in, &numbers) == -(int32_t)coded_values[v];
	}
	return same && lb_decoder_finished(&in);
}

/* A skewed source on two models, raw bits and integers, in a fixed pseudo-random order. */
static void entropy(dd_test* t)
{
	entropy_source source;
	uint32_t seed = 12345;
	size_t raw_count = 0;
	lb_bit_model models[2];
	lb_bit_model prefix[4];
	lb_signed_models numbers;
	lb_range_encoder out;
	lb_bytes damaged;
	size_t predicted;
	char note[160];
	lb_bit_models_init(models, 2);
	lb_bit_models_init(prefix, 4);
	lb_signed_models_init(&numbers);
	lb_range_encoder_init(&out, t->alloc);
	lb_bytes_init(&damaged, t->alloc);
	for (int32_t i = 0; i < DECISIONS; ++i)
	{
		source.bits[i] = (uint8_t)(next_random(&seed) % 10 == 0 ? 1 : 0);
		lb_encode_bit(&out, &models[i & 1], source.bits[i]);
		if (i % RAW_EVERY == 0)
		{
			source.raw[raw_count] = next_random(&seed) & 0xfff;
			lb_encode_bypass(&out, source.raw[raw_count], 12);
			raw_count += 1;
		}
	}
	for (size_t v = 0; v < VALUE_COUNT; ++v)
	{
		lb_encode_golomb(&out, prefix, 4, coded_values[v]);
		lb_encode_signed(&out, &numbers, -(int32_t)coded_values[v]);
	}
	predicted = lb_encoder_size_if_finished(&out);
	if (DD_EXPECT(t, lb_encoder_finish(&out)))
	{
		(void)snprintf(note, sizeof note, "4,000 decisions at 10%% ones, %zu raw bits and %d integers in %zu bytes",
		               raw_count * 12, VALUE_COUNT * 2, out.out.len);
		dd_test_note(t, note);
		/* the coder knows its exact length before it finishes */
		DD_EXPECT_EQ_U64(t, predicted, out.out.len);
		/* a skewed decision costs well under a bit */
		DD_EXPECT(t, (double)out.out.len < (double)DECISIONS * 0.6 / 8.0 + (double)(raw_count * 12 / 8) + 40.0);
		/* decisions, raw bits and integers round trip, consuming every byte */
		DD_EXPECT(t, replay(&source, lb_bytes_view(&out.out)));
		/* a truncated or padded stream is detected */
		if (DD_EXPECT(t, lb_bytes_assign(&damaged, lb_bytes_view(&out.out)) && lb_bytes_push(&damaged, 0)))
		{
			DD_EXPECT(t, !replay(&source, dd_view_u8_make(out.out.p, out.out.len - 1)) &&
			                 !replay(&source, lb_bytes_view(&damaged)));
		}
	}

	lb_bytes_free(&damaged);
	lb_range_encoder_free(&out);
}

/* ---- The wire ---------------------------------------------------------------------------------------------------- */

static lb_wire* make_wire(dd_test* t)
{
	lb_wire* w = NULL;
	dd_error err;
	memset(&err, 0, sizeof err);
	return DD_EXPECT_OK(t, lb_wire_create(t->alloc, &w, &err)) ? w : NULL;
}

/* One packet at the startup quality, without faces. */
static bool encode(lb_wire* w, const lb_plane* source, const lb_plane* importance, const lb_geometry* none,
                   const bool keyframe, const size_t max_bytes, lb_packet* packet)
{
	return lb_wire_encode(w, source, importance, none, keyframe, max_bytes, LB_STARTUP_QUALITY, packet, NULL) == DD_OK;
}

static bool decode(lb_wire* w, const lb_packet* packet, lb_plane* picture)
{
	return lb_wire_decode(w, lb_bytes_view(&packet->bytes), picture);
}

/* A packet coded and handed to the same wire's decoder. */
static bool send(lb_wire* w, const lb_plane* source, const lb_plane* importance, const lb_geometry* none,
                 const bool keyframe, const size_t max_bytes, lb_packet* packet, lb_plane* picture)
{
	return encode(w, source, importance, none, keyframe, max_bytes, packet) && decode(w, packet, picture);
}

/* Blocks of texture, each different, over the whole picture. */
static bool blocky_scene(lb_plane* frame)
{
	if (!lb_plane_resize(frame, 160, 120))
	{
		return false;
	}
	for (int32_t y = 0; y < 120; ++y)
	{
		for (int32_t x = 0; x < 160; ++x)
		{
			const int32_t local_x = x % 20;
			const int32_t local_y = y % 20;
			const int32_t block = x / 20 + y / 20;
			const double value = (double)(40 + block % 5 * 25 + local_x * (block % 3 + 1) +
			                              local_y * ((block + 1) % 3 + 1)) +
			                     30.0 * sin((double)local_x * 0.7 + (double)block) * sin((double)local_y * 0.5);
			lb_plane_row(frame, y)[x] = lb_clamp_u8((int32_t)lround(value));
		}
	}
	return true;
}

/* 32 everywhere, and 255 over the middle, where a face would be. */
static bool face_importance(lb_plane* importance, const int32_t width, const int32_t height)
{
	if (!lb_plane_resize(importance, width, height))
	{
		return false;
	}
	lb_plane_fill(importance, 32);
	for (int32_t y = 30; y < 90; ++y)
	{
		for (int32_t x = 40; x < 120; ++x)
		{
			lb_plane_row(importance, y)[x] = 255;
		}
	}
	return true;
}

static void codec(dd_test* t)
{
	lb_plane frame;
	lb_plane importance;
	lb_plane direct;
	lb_plane decoded;
	lb_plane inverted;
	lb_plane clean_decoded;
	lb_plane unprioritised;
	lb_plane damaged_picture;
	lb_packet keyframe;
	lb_packet delta;
	lb_packet clean_packet;
	lb_bytes damaged;
	lb_wire* wire = make_wire(t);
	lb_wire* clean = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane* planes[] = {&frame,    &importance,    &direct,        &decoded,
	                      &inverted, &clean_decoded, &unprioritised, &damaged_picture};
	lb_reconstruction_quality quality;
	bool rejected = true;
	for (size_t i = 0; i < sizeof planes / sizeof planes[0]; ++i)
	{
		lb_plane_init(planes[i], t->alloc);
	}
	lb_packet_init(&keyframe, t->alloc);
	lb_packet_init(&delta, t->alloc);
	lb_packet_init(&clean_packet, t->alloc);
	lb_bytes_init(&damaged, t->alloc);
	if (wire != NULL && clean != NULL && none != NULL &&
	    DD_EXPECT(t,
	              blocky_scene(&frame) && face_importance(&importance, 160, 120) && lb_plane_copy(&inverted, &frame)))
	{
		/* intra coding keeps the frame size and a usable picture */
		DD_EXPECT(t, lb_intra_picture(&frame, &importance, LB_STARTUP_QUALITY, &direct));
		quality = lb_measure_quality(&frame, &direct, &importance);
		DD_EXPECT(t, direct.width == frame.width && direct.height == frame.height && quality.psnr > 25.0);

		/* a keyframe contains every block, and its bytes match direct intra coding exactly */
		DD_EXPECT(t, encode(wire, &frame, &importance, none, true, 0, &keyframe) && keyframe.keyframe &&
		                 keyframe.updated_blocks == 20 * 15);
		DD_EXPECT(t, decode(wire, &keyframe, &decoded) && lb_plane_eq(&decoded, &direct));

		/* a delta obeys its byte budget, and updates a subset of blocks */
		for (size_t i = 0; i < lb_plane_size(&inverted); ++i)
		{
			inverted.pixels[i] = (uint8_t)(255 - frame.pixels[i]);
		}
		DD_EXPECT(t, encode(wire, &inverted, &importance, none, false, 256, &delta) && !delta.keyframe &&
		                 delta.bytes.len != 0 && delta.bytes.len <= 256);
		DD_EXPECT(t, delta.updated_blocks > 0 && delta.updated_blocks < 20 * 15);

		/* Every damaged copy - truncated, padded, an unknown flag, a foreign stream, a warp with no landmarks - is
		   turned away, and the decoder is left as it was: the real packet still applies afterwards and gives the
		   picture a clean decoder gives. */
		if (delta.bytes.len != 0)
		{
			rejected = rejected && !lb_wire_decode(wire, dd_view_u8_make(delta.bytes.p, delta.bytes.len - 1), &decoded);
			rejected = rejected && lb_bytes_assign(&damaged, lb_bytes_view(&delta.bytes)) &&
			           lb_bytes_push(&damaged, 0) && !lb_wire_decode(wire, lb_bytes_view(&damaged), &decoded);
			rejected = rejected && lb_bytes_assign(&damaged, lb_bytes_view(&delta.bytes));
			damaged.p[0] = (uint8_t)(delta.bytes.p[0] | 8);
			rejected = rejected && !lb_wire_decode(wire, lb_bytes_view(&damaged), &decoded);
			damaged.p[0] = (uint8_t)(delta.bytes.p[0] ^ 0x10);
			rejected = rejected && !lb_wire_decode(wire, lb_bytes_view(&damaged), &decoded);
			damaged.p[0] = (uint8_t)(delta.bytes.p[0] | 4);
			rejected = rejected && !lb_wire_decode(wire, lb_bytes_view(&damaged), &decoded);
		}
		DD_EXPECT(t, rejected);
		DD_EXPECT(t, send(clean, &frame, &importance, none, true, 0, &clean_packet, &clean_decoded) &&
		                 decode(wire, &delta, &decoded) &&
		                 send(clean, &inverted, &importance, none, false, 256, &clean_packet, &clean_decoded) &&
		                 lb_plane_eq(&decoded, &clean_decoded));

		/* face importance improves weighted error */
		DD_EXPECT(t, lb_intra_picture(&frame, NULL, LB_STARTUP_QUALITY, &unprioritised) &&
		                 quality.weighted_rmse < lb_measure_quality(&frame, &unprioritised, &importance).weighted_rmse);

		/* the weighted metric penalises errors in important face areas */
		if (DD_EXPECT(t, lb_plane_copy(&damaged_picture, &frame)))
		{
			lb_reconstruction_quality damaged_quality;
			for (int32_t y = 30; y < 90; ++y)
			{
				for (int32_t x = 40; x < 120; ++x)
				{
					lb_plane_row(&damaged_picture, y)[x] = 128;
				}
			}
			damaged_quality = lb_measure_quality(&frame, &damaged_picture, &importance);
			DD_EXPECT(t, damaged_quality.weighted_rmse > damaged_quality.rmse);
		}
	}

	lb_bytes_free(&damaged);
	lb_packet_free(&clean_packet);
	lb_packet_free(&delta);
	lb_packet_free(&keyframe);
	for (size_t i = 0; i < sizeof planes / sizeof planes[0]; ++i)
	{
		lb_plane_free(planes[i]);
	}
	lbt_geometry_free(t, none);
	lb_wire_destroy(clean);
	lb_wire_destroy(wire);
}

/* A flat mid-grey block quantises to nothing at all, and must still be in a keyframe. */
static void codec_flat_keyframe(dd_test* t)
{
	lb_plane flat;
	lb_plane decoded;
	lb_packet packet;
	lb_wire* wire = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane_init(&flat, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);
	if (wire != NULL && none != NULL && DD_EXPECT(t, lb_plane_resize(&flat, 64, 64)))
	{
		bool exact;
		lb_plane_fill(&flat, 128);
		exact = send(wire, &flat, NULL, none, true, 0, &packet, &decoded);
		for (size_t i = 0; exact && i < lb_plane_size(&decoded); ++i)
		{
			exact = decoded.pixels[i] == 128;
		}
		/* a featureless keyframe carries every block and reconstructs exactly */
		DD_EXPECT(t, packet.updated_blocks == 8 * 8 && exact);
	}
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&flat);
	lbt_geometry_free(t, none);
	lb_wire_destroy(wire);
}

/* The encoder holds what it sent, not the source, and must not mistake the difference for new work every packet. */
static void codec_settles(dd_test* t)
{
	lb_plane frame;
	lb_plane importance;
	lb_plane inverted;
	lb_plane decoded;
	lb_packet packet;
	lb_wire* wire = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane_init(&frame, t->alloc);
	lb_plane_init(&importance, t->alloc);
	lb_plane_init(&inverted, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);
	if (wire != NULL && none != NULL &&
	    DD_EXPECT(t,
	              blocky_scene(&frame) && face_importance(&importance, 160, 120) && lb_plane_copy(&inverted, &frame)))
	{
		bool decodes;
		int32_t packets = 0;
		char note[96];
		for (size_t i = 0; i < lb_plane_size(&inverted); ++i)
		{
			inverted.pixels[i] = (uint8_t)(255 - frame.pixels[i]);
		}
		decodes = send(wire, &frame, &importance, none, true, 0, &packet, &decoded) &&
		          send(wire, &inverted, &importance, none, false, 256, &packet, &decoded);
		for (int32_t step = 0; step < 24; ++step)
		{
			if (!encode(wire, &inverted, &importance, none, false, LB_PACKET_CAP_BYTES, &packet))
			{
				decodes = false;
				break;
			}
			if (packet.bytes.len == 0)
			{
				break;
			}
			packets += 1;
			decodes = decodes && decode(wire, &packet, &decoded);
		}
		(void)snprintf(note, sizeof note, "a held scene settles after %d further packets", (int)packets);
		dd_test_note(t, note);
		/* a scene that stops changing stops costing bytes */
		DD_EXPECT(t, decodes && packets < 24);
	}
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&inverted);
	lb_plane_free(&importance);
	lb_plane_free(&frame);
	lbt_geometry_free(t, none);
	lb_wire_destroy(wire);
}

enum
{
	GHOST_FACE = 48,
	GHOST_PACKETS = 40,
	GHOST_BUDGET = 300
};

static void paint_ghost(lb_plane* target, lb_plane* weight, const int32_t origin, const int32_t phase)
{
	lb_plane_fill(target, 40);
	lb_plane_fill(weight, 32);
	for (int32_t y = 16; y < 16 + GHOST_FACE; ++y)
	{
		for (int32_t x = origin; x < origin + GHOST_FACE; ++x)
		{
			lb_plane_row(target, y)[x] = (uint8_t)(90 + (x * 7 + y * 11 + phase * 29) % 140);
			lb_plane_row(weight, y)[x] = 255;
		}
	}
}

/* A face that keeps changing at a new position must not permanently outbid the blocks it vacated: that starvation is
   what leaves extra copies of a head on screen. The vacated region is static here, so only the ranking can repair
   it. */
static void codec_vacated_region(dd_test* t)
{
	lb_plane moving;
	lb_plane moving_importance;
	lb_plane decoded;
	lb_packet packet;
	lb_wire* wire = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane_init(&moving, t->alloc);
	lb_plane_init(&moving_importance, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);
	if (wire != NULL && none != NULL &&
	    DD_EXPECT(t, lb_plane_resize(&moving, 160, 120) && lb_plane_resize(&moving_importance, 160, 120)))
	{
		bool decodes;
		double vacated_error = 0.0;
		int32_t vacated_pixels = 0;
		char note[128];
		paint_ghost(&moving, &moving_importance, 16, 0);
		decodes = send(wire, &moving, &moving_importance, none, true, 0, &packet, &decoded);
		for (int32_t step = 0; step < GHOST_PACKETS; ++step)
		{
			paint_ghost(&moving, &moving_importance, 96, step + 1);
			decodes = decodes && encode(wire, &moving, &moving_importance, none, false, GHOST_BUDGET, &packet) &&
			          packet.bytes.len <= GHOST_BUDGET && (packet.bytes.len == 0 || decode(wire, &packet, &decoded));
		}
		for (int32_t y = 16; decodes && y < 16 + GHOST_FACE; ++y)
		{
			for (int32_t x = 16; x < 16 + GHOST_FACE; ++x)
			{
				vacated_error += (double)lb_abs((int32_t)lb_plane_at(&decoded, x, y) - lb_plane_at(&moving, x, y));
				vacated_pixels += 1;
			}
		}
		vacated_error /= vacated_pixels > 0 ? (double)vacated_pixels : 1.0;
		(void)snprintf(note, sizeof note, "vacated face region residual %.1f levels after %d 300-byte packets",
		               vacated_error, (int)GHOST_PACKETS);
		dd_test_note(t, note);
		/* a moving-face sequence stays inside its budget and decodes */
		DD_EXPECT(t, decodes);
		/* a region the face moved away from is repaired, not left as a ghost */
		DD_EXPECT(t, decodes && vacated_error < 8.0);
	}
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&moving_importance);
	lb_plane_free(&moving);
	lbt_geometry_free(t, none);
	lb_wire_destroy(wire);
}

/* A detailed subject over a plain scene, drawn at a fractional offset. */
static void paint_panning(lb_plane* panning, const double shift)
{
	for (int32_t y = 0; y < panning->height; ++y)
	{
		for (int32_t x = 0; x < panning->width; ++x)
		{
			const double sx = (double)x - 40.0 - shift;
			const double sy = (double)y - 60.0 - shift;
			double value = (double)(60 + x / 8 + y / 8);
			if (sx >= 0.0 && sx < 64.0 && sy >= 0.0 && sy < 64.0)
			{
				value = 128.0 + 90.0 * sin(sx * 0.31) * cos(sy * 0.27) + 30.0 * sin((sx + sy) * 0.9);
			}
			lb_plane_row(panning, y)[x] = lb_clamp_u8((int32_t)lround(value));
		}
	}
}

/* Translation is the one thing a block transform cannot express, and a head is mostly translation, often by part of a
   pixel. */
static void codec_panning(dd_test* t)
{
	lb_plane panning;
	lb_plane importance;
	lb_plane decoded;
	lb_plane intra;
	lb_packet packet;
	lb_wire* wire = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane_init(&panning, t->alloc);
	lb_plane_init(&importance, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_plane_init(&intra, t->alloc);
	lb_packet_init(&packet, t->alloc);
	if (wire != NULL && none != NULL &&
	    DD_EXPECT(t, lb_plane_resize(&panning, 320, 240) && lb_plane_resize(&importance, 320, 240)))
	{
		bool decodes;
		int64_t bytes = 0;
		double psnr;
		double intra_psnr;
		char note[160];
		lb_plane_fill(&importance, 32);
		paint_panning(&panning, 0.0);
		decodes = send(wire, &panning, &importance, none, true, 0, &packet, &decoded);
		for (int32_t step = 1; step <= 10; ++step)
		{
			paint_panning(&panning, (double)step * 2.5);
			decodes = decodes && encode(wire, &panning, &importance, none, false, 600, &packet) &&
			          packet.bytes.len <= 600 && (packet.bytes.len == 0 || decode(wire, &packet, &decoded));
			bytes += (int64_t)packet.bytes.len;
		}
		psnr = lb_measure_quality(&panning, &decoded, NULL).psnr;
		intra_psnr = lb_intra_picture(&panning, &importance, LB_STARTUP_QUALITY, &intra)
		                 ? lb_measure_quality(&panning, &intra, NULL).psnr
		                 : 0.0;
		(void)snprintf(note, sizeof note,
		               "moving subject holds %.1f dB, intra coding %.1f dB, on %" PRId64 " delta bytes over 10 packets",
		               psnr, intra_psnr, bytes);
		dd_test_note(t, note);
		/* a moving subject stays inside its budget and decodes */
		DD_EXPECT(t, decodes);
		/* a subject moving by fractions of a pixel stays near its intra quality on a capped wire */
		DD_EXPECT(t, intra_psnr > 0.0 && psnr > intra_psnr - 1.5);
	}
	lb_packet_free(&packet);
	lb_plane_free(&intra);
	lb_plane_free(&decoded);
	lb_plane_free(&importance);
	lb_plane_free(&panning);
	lbt_geometry_free(t, none);
	lb_wire_destroy(wire);
}

/* The live startup keyframe is the whole scene at the coded size. */
static void codec_startup_keyframe(dd_test* t)
{
	lb_plane frame;
	lb_plane importance;
	lb_plane decoded;
	lb_plane direct;
	lb_packet packet;
	lb_wire* wire = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	lb_plane_init(&frame, t->alloc);
	lb_plane_init(&importance, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_plane_init(&direct, t->alloc);
	lb_packet_init(&packet, t->alloc);
	if (wire != NULL && none != NULL &&
	    DD_EXPECT(t, lb_plane_resize(&frame, 640 / LB_CODED_SCALE, 480 / LB_CODED_SCALE) &&
	                     lb_plane_resize(&importance, 640 / LB_CODED_SCALE, 480 / LB_CODED_SCALE)))
	{
		lb_plane_fill(&importance, 32);
		for (int32_t y = 0; y < frame.height; ++y)
		{
			for (int32_t x = 0; x < frame.width; ++x)
			{
				lb_plane_row(&frame, y)[x] = (uint8_t)((x * 3 + y * 5) & 0xff);
			}
		}
		/* the startup keyframe reconstructs the whole coded scene exactly */
		DD_EXPECT(t, encode(wire, &frame, &importance, none, true, 0, &packet) && packet.updated_blocks == 40 * 30 &&
		                 decode(wire, &packet, &decoded) &&
		                 lb_intra_picture(&frame, &importance, LB_STARTUP_QUALITY, &direct) &&
		                 lb_plane_eq(&decoded, &direct));
	}
	lb_packet_free(&packet);
	lb_plane_free(&direct);
	lb_plane_free(&decoded);
	lb_plane_free(&importance);
	lb_plane_free(&frame);
	lbt_geometry_free(t, none);
	lb_wire_destroy(wire);
}

enum
{
	REFUSAL_TICK = 4,
	REFUSAL_PACKETS = 40,
	REFUSAL_BUDGET = 12
};

/* Sixteen flat macroblocks whose shades all change every packet, so a tight budget leaves most of them waiting for
   their deadline. */
static bool shaded_macroblocks(lb_plane* frame, uint32_t* seed)
{
	if (!lb_plane_resize(frame, 64, 64))
	{
		return false;
	}
	for (int32_t my = 0; my < 4; ++my)
	{
		for (int32_t mx = 0; mx < 4; ++mx)
		{
			const uint8_t shade = (uint8_t)(16 + next_random(seed) % 224);
			for (int32_t y = my * 16; y < my * 16 + 16; ++y)
			{
				memset(lb_plane_row(frame, y) + mx * 16, shade, 16);
			}
		}
	}
	return true;
}

static bool same_bytes(const lb_packet* a, const lb_packet* b)
{
	return a->bytes.len == b->bytes.len && (a->bytes.len == 0 || memcmp(a->bytes.p, b->bytes.p, a->bytes.len) == 0);
}

/* Two wires given the same pictures, the second's packet at refused_tick coded into an empty packet - first with its
   n-th allocation refused, when n is not 0, then again. True when the refused encode reports it and leaves the packet
   empty, and the two wires send the same bytes throughout; *asked is how many allocations the unrefused encode made. */
static bool refused_alike(dd_test* t, const int32_t refused_tick, const uint64_t n, uint64_t* asked)
{
	lb_plane frame;
	lb_packet sent;
	lb_packet copy;
	lb_wire* reference = make_wire(t);
	lb_wire* refused = make_wire(t);
	lb_geometry* none = lbt_geometry(t);
	uint32_t seed = 7;
	bool alike = reference != NULL && refused != NULL && none != NULL;
	lb_plane_init(&frame, t->alloc);
	lb_packet_init(&sent, t->alloc);
	lb_packet_init(&copy, t->alloc);
	for (int32_t tick = 0; alike && tick < REFUSAL_PACKETS; ++tick)
	{
		const bool keyframe = tick == 0;
		const size_t budget = keyframe ? 0 : REFUSAL_BUDGET;
		uint64_t before = 0;
		alike = shaded_macroblocks(&frame, &seed) && encode(reference, &frame, NULL, none, keyframe, budget, &sent) &&
		        (sent.bytes.len == 0 || decode(reference, &sent, NULL));
		if (alike && tick == refused_tick)
		{
			lb_packet_free(&copy);
			lb_packet_init(&copy, t->alloc);
			if (n != 0)
			{
				dd_tally_refuse_nth(&t->tally, n);
				alike = !encode(refused, &frame, NULL, none, keyframe, budget, &copy) && copy.bytes.len == 0;
				t->tally.refuse_at = 0;
			}
			before = t->tally.asked;
		}
		alike = alike && encode(refused, &frame, NULL, none, keyframe, budget, &copy);
		if (tick == refused_tick)
		{
			*asked = t->tally.asked - before;
		}
		alike = alike && same_bytes(&copy, &sent) && (copy.bytes.len == 0 || decode(refused, &copy, NULL));
	}
	lb_packet_free(&copy);
	lb_packet_free(&sent);
	lb_plane_free(&frame);
	lbt_geometry_free(t, none);
	lb_wire_destroy(refused);
	lb_wire_destroy(reference);
	return alike;
}

/* An encode the allocator refuses commits nothing, the macroblocks' ages included: coded again, that packet and every
   one after it are what a wire that was never refused sends. */
static void codec_refused_packet(dd_test* t)
{
	static const int32_t refused_ticks[] = {0, REFUSAL_TICK}; /* the keyframe, and a delta with macroblocks waiting */
	for (size_t i = 0; i < sizeof refused_ticks / sizeof refused_ticks[0]; ++i)
	{
		uint64_t asked = 0;
		uint64_t diverged = 0;
		char note[128];
		/* the scene codes alike on two wires */
		if (!DD_EXPECT(t, refused_alike(t, refused_ticks[i], 0, &asked) && asked > 0))
		{
			continue;
		}
		for (uint64_t n = 1; n <= asked && diverged == 0; ++n)
		{
			uint64_t again = 0;
			diverged = refused_alike(t, refused_ticks[i], n, &again) ? 0 : n;
		}
		(void)snprintf(note, sizeof note,
		               "packet %d: each of its %" PRIu64 " allocations refused; first to diverge: %" PRIu64,
		               (int)refused_ticks[i], asked, diverged);
		dd_test_note(t, note);
		/* every refusal is reported, leaves the packet empty, and changes nothing the wire sends afterwards */
		DD_EXPECT(t, diverged == 0);
	}
}

/* ---- The loop filter --------------------------------------------------------------------------------------------- */

static void loop_filter(dd_test* t)
{
	uint8_t steps[8 * 2];
	lb_plane blocky;
	lb_plane ramp;
	lb_plane smoothed;
	lb_plane edge;
	lb_plane kept;
	lb_plane_init(&blocky, t->alloc);
	lb_plane_init(&ramp, t->alloc);
	lb_plane_init(&smoothed, t->alloc);
	lb_plane_init(&edge, t->alloc);
	lb_plane_init(&kept, t->alloc);
	memset(steps, 18, sizeof steps);
	if (DD_EXPECT(t,
	              lb_plane_resize(&blocky, 64, 16) && lb_plane_resize(&ramp, 64, 16) && lb_plane_resize(&edge, 32, 16)))
	{
		/* A gentle ramp coded as one level per block: the steps between blocks are the codec's. */
		for (int32_t y = 0; y < 16; ++y)
		{
			for (int32_t x = 0; x < 64; ++x)
			{
				lb_plane_row(&blocky, y)[x] = (uint8_t)(100 + x / 8 * 6);
				lb_plane_row(&ramp, y)[x] = (uint8_t)lround(97.5 + (double)x * 0.75);
			}
		}
		/* steps the quantiser made between blocks are smoothed towards the scene */
		DD_EXPECT(t,
		          lb_plane_copy(&smoothed, &blocky) && lb_deblock_intra(&smoothed, dd_view_u8_make(steps, 8 * 2)) &&
		              lb_abs((int32_t)lb_plane_at(&smoothed, 32, 8) - lb_plane_at(&smoothed, 31, 8)) < 6 &&
		              lb_measure_quality(&ramp, &smoothed, NULL).psnr > lb_measure_quality(&ramp, &blocky, NULL).psnr);

		for (int32_t y = 0; y < 16; ++y)
		{
			for (int32_t x = 0; x < 32; ++x)
			{
				lb_plane_row(&edge, y)[x] = (uint8_t)(x < 16 ? 40 : 200);
			}
		}
		/* a real edge on a block boundary is left alone */
		DD_EXPECT(t, lb_plane_copy(&kept, &edge) && lb_deblock_intra(&kept, dd_view_u8_make(steps, 4 * 2)) &&
		                 lb_plane_eq(&kept, &edge));
	}
	lb_plane_free(&kept);
	lb_plane_free(&edge);
	lb_plane_free(&smoothed);
	lb_plane_free(&ramp);
	lb_plane_free(&blocky);
}

static const dd_test_case codec_cases[] = {
	{"entropy", entropy},
	{"codec", codec},
	{"codec_flat_keyframe", codec_flat_keyframe},
	{"codec_settles", codec_settles},
	{"codec_vacated_region", codec_vacated_region},
	{"codec_panning", codec_panning},
	{"codec_startup_keyframe", codec_startup_keyframe},
	{"codec_refused_packet", codec_refused_packet},
	{"loop_filter", loop_filter},
};

const dd_test_suite lbt_codec_suite = {"codec", codec_cases, sizeof codec_cases / sizeof codec_cases[0]};

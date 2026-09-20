/* low-ban's warp suite: Delaunay triangulation, piecewise-affine face warps, warped streams, landmarks on the wire
   and the sender-side jitter filter. */

#include "low_ban_test.h"

#include "codec.h"
#include "face.h"
#include "landmarks.h"
#include "session.h"
#include "warp.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Delaunay and warp ------------------------------------------------------------------------------------------- */

static void warp(dd_test* t)
{
	static const lb_point square[4] = {{0, 0}, {10, 0}, {10, 10}, {0, 10}};
	static const lb_point repeated[4] = {{0, 0}, {10, 0}, {10, 0}, {0, 10}};
	static const lb_point sample_pts[2] = {{-3, 5}, {4, 7}};
	static const lb_point expect_pts[2] = {{-2, 2}, {2, 3}};
	lb_mesh_triangle halves[LB_MESH_MAX_TRIANGLES];
	lb_point grid[25];
	lb_point face[LB_FACE_POINT_COUNT];
	lb_point moved_points[LB_FACE_POINT_COUNT];
	lb_point mesh[LB_MESH_MAX_POINTS];
	lb_plane reference;
	lb_plane out;
	lb_plane again;
	lb_geometry* from = lbt_geometry(t);
	lb_geometry* to = lbt_geometry(t);
	lb_geometry* scaled = lbt_geometry(t);
	int32_t half_count;
	int64_t square_area = 0;
	bool positive = true;
	int32_t cell_count;
	int64_t grid_area = 0;
	int32_t mesh_count;
	bool translated = true;
	bool moved = false;

	lb_plane_init(&reference, t->alloc);
	lb_plane_init(&out, t->alloc);
	lb_plane_init(&again, t->alloc);

	half_count = lb_delaunay_triangles(square, 4, halves);
	for (int32_t i = 0; i < half_count; ++i)
	{
		const int64_t area = lbt_doubled_area(square[halves[i].a], square[halves[i].b], square[halves[i].c]);
		positive = positive && area > 0;
		square_area += area;
	}
	/* a square triangulates into two positive triangles */
	DD_EXPECT(t, half_count == 2 && positive && square_area == 200);

	for (int32_t y = 0; y < 5; ++y)
	{
		for (int32_t x = 0; x < 5; ++x)
		{
			grid[y * 5 + x] = (lb_point){x * 10, y * 10};
		}
	}
	cell_count = lb_delaunay_triangles(grid, 25, halves);
	for (int32_t i = 0; i < cell_count; ++i)
	{
		grid_area += lbt_doubled_area(grid[halves[i].a], grid[halves[i].b], grid[halves[i].c]);
	}
	/* a cocircular grid still tiles its hull exactly once */
	DD_EXPECT(t, cell_count == 32 && grid_area == 2 * 40 * 40);

	/* repeated points do not make degenerate triangles */
	DD_EXPECT(t, lb_delaunay_triangles(repeated, 4, halves) == 1);

	lbt_synthetic_face(160, 120, 100, 0, face);
	mesh_count = lb_face_mesh_points(face, LB_FACE_POINT_COUNT, mesh);
	/* the mesh reaches from over the forehead to below the chin */
	DD_EXPECT(t, mesh_count == 17 && mesh[5].y < face[LB_EYE_LEFT].y - 30 && mesh[16].y > face[LB_MOUTH_LEFT].y + 15);

	if (from != NULL && to != NULL && scaled != NULL && DD_EXPECT(t, lbt_textured_scene(&reference, 320, 240)))
	{
		(void)lb_geometry_add(from, face, LB_FACE_POINT_COUNT);
		/* unchanged geometry copies the picture exactly */
		DD_EXPECT(t, lb_warp_faces(&reference, from, from, &out, &moved) == DD_OK && !moved &&
		                 lb_plane_eq(&out, &reference));

		for (int32_t i = 0; i < LB_FACE_POINT_COUNT; ++i)
		{
			moved_points[i].x = face[i].x + 6;
			moved_points[i].y = face[i].y + 4;
		}
		(void)lb_geometry_add(to, moved_points, LB_FACE_POINT_COUNT);
		/* moved geometry warps the picture */
		DD_EXPECT(t, lb_warp_faces(&reference, from, to, &out, &moved) == DD_OK && moved);

		for (int32_t y = moved_points[LB_NOSE_TIP].y - 6; y <= moved_points[LB_NOSE_TIP].y + 6; ++y)
		{
			for (int32_t x = moved_points[LB_NOSE_TIP].x - 6; x <= moved_points[LB_NOSE_TIP].x + 6; ++x)
			{
				translated = translated && lb_plane_at(&out, x, y) == lb_plane_at(&reference, x - 6, y - 4);
			}
		}
		/* a whole-pixel translation moves the face exactly */
		DD_EXPECT(t, translated);
		/* pixels outside the face mesh are untouched */
		DD_EXPECT(t, lb_plane_at(&out, 5, 5) == lb_plane_at(&reference, 5, 5) &&
		                 lb_plane_at(&out, 315, 235) == lb_plane_at(&reference, 315, 235));

		(void)lb_warp_faces(&reference, from, to, &again, &moved);
		/* the warp is deterministic */
		DD_EXPECT(t, lb_plane_eq(&out, &again));

		memset(from, 0, sizeof *from);
		(void)lb_geometry_add(from, sample_pts, 2);
		memset(to, 0, sizeof *to);
		(void)lb_geometry_add(to, expect_pts, 2);
		lb_scale_geometry(from, 2, scaled);
		/* scaling geometry rounds towards negative infinity */
		DD_EXPECT(t, lb_geometry_eq(scaled, to));
	}

	lbt_geometry_free(t, scaled);
	lbt_geometry_free(t, to);
	lbt_geometry_free(t, from);
	lb_plane_free(&again);
	lb_plane_free(&out);
	lb_plane_free(&reference);
}

/* ---- Warped stream ----------------------------------------------------------------------------------------------- */

static void geometry_at(const int32_t step, lb_geometry* out)
{
	lb_point pts[LB_FACE_POINT_COUNT];
	memset(out, 0, sizeof *out);
	lbt_synthetic_face(160 + step * 3, 120 + step, 120, step * 2, pts);
	(void)lb_geometry_add(out, pts, LB_FACE_POINT_COUNT);
}

static bool frame_at(const lb_plane* scene, const lb_geometry* rest, const int32_t step, lb_geometry* scratch,
                     lb_plane* out)
{
	bool moved = false;
	geometry_at(step, scratch);
	(void)lb_warp_faces(scene, rest, scratch, out, &moved);
	return !lb_plane_empty(out);
}

typedef struct warp_outcome
{
	bool decodes;
	bool in_sync;
	int64_t bytes;
	int32_t warped;
	double startup_psnr;
	lb_reconstruction_quality quality;
} warp_outcome;

static warp_outcome run_warped(dd_test* t, const lb_plane* scene, const lb_geometry* rest, const bool with_geometry,
                               const bool still_picture)
{
	warp_outcome result;
	lb_wire* wire = NULL;
	lb_plane decoded;
	lb_plane frame0;
	lb_plane source;
	lb_packet packet;
	lb_geometry* start = lbt_geometry(t);
	lb_geometry* step_g = lbt_geometry(t);
	lb_geometry* empty_g = lbt_geometry(t);
	dd_error err;

	memset(&result, 0, sizeof result);
	result.decodes = true;
	result.in_sync = true;
	memset(&err, 0, sizeof err);
	lb_plane_init(&decoded, t->alloc);
	lb_plane_init(&frame0, t->alloc);
	lb_plane_init(&source, t->alloc);
	lb_packet_init(&packet, t->alloc);

	if (DD_EXPECT_OK(t, lb_wire_create(t->alloc, &wire, &err)) && start != NULL && step_g != NULL && empty_g != NULL)
	{
		if (with_geometry)
		{
			geometry_at(0, start);
		}
		result.decodes = frame_at(scene, rest, 0, step_g, &frame0) &&
		                 lb_wire_encode(wire, &frame0, NULL, start, true, 0, LB_STARTUP_QUALITY, &packet, NULL) ==
		                     DD_OK &&
		                 lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded);
		/* Settled first, so whatever follows is the motion's doing, not the startup's refinement. */
		for (int32_t settle = 0; settle < 24; ++settle)
		{
			if (lb_wire_encode(wire, &frame0, NULL, start, false, 1200, LB_STARTUP_QUALITY, &packet, NULL) != DD_OK)
			{
				result.decodes = false;
				break;
			}
			if (packet.bytes.len == 0)
			{
				break;
			}
			result.decodes = result.decodes && lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded);
		}
		result.startup_psnr = lb_measure_quality(&frame0, &decoded, NULL).psnr;

		for (int32_t step = 1; step <= 8; ++step)
		{
			const bool ok_src = still_picture ? lb_plane_copy(&source, &frame0)
			                                  : frame_at(scene, rest, step, step_g, &source);
			const lb_geometry* g = empty_g;
			bool ok_enc;
			if (with_geometry)
			{
				geometry_at(step, step_g);
				g = step_g;
			}
			ok_enc = ok_src &&
			         lb_wire_encode(wire, &source, NULL, g, false, 1200, LB_STARTUP_QUALITY, &packet, NULL) == DD_OK;
			result.bytes += (int64_t)packet.bytes.len;
			if (packet.warped)
			{
				++result.warped;
			}
			result.decodes = result.decodes && ok_enc && packet.bytes.len <= 1200 &&
			                 (packet.bytes.len == 0 || lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded));
			result.in_sync = result.in_sync && lb_wire_in_sync(wire);
		}
		result.quality = lb_measure_quality(&source, &decoded, NULL);
	}
	else
	{
		result.decodes = false;
		result.in_sync = false;
	}

	lb_packet_free(&packet);
	lb_plane_free(&source);
	lb_plane_free(&frame0);
	lb_plane_free(&decoded);
	lbt_geometry_free(t, empty_g);
	lbt_geometry_free(t, step_g);
	lbt_geometry_free(t, start);
	lb_wire_destroy(wire);
	return result;
}

static bool delta_after_keyframe(const lb_plane* scene, const lb_geometry* rest, lb_geometry* scratch, lb_wire* target,
                                 lb_plane* picture, lb_packet* delta)
{
	lb_plane f0;
	lb_plane f2;
	bool ok;
	lb_plane_init(&f0, picture->alloc);
	lb_plane_init(&f2, picture->alloc);
	ok = frame_at(scene, rest, 0, scratch, &f0);
	if (ok)
	{
		geometry_at(0, scratch);
		ok = lb_wire_encode(target, &f0, NULL, scratch, true, 0, LB_STARTUP_QUALITY, delta, NULL) == DD_OK &&
		     lb_wire_decode(target, lb_bytes_view(&delta->bytes), picture);
	}
	if (ok && frame_at(scene, rest, 2, scratch, &f2))
	{
		geometry_at(2, scratch);
		ok = lb_wire_encode(target, &f2, NULL, scratch, false, 1200, LB_STARTUP_QUALITY, delta, NULL) == DD_OK;
	}
	else
	{
		ok = false;
	}
	lb_plane_free(&f2);
	lb_plane_free(&f0);
	return ok;
}

/* Pictures generated by warping a textured scene with landmarks that move: the face drifts and smiles while everything
   else stays still. The motion is made by the same warp the codec predicts with, so this checks the mechanism, not
   how well a real face fits a piecewise affine model. */
static void warped_stream(dd_test* t)
{
	lb_plane scene;
	lb_point rest_pts[LB_FACE_POINT_COUNT];
	lb_geometry* rest = lbt_geometry(t);
	lb_geometry* scratch = lbt_geometry(t);
	lb_geometry* g2 = lbt_geometry(t);

	lb_plane_init(&scene, t->alloc);
	lbt_synthetic_face(160, 120, 120, 0, rest_pts);
	if (rest != NULL && scratch != NULL && g2 != NULL && DD_EXPECT(t, lbt_textured_scene(&scene, 320, 240)))
	{
		warp_outcome warped;
		warp_outcome plain;
		warp_outcome misled;
		char note[160];
		lb_wire* damaged_wire = NULL;
		lb_wire* clean_wire = NULL;
		lb_wire* key_wire = NULL;
		lb_plane damaged_picture;
		lb_plane clean_picture;
		lb_plane decoded;
		lb_packet damaged_delta;
		lb_packet clean_delta;
		lb_packet warped_keyframe;
		lb_bytes unknown_flag;
		lb_bytes no_landmarks;
		dd_error err;

		(void)lb_geometry_add(rest, rest_pts, LB_FACE_POINT_COUNT);
		warped = run_warped(t, &scene, rest, true, false);
		plain = run_warped(t, &scene, rest, false, false);
		(void)snprintf(note, sizeof note,
		               "with landmarks %" PRId64 " bytes at %.1f dB, without %" PRId64 " bytes at %.1f dB",
		               warped.bytes, warped.quality.psnr, plain.bytes, plain.quality.psnr);
		dd_test_note(t, note);
		/* both wires stay inside their budget and decode */
		DD_EXPECT(t, warped.decodes && plain.decodes);
		/* after every packet the encoder holds exactly the picture, quantisers and landmarks the decoder does */
		DD_EXPECT(t, warped.in_sync && plain.in_sync);
		/* moving landmarks are committed as a warp */
		DD_EXPECT(t, warped.warped > 0);
		/* the warp reaches the same picture for fewer bytes */
		DD_EXPECT(t, warped.bytes < plain.bytes && warped.quality.psnr + 0.25 > plain.quality.psnr);

		/* Landmarks that move over a still picture are wrong. The encoder refuses the warp, so they cost only
		   themselves, and the receiver keeps the picture it holds. */
		misled = run_warped(t, &scene, rest, true, true);
		(void)snprintf(note, sizeof note, "landmarks defying a still picture cost %" PRId64 " bytes over 8 packets",
		               misled.bytes);
		dd_test_note(t, note);
		/* landmarks that defy the picture are refused and cost only themselves */
		DD_EXPECT(t, misled.decodes && misled.warped == 0 && misled.bytes <= 8 * 12 &&
		                 misled.quality.psnr == misled.startup_psnr);

		/* A rejected packet must leave the decoder as it was: the next good packet then decodes to exactly what a
		   decoder that never saw the bad one produces. */
		memset(&err, 0, sizeof err);
		lb_plane_init(&damaged_picture, t->alloc);
		lb_plane_init(&clean_picture, t->alloc);
		lb_plane_init(&decoded, t->alloc);
		lb_packet_init(&damaged_delta, t->alloc);
		lb_packet_init(&clean_delta, t->alloc);
		lb_packet_init(&warped_keyframe, t->alloc);
		lb_bytes_init(&unknown_flag, t->alloc);
		lb_bytes_init(&no_landmarks, t->alloc);

		if (DD_EXPECT_OK(t, lb_wire_create(t->alloc, &damaged_wire, &err)) &&
		    DD_EXPECT_OK(t, lb_wire_create(t->alloc, &clean_wire, &err)) &&
		    DD_EXPECT_OK(t, lb_wire_create(t->alloc, &key_wire, &err)))
		{
			if (DD_EXPECT(t,
			              delta_after_keyframe(&scene, rest, scratch, damaged_wire, &damaged_picture, &damaged_delta) &&
			                  delta_after_keyframe(&scene, rest, scratch, clean_wire, &clean_picture, &clean_delta) &&
			                  damaged_delta.bytes.len > 0 &&
			                  lb_bytes_assign(&unknown_flag, lb_bytes_view(&damaged_delta.bytes)) &&
			                  lb_bytes_assign(&no_landmarks, lb_bytes_view(&damaged_delta.bytes))))
			{
				const dd_view_u8 truncated = dd_view_u8_make(damaged_delta.bytes.p, damaged_delta.bytes.len - 1);
				unknown_flag.p[0] = (uint8_t)(unknown_flag.p[0] | 8u);
				no_landmarks.p[0] = (uint8_t)(no_landmarks.p[0] & 0xfd);
				/* truncated, unknown or contradictory warp packets are rejected */
				DD_EXPECT(t, damaged_delta.warped && !lb_wire_decode(damaged_wire, truncated, &damaged_picture) &&
				                 !lb_wire_decode(damaged_wire, lb_bytes_view(&unknown_flag), &damaged_picture) &&
				                 !lb_wire_decode(damaged_wire, lb_bytes_view(&no_landmarks), &damaged_picture));

				geometry_at(2, g2);
				/* a rejected warp leaves decoder state untouched */
				DD_EXPECT(t, lb_wire_decode(damaged_wire, lb_bytes_view(&damaged_delta.bytes), &damaged_picture) &&
				                 lb_wire_decode(clean_wire, lb_bytes_view(&clean_delta.bytes), &clean_picture) &&
				                 lb_plane_eq(&damaged_picture, &clean_picture) &&
				                 lb_geometry_eq(lb_wire_received(damaged_wire), g2));
			}

			if (DD_EXPECT(t, frame_at(&scene, rest, 0, scratch, &decoded)))
			{
				geometry_at(0, scratch);
				if (DD_EXPECT(t, lb_wire_encode(key_wire, &decoded, NULL, scratch, true, 0, LB_STARTUP_QUALITY,
				                                &warped_keyframe, NULL) == DD_OK &&
				                     warped_keyframe.bytes.len > 0))
				{
					warped_keyframe.bytes.p[0] = (uint8_t)(warped_keyframe.bytes.p[0] | 6u);
					/* a keyframe claiming a warp is rejected */
					DD_EXPECT(t, !lb_wire_decode(key_wire, lb_bytes_view(&warped_keyframe.bytes), &decoded));
				}
			}
		}

		lb_bytes_free(&no_landmarks);
		lb_bytes_free(&unknown_flag);
		lb_packet_free(&warped_keyframe);
		lb_packet_free(&clean_delta);
		lb_packet_free(&damaged_delta);
		lb_plane_free(&decoded);
		lb_plane_free(&clean_picture);
		lb_plane_free(&damaged_picture);
		lb_wire_destroy(key_wire);
		lb_wire_destroy(clean_wire);
		lb_wire_destroy(damaged_wire);
	}

	lbt_geometry_free(t, g2);
	lbt_geometry_free(t, scratch);
	lbt_geometry_free(t, rest);
	lb_plane_free(&scene);
}

/* ---- Landmarks on the wire --------------------------------------------------------------------------------------- */

static bool send_landmarks(lb_wire* wire, const lb_plane* picture, const lb_geometry* faces, lb_packet* packet,
                           lb_plane* decoded, size_t* bytes)
{
	const bool ok = lb_wire_encode(wire, picture, NULL, faces, false, 1200, LB_STARTUP_QUALITY, packet, NULL) == DD_OK;
	*bytes = packet->bytes.len;
	return ok && packet->geometry && lb_wire_decode(wire, lb_bytes_view(&packet->bytes), decoded) &&
	       lb_geometry_eq(lb_wire_received(wire), faces) && lb_geometry_eq(lb_wire_transmitted(wire), faces);
}

static void landmark_wire(dd_test* t)
{
	lb_plane picture;
	lb_plane decoded;
	lb_packet packet;
	lb_wire* wire = NULL;
	lb_geometry* g_face = lbt_geometry(t);
	lb_geometry* g_shifted = lbt_geometry(t);
	lb_geometry* g_smile = lbt_geometry(t);
	lb_geometry* g_jump = lbt_geometry(t);
	lb_geometry* g_two = lbt_geometry(t);
	lb_geometry* g_second = lbt_geometry(t);
	lb_geometry* g_none = lbt_geometry(t);
	dd_error err;

	memset(&err, 0, sizeof err);
	lb_plane_init(&picture, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);

	if (DD_EXPECT_OK(t, lb_wire_create(t->alloc, &wire, &err)) && g_face != NULL && g_shifted != NULL &&
	    g_smile != NULL && g_jump != NULL && g_two != NULL && g_second != NULL && g_none != NULL &&
	    DD_EXPECT(t, lbt_textured_scene(&picture, 320, 240)))
	{
		lb_point face[LB_FACE_POINT_COUNT];
		lb_point second[LB_FACE_POINT_COUNT];
		bool decodes;
		size_t shift_bytes = 0;
		size_t smile_bytes = 0;
		size_t jump_bytes = 0;
		size_t pair_bytes = 0;
		size_t alone_bytes = 0;
		size_t none_bytes = 0;
		char note[160];

		lbt_synthetic_face(100, 80, 60, 0, face);
		(void)lb_geometry_add(g_face, face, LB_FACE_POINT_COUNT);

		decodes = lb_wire_encode(wire, &picture, NULL, g_face, true, 0, LB_STARTUP_QUALITY, &packet, NULL) == DD_OK &&
		          lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded);
		/* landmarks travel exactly in the keyframe */
		DD_EXPECT(t, decodes && lb_geometry_eq(lb_wire_received(wire), g_face) &&
		                 lb_geometry_eq(lb_wire_transmitted(wire), lb_wire_received(wire)));

		for (int32_t step = 0; step < 24; ++step)
		{
			if (lb_wire_encode(wire, &picture, NULL, g_face, false, 1200, LB_STARTUP_QUALITY, &packet, NULL) != DD_OK)
			{
				decodes = false;
				break;
			}
			if (packet.bytes.len == 0)
			{
				break;
			}
			decodes = decodes && lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded);
		}
		/* a still scene with still landmarks sends nothing */
		DD_EXPECT(t, decodes &&
		                 lb_wire_encode(wire, &picture, NULL, g_face, false, 1200, LB_STARTUP_QUALITY, &packet, NULL) ==
		                     DD_OK &&
		                 packet.bytes.len == 0);

		/* A head that moves without changing expression is one shift and no residuals. */
		*g_shifted = *g_face;
		for (int32_t i = 0; i < g_shifted->faces[0].count; ++i)
		{
			g_shifted->faces[0].p[i].x += 4;
			g_shifted->faces[0].p[i].y -= 3;
		}
		/* a rigid head movement costs a shift, not a point each */
		DD_EXPECT(t, send_landmarks(wire, &picture, g_shifted, &packet, &decoded, &shift_bytes) && shift_bytes <= 9);

		*g_smile = *g_shifted;
		g_smile->faces[0].p[LB_MOUTH_LEFT].x -= 2;
		g_smile->faces[0].p[LB_MOUTH_RIGHT].x += 2;
		/* a smile costs its mouth corners */
		DD_EXPECT(t, send_landmarks(wire, &picture, g_smile, &packet, &decoded, &smile_bytes) && smile_bytes <= 10);

		*g_jump = *g_smile;
		g_jump->faces[0].p[LB_NOSE_TIP].y += 40;
		/* large motion still decodes exactly */
		DD_EXPECT(t, send_landmarks(wire, &picture, g_jump, &packet, &decoded, &jump_bytes));

		lbt_synthetic_face(220, 90, 50, 0, second);
		*g_two = *g_jump;
		(void)lb_geometry_add(g_two, second, LB_FACE_POINT_COUNT);
		(void)lb_geometry_add(g_second, second, LB_FACE_POINT_COUNT);
		/* faces arriving and leaving re-send the layout exactly */
		DD_EXPECT(t, send_landmarks(wire, &picture, g_two, &packet, &decoded, &pair_bytes) &&
		                 send_landmarks(wire, &picture, g_second, &packet, &decoded, &alone_bytes) &&
		                 send_landmarks(wire, &picture, g_none, &packet, &decoded, &none_bytes));

		(void)snprintf(note, sizeof note, "shift %zu, smile %zu, jump %zu, two faces %zu bytes a packet", shift_bytes,
		               smile_bytes, jump_bytes, pair_bytes);
		dd_test_note(t, note);
	}

	lbt_geometry_free(t, g_none);
	lbt_geometry_free(t, g_second);
	lbt_geometry_free(t, g_two);
	lbt_geometry_free(t, g_jump);
	lbt_geometry_free(t, g_smile);
	lbt_geometry_free(t, g_shifted);
	lbt_geometry_free(t, g_face);
	lb_wire_destroy(wire);
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&picture);
}

/* A packet whose records cannot fit its budget still carries a moved face's landmarks: the cap governs records only. */
static void landmark_over_budget(dd_test* t)
{
	lb_plane picture;
	lb_plane decoded;
	lb_packet packet;
	lb_wire* wire = NULL;
	lb_geometry* face = lbt_geometry(t);
	lb_geometry* moved = lbt_geometry(t);
	dd_error err;

	memset(&err, 0, sizeof err);
	lb_plane_init(&picture, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);

	if (DD_EXPECT_OK(t, lb_wire_create(t->alloc, &wire, &err)) && face != NULL && moved != NULL &&
	    DD_EXPECT(t, lbt_textured_scene(&picture, 320, 240)))
	{
		lb_point points[LB_FACE_POINT_COUNT];
		const size_t budget = 1;
		bool sent;

		lbt_synthetic_face(100, 80, 60, 0, points);
		(void)lb_geometry_add(face, points, LB_FACE_POINT_COUNT);
		DD_EXPECT(t, lb_wire_encode(wire, &picture, NULL, face, true, 0, LB_STARTUP_QUALITY, &packet, NULL) == DD_OK &&
		                 lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded));

		*moved = *face;
		for (int32_t i = 0; i < moved->faces[0].count; ++i)
		{
			moved->faces[0].p[i].x += 4;
			moved->faces[0].p[i].y -= 3;
		}
		/* Nothing but the shift fits in one byte, so the packet is landmarks alone, and larger than its budget. */
		sent = lb_wire_encode(wire, &picture, NULL, moved, false, budget, LB_STARTUP_QUALITY, &packet, NULL) == DD_OK;
		DD_EXPECT(t, sent && packet.geometry && !packet.keyframe && packet.bytes.len > budget);
		DD_EXPECT(t, sent && lb_wire_decode(wire, lb_bytes_view(&packet.bytes), &decoded) &&
		                 lb_geometry_eq(lb_wire_received(wire), moved) && lb_wire_in_sync(wire));
	}

	lbt_geometry_free(t, moved);
	lbt_geometry_free(t, face);
	lb_wire_destroy(wire);
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&picture);
}

/* ---- Landmark smoothing and error -------------------------------------------------------------------------------- */

static void landmark_filter(dd_test* t)
{
	lb_landmark_filter* filter = (lb_landmark_filter*)dd_alloc(t->alloc, sizeof *filter);
	lb_geometry* still = lbt_geometry(t);
	lb_geometry* out = lbt_geometry(t);
	lb_geometry* jittered = lbt_geometry(t);
	lb_geometry* stepped = lbt_geometry(t);

	if (DD_EXPECT(t, filter != NULL) && still != NULL && out != NULL && jittered != NULL && stepped != NULL)
	{
		lb_point face[LB_FACE_POINT_COUNT];
		int32_t raw_span = 4;
		int32_t smoothed_span;
		int32_t smoothed_low = 1 << 20;
		int32_t smoothed_high = -(1 << 20);
		lb_landmark_error error;
		lb_face_points offset;
		lb_face_points empty_face;
		double ocular;
		char note[128];

		memset(filter, 0, sizeof *filter);
		lb_landmark_filter_reset(filter);

		lbt_synthetic_face(320, 240, 160, 0, face);
		(void)lb_geometry_add(still, face, LB_FACE_POINT_COUNT);

		for (int32_t i = 0; i < 30; ++i)
		{
			lb_landmark_filter_apply(filter, still, (double)i / 30.0, out);
		}
		/* a still face passes through unchanged */
		DD_EXPECT(t, lb_geometry_eq(out, still));

		lb_landmark_filter_reset(filter);
		for (int32_t i = 0; i < 60; ++i)
		{
			*jittered = *still;
			for (int32_t k = 0; k < jittered->faces[0].count; ++k)
			{
				jittered->faces[0].p[k].x += i % 2 == 0 ? 2 : -2;
			}
			lb_landmark_filter_apply(filter, jittered, (double)i / 30.0, out);
			if (i >= 30)
			{
				smoothed_low = lb_min(smoothed_low, out->faces[0].p[LB_NOSE_TIP].x);
				smoothed_high = lb_max(smoothed_high, out->faces[0].p[LB_NOSE_TIP].x);
			}
		}
		smoothed_span = smoothed_high - smoothed_low;
		(void)snprintf(note, sizeof note, "jitter of %d pixels comes out as %d", (int)raw_span, (int)smoothed_span);
		dd_test_note(t, note);
		/* frame to frame jitter is suppressed */
		DD_EXPECT(t, smoothed_span < raw_span);

		lb_landmark_filter_reset(filter);
		*stepped = *still;
		for (int32_t k = 0; k < stepped->faces[0].count; ++k)
		{
			stepped->faces[0].p[k].x += 40;
		}
		for (int32_t i = 0; i < 30; ++i)
		{
			lb_landmark_filter_apply(filter, still, (double)i / 30.0, out);
		}
		for (int32_t i = 30; i < 40; ++i)
		{
			lb_landmark_filter_apply(filter, stepped, (double)i / 30.0, out);
		}
		/* real motion is followed within a third of a second */
		DD_EXPECT(t, lb_abs(out->faces[0].p[LB_NOSE_TIP].x - stepped->faces[0].p[LB_NOSE_TIP].x) <= 2);

		/* identical landmarks have no error */
		DD_EXPECT(t, lb_compare_landmarks(&still->faces[0], &still->faces[0], &error) && error.overall == 0.0 &&
		                 error.mouth == 0.0);

		offset = still->faces[0];
		for (int32_t k = 0; k < offset.count; ++k)
		{
			offset.p[k].x += 3;
			offset.p[k].y += 4;
		}
		ocular = hypot((double)(still->faces[0].p[LB_EYE_RIGHT].x - still->faces[0].p[LB_EYE_LEFT].x),
		               (double)(still->faces[0].p[LB_EYE_RIGHT].y - still->faces[0].p[LB_EYE_LEFT].y));
		/* landmark error is normalised by the eye spacing */
		DD_EXPECT(t, lb_compare_landmarks(&still->faces[0], &offset, &error) &&
		                 fabs(error.overall - 5.0 / ocular) < 1e-9 && fabs(error.mouth - 5.0 / ocular) < 1e-9);

		memset(&empty_face, 0, sizeof empty_face);
		/* a missing face cannot be scored */
		DD_EXPECT(t, !lb_compare_landmarks(&still->faces[0], &empty_face, &error));
	}

	lbt_geometry_free(t, stepped);
	lbt_geometry_free(t, jittered);
	lbt_geometry_free(t, out);
	lbt_geometry_free(t, still);
	if (filter != NULL)
	{
		dd_free(t->alloc, filter, sizeof *filter);
	}
}

/* Codes the startup keyframe and two settled packets of the scene's motion, so the wire holds a picture and a warp to
   predict the next packet from. */
static bool prime_wire(dd_test* t, lb_wire* wire, const lb_plane* scene, const lb_geometry* rest, lb_plane* source,
                       lb_geometry* scratch, lb_plane* decoded, lb_packet* packet)
{
	dd_error error;
	memset(&error, 0, sizeof error);
	bool ok = frame_at(scene, rest, 0, scratch, source);
	geometry_at(0, scratch);
	ok = ok && lb_wire_encode(wire, source, NULL, scratch, true, 0, LB_STARTUP_QUALITY, packet, &error) == DD_OK &&
	     lb_wire_decode(wire, lb_bytes_view(&packet->bytes), decoded);
	for (int32_t step = 1; ok && step <= 2; ++step)
	{
		ok = frame_at(scene, rest, step, scratch, source);
		geometry_at(step, scratch);
		ok = ok &&
		     lb_wire_encode(wire, source, NULL, scratch, false, 1200, LB_STARTUP_QUALITY, packet, &error) == DD_OK &&
		     lb_wire_decode(wire, lb_bytes_view(&packet->bytes), decoded);
	}
	return ok && DD_EXPECT(t, lb_wire_in_sync(wire));
}

/* A warp the allocator refuses is refused, never dropped. Two wires share one history; on one, the next packet's warp is
   refused its plane, and the encode says so and commits nothing. Coded again with memory, that packet is the one the
   other wire sends unrefused, warp and all. */
static void warp_refusal(dd_test* t)
{
	lb_plane scene;
	lb_plane source;
	lb_plane decoded;
	lb_geometry* rest = lbt_geometry(t);
	lb_geometry* step_g = lbt_geometry(t);
	lb_packet packet;
	lb_packet reference;
	lb_wire* refused = NULL;
	lb_wire* plain = NULL;
	dd_error error;
	dd_status status;

	memset(&error, 0, sizeof error);
	lb_plane_init(&scene, t->alloc);
	lb_plane_init(&source, t->alloc);
	lb_plane_init(&decoded, t->alloc);
	lb_packet_init(&packet, t->alloc);
	lb_packet_init(&reference, t->alloc);
	if (rest != NULL && step_g != NULL && DD_EXPECT(t, lbt_textured_scene(&scene, 320, 240)) &&
	    DD_EXPECT_OK(t, lb_wire_create(t->alloc, &refused, &error)) &&
	    DD_EXPECT_OK(t, lb_wire_create(t->alloc, &plain, &error)))
	{
		geometry_at(0, rest);
		const bool primed = prime_wire(t, refused, &scene, rest, &source, step_g, &decoded, &packet) &&
		                    prime_wire(t, plain, &scene, rest, &source, step_g, &decoded, &packet);
		if (DD_EXPECT(t, primed && frame_at(&scene, rest, 3, step_g, &source)))
		{
			geometry_at(3, step_g);
			/* The next allocation is the plane the warp needs: refused, it is the encode's status, and it says the
			   warp was refused rather than passing for a packet that needed none. */
			dd_tally_refuse_nth(&t->tally, 1);
			status = lb_wire_encode(refused, &source, NULL, step_g, false, 1200, LB_STARTUP_QUALITY, &packet, &error);
			t->tally.refuse_at = 0;
			DD_EXPECT(t, status == DD_NO_MEMORY && strstr(error.text, "warp") != NULL && packet.bytes.len == 0);
			/* a refused encode commits nothing: the wire still agrees with its decoder */
			DD_EXPECT(t, lb_wire_in_sync(refused));

			memset(&error, 0, sizeof error);
			status = lb_wire_encode(refused, &source, NULL, step_g, false, 1200, LB_STARTUP_QUALITY, &packet, &error);
			DD_EXPECT_OK(t, status);
			DD_EXPECT_OK(t, lb_wire_encode(plain, &source, NULL, step_g, false, 1200, LB_STARTUP_QUALITY, &reference,
			                               NULL));
			/* the retry is the packet the unrefused wire sends, and it carries the warp the refusal asked for */
			DD_EXPECT(t, reference.warped && packet.warped == reference.warped &&
			                 packet.bytes.len == reference.bytes.len &&
			                 memcmp(packet.bytes.p, reference.bytes.p, packet.bytes.len) == 0);
			DD_EXPECT(t, lb_wire_decode(refused, lb_bytes_view(&packet.bytes), &decoded) && lb_wire_in_sync(refused));
		}
	}

	lb_wire_destroy(plain);
	lb_wire_destroy(refused);
	lb_packet_free(&reference);
	lb_packet_free(&packet);
	lb_plane_free(&decoded);
	lb_plane_free(&source);
	lb_plane_free(&scene);
	lbt_geometry_free(t, step_g);
	lbt_geometry_free(t, rest);
}

static const dd_test_case warp_cases[] = {
	{"warp", warp},
	{"warped_stream", warped_stream},
	{"warp_refusal", warp_refusal},
	{"landmark_wire", landmark_wire},
	{"landmark_over_budget", landmark_over_budget},
	{"landmark_filter", landmark_filter},
};

const dd_test_suite lbt_warp_suite = {"warp", warp_cases, sizeof warp_cases / sizeof warp_cases[0]};

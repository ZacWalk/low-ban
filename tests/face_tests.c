/* low-ban's face suite: libmug face detection on synthetic negatives and a sample still, and the importance map built
   from the expression prior. */

#include "low_ban_test.h"

#include "capture.h"
#include "face.h"
#include "session.h"

#include <stdio.h>
#include <string.h>

static void detector(dd_test* t)
{
	lb_face_detector* det = NULL;
	dd_error error;
	lb_detected_face detected[LB_MAX_DETECTED];
	lb_frame ellipse;
	lb_plane noise;
	lb_plane empty_img;
	lb_frame sample;
	uint8_t path_buf[4096];
	dd_string sample_path;
	int32_t count = -1;

	memset(&error, 0, sizeof error);
	if (!DD_EXPECT_OK(t, lb_face_detector_create(t->alloc, &det, &error)))
	{
		return;
	}

	lb_frame_init(&ellipse, t->alloc);
	lb_plane_init(&noise, t->alloc);
	lb_plane_init(&empty_img, t->alloc);
	lb_frame_init(&sample, t->alloc);

	/* a skin coloured blob is not reported as a face */
	DD_EXPECT(t, lbt_face_frame(&ellipse, 640, 480, 320, 200, 60, 80) &&
	                 lb_face_detect(det, &ellipse.luma, detected, &count, &error) == DD_OK && count == 0);

	if (DD_EXPECT(t, lb_plane_resize(&noise, 640, 480)))
	{
		uint32_t seed = 1;
		const size_t n = lb_plane_size(&noise);
		for (size_t i = 0; i < n; ++i)
		{
			seed = seed * 1664525u + 1013904223u;
			noise.pixels[i] = (uint8_t)(seed >> 24);
		}
		/* random noise is not reported as a face */
		DD_EXPECT(t, lb_face_detect(det, &noise, detected, &count, &error) == DD_OK && count == 0);
	}
	/* a picture with no luma to read is an invalid argument, not a picture without faces */
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, lb_face_detect(det, &empty_img, detected, &count, &error));

	/* A real face, from the stills the evaluation scores, read as the camera delivers frames. */
	sample_path = lbt_sample_path(t, "samp01.png", dd_slice_u8_make(path_buf, sizeof path_buf));
	memset(&error, 0, sizeof error);
	if (sample_path.len == 0 || lb_load_still(sample_path, 640, 480, &sample, &error) != LB_STILL_LOADED)
	{
		dd_test_skip(t, error.text[0] != '\0' ? error.text : "samples/samp01.png could not be read");
	}
	else
	{
		char note[96];
		DD_EXPECT_OK(t, lb_face_detect(det, &sample.luma, detected, &count, &error));
		(void)snprintf(note, sizeof note, "%d faces in samp01.png", (int)count);
		dd_test_note(t, note);
		/* the sample's face is found */
		if (DD_EXPECT(t, count > 0))
		{
			const lb_detected_face* largest = &detected[0];
			const lb_point* p;
			bool inside = true;
			lb_detected_face again[LB_MAX_DETECTED];
			int32_t again_count = -1;
			bool same;
			lb_face_analysis analysis;
			lb_landmark_error unchanged;
			lb_plane blank;
			bool measured = false;

			for (int32_t i = 1; i < count; ++i)
			{
				if (lb_rect_width(detected[i].box) > lb_rect_width(largest->box))
				{
					largest = &detected[i];
				}
			}
			p = largest->points;
			/* eyes, nose and mouth are found in their places */
			DD_EXPECT(t, largest->point_count == LB_FACE_POINT_COUNT && p[LB_EYE_LEFT].x < p[LB_EYE_RIGHT].x &&
			                 p[LB_EYE_LEFT].y < p[LB_NOSE_TIP].y && p[LB_EYE_RIGHT].y < p[LB_NOSE_TIP].y &&
			                 p[LB_NOSE_TIP].y < p[LB_MOUTH_LEFT].y && p[LB_NOSE_TIP].y < p[LB_MOUTH_RIGHT].y);

			for (int32_t k = 0; k < largest->point_count; ++k)
			{
				inside = inside && p[k].x >= largest->box.left && p[k].x <= largest->box.right &&
				         p[k].y >= largest->box.top && p[k].y <= largest->box.bottom;
			}
			/* the landmarks lie inside the face's box */
			DD_EXPECT(t, inside);

			again_count = -1;
			DD_EXPECT_OK(t, lb_face_detect(det, &sample.luma, again, &again_count, &error));
			same = again_count == count;
			for (int32_t i = 0; same && i < count; ++i)
			{
				same = again[i].point_count == detected[i].point_count && again[i].box.left == detected[i].box.left &&
				       again[i].box.top == detected[i].box.top && again[i].confidence == detected[i].confidence;
				for (int32_t k = 0; same && k < detected[i].point_count; ++k)
				{
					same = lb_point_eq(again[i].points[k], detected[i].points[k]);
				}
			}
			/* detection is deterministic */
			DD_EXPECT(t, same);

			/* The receivers are scored by finding the face again: in an unchanged picture it has not moved. */
			DD_EXPECT_OK(t, lb_analyse_faces(det, &sample.luma, &analysis, &error));
			/* landmarks found again in the same picture have no error */
			DD_EXPECT(t, lb_measure_expression(det, &sample.luma, &analysis, &unchanged, &measured, &error) == DD_OK &&
			                 measured && unchanged.overall == 0.0);

			lb_plane_init(&blank, t->alloc);
			if (DD_EXPECT(t, lb_plane_resize(&blank, 640, 480)))
			{
				lb_landmark_error lost;
				lb_plane_fill(&blank, 128);
				/* a face lost from the received picture counts as a whole eye spacing out */
				DD_EXPECT(t, lb_measure_expression(det, &blank, &analysis, &lost, &measured, &error) == DD_OK &&
				                 measured && lost.overall == 1.0);
			}
			lb_plane_free(&blank);
		}
	}

	lb_frame_free(&sample);
	lb_plane_free(&empty_img);
	lb_plane_free(&noise);
	lb_frame_free(&ellipse);
	lb_face_detector_destroy(det);
}

/* A detector whose scratch is refused is a status, never a picture without faces: detection says so, and a measure that
   cannot look for a face says so too, rather than counting the face as a whole eye spacing out. */
static void detector_refusal(dd_test* t)
{
	uint8_t path_buf[4096];
	const dd_string sample_path = lbt_sample_path(t, "samp01.png", dd_slice_u8_make(path_buf, sizeof path_buf));
	lbt_gate refusing = {t->alloc, false};
	const dd_allocator gated = lbt_gate_allocator(&refusing);
	lb_face_detector* det = NULL;
	lb_frame sample;
	lb_detected_face detected[LB_MAX_DETECTED];
	lb_face_analysis faces;
	lb_point points[LB_FACE_POINT_COUNT];
	lb_landmark_error expression = {0.0, 0.0};
	dd_error error;
	int32_t count = -1;
	bool measured = true;

	memset(&error, 0, sizeof error);
	lb_frame_init(&sample, t->alloc);
	if (sample_path.len == 0 || lb_load_still(sample_path, 640, 480, &sample, &error) != LB_STILL_LOADED)
	{
		dd_test_skip(t, error.text[0] != '\0' ? error.text : "samples/samp01.png could not be read");
	}
	else if (DD_EXPECT_OK(t, lb_face_detector_create(&gated, &det, &error)))
	{
		/* The detector's first detection takes its scratch from the allocator, which now refuses. */
		refusing.refuse = true;
		DD_EXPECT(t, lb_face_detect(det, &sample.luma, detected, &count, &error) == DD_NO_MEMORY && count == -1);

		lbt_synthetic_face(160, 120, 120, 0, points);
		memset(&faces, 0, sizeof faces);
		faces.count = 1;
		faces.faces[0].point_count = LB_FACE_POINT_COUNT;
		memcpy(faces.faces[0].points, points, sizeof points);
		DD_EXPECT(t, lb_measure_expression(det, &sample.luma, &faces, &expression, &measured, &error) == DD_NO_MEMORY &&
		                 !measured && expression.overall == 0.0);

		/* Once the allocator takes memory again the same detector finds the sample's face: the refusal was the
		   detector's, and nothing it kept is lost. */
		refusing.refuse = false;
		DD_EXPECT(t, lb_face_detect(det, &sample.luma, detected, &count, &error) == DD_OK && count > 0);
		lb_face_detector_destroy(det);
	}
	lb_frame_free(&sample);
}

static int32_t prior_value(const double x, const double y)
{
	const double cell = 112.0 / (double)LB_EXPRESSION_PRIOR_CELLS;
	const int32_t ix = (int32_t)(x / cell);
	const int32_t iy = (int32_t)(y / cell);
	return (int32_t)lb_expression_prior[iy * LB_EXPRESSION_PRIOR_CELLS + ix];
}

static void importance(dd_test* t)
{
	uint8_t prior_peak = 0;
	lb_point face[LB_FACE_POINT_COUNT];
	lb_point turned[LB_FACE_POINT_COUNT];
	lb_plane map;
	lb_plane rotated;

	for (size_t i = 0; i < sizeof lb_expression_prior / sizeof lb_expression_prior[0]; ++i)
	{
		if (lb_expression_prior[i] > prior_peak)
		{
			prior_peak = lb_expression_prior[i];
		}
	}
	/* the prior reaches the most important */
	DD_EXPECT(t, prior_peak == 255);
	/* the mouth and the eyes outrank the cheek */
	DD_EXPECT(t,
	          prior_value(56.0, 92.0) > prior_value(10.0, 72.0) && prior_value(38.0, 48.0) > prior_value(10.0, 72.0));

	lbt_synthetic_face(160, 120, 112, 0, face);
	lb_plane_init(&map, t->alloc);
	lb_plane_init(&rotated, t->alloc);
	if (DD_EXPECT(t, lb_plane_resize(&map, 320, 240) && lb_plane_resize(&rotated, 320, 240)))
	{
		const lb_point mouth = {(face[LB_MOUTH_LEFT].x + face[LB_MOUTH_RIGHT].x) / 2,
		                        (face[LB_MOUTH_LEFT].y + face[LB_MOUTH_RIGHT].y) / 2};
		const lb_point turned_mouth = {160 - (mouth.y - 120), 120 + (mouth.x - 160)};

		lb_plane_fill(&map, LB_BACKGROUND_IMPORTANCE);
		lb_add_face_importance(&map, lb_rect_from_size(104, 60, 112, 130), face, LB_FACE_POINT_COUNT);
		/* the background keeps its weight */
		DD_EXPECT(t, lb_plane_at(&map, 5, 5) == LB_BACKGROUND_IMPORTANCE);
		/* the box below the template square takes the face's weight */
		DD_EXPECT(t, lb_plane_at(&map, 106, 185) == LB_FACE_IMPORTANCE);
		/* the mouth outranks the cheek */
		DD_EXPECT(t, lb_plane_at(&map, mouth.x, mouth.y) >
		                 lb_plane_at(&map, face[LB_NOSE_TIP].x - 50, face[LB_NOSE_TIP].y));

		/* Turned a quarter with the head, the importance turns with it. */
		for (int32_t i = 0; i < LB_FACE_POINT_COUNT; ++i)
		{
			turned[i].x = 160 - (face[i].y - 120);
			turned[i].y = 120 + (face[i].x - 160);
		}
		lb_plane_fill(&rotated, LB_BACKGROUND_IMPORTANCE);
		lb_add_face_importance(&rotated, (lb_rect){0, 0, -1, -1}, turned, LB_FACE_POINT_COUNT);
		/* the importance turns with the face */
		DD_EXPECT(t, lb_abs((int32_t)lb_plane_at(&rotated, turned_mouth.x, turned_mouth.y) -
		                    (int32_t)lb_plane_at(&map, mouth.x, mouth.y)) <= 2);
	}
	lb_plane_free(&rotated);
	lb_plane_free(&map);
}

static const dd_test_case face_cases[] = {
	{"detector", detector},
	{"detector_refusal", detector_refusal},
	{"importance", importance},
};

const dd_test_suite lbt_face_suite = {"face", face_cases, sizeof face_cases / sizeof face_cases[0]};

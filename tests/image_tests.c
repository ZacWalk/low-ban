/* low-ban's image suite: the plane operations, the camera's pixel formats, the framing of a camera that will not
   deliver the size asked for, and copies that a refused allocation leaves as they were. */

#include "low_ban_test.h"

#include "capture.h"

#include <math.h>
#include <string.h>

static uint8_t px(const lb_plane* img, const int32_t x, const int32_t y)
{
	return lb_plane_at(img, x, y);
}

static void image_ops(dd_test* t)
{
	lb_plane src;
	lb_plane small;
	lb_plane doubled;
	lb_plane ramp;
	lb_plane ramp_doubled;
	lb_plane flat;
	lb_plane blurred;
	lb_plane edges;
	lb_plane narrow;
	lb_plane* planes[] = {&src, &small, &doubled, &ramp, &ramp_doubled, &flat, &blurred, &edges, &narrow};
	bool ramp_kept = true;
	for (size_t i = 0; i < sizeof planes / sizeof planes[0]; ++i)
	{
		lb_plane_init(planes[i], t->alloc);
	}
	if (DD_EXPECT(t, lb_plane_resize(&src, 64, 64) && lb_plane_resize(&small, 16, 16) &&
	                     lb_plane_resize(&doubled, 128, 128) && lb_plane_resize(&ramp, 32, 32) &&
	                     lb_plane_resize(&ramp_doubled, 64, 64) && lb_plane_resize(&flat, 32, 32) &&
	                     lb_plane_resize(&narrow, 16, 16)))
	{
		for (int32_t y = 0; y < 64; ++y)
		{
			for (int32_t x = 0; x < 64; ++x)
			{
				lb_plane_row(&src, y)[x] = (uint8_t)(x < 32 ? 40 : 200);
			}
		}

		/* bilinear resize preserves a step edge */
		lb_resize_bilinear(&src, &small);
		DD_EXPECT(t, px(&small, 2, 8) < 100 && px(&small, 13, 8) > 150);

		/* bicubic enlarging keeps flat regions and ramps exact and edges in place */
		for (int32_t y = 0; y < 32; ++y)
		{
			for (int32_t x = 0; x < 32; ++x)
			{
				lb_plane_row(&ramp, y)[x] = (uint8_t)(20 + x * 6);
			}
		}
		DD_EXPECT(t, lb_resize_bicubic(&src, &doubled) && lb_resize_bicubic(&ramp, &ramp_doubled));
		for (int32_t x = 4; x < 60; ++x)
		{
			const double expected = 20.0 + (((double)x + 0.5) / 2.0 - 0.5) * 6.0;
			ramp_kept = ramp_kept && fabs((double)px(&ramp_doubled, x, 32) - expected) <= 1.0;
		}
		DD_EXPECT(t, px(&doubled, 20, 64) == 40 && px(&doubled, 108, 64) == 200 &&
		                 px(&doubled, 62, 64) < px(&doubled, 66, 64) && ramp_kept);

		/* gaussian blur leaves a flat image unchanged */
		lb_plane_fill(&flat, 123);
		DD_EXPECT(t, lb_gaussian_blur(&flat, &blurred) && px(&blurred, 16, 16) == 123 && px(&blurred, 0, 0) == 123);

		/* sobel responds at the edge, and is quiet in flat regions */
		if (DD_EXPECT(t, lb_sobel_edges(&src, &edges)))
		{
			DD_EXPECT(t, px(&edges, 31, 32) > 20 || px(&edges, 32, 32) > 20);
			DD_EXPECT(t, px(&edges, 8, 32) == 0 && px(&edges, 56, 32) == 0);
		}

		/* contrast stretch spans the full range */
		lb_plane_fill(&narrow, 100);
		lb_plane_row(&narrow, 8)[8] = 140;
		lb_contrast_stretch(&narrow);
		DD_EXPECT(t, px(&narrow, 0, 0) == 0 && px(&narrow, 8, 8) == 255);
	}

	for (size_t i = 0; i < sizeof planes / sizeof planes[0]; ++i)
	{
		lb_plane_free(planes[i]);
	}
}

enum
{
	YUY2_WIDTH = 8,
	YUY2_HEIGHT = 4,
	YUY2_STRIDE = YUY2_WIDTH * 2,
	NV12_STRIDE = 10,
	NV12_PLANE_ROWS = YUY2_HEIGHT + 2
};

static void yuy2(dd_test* t)
{
	uint8_t buffer[YUY2_STRIDE * YUY2_HEIGHT] = {0};
	/* Two luma rows of padding before the chroma plane, as a decoder aligning its height would leave. */
	uint8_t nv12[NV12_STRIDE * (NV12_PLANE_ROWS + YUY2_HEIGHT / 2)];
	lb_frame frame;
	lb_frame flipped;
	lb_frame rejected;
	lb_frame from_nv12;
	lb_bytes packed;
	const dd_view_u8 whole = dd_view_u8_make(buffer, sizeof buffer);
	lb_frame_init(&frame, t->alloc);
	lb_frame_init(&flipped, t->alloc);
	lb_frame_init(&rejected, t->alloc);
	lb_frame_init(&from_nv12, t->alloc);
	lb_bytes_init(&packed, t->alloc);

	for (int32_t y = 0; y < YUY2_HEIGHT; ++y)
	{
		for (int32_t x = 0; x < YUY2_WIDTH / 2; ++x)
		{
			uint8_t* p = buffer + y * YUY2_STRIDE + x * 4;
			p[0] = (uint8_t)(y * 10 + x * 2);
			p[1] = 100;
			p[2] = (uint8_t)(y * 10 + x * 2 + 1);
			p[3] = 200;
		}
	}

	/* top-down decode succeeds, and the planes carry the right values */
	if (DD_EXPECT(t, lb_decode_yuy2(&frame, whole, YUY2_WIDTH, YUY2_HEIGHT, YUY2_STRIDE)))
	{
		DD_EXPECT(t, px(&frame.luma, 3, 2) == 23 && px(&frame.cb, 1, 2) == 100 && px(&frame.cr, 1, 2) == 200);
		/* bottom-up decode succeeds, its negative stride normalised to top-down */
		if (DD_EXPECT(t, lb_decode_yuy2(&flipped, whole, YUY2_WIDTH, YUY2_HEIGHT, -YUY2_STRIDE)))
		{
			DD_EXPECT(t, px(&flipped.luma, 3, 1) == px(&frame.luma, 3, 2));
		}
		/* packing planes back into YUY2 reproduces the camera buffer */
		if (DD_EXPECT(t, lb_encode_yuy2(&frame, &packed)))
		{
			DD_EXPECT_BYTES(t, whole, lb_bytes_view(&packed));
		}
	}
	/* short buffers are rejected */
	DD_EXPECT(t, !lb_decode_yuy2(&rejected, dd_view_u8_make(buffer, 4), YUY2_WIDTH, YUY2_HEIGHT, YUY2_STRIDE));
	/* Stride is metadata, not proof that the bytes for those rows exist. */
	DD_EXPECT(t, !lb_decode_yuy2(&rejected, whole, YUY2_WIDTH, YUY2_HEIGHT, PTRDIFF_MIN));
	/* The total byte count would wrap to zero if computed by multiplying. Refuse the first allocation if asked. */
	const uint64_t before_yuy2 = t->tally.asked;
	dd_tally_refuse_nth(&t->tally, 1);
	DD_EXPECT(t, !lb_decode_yuy2(&rejected, whole, YUY2_WIDTH, YUY2_HEIGHT, PTRDIFF_MAX / 2 + 1) &&
	                 t->tally.asked == before_yuy2);
	t->tally.refuse_at = 0;

	memset(nv12, 0, sizeof nv12);
	for (int32_t y = 0; y < YUY2_HEIGHT; ++y)
	{
		for (int32_t x = 0; x < YUY2_WIDTH; ++x)
		{
			nv12[y * NV12_STRIDE + x] = (uint8_t)(y * 10 + x);
		}
	}
	for (int32_t y = 0; y < YUY2_HEIGHT / 2; ++y)
	{
		for (int32_t x = 0; x < YUY2_WIDTH / 2; ++x)
		{
			nv12[(NV12_PLANE_ROWS + y) * NV12_STRIDE + x * 2] = (uint8_t)(60 + y);
			nv12[(NV12_PLANE_ROWS + y) * NV12_STRIDE + x * 2 + 1] = (uint8_t)(190 + y);
		}
	}
	/* NV12 decodes into the same planes, chroma rows repeated */
	DD_EXPECT(t, lb_decode_nv12(&from_nv12, dd_view_u8_make(nv12, sizeof nv12), YUY2_WIDTH, YUY2_HEIGHT, NV12_STRIDE,
	                            NV12_PLANE_ROWS) &&
	                 px(&from_nv12.luma, 5, 3) == 35 && px(&from_nv12.cb, 1, 3) == 61 &&
	                 px(&from_nv12.cr, 1, 0) == 190);
	/* short NV12 buffers are rejected */
	DD_EXPECT(t, !lb_decode_nv12(&from_nv12, dd_view_u8_make(nv12, sizeof nv12 - 1), YUY2_WIDTH, YUY2_HEIGHT,
	                             NV12_STRIDE, NV12_PLANE_ROWS));
	const uint64_t before_nv12 = t->tally.asked;
	dd_tally_refuse_nth(&t->tally, 1);
	DD_EXPECT(t, !lb_decode_nv12(&rejected, whole, YUY2_WIDTH, YUY2_HEIGHT, PTRDIFF_MAX / 4 + 1, NV12_PLANE_ROWS) &&
	                 t->tally.asked == before_nv12);
	t->tally.refuse_at = 0;
	DD_EXPECT(t, lb_frame_empty(&rejected));

	lb_bytes_free(&packed);
	lb_frame_free(&from_nv12);
	lb_frame_free(&rejected);
	lb_frame_free(&flipped);
	lb_frame_free(&frame);
}

enum
{
	CAMERA_WIDTH = 8,
	CAMERA_HEIGHT = 4,
	CAMERA_STRIDE = 24,
	CAMERA_NV12_STRIDE = 10,
	WIDE_WIDTH = 32,
	WIDE_HEIGHT = 12
};

/* A camera that hands over its own buffers, as V4L2 does. At the wanted size a buffer is only unpacked, past its rows'
   padding; at another the middle of it, at the wanted shape, is scaled. */
static void camera_frames(dd_test* t)
{
	/* Every row is padded to 24 bytes with a value no plane holds. */
	uint8_t yuyv[CAMERA_STRIDE * CAMERA_HEIGHT];
	uint8_t nv12[CAMERA_NV12_STRIDE * (CAMERA_HEIGHT + CAMERA_HEIGHT / 2)];
	uint8_t wide[WIDE_WIDTH * 2 * WIDE_HEIGHT];
	static const int32_t scales[] = {1, 4};
	const lb_camera_layout packed = {LB_CAMERA_YUYV, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_STRIDE};
	const lb_camera_layout planar = {LB_CAMERA_NV12, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_NV12_STRIDE};
	const lb_camera_layout wider = {LB_CAMERA_YUYV, WIDE_WIDTH, WIDE_HEIGHT, WIDE_WIDTH * 2};
	lb_frame frame;
	bool framed = true;
	lb_frame_init(&frame, t->alloc);

	memset(yuyv, 0xee, sizeof yuyv);
	for (int32_t y = 0; y < CAMERA_HEIGHT; ++y)
	{
		for (int32_t x = 0; x < CAMERA_WIDTH / 2; ++x)
		{
			uint8_t* p = yuyv + y * CAMERA_STRIDE + x * 4;
			p[0] = (uint8_t)(y * 10 + x * 2);
			p[1] = (uint8_t)(100 + y);
			p[2] = (uint8_t)(y * 10 + x * 2 + 1);
			p[3] = (uint8_t)(200 + y);
		}
	}
	/* a YUYV buffer at the wanted size is unpacked past its row padding */
	DD_EXPECT(t, lb_convert_camera_frame(&packed, dd_view_u8_make(yuyv, sizeof yuyv), CAMERA_WIDTH, CAMERA_HEIGHT,
	                                     &frame) &&
	                 lb_frame_width(&frame) == CAMERA_WIDTH && lb_frame_height(&frame) == CAMERA_HEIGHT &&
	                 px(&frame.luma, 7, 3) == 37 && px(&frame.cb, 3, 2) == 102 && px(&frame.cr, 0, 1) == 201);
	/* a camera buffer shorter than its layout is rejected */
	DD_EXPECT(t, !lb_convert_camera_frame(&packed, dd_view_u8_make(yuyv, sizeof yuyv - 1), CAMERA_WIDTH, CAMERA_HEIGHT,
	                                      &frame));

	memset(nv12, 0xee, sizeof nv12);
	for (int32_t y = 0; y < CAMERA_HEIGHT; ++y)
	{
		for (int32_t x = 0; x < CAMERA_WIDTH; ++x)
		{
			nv12[y * CAMERA_NV12_STRIDE + x] = (uint8_t)(y * 10 + x);
		}
	}
	for (int32_t y = 0; y < CAMERA_HEIGHT / 2; ++y)
	{
		for (int32_t x = 0; x < CAMERA_WIDTH / 2; ++x)
		{
			nv12[(CAMERA_HEIGHT + y) * CAMERA_NV12_STRIDE + x * 2] = (uint8_t)(60 + y);
			nv12[(CAMERA_HEIGHT + y) * CAMERA_NV12_STRIDE + x * 2 + 1] = (uint8_t)(190 + y);
		}
	}
	/* an NV12 buffer at the wanted size is unpacked, its chroma rows repeated */
	DD_EXPECT(t, lb_convert_camera_frame(&planar, dd_view_u8_make(nv12, sizeof nv12), CAMERA_WIDTH, CAMERA_HEIGHT,
	                                     &frame) &&
	                 px(&frame.luma, 5, 3) == 35 && px(&frame.cb, 1, 3) == 61 && px(&frame.cr, 2, 0) == 190);

	/* Wider than 4:3 by half: its outer quarters never reach the frame, and the flat middle keeps its values through
	   the scaling, down or up. */
	for (int32_t y = 0; y < WIDE_HEIGHT; ++y)
	{
		for (int32_t x = 0; x < WIDE_WIDTH; x += 2)
		{
			uint8_t* p = wide + (y * WIDE_WIDTH + x) * 2;
			const uint8_t luma = (uint8_t)(x < 8 ? 16 : x >= 24 ? 235 : 120);
			p[0] = luma;
			p[1] = 90;
			p[2] = luma;
			p[3] = 160;
		}
	}
	for (size_t s = 0; s < sizeof scales / sizeof scales[0]; ++s)
	{
		const int32_t out_width = 8 * scales[s];
		const int32_t out_height = 6 * scales[s];
		framed = framed &&
		         lb_convert_camera_frame(&wider, dd_view_u8_make(wide, sizeof wide), out_width, out_height, &frame) &&
		         lb_frame_width(&frame) == out_width && lb_frame_height(&frame) == out_height;
		for (int32_t y = 0; framed && y < out_height; ++y)
		{
			for (int32_t x = 0; framed && x < out_width; ++x)
			{
				framed = px(&frame.luma, x, y) == 120 && px(&frame.cb, x / 2, y) == 90 &&
				         px(&frame.cr, x / 2, y) == 160;
			}
		}
	}
	/* a wider camera is framed about its middle at the wanted shape and scaled to it */
	DD_EXPECT(t, framed);
	lb_frame_free(&frame);
}

static bool frame_eq(const lb_frame* a, const lb_frame* b)
{
	return lb_plane_eq(&a->luma, &b->luma) && lb_plane_eq(&a->cb, &b->cb) && lb_plane_eq(&a->cr, &b->cr);
}

/* A copy into a frame too small for it needs a new block for each plane. With any one of them refused, the copy fails
   and leaves the frame exactly as it was, every plane included, as a single plane's copy does. */
static void copy_refused(dd_test* t)
{
	lb_frame small;
	lb_frame large;
	lb_frame copy;
	bool kept = true;
	lb_frame_init(&small, t->alloc);
	lb_frame_init(&large, t->alloc);
	lb_frame_init(&copy, t->alloc);
	if (DD_EXPECT(t, lbt_face_frame(&small, 32, 24, 16, 12, 6, 8) && lbt_face_frame(&large, 64, 48, 32, 24, 12, 16)))
	{
		for (uint64_t n = 1; kept && n <= 3; ++n)
		{
			lb_frame_free(&copy);
			kept = lb_frame_copy(&copy, &small);
			dd_tally_refuse_nth(&t->tally, n);
			kept = kept && !lb_frame_copy(&copy, &large);
			t->tally.refuse_at = 0;
			kept = kept && frame_eq(&copy, &small);
		}
		/* each of the three planes' blocks refused in turn leaves the frame as it was */
		DD_EXPECT(t, kept);

		lb_frame_free(&copy);
		kept = lb_frame_copy(&copy, &small);
		dd_tally_refuse_nth(&t->tally, 1);
		kept = kept && !lb_plane_copy(&copy.luma, &large.luma);
		t->tally.refuse_at = 0;
		/* a single plane's refused copy leaves it as it was */
		DD_EXPECT(t, kept && lb_plane_eq(&copy.luma, &small.luma));
		/* and once allowed, the copy is whole */
		DD_EXPECT(t, lb_frame_copy(&copy, &large) && frame_eq(&copy, &large));
	}
	lb_frame_free(&copy);
	lb_frame_free(&large);
	lb_frame_free(&small);
}

static const dd_test_case image_cases[] = {
	{"image_ops", image_ops},
	{"yuy2", yuy2},
	{"camera_frames", camera_frames},
	{"copy_refused", copy_refused},
};

const dd_test_suite lbt_image_suite = {"image", image_cases, sizeof image_cases / sizeof image_cases[0]};

/* low-ban's suites: what they share - the synthetic pictures and faces the cases are built from, and the run's own
   folder for the files they write. */
#ifndef LOW_BAN_TEST_H
#define LOW_BAN_TEST_H

#include "dd_test.h"

#include "image.h"

extern const dd_test_suite lbt_image_suite;
extern const dd_test_suite lbt_codec_suite;
extern const dd_test_suite lbt_warp_suite;
extern const dd_test_suite lbt_media_suite;
extern const dd_test_suite lbt_face_suite;
extern const dd_test_suite lbt_app_suite;

/* A skin coloured ellipse on a neutral grey background into frame, from its allocator; false when refused. */
bool lbt_face_frame(lb_frame* frame, int32_t width, int32_t height, int32_t cx, int32_t cy, int32_t rx, int32_t ry);

/* A plausible face's five landmarks - libmug's template face - centred on (cx, cy) and size pixels across, smiling
   smile pixels: the mouth corners that much further apart and a third of it higher. */
void lbt_synthetic_face(int32_t cx, int32_t cy, int32_t size, int32_t smile, lb_point out[5]);

/* Detail everywhere, so a wrong prediction always costs bytes or decibels. */
bool lbt_textured_scene(lb_plane* img, int32_t width, int32_t height);

/* luma with flat chroma, into frame. */
bool lbt_grey_frame(lb_frame* frame, const lb_plane* luma);

int64_t lbt_doubled_area(lb_point a, lb_point b, lb_point c);

/* A geometry from the test's allocator, zeroed: 16 KB is too much for a frame. Null, with the test failed, when
   refused. */
lb_geometry* lbt_geometry(dd_test* t);
void lbt_geometry_free(dd_test* t, lb_geometry* g);

/* name in the run's own folder, written NUL-terminated into storage; empty, with the test failed, when the folder
   cannot be made or the path does not fit. */
dd_string lbt_temp_path(dd_test* t, const char* name, dd_slice_u8 storage);
/* A file in the samples folder (--data), into storage; empty without the folder. */
dd_string lbt_sample_path(dd_test* t, const char* name, dd_slice_u8 storage);

/* Removes the run's folder after the last case; false when it could not be. */
bool lbt_end(void);

/* An allocator that refuses every allocation while refuse is set, and otherwise takes memory from inner: a call made
   over it is refused its memory on demand, so its status for that refusal can be checked. */
typedef struct lbt_gate
{
	const dd_allocator* inner;
	bool refuse;
} lbt_gate;

/* The allocator over gate, which must outlive every block it hands out. */
dd_allocator lbt_gate_allocator(lbt_gate* gate);

#endif

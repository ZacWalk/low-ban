/* Faces: where they are, their five landmarks, and how much each part of a face matters.

   Detection is libmug's: YuNet - libfacedetection's network and weights, under its 3-clause BSD licence - run on
   libmug's SIMD kernels over the frame's luma, read where it lies at video range. Each face comes with a box and five
   landmarks, the same five every frame, so they are what the landmark wire carries and what the receiver's warp moves.

   Importance is where the transform codec spends its bits. Five points cannot say whether a mouth is open, a brow
   raised or an eye shut, so the receiver's warp cannot reproduce those; they have to come through the picture. The
   expression prior is a map, learned offline by tools/learn_expression_prior.py, of how far each part of a face moves
   in ways the five points do not predict, in the frame libmug's template fit aligns every face to. */
#ifndef LB_FACE_H
#define LB_FACE_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

/* The five landmarks, in this order on every face. Left and right are the picture's. */
typedef enum lb_face_point
{
	LB_EYE_LEFT,
	LB_EYE_RIGHT,
	LB_NOSE_TIP,
	LB_MOUTH_LEFT,
	LB_MOUTH_RIGHT,
	LB_FACE_POINT_COUNT
} lb_face_point;

enum
{
	/* The most faces a detection reports: the most confident. */
	LB_MAX_DETECTED = 8,
	/* The expression prior: a square grid of cells over the 112-pixel square that mug_template_fit aligns faces to. */
	LB_EXPRESSION_PRIOR_CELLS = 28,
	/* The background's and a face box's importance, on the 0 to 255 scale the codec reads; the prior raises a face
	   from its box's weight towards 255. */
	LB_BACKGROUND_IMPORTANCE = 32,
	LB_FACE_IMPORTANCE = 96
};

typedef struct lb_detected_face
{
	lb_rect box; /* the network's box, hairline to chin */
	int32_t point_count;
	lb_point points[LB_FACE_POINT_COUNT];
	int32_t confidence; /* 0 to 100 */
} lb_detected_face;

/* libmug's network and detector, the records a detection is written to, and the scratch arena its calls take from, so
   it serves one thread at a time. */
typedef struct lb_face_detector lb_face_detector;

dd_status lb_face_detector_create(const dd_allocator* alloc, lb_face_detector** out, dd_error* error);
void lb_face_detector_destroy(lb_face_detector* detector);

/* The faces in a frame's luma at video range, left to right then top to bottom: at most LB_MAX_DETECTED, the most
   confident, written to out, and how many to *count. A picture with no faces in it has none, and DD_OK. A picture
   there is no luma to read is DD_INVALID_ARGUMENT, and a detection that fails - its scratch refused, or libmug unable
   to read the picture - is that status, with out and *count left as they were: a failure is never zero faces. */
dd_status lb_face_detect(lb_face_detector* detector, const lb_plane* luma, lb_detected_face* out, int32_t* count,
                         dd_error* error);

/* 0 where a face's appearance is fully predicted by its five landmarks and 255 where it varies most beyond them.
   Generated into expression_prior.c. */
extern const uint8_t lb_expression_prior[LB_EXPRESSION_PRIOR_CELLS * LB_EXPRESSION_PRIOR_CELLS];

/* The importance a face adds to the map, never lowering what is there: the face's box at the face's own weight,
   raised towards the most important by the expression prior where the five landmarks place it. */
void lb_add_face_importance(lb_plane* importance, lb_rect box, const lb_point* points, int32_t count);

#ifdef __cplusplus
}
#endif

#endif

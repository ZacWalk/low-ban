/* The sender-side jitter filter for landmarks, and landmark error.

   Landmarks are the five points libmug's detector finds on each face - the eye centres, the tip of the nose and the
   corners of the mouth - in that order. They travel inside low-ban's packets (codec.h), so the receiver can move the
   face it holds when the face moves, and the same five points found again in a received picture measure whether the
   face survived the wire. */
#ifndef LB_LANDMARKS_H
#define LB_LANDMARKS_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_filter_axis
{
	double value;
	double speed;
} lb_filter_axis;

/* Suppresses landmark jitter before transmission: the "one euro" filter of Casiez, Roussel and Vogel (2012), whose
   cut-off rises with speed. A still face otherwise flickers by a pixel every frame, which costs landmark bits and makes
   the receiver's warped face shimmer, while a fast cut-off during real motion keeps the mouth from lagging. About
   64 KB: it lives in a block. A zeroed filter is reset. */
typedef struct lb_landmark_filter
{
	int32_t faces;
	int32_t axes[LB_MAX_FACES]; /* x and y of every point, per face */
	lb_filter_axis state[LB_MAX_FACES][LB_MAX_FACE_POINTS * 2];
	double previous_seconds;
} lb_landmark_filter;

void lb_landmark_filter_reset(lb_landmark_filter* f);
/* smoothed may be faces. */
void lb_landmark_filter_apply(lb_landmark_filter* f, const lb_geometry* faces, double seconds, lb_geometry* smoothed);

/* Normalised mean error: the average distance between corresponding points, as a fraction of the reference's distance
   between the eye centres. Computed on the landmarks found in a received picture against those found in the source,
   it measures whether the face survived the wire. */
typedef struct lb_landmark_error
{
	double overall;
	double mouth; /* the two mouth corners alone, which a smile or speech moves most */
} lb_landmark_error;

bool lb_compare_landmarks(const lb_face_points* reference, const lb_face_points* measured, lb_landmark_error* error);

#ifdef __cplusplus
}
#endif

#endif

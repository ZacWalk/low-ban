/* An evaluation's scores: the pictures a receiver is scored on, and the means over them. Each mean divides its own sum by
   the rows that sum took, so a picture without a landmark measurement counts in PSNR and not in the landmark error, and
   a picture a receiver never showed counts in neither. */
#ifndef LB_SCORE_H
#define LB_SCORE_H

#include "codec.h"
#include "landmarks.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_score
{
	double psnr;       /* over the pictures */
	double face_psnr;  /* over the pictures */
	double kbit;       /* over the pictures: a still's size, which a clip's rows leave at zero */
	double expression; /* over the measured pictures */
	double mouth;      /* over the measured pictures */
	int32_t pictures;
	int32_t measured;
} lb_score;

/* Adds one picture: its quality, its size and, when there was one, its landmark error. */
void lb_score_add(lb_score* s, lb_reconstruction_quality quality, double kbit, const lb_landmark_error* error);
/* Adds the pictures of other to s. */
void lb_score_join(lb_score* s, const lb_score* other);

/* Zero with no pictures. */
double lb_score_mean_psnr(const lb_score* s);
double lb_score_mean_face_psnr(const lb_score* s);
double lb_score_mean_kbit(const lb_score* s);
/* Percentages of the eye spacing; -1 when no picture was measured. */
double lb_score_mean_expression(const lb_score* s);
double lb_score_mean_mouth(const lb_score* s);

#ifdef __cplusplus
}
#endif

#endif

#include "score.h"

void lb_score_add(lb_score* s, lb_reconstruction_quality quality, double kbit, const lb_landmark_error* error)
{
	s->psnr += quality.psnr;
	s->face_psnr += quality.weighted_psnr;
	s->kbit += kbit;
	++s->pictures;
	if (error == NULL)
	{
		return;
	}
	s->expression += error->overall;
	s->mouth += error->mouth;
	++s->measured;
}

void lb_score_join(lb_score* s, const lb_score* other)
{
	s->psnr += other->psnr;
	s->face_psnr += other->face_psnr;
	s->kbit += other->kbit;
	s->expression += other->expression;
	s->mouth += other->mouth;
	s->pictures += other->pictures;
	s->measured += other->measured;
}

double lb_score_mean_psnr(const lb_score* s)
{
	return s->pictures > 0 ? s->psnr / s->pictures : 0.0;
}

double lb_score_mean_face_psnr(const lb_score* s)
{
	return s->pictures > 0 ? s->face_psnr / s->pictures : 0.0;
}

double lb_score_mean_kbit(const lb_score* s)
{
	return s->pictures > 0 ? s->kbit / s->pictures : 0.0;
}

double lb_score_mean_expression(const lb_score* s)
{
	return s->measured > 0 ? s->expression / s->measured * 100.0 : -1.0;
}

double lb_score_mean_mouth(const lb_score* s)
{
	return s->measured > 0 ? s->mouth / s->measured * 100.0 : -1.0;
}

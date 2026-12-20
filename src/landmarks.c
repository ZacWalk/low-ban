#include "landmarks.h"

#include <math.h>

/* One euro filter: cut-offs in hertz, and the speed term in hertz per pixel per second. A still landmark is held to
   1.5 Hz; one moving at 200 pixels a second is followed at 7.5 Hz. */
static const double filter_min_cutoff = 1.5;
static const double filter_speed_gain = 0.03;
static const double filter_speed_cutoff = 1.0;
static const double filter_pi = 3.14159265358979323846;

static double smoothing(double cutoff, double seconds)
{
	double time_constant = 1.0 / (2.0 * filter_pi * cutoff);
	return 1.0 / (1.0 + time_constant / seconds);
}

void lb_landmark_filter_reset(lb_landmark_filter* f)
{
	f->faces = 0;
	f->previous_seconds = 0.0;
}

void lb_landmark_filter_apply(lb_landmark_filter* f, const lb_geometry* faces, double seconds, lb_geometry* smoothed)
{
	bool fresh = f->faces != faces->count;
	for (int32_t face = 0; !fresh && face < faces->count; ++face)
	{
		fresh = f->axes[face] != faces->faces[face].count * 2;
	}
	if (smoothed != faces)
	{
		*smoothed = *faces;
	}
	double elapsed = seconds - f->previous_seconds;

	/* Faces are paired by index, so a change in count, or a long gap, starts over from the raw landmarks rather than
	   dragging one face's history onto another. */
	if (fresh || elapsed > 1.0 || elapsed < 0.0)
	{
		f->faces = faces->count;
		for (int32_t face = 0; face < faces->count; ++face)
		{
			const lb_face_points* points = &faces->faces[face];
			f->axes[face] = points->count * 2;
			for (int32_t i = 0; i < points->count; ++i)
			{
				f->state[face][i * 2] = (lb_filter_axis){(double)points->p[i].x, 0.0};
				f->state[face][i * 2 + 1] = (lb_filter_axis){(double)points->p[i].y, 0.0};
			}
		}
		f->previous_seconds = seconds;
		return;
	}

	for (int32_t face = 0; face < faces->count; ++face)
	{
		lb_face_points* out = &smoothed->faces[face];
		for (int32_t point = 0; point < out->count; ++point)
		{
			for (int32_t axis_index = 0; axis_index < 2; ++axis_index)
			{
				lb_filter_axis* filtered = &f->state[face][point * 2 + axis_index];
				int32_t* value = axis_index == 0 ? &out->p[point].x : &out->p[point].y;
				if (elapsed > 0.0)
				{
					double raw = (double)*value;
					double speed = (raw - filtered->value) / elapsed;
					filtered->speed += smoothing(filter_speed_cutoff, elapsed) * (speed - filtered->speed);
					double cutoff = filter_min_cutoff + filter_speed_gain * fabs(filtered->speed);
					filtered->value += smoothing(cutoff, elapsed) * (raw - filtered->value);
				}
				*value = (int32_t)lround(filtered->value);
			}
		}
	}
	f->previous_seconds = seconds;
}

bool lb_compare_landmarks(const lb_face_points* reference, const lb_face_points* measured, lb_landmark_error* error)
{
	error->overall = 0.0;
	error->mouth = 0.0;
	enum
	{
		points = 5
	};
	if (reference->count != points || measured->count != points)
	{
		return false;
	}
	double ocular = hypot((double)(reference->p[1].x - reference->p[0].x),
	                      (double)(reference->p[1].y - reference->p[0].y));
	if (ocular < 1.0)
	{
		return false;
	}
	double overall = 0.0;
	double mouth = 0.0;
	for (int32_t i = 0; i < points; ++i)
	{
		double distance = hypot((double)(measured->p[i].x - reference->p[i].x),
		                        (double)(measured->p[i].y - reference->p[i].y));
		overall += distance;
		if (i >= 3)
		{
			mouth += distance;
		}
	}
	error->overall = overall / (double)points / ocular;
	error->mouth = mouth / 2.0 / ocular;
	return true;
}

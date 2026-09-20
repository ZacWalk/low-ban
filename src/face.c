/* Faces through libmug, and the importance the expression prior gives them. */
#include "face.h"

#include <float.h>
#include <math.h>

#include "libmug/detect.h"

enum
{
	/* Detection reads the luma reduced to this long edge. A face in a webcam frame is a hundred pixels or more across,
	   so half of a 640-pixel frame costs nothing in recall and three quarters of the arithmetic. */
	detect_edge = 320,
	/* Below libmug's default of 70, which suits photographs: a webcam face in poor light scores lower, and a face that
	   drops out for a frame costs a geometry keyframe and its importance. */
	detect_confidence = 50
};

struct lb_face_detector
{
	const dd_allocator* alloc;
	/* The detector reads the network, so the detector is destroyed first. */
	mug_network* network;
	mug_detector* detector;
	/* The scratch of a detection, sized for the edge detect reads; each detection gives it back. */
	dd_arena scratch;
	mug_face records[MUG_MAX_FACES];
};

static int32_t round_to_int(double v)
{
	return (int32_t)lround(v);
}

static double prior_cell(int32_t cx, int32_t cy)
{
	return (double)lb_expression_prior[cy * LB_EXPRESSION_PRIOR_CELLS + cx];
}

/* The prior at a point of the template square, bilinear between cell centres; negative past the grid. */
static double prior_at(double x, double y)
{
	const double cell = (double)MUG_CROP_EXTENT / LB_EXPRESSION_PRIOR_CELLS;
	const int32_t last = LB_EXPRESSION_PRIOR_CELLS - 1;
	double gx = x / cell - 0.5;
	double gy = y / cell - 0.5;
	if (gx < -0.5 || gy < -0.5 || gx > last + 0.5 || gy > last + 0.5)
	{
		return -1.0;
	}
	double fx = gx < 0.0 ? 0.0 : (gx > (double)last ? (double)last : gx);
	double fy = gy < 0.0 ? 0.0 : (gy > (double)last ? (double)last : gy);
	int32_t x0 = lb_min((int32_t)fx, last - 1);
	int32_t y0 = lb_min((int32_t)fy, last - 1);
	double ax = fx - x0;
	double ay = fy - y0;
	double top = prior_cell(x0, y0) * (1.0 - ax) + prior_cell(x0 + 1, y0) * ax;
	double bottom = prior_cell(x0, y0 + 1) * (1.0 - ax) + prior_cell(x0 + 1, y0 + 1) * ax;
	return top * (1.0 - ay) + bottom * ay;
}

dd_status lb_face_detector_create(const dd_allocator* alloc, lb_face_detector** out, dd_error* error)
{
	lb_face_detector* d = (lb_face_detector*)dd_alloc(alloc, sizeof(lb_face_detector));
	if (d == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for the face detector"));
	}
	memset(d, 0, sizeof *d);
	d->alloc = alloc;
	mug_network_config network = {MUG_YUNET, mug_model_blob(MUG_YUNET)};
	dd_status status = mug_network_create(&network, alloc, &d->network, error);
	if (status == DD_OK)
	{
		status = mug_detector_create(NULL, d->network, alloc, &d->detector, error);
	}
	if (status != DD_OK)
	{
		lb_face_detector_destroy(d);
		return status;
	}
	dd_arena_init_growable(&d->scratch, alloc, mug_detect_scratch_size(NULL, detect_edge));
	*out = d;
	return DD_OK;
}

void lb_face_detector_destroy(lb_face_detector* d)
{
	if (d == NULL)
	{
		return;
	}
	const dd_allocator* alloc = d->alloc;
	if (d->scratch.alloc != NULL)
	{
		dd_arena_free(&d->scratch);
	}
	mug_detector_destroy(d->detector, alloc);
	mug_network_destroy(d->network, alloc);
	dd_free(alloc, d, sizeof *d);
}

dd_status lb_face_detect(lb_face_detector* d, const lb_plane* luma, lb_detected_face* out, int32_t* count,
                         dd_error* error)
{
	if (lb_plane_empty(luma))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("there is no picture to find faces in"));
	}
	dd_image_view view = lb_plane_view(luma);
	view.orientation = DD_ORIENTATION_TOP_LEFT;
	view.limited_range = true;
	mug_detect_options options = mug_detect_default_options();
	options.confidence = detect_confidence;
	options.edge = detect_edge;
	mug_slice_face records = {d->records, MUG_MAX_FACES};
	mug_detection found = {{0, 0}, 0};
	const dd_status status = mug_detect(d->detector, &view, &options, &d->scratch, records, &found, error);
	if (status != DD_OK)
	{
		return status;
	}
	size_t n = found.count;
	if (n > LB_MAX_DETECTED)
	{
		/* The most confident, the stable order kept among equals, then put back in the stable order. */
		for (size_t i = 1; i < n; ++i)
		{
			mug_face moving = d->records[i];
			size_t j = i;
			while (j > 0 && d->records[j - 1].confidence < moving.confidence)
			{
				d->records[j] = d->records[j - 1];
				--j;
			}
			d->records[j] = moving;
		}
		n = LB_MAX_DETECTED;
		mug_order_faces((mug_slice_face){d->records, n});
	}
	for (size_t i = 0; i < n; ++i)
	{
		const mug_face* face = &d->records[i];
		lb_detected_face* f = &out[i];
		f->box = lb_rect_from_size(round_to_int(face->bounds.x), round_to_int(face->bounds.y),
		                           lb_max(1, round_to_int(face->bounds.width)),
		                           lb_max(1, round_to_int(face->bounds.height)));
		f->point_count = LB_FACE_POINT_COUNT;
		for (int32_t k = 0; k < LB_FACE_POINT_COUNT; ++k)
		{
			f->points[k].x = round_to_int(face->marks.points[k].x);
			f->points[k].y = round_to_int(face->marks.points[k].y);
		}
		f->confidence = face->confidence;
	}
	*count = (int32_t)n;
	return DD_OK;
}

void lb_add_face_importance(lb_plane* importance, lb_rect box, const lb_point* points, int32_t count)
{
	if (lb_plane_empty(importance))
	{
		return;
	}
	if (!lb_rect_empty(box))
	{
		int32_t left = lb_clamp(box.left, 0, importance->width - 1);
		int32_t right = lb_clamp(box.right, 0, importance->width - 1);
		int32_t top = lb_clamp(box.top, 0, importance->height - 1);
		int32_t bottom = lb_clamp(box.bottom, 0, importance->height - 1);
		for (int32_t y = top; y <= bottom; ++y)
		{
			uint8_t* row = lb_plane_row(importance, y);
			for (int32_t x = left; x <= right; ++x)
			{
				if (row[x] < LB_FACE_IMPORTANCE)
				{
					row[x] = LB_FACE_IMPORTANCE;
				}
			}
		}
	}
	if (count != LB_FACE_POINT_COUNT)
	{
		return;
	}
	mug_landmarks marks;
	for (int32_t i = 0; i < MUG_LANDMARK_COUNT; ++i)
	{
		marks.points[i].x = (double)points[i].x;
		marks.points[i].y = (double)points[i].y;
	}
	mug_affine to_template;
	if (mug_template_fit(marks, &to_template) != DD_OK)
	{
		return;
	}
	mug_affine from_template;
	if (mug_affine_invert(to_template, &from_template) != DD_OK)
	{
		return;
	}

	/* The frame rectangle the template square lands in. */
	double left = DBL_MAX;
	double top = DBL_MAX;
	double right = -DBL_MAX;
	double bottom = -DBL_MAX;
	const double extent = (double)MUG_CROP_EXTENT;
	const mug_point corners[4] = {{0, 0}, {extent, 0}, {0, extent}, {extent, extent}};
	for (int32_t i = 0; i < 4; ++i)
	{
		mug_point p = mug_affine_apply(from_template, corners[i]);
		left = fmin(left, p.x);
		top = fmin(top, p.y);
		right = fmax(right, p.x);
		bottom = fmax(bottom, p.y);
	}
	if (!isfinite(left) || !isfinite(top) || !isfinite(right) || !isfinite(bottom))
	{
		return;
	}
	int32_t x0 = lb_clamp((int32_t)fmax(fmin(floor(left), 1e9), -1e9), 0, importance->width - 1);
	int32_t x1 = lb_clamp((int32_t)fmax(fmin(ceil(right), 1e9), -1e9), 0, importance->width - 1);
	int32_t y0 = lb_clamp((int32_t)fmax(fmin(floor(top), 1e9), -1e9), 0, importance->height - 1);
	int32_t y1 = lb_clamp((int32_t)fmax(fmin(ceil(bottom), 1e9), -1e9), 0, importance->height - 1);
	const double span = 255.0 - LB_FACE_IMPORTANCE;
	for (int32_t y = y0; y <= y1; ++y)
	{
		uint8_t* row = lb_plane_row(importance, y);
		for (int32_t x = x0; x <= x1; ++x)
		{
			mug_point at = {(double)x, (double)y};
			mug_point q = mug_affine_apply(to_template, at);
			double prior = prior_at(q.x, q.y);
			if (prior < 0.0)
			{
				continue;
			}
			uint8_t value = (uint8_t)(LB_FACE_IMPORTANCE + lround(span * prior / 255.0));
			if (row[x] < value)
			{
				row[x] = value;
			}
		}
	}
}

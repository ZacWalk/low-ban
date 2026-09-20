#include "warp.h"

enum
{
	landmark_count = 5,
	/* Mesh coordinates are clamped to this range and the enclosing triangle is kept within a few spans of the points,
	   so every predicate below fits comfortably in 64 bits. */
	coordinate_limit = 2048,
	max_edges = 3 * LB_MESH_MAX_TRIANGLES
};

/* The outline ring, each point from the eye centre or the mouth centre, plus tenths of the up vector (mouth centre to
   eye centre) and of the across vector (left eye to right eye). On libmug's template face these reach the hairline,
   the temples, the cheeks, the jaw and the chin. */
typedef struct outline_point
{
	bool from_eyes;
	int32_t up_tenths;
	int32_t across_tenths;
} outline_point;

// clang-format off
static const outline_point outline[LB_OUTLINE_POINTS] = {
	{true, 14, 0},                     /* forehead */
	{true, 11, -9},   {true, 11, 9},   /* forehead sides */
	{true, 2, -14},   {true, 2, 14},   /* temples */
	{false, 5, -15},  {false, 5, 15},  /* cheeks, halfway up */
	{false, -3, -12}, {false, -3, 12}, /* jaw */
	{false, -5, -6},  {false, -5, 6},  /* either side of the chin */
	{false, -6, 0},                    /* chin */
};
// clang-format on

static int64_t floor_div(int64_t value, int64_t divisor)
{
	int64_t quotient = value / divisor;
	return quotient * divisor > value ? quotient - 1 : quotient;
}

static int64_t round_div(int64_t value, int64_t divisor)
{
	return floor_div(value + divisor / 2, divisor);
}

/* Twice the signed area of oab. Positive means b is to the left of o->a in a y-up frame. */
static int64_t cross(lb_point o, lb_point a, lb_point b)
{
	return (int64_t)(a.x - o.x) * (b.y - o.y) - (int64_t)(a.y - o.y) * (b.x - o.x);
}

/* True when d lies strictly inside the circumcircle of abc, which must have positive area. */
static bool in_circumcircle(lb_point a, lb_point b, lb_point c, lb_point d)
{
	int64_t adx = a.x - d.x;
	int64_t ady = a.y - d.y;
	int64_t bdx = b.x - d.x;
	int64_t bdy = b.y - d.y;
	int64_t cdx = c.x - d.x;
	int64_t cdy = c.y - d.y;
	int64_t alift = adx * adx + ady * ady;
	int64_t blift = bdx * bdx + bdy * bdy;
	int64_t clift = cdx * cdx + cdy * cdy;
	return adx * (bdy * clift - cdy * blift) - ady * (bdx * clift - cdx * blift) + alift * (bdx * cdy - cdx * bdy) > 0;
}

static lb_point clamp_point(lb_point p)
{
	lb_point r;
	r.x = lb_clamp(p.x, -coordinate_limit, coordinate_limit);
	r.y = lb_clamp(p.y, -coordinate_limit, coordinate_limit);
	return r;
}

static int32_t pixel_at(const lb_plane* img, int64_t x, int64_t y)
{
	int64_t cx = x < 0 ? 0 : (x > img->width - 1 ? img->width - 1 : x);
	int64_t cy = y < 0 ? 0 : (y > img->height - 1 ? img->height - 1 : y);
	return lb_plane_at(img, (int32_t)cx, (int32_t)cy);
}

/* Bilinear sample at a position in 1/256 pixel units, edges clamped. */
static uint8_t sample(const lb_plane* img, int64_t fx, int64_t fy)
{
	int64_t x0 = floor_div(fx, 256);
	int64_t y0 = floor_div(fy, 256);
	int32_t ax = (int32_t)(fx - x0 * 256);
	int32_t ay = (int32_t)(fy - y0 * 256);
	int32_t top = pixel_at(img, x0, y0) * (256 - ax) + pixel_at(img, x0 + 1, y0) * ax;
	int32_t bottom = pixel_at(img, x0, y0 + 1) * (256 - ax) + pixel_at(img, x0 + 1, y0 + 1) * ax;
	return (uint8_t)((top * (256 - ay) + bottom * ay + 32768) >> 16);
}

static int32_t min3(int32_t a, int32_t b, int32_t c)
{
	return lb_min(a, lb_min(b, c));
}

static int32_t max3(int32_t a, int32_t b, int32_t c)
{
	return lb_max(a, lb_max(b, c));
}

/* Fills the pixels of triangle d0 d1 d2 by sampling the matching point of s0 s1 s2. The first triangle to reach a
   pixel keeps it, so shared edges are written exactly once. */
static void warp_triangle(const lb_plane* reference, lb_point s0, lb_point s1, lb_point s2, lb_point d0, lb_point d1,
                          lb_point d2, lb_plane* covered, lb_plane* out)
{
	int64_t area = cross(d0, d1, d2);
	if (area == 0)
	{
		return;
	}
	if (area < 0)
	{
		lb_point t = d1;
		d1 = d2;
		d2 = t;
		t = s1;
		s1 = s2;
		s2 = t;
		area = -area;
	}
	int32_t left = lb_max(0, min3(d0.x, d1.x, d2.x));
	int32_t right = lb_min(out->width - 1, max3(d0.x, d1.x, d2.x));
	int32_t top = lb_max(0, min3(d0.y, d1.y, d2.y));
	int32_t bottom = lb_min(out->height - 1, max3(d0.y, d1.y, d2.y));
	for (int32_t y = top; y <= bottom; ++y)
	{
		uint8_t* covered_row = lb_plane_row(covered, y);
		uint8_t* out_row = lb_plane_row(out, y);
		for (int32_t x = left; x <= right; ++x)
		{
			lb_point p = {x, y};
			/* Barycentric weights of d1 and d2, scaled by the area. */
			int64_t w1 = cross(d0, p, d2);
			int64_t w2 = cross(d0, d1, p);
			if (w1 < 0 || w2 < 0 || w1 + w2 > area || covered_row[x] != 0)
			{
				continue;
			}
			covered_row[x] = 1;
			int64_t sx = floor_div((s0.x * area + w1 * (s1.x - s0.x) + w2 * (s2.x - s0.x)) * 256, area);
			int64_t sy = floor_div((s0.y * area + w1 * (s1.y - s0.y) + w2 * (s2.y - s0.y)) * 256, area);
			out_row[x] = sample(reference, sx, sy);
		}
	}
}

static bool same_points(const lb_face_points* a, const lb_face_points* b)
{
	if (a->count != b->count)
	{
		return false;
	}
	for (int32_t i = 0; i < a->count; ++i)
	{
		if (!lb_point_eq(a->p[i], b->p[i]))
		{
			return false;
		}
	}
	return true;
}

int32_t lb_face_mesh_points(const lb_point* landmarks, int32_t count, lb_point* mesh)
{
	int32_t n = lb_clamp(count, 0, LB_MAX_FACE_POINTS);
	for (int32_t i = 0; i < n; ++i)
	{
		mesh[i] = clamp_point(landmarks[i]);
	}
	if (count != landmark_count)
	{
		return n;
	}
	/* Everything at twice its size until the final division, so the eye and mouth centres stay whole: a translation of
	   every landmark by whole pixels moves every outline point exactly as far. */
	int64_t eye_x = (int64_t)landmarks[0].x + landmarks[1].x;
	int64_t eye_y = (int64_t)landmarks[0].y + landmarks[1].y;
	int64_t mouth_x = (int64_t)landmarks[3].x + landmarks[4].x;
	int64_t mouth_y = (int64_t)landmarks[3].y + landmarks[4].y;
	int64_t up_x = eye_x - mouth_x;
	int64_t up_y = eye_y - mouth_y;
	int64_t across_x = 2 * (int64_t)(landmarks[1].x - landmarks[0].x);
	int64_t across_y = 2 * (int64_t)(landmarks[1].y - landmarks[0].y);
	for (int32_t i = 0; i < LB_OUTLINE_POINTS; ++i)
	{
		const outline_point* o = &outline[i];
		int64_t base_x = o->from_eyes ? eye_x : mouth_x;
		int64_t base_y = o->from_eyes ? eye_y : mouth_y;
		lb_point p;
		p.x = (int32_t)round_div(base_x * 10 + o->up_tenths * up_x + o->across_tenths * across_x, 20);
		p.y = (int32_t)round_div(base_y * 10 + o->up_tenths * up_y + o->across_tenths * across_y, 20);
		mesh[n++] = clamp_point(p);
	}
	return n;
}

typedef struct mesh_edge
{
	int32_t first;
	int32_t second;
} mesh_edge;

int32_t lb_delaunay_triangles(const lb_point* input, int32_t input_count, lb_mesh_triangle* out)
{
	lb_point points[LB_MESH_MAX_POINTS + 3];
	int32_t original[LB_MESH_MAX_POINTS];
	int32_t count = 0;
	int32_t limit = lb_min(input_count, LB_MESH_MAX_POINTS);
	for (int32_t i = 0; i < limit; ++i)
	{
		lb_point p = clamp_point(input[i]);
		bool repeated = false;
		for (int32_t q = 0; q < count; ++q)
		{
			if (lb_point_eq(points[q], p))
			{
				repeated = true;
			}
		}
		if (repeated)
		{
			continue;
		}
		points[count] = p;
		original[count] = i;
		++count;
	}
	if (count < 3)
	{
		return 0;
	}

	int32_t left = points[0].x;
	int32_t right = points[0].x;
	int32_t top = points[0].y;
	int32_t bottom = points[0].y;
	for (int32_t i = 0; i < count; ++i)
	{
		left = lb_min(left, points[i].x);
		right = lb_max(right, points[i].x);
		top = lb_min(top, points[i].y);
		bottom = lb_max(bottom, points[i].y);
	}

	/* An enclosing triangle with a generous margin around the bounding box. Triangles that still touch it at the end
	   are dropped, which can leave a sliver of the convex hull uncovered; uncovered pixels are simply not warped. */
	int32_t span = lb_max(right - left, bottom - top) + 16;
	int32_t centre_x = (left + right) / 2;
	int32_t centre_y = (top + bottom) / 2;
	points[count] = (lb_point){centre_x - 2 * span, centre_y - span};
	points[count + 1] = (lb_point){centre_x, centre_y + 2 * span};
	points[count + 2] = (lb_point){centre_x + 2 * span, centre_y - span};

	lb_mesh_triangle triangles[LB_MESH_MAX_TRIANGLES];
	lb_mesh_triangle kept[LB_MESH_MAX_TRIANGLES];
	mesh_edge edges[max_edges];
	int32_t triangle_count = 1;
	triangles[0] = (lb_mesh_triangle){count, count + 1, count + 2};
	if (cross(points[count], points[count + 1], points[count + 2]) < 0)
	{
		triangles[0].b = count + 2;
		triangles[0].c = count + 1;
	}

	for (int32_t p = 0; p < count; ++p)
	{
		int32_t kept_count = 0;
		int32_t edge_count = 0;
		for (int32_t t = 0; t < triangle_count; ++t)
		{
			lb_mesh_triangle tri = triangles[t];
			if (in_circumcircle(points[tri.a], points[tri.b], points[tri.c], points[p]))
			{
				if (edge_count + 3 <= max_edges)
				{
					edges[edge_count++] = (mesh_edge){tri.a, tri.b};
					edges[edge_count++] = (mesh_edge){tri.b, tri.c};
					edges[edge_count++] = (mesh_edge){tri.c, tri.a};
				}
			}
			else if (kept_count < LB_MESH_MAX_TRIANGLES)
			{
				kept[kept_count++] = tri;
			}
		}
		/* An edge shared by two removed triangles appears once in each direction; the rest form the boundary of the
		   cavity, and each is joined to the new point. */
		for (int32_t e = 0; e < edge_count; ++e)
		{
			bool shared = false;
			for (int32_t o = 0; o < edge_count; ++o)
			{
				if (edges[o].first == edges[e].second && edges[o].second == edges[e].first)
				{
					shared = true;
				}
			}
			if (!shared && kept_count < LB_MESH_MAX_TRIANGLES)
			{
				kept[kept_count++] = (lb_mesh_triangle){edges[e].first, edges[e].second, p};
			}
		}
		memcpy(triangles, kept, sizeof(lb_mesh_triangle) * (size_t)kept_count);
		triangle_count = kept_count;
	}

	int32_t result = 0;
	for (int32_t t = 0; t < triangle_count; ++t)
	{
		lb_mesh_triangle tri = triangles[t];
		if (tri.a >= count || tri.b >= count || tri.c >= count)
		{
			continue;
		}
		if (cross(points[tri.a], points[tri.b], points[tri.c]) <= 0)
		{
			continue;
		}
		out[result++] = (lb_mesh_triangle){original[tri.a], original[tri.b], original[tri.c]};
	}
	return result;
}

/* Whether face a of the held geometry moves onto face b of the new: both have all their landmarks, and they differ. */
static bool face_moves(const lb_face_points* a, const lb_face_points* b)
{
	return a->count == landmark_count && b->count == landmark_count && !same_points(a, b);
}

dd_status lb_warp_faces(const lb_plane* reference, const lb_geometry* from, const lb_geometry* to, lb_plane* out,
                        bool* moved)
{
	const int32_t faces = lb_min(from->count, to->count);
	bool any = false;
	*moved = false;
	for (int32_t face = 0; face < faces; ++face)
	{
		any = any || face_moves(&from->faces[face], &to->faces[face]);
	}
	if (!any || lb_plane_empty(reference))
	{
		return lb_plane_copy(out, reference) ? DD_OK : DD_NO_MEMORY;
	}

	/* The covered plane is made before out is touched, so a refusal leaves out as it was. */
	lb_plane covered;
	lb_plane_init(&covered, out->alloc);
	if (!lb_plane_resize(&covered, reference->width, reference->height) || !lb_plane_copy(out, reference))
	{
		lb_plane_free(&covered);
		return DD_NO_MEMORY;
	}
	for (int32_t face = 0; face < faces; ++face)
	{
		const lb_face_points* a = &from->faces[face];
		const lb_face_points* b = &to->faces[face];
		if (!face_moves(a, b))
		{
			continue;
		}
		lb_point source[LB_MESH_MAX_POINTS];
		lb_point target[LB_MESH_MAX_POINTS];
		lb_mesh_triangle triangles[LB_MESH_MAX_TRIANGLES];
		(void)lb_face_mesh_points(a->p, a->count, source);
		int32_t target_count = lb_face_mesh_points(b->p, b->count, target);
		int32_t n = lb_delaunay_triangles(target, target_count, triangles);
		for (int32_t t = 0; t < n; ++t)
		{
			lb_mesh_triangle tri = triangles[t];
			warp_triangle(reference, source[tri.a], source[tri.b], source[tri.c], target[tri.a], target[tri.b],
			              target[tri.c], &covered, out);
		}
	}
	lb_plane_free(&covered);
	*moved = true;
	return DD_OK;
}

void lb_scale_geometry(const lb_geometry* geometry, int32_t divisor, lb_geometry* out)
{
	if (out != geometry)
	{
		*out = *geometry;
	}
	if (divisor <= 1)
	{
		return;
	}
	for (int32_t f = 0; f < out->count; ++f)
	{
		lb_face_points* face = &out->faces[f];
		for (int32_t i = 0; i < face->count; ++i)
		{
			face->p[i].x = (int32_t)floor_div(face->p[i].x, divisor);
			face->p[i].y = (int32_t)floor_div(face->p[i].y, divisor);
		}
	}
}

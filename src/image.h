/* Basic image containers and pixel operations.
   Everything downstream works on these types, never on raw capture buffers. Every buffer comes from the allocator the
   container was made with, and a container is freed by the code that made it. */
#ifndef LB_IMAGE_H
#define LB_IMAGE_H

#include "dd.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_point
{
	int32_t x;
	int32_t y;
} lb_point;

typedef struct lb_point_f
{
	float x;
	float y;
} lb_point_f;

/* Inclusive on all four edges; {0, 0, -1, -1} is empty. */
typedef struct lb_rect
{
	int32_t left;
	int32_t top;
	int32_t right;
	int32_t bottom;
} lb_rect;

static inline bool lb_point_eq(lb_point a, lb_point b)
{
	return a.x == b.x && a.y == b.y;
}

static inline int32_t lb_rect_width(lb_rect r)
{
	return r.right - r.left + 1;
}

static inline int32_t lb_rect_height(lb_rect r)
{
	return r.bottom - r.top + 1;
}

static inline bool lb_rect_empty(lb_rect r)
{
	return r.right < r.left || r.bottom < r.top;
}

static inline lb_rect lb_rect_from_size(int32_t x, int32_t y, int32_t w, int32_t h)
{
	lb_rect r;
	r.left = x;
	r.top = y;
	r.right = x + w - 1;
	r.bottom = y + h - 1;
	return r;
}

static inline int32_t lb_clamp(int32_t v, int32_t lo, int32_t hi)
{
	return v < lo ? lo : (v > hi ? hi : v);
}

static inline int32_t lb_min(int32_t a, int32_t b)
{
	return a < b ? a : b;
}

static inline int32_t lb_max(int32_t a, int32_t b)
{
	return a > b ? a : b;
}

static inline int32_t lb_abs(int32_t v)
{
	return v < 0 ? -v : v;
}

static inline uint8_t lb_clamp_u8(int32_t v)
{
	return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/* Landmark sets, one per face. Faces are paired between frames by index. The bounds are the wire's: a packet that
   says more is malformed. A geometry is 16 KB, so it lives in a block, never in a frame. */
enum
{
	LB_MAX_FACES = 32,
	LB_MAX_FACE_POINTS = 64
};

typedef struct lb_face_points
{
	int32_t count;
	lb_point p[LB_MAX_FACE_POINTS];
} lb_face_points;

typedef struct lb_geometry
{
	int32_t count;
	lb_face_points faces[LB_MAX_FACES];
} lb_geometry;

bool lb_geometry_eq(const lb_geometry* a, const lb_geometry* b);
/* Appends a face of points, cut to the bounds; false when the geometry is full. */
bool lb_geometry_add(lb_geometry* g, const lb_point* points, int32_t count);

/* A growable run of bytes from its allocator. Once a push is refused, failed stays set until cleared. */
typedef struct lb_bytes
{
	uint8_t* p;
	size_t len;
	size_t cap;
	const dd_allocator* alloc;
	bool failed;
} lb_bytes;

void lb_bytes_init(lb_bytes* b, const dd_allocator* alloc);
bool lb_bytes_reserve(lb_bytes* b, size_t cap);
/* len bytes, the old ones kept and the new ones zeroed. */
bool lb_bytes_resize(lb_bytes* b, size_t len);
bool lb_bytes_push(lb_bytes* b, uint8_t v);
bool lb_bytes_append(lb_bytes* b, dd_view_u8 v);
bool lb_bytes_assign(lb_bytes* b, dd_view_u8 v);
void lb_bytes_clear(lb_bytes* b);
void lb_bytes_free(lb_bytes* b);

static inline dd_view_u8 lb_bytes_view(const lb_bytes* b)
{
	return dd_view_u8_make(b->p, b->len);
}

/* An 8-bit plane. */
typedef struct lb_plane
{
	uint8_t* pixels;
	int32_t width;
	int32_t height;
	size_t cap;
	const dd_allocator* alloc;
} lb_plane;

void lb_plane_init(lb_plane* img, const dd_allocator* alloc);
/* A new size zeroes every pixel; the same size keeps them. False, and empty, when refused. */
bool lb_plane_resize(lb_plane* img, int32_t w, int32_t h);
/* Room for size pixels, the plane's own kept. False, the plane as it was, when refused. */
bool lb_plane_reserve(lb_plane* img, size_t size);
/* dst takes src's size and pixels. False, dst as it was, when refused. */
bool lb_plane_copy(lb_plane* dst, const lb_plane* src);
void lb_plane_fill(lb_plane* img, uint8_t v);
void lb_plane_free(lb_plane* img);
bool lb_plane_eq(const lb_plane* a, const lb_plane* b);

static inline size_t lb_plane_size(const lb_plane* img)
{
	return (size_t)img->width * (size_t)img->height;
}

static inline bool lb_plane_empty(const lb_plane* img)
{
	return img->pixels == NULL || lb_plane_size(img) == 0;
}

static inline uint8_t* lb_plane_row(const lb_plane* img, int32_t y)
{
	return img->pixels + (size_t)y * (size_t)img->width;
}

static inline uint8_t lb_plane_at(const lb_plane* img, int32_t x, int32_t y)
{
	return img->pixels[(size_t)y * (size_t)img->width + (size_t)x];
}

static inline bool lb_plane_contains(const lb_plane* img, int32_t x, int32_t y)
{
	return x >= 0 && y >= 0 && x < img->width && y < img->height;
}

/* The plane as a GRAY8 view at full range. */
dd_image_view lb_plane_view(const lb_plane* img);

/* A captured frame in planar form. Chroma is half width (YUY2 subsampling) and full height. */
typedef struct lb_frame
{
	lb_plane luma;
	lb_plane cb;
	lb_plane cr;
} lb_frame;

void lb_frame_init(lb_frame* f, const dd_allocator* alloc);
/* dst takes src's planes, all or none: false, dst as it was, when refused. */
bool lb_frame_copy(lb_frame* dst, const lb_frame* src);
void lb_frame_free(lb_frame* f);

static inline int32_t lb_frame_width(const lb_frame* f)
{
	return f->luma.width;
}

static inline int32_t lb_frame_height(const lb_frame* f)
{
	return f->luma.height;
}

static inline bool lb_frame_empty(const lb_frame* f)
{
	return lb_plane_empty(&f->luma);
}

/* Decodes a packed YUY2 buffer (Y0 Cb Y1 Cr) into planes. A negative stride means the source rows are stored
   bottom-up, which is normalised away here. */
bool lb_decode_yuy2(lb_frame* out, dd_view_u8 buffer, int32_t width, int32_t height, ptrdiff_t stride);

/* Packs planes back into YUY2, the inverse of lb_decode_yuy2. Recorded clips are written in the format the camera
   delivered. */
bool lb_encode_yuy2(const lb_frame* frame, lb_bytes* buffer);

/* Decodes NV12 - a luma plane of plane_rows rows, then interleaved Cb Cr at half size in both directions - into the
   planes lb_decode_yuy2 produces, repeating each chroma row. */
bool lb_decode_nv12(lb_frame* out, dd_view_u8 buffer, int32_t width, int32_t height, ptrdiff_t stride,
                    int32_t plane_rows);

bool lb_yuv_to_bgra(const lb_frame* frame, lb_bytes* bgra);

/* The destination must already be at the wanted size; that is what selects the scale. */
void lb_resize_bilinear(const lb_plane* src, lb_plane* dst);
/* Catmull-Rom, for enlarging: what both receivers show their coded pictures with. Like lb_resize_bilinear, the
   destination's size selects the scale; false when its scratch is refused. */
bool lb_resize_bicubic(const lb_plane* src, lb_plane* dst);
bool lb_gaussian_blur(const lb_plane* src, lb_plane* dst);
bool lb_sobel_edges(const lb_plane* src, lb_plane* dst);
void lb_contrast_stretch(lb_plane* img);

#ifdef __cplusplus
}
#endif

#endif

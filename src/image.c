#include "image.h"

#include <math.h>

bool lb_geometry_eq(const lb_geometry* a, const lb_geometry* b)
{
	if (a->count != b->count)
	{
		return false;
	}
	for (int32_t f = 0; f < a->count; ++f)
	{
		const lb_face_points* fa = &a->faces[f];
		const lb_face_points* fb = &b->faces[f];
		if (fa->count != fb->count)
		{
			return false;
		}
		for (int32_t i = 0; i < fa->count; ++i)
		{
			if (!lb_point_eq(fa->p[i], fb->p[i]))
			{
				return false;
			}
		}
	}
	return true;
}

bool lb_geometry_add(lb_geometry* g, const lb_point* points, int32_t count)
{
	if (g->count >= LB_MAX_FACES)
	{
		return false;
	}
	lb_face_points* face = &g->faces[g->count++];
	face->count = lb_clamp(count, 0, LB_MAX_FACE_POINTS);
	for (int32_t i = 0; i < face->count; ++i)
	{
		face->p[i] = points[i];
	}
	return true;
}

void lb_bytes_init(lb_bytes* b, const dd_allocator* alloc)
{
	b->p = NULL;
	b->len = 0;
	b->cap = 0;
	b->alloc = alloc;
	b->failed = false;
}

bool lb_bytes_reserve(lb_bytes* b, size_t cap)
{
	if (cap <= b->cap)
	{
		return true;
	}
	size_t want = b->cap < 256 ? 256 : b->cap;
	while (want < cap)
	{
		if (want > SIZE_MAX / 2)
		{
			want = cap;
			break;
		}
		want *= 2;
	}
	uint8_t* p = (uint8_t*)dd_alloc(b->alloc, want);
	if (p == NULL)
	{
		b->failed = true;
		return false;
	}
	if (b->len != 0)
	{
		memcpy(p, b->p, b->len);
	}
	dd_free(b->alloc, b->p, b->cap);
	b->p = p;
	b->cap = want;
	return true;
}

bool lb_bytes_resize(lb_bytes* b, size_t len)
{
	if (!lb_bytes_reserve(b, len))
	{
		return false;
	}
	if (len > b->len)
	{
		memset(b->p + b->len, 0, len - b->len);
	}
	b->len = len;
	return true;
}

bool lb_bytes_push(lb_bytes* b, uint8_t v)
{
	if (b->len == b->cap && !lb_bytes_reserve(b, b->len + 1))
	{
		return false;
	}
	b->p[b->len++] = v;
	return true;
}

bool lb_bytes_append(lb_bytes* b, dd_view_u8 v)
{
	if (v.len == 0)
	{
		return true;
	}
	if (!lb_bytes_reserve(b, b->len + v.len))
	{
		return false;
	}
	memcpy(b->p + b->len, v.p, v.len);
	b->len += v.len;
	return true;
}

bool lb_bytes_assign(lb_bytes* b, dd_view_u8 v)
{
	b->len = 0;
	return lb_bytes_append(b, v);
}

void lb_bytes_clear(lb_bytes* b)
{
	b->len = 0;
	b->failed = false;
}

void lb_bytes_free(lb_bytes* b)
{
	dd_free(b->alloc, b->p, b->cap);
	b->p = NULL;
	b->len = 0;
	b->cap = 0;
	b->failed = false;
}

void lb_plane_init(lb_plane* img, const dd_allocator* alloc)
{
	img->pixels = NULL;
	img->width = 0;
	img->height = 0;
	img->cap = 0;
	img->alloc = alloc;
}

bool lb_plane_resize(lb_plane* img, int32_t w, int32_t h)
{
	if (w == img->width && h == img->height && (img->pixels != NULL || (size_t)w * (size_t)h == 0))
	{
		return true;
	}
	if (w <= 0 || h <= 0)
	{
		img->width = w > 0 ? w : 0;
		img->height = h > 0 ? h : 0;
		return true;
	}
	size_t size = (size_t)w * (size_t)h;
	if (size > img->cap)
	{
		uint8_t* p = (uint8_t*)dd_alloc(img->alloc, size);
		if (p == NULL)
		{
			lb_plane_free(img);
			return false;
		}
		dd_free(img->alloc, img->pixels, img->cap);
		img->pixels = p;
		img->cap = size;
	}
	img->width = w;
	img->height = h;
	memset(img->pixels, 0, size);
	return true;
}

bool lb_plane_reserve(lb_plane* img, size_t size)
{
	if (size <= img->cap)
	{
		return true;
	}
	uint8_t* p = (uint8_t*)dd_alloc(img->alloc, size);
	if (p == NULL)
	{
		return false;
	}
	if (!lb_plane_empty(img))
	{
		memcpy(p, img->pixels, lb_plane_size(img));
	}
	dd_free(img->alloc, img->pixels, img->cap);
	img->pixels = p;
	img->cap = size;
	return true;
}

/* The pixels src's size needs, its negative sides counted as empty. */
static size_t plane_room(const lb_plane* src)
{
	return src->width > 0 && src->height > 0 ? lb_plane_size(src) : 0;
}

/* src into dst, which already has the room for it. */
static void plane_copy_reserved(lb_plane* dst, const lb_plane* src)
{
	const size_t size = plane_room(src);
	dst->width = src->width > 0 ? src->width : 0;
	dst->height = src->height > 0 ? src->height : 0;
	if (size == 0)
	{
		return;
	}
	if (src->pixels != NULL)
	{
		memcpy(dst->pixels, src->pixels, size);
	}
	else
	{
		memset(dst->pixels, 0, size);
	}
}

bool lb_plane_copy(lb_plane* dst, const lb_plane* src)
{
	if (dst == src)
	{
		return true;
	}
	if (!lb_plane_reserve(dst, plane_room(src)))
	{
		return false;
	}
	plane_copy_reserved(dst, src);
	return true;
}

void lb_plane_fill(lb_plane* img, uint8_t v)
{
	if (!lb_plane_empty(img))
	{
		memset(img->pixels, v, lb_plane_size(img));
	}
}

void lb_plane_free(lb_plane* img)
{
	dd_free(img->alloc, img->pixels, img->cap);
	img->pixels = NULL;
	img->width = 0;
	img->height = 0;
	img->cap = 0;
}

bool lb_plane_eq(const lb_plane* a, const lb_plane* b)
{
	if (a->width != b->width || a->height != b->height)
	{
		return false;
	}
	return lb_plane_size(a) == 0 || memcmp(a->pixels, b->pixels, lb_plane_size(a)) == 0;
}

dd_image_view lb_plane_view(const lb_plane* img)
{
	dd_image_view v;
	memset(&v, 0, sizeof v);
	v.pixels = img->pixels;
	v.stride = (ptrdiff_t)img->width;
	v.width = img->width;
	v.height = img->height;
	v.format = DD_PIXEL_GRAY8;
	v.limited_range = false;
	v.orientation = DD_ORIENTATION_NONE;
	return v;
}

void lb_frame_init(lb_frame* f, const dd_allocator* alloc)
{
	lb_plane_init(&f->luma, alloc);
	lb_plane_init(&f->cb, alloc);
	lb_plane_init(&f->cr, alloc);
}

bool lb_frame_copy(lb_frame* dst, const lb_frame* src)
{
	if (dst == src)
	{
		return true;
	}
	/* Every plane has its room before any is written, so a refusal leaves dst as it was. */
	if (!lb_plane_reserve(&dst->luma, plane_room(&src->luma)) || !lb_plane_reserve(&dst->cb, plane_room(&src->cb)) ||
	    !lb_plane_reserve(&dst->cr, plane_room(&src->cr)))
	{
		return false;
	}
	plane_copy_reserved(&dst->luma, &src->luma);
	plane_copy_reserved(&dst->cb, &src->cb);
	plane_copy_reserved(&dst->cr, &src->cr);
	return true;
}

void lb_frame_free(lb_frame* f)
{
	lb_plane_free(&f->luma);
	lb_plane_free(&f->cb);
	lb_plane_free(&f->cr);
}

static bool frame_resize(lb_frame* out, int32_t width, int32_t height)
{
	return lb_plane_resize(&out->luma, width, height) && lb_plane_resize(&out->cb, width / 2, height) &&
	       lb_plane_resize(&out->cr, width / 2, height);
}

bool lb_decode_yuy2(lb_frame* out, dd_view_u8 buffer, int32_t width, int32_t height, ptrdiff_t stride)
{
	if (buffer.p == NULL || width <= 1 || height <= 0 || (width & 1) != 0 || stride == PTRDIFF_MIN)
	{
		return false;
	}
	const size_t row = (size_t)(stride < 0 ? -stride : stride);
	if (row < (size_t)width * 2 || (size_t)height > buffer.len / row)
	{
		return false;
	}
	if (!frame_resize(out, width, height))
	{
		return false;
	}
	int32_t chroma_width = width / 2;
	for (int32_t y = 0; y < height; ++y)
	{
		int32_t src_y = stride < 0 ? height - 1 - y : y;
		const uint8_t* src = buffer.p + (size_t)src_y * row;
		uint8_t* luma = lb_plane_row(&out->luma, y);
		uint8_t* cb = lb_plane_row(&out->cb, y);
		uint8_t* cr = lb_plane_row(&out->cr, y);
		for (size_t x = 0; x < (size_t)chroma_width; ++x)
		{
			luma[x * 2 + 0] = src[x * 4 + 0];
			cb[x] = src[x * 4 + 1];
			luma[x * 2 + 1] = src[x * 4 + 2];
			cr[x] = src[x * 4 + 3];
		}
	}
	return true;
}

bool lb_encode_yuy2(const lb_frame* frame, lb_bytes* buffer)
{
	int32_t width = lb_frame_width(frame);
	int32_t height = lb_frame_height(frame);
	if (!lb_bytes_resize(buffer, (size_t)width * (size_t)height * 2))
	{
		return false;
	}
	for (int32_t y = 0; y < height; ++y)
	{
		const uint8_t* luma = lb_plane_row(&frame->luma, y);
		const uint8_t* cb = lb_plane_row(&frame->cb, y);
		const uint8_t* cr = lb_plane_row(&frame->cr, y);
		uint8_t* out = buffer->p + (size_t)y * (size_t)width * 2;
		for (int32_t x = 0; x < width / 2; ++x)
		{
			out[x * 4 + 0] = luma[x * 2 + 0];
			out[x * 4 + 1] = cb[x];
			out[x * 4 + 2] = luma[x * 2 + 1];
			out[x * 4 + 3] = cr[x];
		}
	}
	return true;
}

bool lb_decode_nv12(lb_frame* out, dd_view_u8 buffer, int32_t width, int32_t height, ptrdiff_t stride,
                    int32_t plane_rows)
{
	if (buffer.p == NULL || width <= 1 || height <= 1 || (width & 1) != 0 || (height & 1) != 0)
	{
		return false;
	}
	if (stride < (ptrdiff_t)width || plane_rows < height)
	{
		return false;
	}
	const size_t row = (size_t)stride;
	if ((size_t)plane_rows + (size_t)(height / 2) > buffer.len / row)
	{
		return false;
	}
	if (!frame_resize(out, width, height))
	{
		return false;
	}
	for (int32_t y = 0; y < height; ++y)
	{
		memcpy(lb_plane_row(&out->luma, y), buffer.p + (size_t)y * row, (size_t)width);
	}
	const uint8_t* chroma = buffer.p + row * (size_t)plane_rows;
	for (int32_t y = 0; y < height; ++y)
	{
		const uint8_t* line = chroma + (size_t)(y / 2) * row;
		uint8_t* cb = lb_plane_row(&out->cb, y);
		uint8_t* cr = lb_plane_row(&out->cr, y);
		for (int32_t x = 0; x < width / 2; ++x)
		{
			cb[x] = line[x * 2];
			cr[x] = line[x * 2 + 1];
		}
	}
	return true;
}

bool lb_yuv_to_bgra(const lb_frame* frame, lb_bytes* bgra)
{
	int32_t w = lb_frame_width(frame);
	int32_t h = lb_frame_height(frame);
	if (!lb_bytes_resize(bgra, (size_t)w * (size_t)h * 4))
	{
		return false;
	}
	for (int32_t y = 0; y < h; ++y)
	{
		const uint8_t* luma = lb_plane_row(&frame->luma, y);
		const uint8_t* cb = lb_plane_row(&frame->cb, y);
		const uint8_t* cr = lb_plane_row(&frame->cr, y);
		uint8_t* dst = bgra->p + (size_t)y * (size_t)w * 4;
		for (int32_t x = 0; x < w; ++x)
		{
			int32_t c = luma[x] - 16;
			int32_t d = cb[x / 2] - 128;
			int32_t e = cr[x / 2] - 128;
			dst[x * 4 + 0] = lb_clamp_u8((298 * c + 516 * d + 128) >> 8);
			dst[x * 4 + 1] = lb_clamp_u8((298 * c - 100 * d - 208 * e + 128) >> 8);
			dst[x * 4 + 2] = lb_clamp_u8((298 * c + 409 * e + 128) >> 8);
			dst[x * 4 + 3] = 255;
		}
	}
	return true;
}

void lb_resize_bilinear(const lb_plane* src, lb_plane* dst)
{
	int32_t sw = src->width;
	int32_t sh = src->height;
	int32_t dw = dst->width;
	int32_t dh = dst->height;
	if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
	{
		return;
	}
	/* Half-pixel centred mapping in 16.16 fixed point. */
	int64_t x_ratio = ((int64_t)sw << 16) / dw;
	int64_t y_ratio = ((int64_t)sh << 16) / dh;
	for (int32_t y = 0; y < dh; ++y)
	{
		int64_t sy = ((int64_t)y * y_ratio + (y_ratio >> 1)) - (1 << 15);
		int32_t y0 = lb_clamp((int32_t)(sy >> 16), 0, sh - 1);
		int32_t y1 = lb_min(y0 + 1, sh - 1);
		int32_t fy = (int32_t)(sy < 0 ? 0 : (sy & 0xFFFF));
		const uint8_t* r0 = lb_plane_row(src, y0);
		const uint8_t* r1 = lb_plane_row(src, y1);
		uint8_t* out = lb_plane_row(dst, y);
		for (int32_t x = 0; x < dw; ++x)
		{
			int64_t sx = ((int64_t)x * x_ratio + (x_ratio >> 1)) - (1 << 15);
			int32_t x0 = lb_clamp((int32_t)(sx >> 16), 0, sw - 1);
			int32_t x1 = lb_min(x0 + 1, sw - 1);
			int32_t fx = (int32_t)(sx < 0 ? 0 : (sx & 0xFFFF));
			int32_t top = r0[x0] + (((r0[x1] - r0[x0]) * fx) >> 16);
			int32_t bottom = r1[x0] + (((r1[x1] - r1[x0]) * fx) >> 16);
			out[x] = lb_clamp_u8(top + (((bottom - top) * fy) >> 16));
		}
	}
}

/* Catmull-Rom taps along one axis: for every output position, the first of the four source positions around it, and
   their weights in 256ths, which sum to exactly 256. */
typedef struct bicubic_tap
{
	int32_t first;
	int32_t weights[4];
} bicubic_tap;

static void make_bicubic_taps(bicubic_tap* taps, int32_t source_size, int32_t target_size)
{
	double ratio = (double)source_size / target_size;
	for (int32_t i = 0; i < target_size; ++i)
	{
		double position = (i + 0.5) * ratio - 0.5;
		double base = floor(position);
		double t = position - base;
		double weight[4] = {((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0,
		                    ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t};
		int32_t* fixed = taps[i].weights;
		int32_t sum = 0;
		int32_t largest = 0;
		for (int32_t k = 0; k < 4; ++k)
		{
			fixed[k] = (int32_t)lround(weight[k] * 256.0);
			sum += fixed[k];
			if (fixed[k] > fixed[largest])
			{
				largest = k;
			}
		}
		fixed[largest] += 256 - sum;
		taps[i].first = (int32_t)base - 1;
	}
}

bool lb_resize_bicubic(const lb_plane* src, lb_plane* dst)
{
	int32_t sw = src->width;
	int32_t sh = src->height;
	int32_t dw = dst->width;
	int32_t dh = dst->height;
	if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
	{
		return true;
	}
	const dd_allocator* alloc = dst->alloc;
	size_t columns_size = sizeof(bicubic_tap) * (size_t)dw;
	size_t rows_size = sizeof(bicubic_tap) * (size_t)dh;
	size_t horizontal_size = sizeof(int32_t) * (size_t)dw * (size_t)sh;
	bicubic_tap* columns = (bicubic_tap*)dd_alloc(alloc, columns_size);
	bicubic_tap* rows = (bicubic_tap*)dd_alloc(alloc, rows_size);
	int32_t* horizontal = (int32_t*)dd_alloc(alloc, horizontal_size);
	bool ok = columns != NULL && rows != NULL && horizontal != NULL;
	if (ok)
	{
		make_bicubic_taps(columns, sw, dw);
		make_bicubic_taps(rows, sh, dh);
		/* Rows first, kept at 256 times scale, then columns over them. */
		for (int32_t y = 0; y < sh; ++y)
		{
			const uint8_t* in = lb_plane_row(src, y);
			int32_t* out = horizontal + (size_t)y * (size_t)dw;
			for (int32_t x = 0; x < dw; ++x)
			{
				const bicubic_tap* tap = &columns[x];
				int32_t sum = 0;
				for (int32_t k = 0; k < 4; ++k)
				{
					sum += tap->weights[k] * in[lb_clamp(tap->first + k, 0, sw - 1)];
				}
				out[x] = sum;
			}
		}
		for (int32_t y = 0; y < dh; ++y)
		{
			const bicubic_tap* tap = &rows[y];
			const int32_t* line[4];
			for (int32_t k = 0; k < 4; ++k)
			{
				line[k] = horizontal + (size_t)lb_clamp(tap->first + k, 0, sh - 1) * (size_t)dw;
			}
			uint8_t* out = lb_plane_row(dst, y);
			for (int32_t x = 0; x < dw; ++x)
			{
				int32_t sum = tap->weights[0] * line[0][x] + tap->weights[1] * line[1][x] +
				              tap->weights[2] * line[2][x] + tap->weights[3] * line[3][x];
				out[x] = lb_clamp_u8(sum <= 0 ? 0 : (sum + 32768) >> 16);
			}
		}
	}
	dd_free(alloc, horizontal, horizontal_size);
	dd_free(alloc, rows, rows_size);
	dd_free(alloc, columns, columns_size);
	return ok;
}

bool lb_gaussian_blur(const lb_plane* src, lb_plane* dst)
{
	int32_t w = src->width;
	int32_t h = src->height;
	if (!lb_plane_resize(dst, w, h))
	{
		return false;
	}
	if (w < 5 || h < 5)
	{
		if (!lb_plane_empty(src))
		{
			memcpy(dst->pixels, src->pixels, lb_plane_size(src));
		}
		return true;
	}
	/* Separable [1 4 6 4 1] / 16, edges clamped. */
	static const int32_t kernel[5] = {1, 4, 6, 4, 1};
	size_t tmp_size = sizeof(uint16_t) * lb_plane_size(src);
	uint16_t* tmp = (uint16_t*)dd_alloc(dst->alloc, tmp_size);
	if (tmp == NULL)
	{
		return false;
	}
	for (int32_t y = 0; y < h; ++y)
	{
		const uint8_t* in = lb_plane_row(src, y);
		uint16_t* out = tmp + (size_t)y * (size_t)w;
		for (int32_t x = 0; x < w; ++x)
		{
			int32_t sum = 0;
			for (int32_t k = -2; k <= 2; ++k)
			{
				sum += kernel[k + 2] * in[lb_clamp(x + k, 0, w - 1)];
			}
			out[x] = (uint16_t)sum;
		}
	}
	for (int32_t y = 0; y < h; ++y)
	{
		uint8_t* out = lb_plane_row(dst, y);
		for (int32_t x = 0; x < w; ++x)
		{
			int32_t sum = 0;
			for (int32_t k = -2; k <= 2; ++k)
			{
				sum += kernel[k + 2] * tmp[(size_t)lb_clamp(y + k, 0, h - 1) * (size_t)w + (size_t)x];
			}
			out[x] = lb_clamp_u8(sum / 256);
		}
	}
	dd_free(dst->alloc, tmp, tmp_size);
	return true;
}

static int32_t gradient_at(const int16_t* gx, const int16_t* gy, size_t w, int32_t x, int32_t y)
{
	size_t i = (size_t)y * w + (size_t)x;
	return lb_abs(gx[i]) + lb_abs(gy[i]);
}

bool lb_sobel_edges(const lb_plane* src, lb_plane* dst)
{
	int32_t w = src->width;
	int32_t h = src->height;
	if (!lb_plane_resize(dst, w, h))
	{
		return false;
	}
	lb_plane_fill(dst, 0);
	if (w < 3 || h < 3)
	{
		return true;
	}
	size_t plane = sizeof(int16_t) * lb_plane_size(src);
	int16_t* gx = (int16_t*)dd_alloc(dst->alloc, plane);
	int16_t* gy = (int16_t*)dd_alloc(dst->alloc, plane);
	if (gx == NULL || gy == NULL)
	{
		dd_free(dst->alloc, gy, plane);
		dd_free(dst->alloc, gx, plane);
		return false;
	}
	memset(gx, 0, plane);
	memset(gy, 0, plane);
	size_t sw = (size_t)w;
	for (int32_t y = 1; y < h - 1; ++y)
	{
		const uint8_t* r0 = lb_plane_row(src, y - 1);
		const uint8_t* r1 = lb_plane_row(src, y);
		const uint8_t* r2 = lb_plane_row(src, y + 1);
		for (int32_t x = 1; x < w - 1; ++x)
		{
			size_t i = (size_t)y * sw + (size_t)x;
			gx[i] = (int16_t)((r0[x + 1] + 2 * r1[x + 1] + r2[x + 1]) - (r0[x - 1] + 2 * r1[x - 1] + r2[x - 1]));
			gy[i] = (int16_t)((r2[x - 1] + 2 * r2[x] + r2[x + 1]) - (r0[x - 1] + 2 * r0[x] + r0[x + 1]));
		}
	}
	/* Non-maximum suppression along the gradient direction, quantised to 4 orientations. */
	for (int32_t y = 1; y < h - 1; ++y)
	{
		for (int32_t x = 1; x < w - 1; ++x)
		{
			size_t i = (size_t)y * sw + (size_t)x;
			int32_t dx = gx[i];
			int32_t dy = gy[i];
			int32_t magnitude = lb_abs(dx) + lb_abs(dy);
			if (magnitude == 0)
			{
				continue;
			}
			int32_t step_x = 0;
			int32_t step_y = 0;
			int32_t adx = lb_abs(dx);
			int32_t ady = lb_abs(dy);
			if (adx > 2 * ady)
			{
				step_x = 1;
			}
			else if (ady > 2 * adx)
			{
				step_y = 1;
			}
			else
			{
				step_x = 1;
				step_y = (dx > 0) == (dy > 0) ? 1 : -1;
			}
			if (magnitude >= gradient_at(gx, gy, sw, x + step_x, y + step_y) &&
			    magnitude > gradient_at(gx, gy, sw, x - step_x, y - step_y))
			{
				lb_plane_row(dst, y)[x] = lb_clamp_u8(magnitude / 4);
			}
		}
	}
	dd_free(dst->alloc, gy, plane);
	dd_free(dst->alloc, gx, plane);
	return true;
}

void lb_contrast_stretch(lb_plane* img)
{
	if (lb_plane_empty(img))
	{
		return;
	}
	uint8_t lo = 255;
	uint8_t hi = 0;
	size_t n = lb_plane_size(img);
	for (size_t i = 0; i < n; ++i)
	{
		if (img->pixels[i] < lo)
		{
			lo = img->pixels[i];
		}
		if (img->pixels[i] > hi)
		{
			hi = img->pixels[i];
		}
	}
	int32_t range = hi - lo;
	if (range <= 0)
	{
		return;
	}
	for (size_t i = 0; i < n; ++i)
	{
		img->pixels[i] = lb_clamp_u8((img->pixels[i] - lo) * 255 / range);
	}
}

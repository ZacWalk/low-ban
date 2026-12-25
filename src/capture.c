/* What every system's capture shares: YUV4MPEG2 replay, the scaling that frames a stream or a camera at the capture's
   shape, the conversion of camera buffers into planes, stills, which libdesktop decodes, and the thread console modes
   run their media work on. */
#include "capture_internal.h"

#include "libdesktop/platform/image.h"
#include "libdesktop/sys/console.h"
#include "libdesktop/sys/thread.h"

#include <math.h>
#include <string.h>

enum
{
	longest_line = 1024,
	largest_side = 8192,
	/* The decoder's working memory grows in chunks of this much. */
	still_scratch_chunk = 1 << 20
};

/* Where each output sample along one axis reads from: the footprint it covers when shrinking, so nothing aliases, or
   its two nearest neighbours when enlarging. Each output has up to most taps, stored flat. */
typedef struct resample_taps
{
	int32_t* first;
	int32_t* count;
	float* weights;
	int32_t most;
	int32_t target;
} resample_taps;

static size_t taps_bytes(int32_t target, int32_t most)
{
	return (size_t)target * (sizeof(int32_t) * 2 + sizeof(float) * (size_t)most);
}

static bool make_resample_taps(int32_t source, int32_t target, const dd_allocator* alloc, resample_taps* taps)
{
	const double ratio = (double)source / target;
	taps->most = ratio > 1.0 ? (int32_t)ceil(ratio) + 2 : 2;
	taps->target = target;
	uint8_t* bytes = dd_alloc(alloc, taps_bytes(target, taps->most));
	if (bytes == NULL)
	{
		return false;
	}
	taps->first = (int32_t*)bytes;
	taps->count = taps->first + target;
	taps->weights = (float*)(void*)(taps->count + target);
	for (int32_t i = 0; i < target; ++i)
	{
		float* weights = taps->weights + (size_t)i * (size_t)taps->most;
		if (ratio > 1.0)
		{
			const double start = i * ratio;
			const double end = start + ratio;
			const int32_t first = (int32_t)floor(start);
			int32_t n = 0;
			taps->first[i] = first;
			for (int32_t s = first; s < end && s < source && n < taps->most; ++s)
			{
				const double high = (double)(s + 1) < end ? (double)(s + 1) : end;
				const double low = (double)s > start ? (double)s : start;
				weights[n++] = (float)((high - low) / ratio);
			}
			taps->count[i] = n;
		}
		else
		{
			const double wanted = (i + 0.5) * ratio - 0.5;
			const double centre = wanted > 0.0 ? wanted : 0.0;
			const int32_t first = lb_min((int32_t)centre, source - 1);
			const float t = (float)(centre - first);
			taps->first[i] = first;
			weights[0] = 1.0f - t;
			weights[1] = t;
			taps->count[i] = 2;
		}
	}
	return true;
}

static void free_resample_taps(resample_taps* taps, const dd_allocator* alloc)
{
	if (taps->first != NULL)
	{
		dd_free(alloc, taps->first, taps_bytes(taps->target, taps->most));
	}
	taps->first = NULL;
}

/* The middle of a picture at another shape, on even pixels, as a camera of that shape would frame it. */
typedef struct frame_crop
{
	int32_t left;
	int32_t top;
	int32_t width;
	int32_t height;
} frame_crop;

static frame_crop centre_crop(int32_t sw, int32_t sh, int32_t tw, int32_t th)
{
	frame_crop crop;
	int32_t crop_width = sw;
	int32_t crop_height = sh;
	if ((int64_t)sw * th > (int64_t)sh * tw)
	{
		crop_width = (int32_t)((int64_t)sh * tw / th) & ~1;
	}
	else
	{
		crop_height = (int32_t)((int64_t)sw * th / tw) & ~1;
	}
	crop.left = ((sw - crop_width) / 2) & ~1;
	crop.top = ((sh - crop_height) / 2) & ~1;
	crop.width = crop_width;
	crop.height = crop_height;
	return crop;
}

static int32_t round_sample(float sum)
{
	const double v = (double)sum;
	return (int32_t)(v < 0.0 ? -floor(-v + 0.5) : floor(v + 0.5));
}

/* A window of a plane scaled to fill out, which is already at its size: each output sample averages the footprint it
   covers where the window shrinks, so nothing aliases, and its two nearest samples where it grows. */
static bool resample_plane(const uint8_t* plane, int32_t stride, int32_t left, int32_t top, int32_t width,
                           int32_t height, lb_plane* out)
{
	const dd_allocator* alloc = out->alloc;
	const int32_t ow = out->width;
	const int32_t oh = out->height;
	resample_taps columns = {0};
	resample_taps rows = {0};
	const size_t horizontal_bytes = (size_t)ow * (size_t)height * sizeof(float);
	float* horizontal = NULL;
	bool made = make_resample_taps(width, ow, alloc, &columns) && make_resample_taps(height, oh, alloc, &rows);
	if (made)
	{
		horizontal = dd_alloc(alloc, horizontal_bytes);
		made = horizontal != NULL;
	}
	if (made)
	{
		for (int32_t y = 0; y < height; ++y)
		{
			const uint8_t* in = plane + (size_t)(top + y) * (size_t)stride + (size_t)left;
			for (int32_t x = 0; x < ow; ++x)
			{
				const float* weights = columns.weights + (size_t)x * (size_t)columns.most;
				const int32_t first = columns.first[x];
				float sum = 0.0f;
				for (int32_t k = 0; k < columns.count[x]; ++k)
				{
					sum += weights[k] * in[lb_min(first + k, width - 1)];
				}
				horizontal[(size_t)y * (size_t)ow + (size_t)x] = sum;
			}
		}
		for (int32_t y = 0; y < oh; ++y)
		{
			const float* weights = rows.weights + (size_t)y * (size_t)rows.most;
			const int32_t first = rows.first[y];
			uint8_t* row = lb_plane_row(out, y);
			for (int32_t x = 0; x < ow; ++x)
			{
				float sum = 0.0f;
				for (int32_t k = 0; k < rows.count[y]; ++k)
				{
					sum += weights[k] * horizontal[(size_t)lb_min(first + k, height - 1) * (size_t)ow + (size_t)x];
				}
				row[x] = lb_clamp_u8(round_sample(sum));
			}
		}
	}
	if (horizontal != NULL)
	{
		dd_free(alloc, horizontal, horizontal_bytes);
	}
	free_resample_taps(&rows, alloc);
	free_resample_taps(&columns, alloc);
	return made;
}

static bool size_frame(lb_frame* frame, int32_t width, int32_t height)
{
	return lb_plane_resize(&frame->luma, width, height) && lb_plane_resize(&frame->cb, width / 2, height) &&
	       lb_plane_resize(&frame->cr, width / 2, height);
}

/* Top-down BGRA pixels at the frame's size as the planes the camera delivers: BT.601 at video range, chroma half
   width. width must be even. */
static bool frame_from_bgra(const uint8_t* pixels, size_t stride, int32_t width, int32_t height, lb_frame* frame)
{
	if (!size_frame(frame, width, height))
	{
		return false;
	}
	for (int32_t y = 0; y < height; ++y)
	{
		uint8_t* luma = lb_plane_row(&frame->luma, y);
		uint8_t* cb = lb_plane_row(&frame->cb, y);
		uint8_t* cr = lb_plane_row(&frame->cr, y);
		for (int32_t x = 0; x < width; x += 2)
		{
			int32_t cb_sum = 0;
			int32_t cr_sum = 0;
			for (int32_t offset = 0; offset < 2; ++offset)
			{
				const uint8_t* pixel = pixels + (size_t)y * stride + (size_t)(x + offset) * 4;
				const int32_t blue = pixel[0];
				const int32_t green = pixel[1];
				const int32_t red = pixel[2];
				luma[x + offset] = lb_clamp_u8(16 + ((66 * red + 129 * green + 25 * blue + 128) >> 8));
				cb_sum += 128 + ((-38 * red - 74 * green + 112 * blue + 128) >> 8);
				cr_sum += 128 + ((112 * red - 94 * green - 18 * blue + 128) >> 8);
			}
			cb[x / 2] = lb_clamp_u8(cb_sum / 2);
			cr[x / 2] = lb_clamp_u8(cr_sum / 2);
		}
	}
	return true;
}

bool lb_capture_size_ok(int32_t width, int32_t height)
{
	return width > 0 && height > 0 && width % 2 == 0;
}

typedef struct mta_call
{
	lb_media_fn fn;
	void* ctx;
	int result;
} mta_call;

static void mta_thread(void* ctx)
{
	mta_call* call = ctx;
	bool entered = false;
	dd_error error;
	memset(&error, 0, sizeof error);
	if (lb_media_thread_enter(&entered, &error) != DD_OK)
	{
		sys_console_write_text(SYS_STREAM_ERR, dd_string_cstr("could not initialise the console MTA: "), NULL);
		sys_console_write_text(SYS_STREAM_ERR, dd_string_cstr(error.text), NULL);
		sys_console_write_text(SYS_STREAM_ERR, dd_string_cstr("\n"), NULL);
		return;
	}
	call->result = call->fn(call->ctx);
	if (entered)
	{
		lb_media_thread_leave();
	}
}

/* A plain thread rather than a pool's: it makes one call and is joined at once, with nothing to stop, wait for or
   wake. */
int lb_run_on_mta(lb_media_fn fn, void* ctx)
{
	mta_call call;
	sys_thread thread = {0};
	call.fn = fn;
	call.ctx = ctx;
	call.result = 1;
	if (sys_thread_start(&thread, mta_thread, &call, NULL) != DD_OK)
	{
		sys_console_write_text(SYS_STREAM_ERR, dd_string_cstr("could not start the console MTA\n"), NULL);
		return 1;
	}
	sys_thread_join(&thread);
	return call.result;
}

bool lb_is_y4m(dd_string path)
{
	static const char wanted[] = ".y4m";
	const size_t n = sizeof wanted - 1;
	if (path.len < n)
	{
		return false;
	}
	for (size_t i = 0; i < n; ++i)
	{
		const uint8_t c = path.p[path.len - n + i];
		const uint8_t lower = c >= 'A' && c <= 'Z' ? (uint8_t)(c - 'A' + 'a') : c;
		if (lower != (uint8_t)wanted[i])
		{
			return false;
		}
	}
	/* The extension is what follows the name's last dot, so ".y4m" alone is a name without one. */
	return path.len > n && path.p[path.len - n - 1] != '/' && path.p[path.len - n - 1] != '\\';
}

/* Reads exactly out.len bytes at offset, or fewer at the end of the file. */
static dd_status read_fully(const sys_file* file, uint64_t offset, dd_slice_u8 out, size_t* done, dd_error* error)
{
	size_t total = 0;
	while (total < out.len)
	{
		size_t got = 0;
		const dd_status status = sys_file_read_at(file, offset + total,
		                                          dd_slice_u8_make(out.p + total, out.len - total), &got, error);
		if (status != DD_OK)
		{
			return status;
		}
		if (got == 0)
		{
			break;
		}
		total += got;
	}
	*done = total;
	return DD_OK;
}

/* The next line, without its line feed, of at most longest_line bytes; false at the end of the file or for a line
   longer. */
static bool read_line(lb_y4m_stream* stream, char* line, size_t* len)
{
	uint8_t chunk[longest_line + 1];
	size_t got = 0;
	if (read_fully(&stream->file, stream->offset, dd_slice_u8_make(chunk, sizeof chunk), &got, NULL) != DD_OK ||
	    got == 0)
	{
		return false;
	}
	for (size_t i = 0; i < got; ++i)
	{
		if (chunk[i] == '\n')
		{
			memcpy(line, chunk, i);
			line[i] = '\0';
			*len = i;
			stream->offset += i + 1;
			return true;
		}
	}
	if (got > longest_line)
	{
		return false;
	}
	memcpy(line, chunk, got);
	line[got] = '\0';
	*len = got;
	stream->offset += got;
	return true;
}

/* A decimal number as strtol reads one - leading spaces, a sign, digits - held to the range of int32_t, with
   where it stopped. */
static int64_t parse_number(const char* text, const char** stop)
{
	const char* p = text;
	int64_t value = 0;
	bool negative = false;
	while (*p == ' ' || (*p >= '\t' && *p <= '\r'))
	{
		++p;
	}
	if (*p == '+' || *p == '-')
	{
		negative = *p == '-';
		++p;
	}
	while (*p >= '0' && *p <= '9')
	{
		if (value <= INT32_MAX)
		{
			value = value * 10 + (*p - '0');
		}
		++p;
	}
	if (stop != NULL)
	{
		*stop = p;
	}
	if (value > INT32_MAX)
	{
		value = INT32_MAX;
	}
	return negative ? -value : value;
}

static bool starts_with(const char* text, size_t len, const char* prefix)
{
	const size_t n = strlen(prefix);
	return len >= n && memcmp(text, prefix, n) == 0;
}

/* The stream's header: its size, its frame rate and 4:2:0 chroma, the only layout read here. */
dd_status lb_y4m_open(lb_y4m_stream* stream, dd_string path, int32_t width, int32_t height, const dd_allocator* alloc,
                      dd_error* error)
{
	sys_open_mode mode = {0};
	char header[longest_line + 1];
	size_t header_len = 0;
	int64_t rate = 0;
	int64_t scale = 0;
	bool four_two_zero = true;
	memset(stream, 0, sizeof *stream);
	lb_bytes_init(&stream->buffer, alloc);
	mode.access = SYS_ACCESS_READ;
	mode.disposition = SYS_OPEN_EXISTING;
	mode.share = SYS_SHARE_READ;
	if (sys_file_open(path, mode, &stream->file, NULL) != DD_OK)
	{
		return dd_fail(error, DD_NOT_FOUND, dd_string_cstr("could not open the clip"));
	}
	if (!read_line(stream, header, &header_len) || !starts_with(header, header_len, "YUV4MPEG2 "))
	{
		lb_y4m_close(stream);
		return dd_fail(error, DD_MALFORMED, dd_string_cstr("the clip is not a YUV4MPEG2 stream"));
	}
	for (size_t start = 10; start < header_len;)
	{
		size_t end = start;
		while (end < header_len && header[end] != ' ')
		{
			++end;
		}
		if (end > start)
		{
			/* Each field is cut out as its own string, as the fields' numbers end at the next space. */
			char field[longest_line + 1];
			const size_t n = end - start;
			const char* value = field + 1;
			memcpy(field, header + start, n);
			field[n] = '\0';
			if (field[0] == 'W')
			{
				stream->source_width = (int32_t)parse_number(value, NULL);
			}
			else if (field[0] == 'H')
			{
				stream->source_height = (int32_t)parse_number(value, NULL);
			}
			else if (field[0] == 'F')
			{
				const char* colon = NULL;
				rate = parse_number(value, &colon);
				scale = *colon == ':' ? parse_number(colon + 1, NULL) : 0;
			}
			else if (field[0] == 'C')
			{
				four_two_zero = starts_with(field, n, "C420");
			}
		}
		start = end + 1;
	}
	if (stream->source_width <= 0 || stream->source_height <= 0 || stream->source_width % 2 != 0 ||
	    stream->source_height % 2 != 0 || stream->source_width > largest_side || stream->source_height > largest_side ||
	    rate <= 0 || scale <= 0 || !four_two_zero)
	{
		lb_y4m_close(stream);
		return dd_fail(error, DD_MALFORMED,
		               dd_string_cstr("the clip is not an even-sized 4:2:0 stream with a frame rate"));
	}

	/* Each frame is cropped to its middle at the capture's shape and the chroma to half that, so the crop needs two
	   rows and two columns: a narrower one has nothing to scale. */
	const frame_crop crop = centre_crop(stream->source_width, stream->source_height, width, height);
	if (crop.width < 2 || crop.height < 2)
	{
		lb_y4m_close(stream);
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the clip is too small to frame at the capture's shape"));
	}
	stream->target_width = width;
	stream->target_height = height;
	stream->frame_seconds = (double)scale / (double)rate;
	if (!lb_bytes_resize(&stream->buffer, (size_t)stream->source_width * (size_t)stream->source_height * 3 / 2))
	{
		lb_y4m_close(stream);
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the clip's frame buffer was refused"));
	}
	return DD_OK;
}

dd_status lb_y4m_read(lb_y4m_stream* stream, lb_frame* frame, double* seconds, bool* ended, dd_error* error)
{
	char marker[longest_line + 1];
	size_t marker_len = 0;
	size_t got = 0;
	*ended = false;
	if (!read_line(stream, marker, &marker_len))
	{
		*ended = true;
		return DD_OK;
	}
	if (!starts_with(marker, marker_len, "FRAME"))
	{
		return dd_fail(error, DD_MALFORMED, dd_string_cstr("a frame of the clip has no FRAME marker"));
	}
	if (read_fully(&stream->file, stream->offset, dd_slice_u8_make(stream->buffer.p, stream->buffer.len), &got, NULL) !=
	        DD_OK ||
	    got != stream->buffer.len)
	{
		return dd_fail(error, DD_TRUNCATED, dd_string_cstr("the clip's last frame is cut short"));
	}
	stream->offset += got;

	/* The middle of the frame at the capture's shape, as a camera of that shape would frame it. */
	const int32_t sw = stream->source_width;
	const int32_t sh = stream->source_height;
	const int32_t tw = stream->target_width;
	const int32_t th = stream->target_height;
	const frame_crop crop = centre_crop(sw, sh, tw, th);

	const uint8_t* luma = stream->buffer.p;
	const uint8_t* cb = luma + (size_t)sw * (size_t)sh;
	const uint8_t* cr = cb + (size_t)(sw / 2) * (size_t)(sh / 2);
	if (!size_frame(frame, tw, th) ||
	    !resample_plane(luma, sw, crop.left, crop.top, crop.width, crop.height, &frame->luma) ||
	    !resample_plane(cb, sw / 2, crop.left / 2, crop.top / 2, crop.width / 2, crop.height / 2, &frame->cb) ||
	    !resample_plane(cr, sw / 2, crop.left / 2, crop.top / 2, crop.width / 2, crop.height / 2, &frame->cr))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the clip's frame could not be scaled"));
	}
	*seconds = stream->frames++ * stream->frame_seconds;
	return DD_OK;
}

void lb_y4m_close(lb_y4m_stream* stream)
{
	sys_file_close(&stream->file);
	lb_bytes_free(&stream->buffer);
}

bool lb_convert_camera_frame(const lb_camera_layout* layout, dd_view_u8 bytes, int32_t width, int32_t height,
                             lb_frame* frame)
{
	if (!lb_capture_size_ok(width, height))
	{
		return false;
	}

	/* At the wanted size the buffer only has to be unpacked. */
	const bool scaled = layout->width != width || layout->height != height;
	lb_frame native;
	lb_frame_init(&native, frame->luma.alloc);
	lb_frame* unpacked = scaled ? &native : frame;
	bool converted = false;
	switch (layout->pixels)
	{
	case LB_CAMERA_YUYV:
		converted = lb_decode_yuy2(unpacked, bytes, layout->width, layout->height, layout->stride);
		break;
	case LB_CAMERA_NV12:
		converted = lb_decode_nv12(unpacked, bytes, layout->width, layout->height, layout->stride, layout->height);
		break;
	}
	if (converted && scaled)
	{
		const frame_crop crop = centre_crop(layout->width, layout->height, width, height);
		converted = crop.width >= 2 && crop.height >= 1 && size_frame(frame, width, height) &&
		            resample_plane(native.luma.pixels, native.luma.width, crop.left, crop.top, crop.width, crop.height,
		                           &frame->luma) &&
		            resample_plane(native.cb.pixels, native.cb.width, crop.left / 2, crop.top, crop.width / 2,
		                           crop.height, &frame->cb) &&
		            resample_plane(native.cr.pixels, native.cr.width, crop.left / 2, crop.top, crop.width / 2,
		                           crop.height, &frame->cr);
	}
	lb_frame_free(&native);
	return converted;
}

/* The picture's blue, green and red at its own size, each scaled to the frame's and packed back as BGRA. */
static bool scale_picture(const dd_image_view* picture, int32_t width, int32_t height, const dd_allocator* alloc,
                          lb_bytes* pixels)
{
	const int32_t source_width = (int32_t)picture->width;
	const int32_t source_height = (int32_t)picture->height;
	lb_plane channel;
	lb_plane scaled;
	bool made = lb_bytes_resize(pixels, (size_t)width * (size_t)height * 4);
	lb_plane_init(&channel, alloc);
	lb_plane_init(&scaled, alloc);
	made = made && lb_plane_resize(&channel, source_width, source_height) && lb_plane_resize(&scaled, width, height);
	for (size_t c = 0; made && c < 3; ++c)
	{
		for (int32_t y = 0; y < source_height; ++y)
		{
			const uint8_t* row = (const uint8_t*)picture->pixels + (size_t)y * (size_t)picture->stride;
			uint8_t* out = lb_plane_row(&channel, y);
			for (int32_t x = 0; x < source_width; ++x)
			{
				out[x] = row[(size_t)x * 4 + c];
			}
		}
		made = resample_plane(channel.pixels, source_width, 0, 0, source_width, source_height, &scaled);
		for (size_t i = 0; made && i < lb_plane_size(&scaled); ++i)
		{
			pixels->p[i * 4 + c] = scaled.pixels[i];
		}
	}
	lb_plane_free(&scaled);
	lb_plane_free(&channel);
	return made;
}

lb_still_result lb_load_still(dd_string path, int32_t width, int32_t height, lb_frame* frame, dd_error* error)
{
	if (!lb_capture_size_ok(width, height))
	{
		dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("a still is read at an even width"));
		return LB_STILL_FAILED;
	}

	const dd_allocator* alloc = frame->luma.alloc;
	dd_pack pack = dd_pack_alloc(alloc);
	dd_arena scratch;
	pf_image_options options;
	const pf_image_block* loaded = NULL;
	lb_still_result result = LB_STILL_LOADED;
	/* No camera frames more than largest_side square, and a still bigger than that is refused from its header, before
	   its pixels are decoded. */
	memset(&options, 0, sizeof options);
	options.max_pixels = (uint64_t)largest_side * largest_side;
	dd_arena_init_growable(&scratch, alloc, still_scratch_chunk);
	const dd_status status = pf_image_load_file(path, &options, &pack, &scratch, &loaded);
	dd_arena_free(&scratch);
	if (status != DD_OK || loaded == NULL)
	{
		dd_fail(error, status != DD_OK ? status : DD_NO_MEMORY, dd_string_cstr("the picture could not be decoded"));
		return LB_STILL_FAILED;
	}
	if (!pf_image_success(loaded))
	{
		const pf_image_error failure = pf_image_failure(loaded);
		const dd_string diagnostic = pf_image_diagnostic(loaded);
		if (failure == PF_IMAGE_TOO_LARGE)
		{
			dd_fail(error, DD_LIMIT,
			        dd_string_cstr("the picture has more pixels than 8192 x 8192, the most a still has"));
		}
		else
		{
			dd_fail(error, DD_MALFORMED,
			        diagnostic.len != 0 ? diagnostic : dd_string_cstr("the picture could not be decoded"));
		}
		result = failure == PF_IMAGE_UNAVAILABLE ? LB_STILL_UNSUPPORTED : LB_STILL_FAILED;
	}
	else
	{
		const dd_image_view picture = pf_image_view(loaded);
		lb_bytes pixels;
		lb_bytes_init(&pixels, alloc);
		if (picture.width <= 0 || picture.height <= 0)
		{
			dd_fail(error, DD_MALFORMED, dd_string_cstr("the picture decoded to pixels that cannot be converted"));
			result = LB_STILL_FAILED;
		}
		else if (!scale_picture(&picture, width, height, alloc, &pixels) ||
		         !frame_from_bgra(pixels.p, (size_t)width * 4, width, height, frame))
		{
			dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the picture could not be scaled"));
			result = LB_STILL_FAILED;
		}
		lb_bytes_free(&pixels);
	}
	dd_block_free(&loaded->header, alloc);
	return result;
}

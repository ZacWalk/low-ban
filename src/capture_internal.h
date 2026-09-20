/* What capture.c shares with the camera and clip backends. Like capture.h, it names no system's API. */
#ifndef LB_CAPTURE_INTERNAL_H
#define LB_CAPTURE_INTERNAL_H

#include "capture.h"

#include "libdesktop/sys/file.h"

#ifdef __cplusplus
extern "C"
{
#endif

/* A YUV4MPEG2 stream with 4:2:0 chroma - the format the standard video test sequences are published in - read
   straight from its file a frame at a time, the same on every system. Zeroed is closed. */
typedef struct lb_y4m_stream
{
	sys_file file;
	uint64_t offset;
	int32_t source_width;
	int32_t source_height;
	int32_t target_width;
	int32_t target_height;
	double frame_seconds;
	int32_t frames;
	lb_bytes buffer;
} lb_y4m_stream;

dd_status lb_y4m_open(lb_y4m_stream* stream, dd_string path, int32_t width, int32_t height, const dd_allocator* alloc,
                      dd_error* error);
/* DD_OK with *ended true at the end of the stream, and never at a damaged one: a FRAME line that is not one, or longer
   than a line may be, is DD_MALFORMED; a frame cut short DD_TRUNCATED; a read that fails DD_IO. */
dd_status lb_y4m_read(lb_y4m_stream* stream, lb_frame* frame, double* seconds, bool* ended, dd_error* error);
void lb_y4m_close(lb_y4m_stream* stream);

/* The opens every backend checks the same way. */
bool lb_capture_size_ok(int32_t width, int32_t height);

#ifdef __cplusplus
}
#endif

#endif

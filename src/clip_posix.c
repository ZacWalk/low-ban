/* Linux and macOS replay YUV4MPEG2 streams without a system video codec. */
#include "capture_internal.h"

#if defined(__APPLE__)
static const dd_string recording_unavailable = DD_STR("macOS clip recording is not implemented yet");
static const dd_string replay_unavailable = DD_STR("macOS clip replay currently opens YUV4MPEG2 (.y4m) streams only");
#else
static const dd_string recording_unavailable = DD_STR("Linux has no system H.264 encoder to record a clip with");
static const dd_string replay_unavailable = DD_STR("Linux has no system H.264 decoder to replay a recorded clip with");
#endif

bool lb_clip_writer_available(void)
{
	return false;
}

bool lb_mp4_replay_available(void)
{
	return false;
}

dd_status lb_clip_writer_open(dd_string path, int32_t width, int32_t height, int32_t frames_per_second,
                              const dd_allocator* alloc, lb_clip_writer** out, dd_error* error)
{
	(void)path;
	(void)width;
	(void)height;
	(void)frames_per_second;
	(void)alloc;
	*out = NULL;
	return dd_fail(error, DD_UNSUPPORTED, recording_unavailable);
}

dd_status lb_clip_writer_write(lb_clip_writer* clip, const lb_frame* frame, dd_error* error)
{
	(void)clip;
	(void)frame;
	return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("no clip is open"));
}

int32_t lb_clip_writer_frames(const lb_clip_writer* clip)
{
	(void)clip;
	return 0;
}

dd_status lb_clip_writer_close(lb_clip_writer* clip, dd_error* error)
{
	(void)clip;
	(void)error;
	return DD_OK;
}

struct lb_clip_reader
{
	const dd_allocator* alloc;
	lb_y4m_stream y4m;
};

dd_status lb_clip_reader_open(dd_string path, int32_t width, int32_t height, const dd_allocator* alloc,
                              lb_clip_reader** out, dd_error* error)
{
	*out = NULL;
	if (!lb_capture_size_ok(width, height))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("a clip is replayed at an even width"));
	}
	if (!lb_is_y4m(path))
	{
		return dd_fail(error, DD_UNSUPPORTED, replay_unavailable);
	}
	lb_clip_reader* clip = dd_alloc(alloc, sizeof *clip);
	if (clip == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the clip's state was refused"));
	}
	clip->alloc = alloc;
	const dd_status status = lb_y4m_open(&clip->y4m, path, width, height, alloc, error);
	if (status != DD_OK)
	{
		dd_free(alloc, clip, sizeof *clip);
		return status;
	}
	*out = clip;
	return DD_OK;
}

dd_status lb_clip_reader_read(lb_clip_reader* clip, lb_frame* frame, double* seconds, bool* ended, dd_error* error)
{
	*ended = false;
	if (clip == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("no clip is open"));
	}
	return lb_y4m_read(&clip->y4m, frame, seconds, ended, error);
}

void lb_clip_reader_close(lb_clip_reader* clip)
{
	if (clip == NULL)
	{
		return;
	}
	lb_y4m_close(&clip->y4m);
	dd_free(clip->alloc, clip, sizeof *clip);
}

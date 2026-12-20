/* Linux's capture backend: the first V4L2 capture device, streamed through memory-mapped buffers as YUYV or NV12 and
   converted by hand. Linux ships no H.264 codec low-ban drives, so clips are neither recorded nor replayed from MP4;
   YUV4MPEG2 replay and stills are capture.c's. It is fenced: it calls V4L2's ioctls, mmap and poll. */
#define _GNU_SOURCE
#include "capture_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

enum
{
	/* Video nodes are numbered from zero; one past these is not looked for. */
	video_nodes = 64,
	/* How long a read waits for a frame before handing back to its caller, which may be stopping. */
	frame_wait_ms = 500,
	camera_buffers = 4,
	/* Larger than any camera: a driver claiming more is not believed. */
	largest_frame_side = 8192,
	most_formats = 64
};

static int retry_ioctl(int fd, unsigned long request, void* argument)
{
	int result = 0;
	do
	{
		result = ioctl(fd, request, argument);
	} while (result == -1 && errno == EINTR);
	return result;
}

static void fourcc_name(uint32_t fourcc, char* name)
{
	for (int32_t i = 0; i < 4; ++i)
	{
		const char c = (char)((fourcc >> (i * 8)) & 0xff);
		name[i] = c < 32 || c > 126 ? '?' : c;
	}
	name[4] = '\0';
}

static dd_status with_reason(dd_error* error, const char* what, int code)
{
	char text[192];
	snprintf(text, sizeof text, "%s (%s)", what, strerror(code));
	return dd_fail(error, DD_IO, dd_string_cstr(text));
}

/* A camera's failure in the words Windows' capture uses for it. */
static dd_status describe_failure(dd_error* error, int code)
{
	if (code == EBUSY)
	{
		return dd_fail(error, DD_ACCESS_DENIED, dd_string_cstr("the camera is in use by another application"));
	}
	if (code == ENODEV)
	{
		return dd_fail(error, DD_NOT_FOUND, dd_string_cstr("the camera was disconnected"));
	}
	return with_reason(error, "the camera stopped delivering frames", code);
}

typedef struct mapped_buffer
{
	void* start;
	size_t length;
} mapped_buffer;

bool lb_media_thread_enter(void)
{
	return true;
}

void lb_media_thread_leave(void)
{
}

bool lb_is_mta_thread(void)
{
	return true;
}

/* Linux has no media framework to start. */
bool lb_media_start(void)
{
	return true;
}

void lb_media_stop(bool started)
{
	(void)started;
}

struct lb_webcam
{
	const dd_allocator* alloc;
	int fd;
	mapped_buffer buffers[camera_buffers];
	uint32_t buffer_count;
	bool streaming;
	lb_camera_layout layout;
	int32_t width;
	int32_t height;
};

/* The first video node that captures video and streams it, as Windows takes the first camera that activates. */
static dd_status open_first_camera(lb_webcam* camera, dd_error* error)
{
	int refused = 0;
	for (int32_t n = 0; n < video_nodes; ++n)
	{
		char node[32];
		snprintf(node, sizeof node, "/dev/video%d", (int)n);
		const int candidate = open(node, O_RDWR | O_NONBLOCK | O_CLOEXEC);
		if (candidate < 0)
		{
			if (errno != ENOENT && refused == 0)
			{
				refused = errno;
			}
			continue;
		}

		struct v4l2_capability capability;
		memset(&capability, 0, sizeof capability);
		if (retry_ioctl(candidate, VIDIOC_QUERYCAP, &capability) == 0)
		{
			const uint32_t caps = (capability.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 ? capability.device_caps
			                                                                            : capability.capabilities;
			if ((caps & V4L2_CAP_VIDEO_CAPTURE) != 0 && (caps & V4L2_CAP_STREAMING) != 0)
			{
				camera->fd = candidate;
				return DD_OK;
			}
		}
		close(candidate);
	}

	if (refused == EBUSY)
	{
		return describe_failure(error, EBUSY);
	}
	if (refused != 0)
	{
		return with_reason(error, "no camera could be opened", refused);
	}
	return dd_fail(error, DD_NOT_FOUND, dd_string_cstr("no camera was found"));
}

/* YUYV, which Windows asks for too, else NV12, at the size the driver has nearest the one wanted. */
static dd_status choose_format(lb_webcam* camera, dd_error* error)
{
	uint32_t offered[most_formats];
	size_t offered_count = 0;
	struct v4l2_fmtdesc description;
	memset(&description, 0, sizeof description);
	description.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	while (offered_count < most_formats && retry_ioctl(camera->fd, VIDIOC_ENUM_FMT, &description) == 0)
	{
		offered[offered_count++] = description.pixelformat;
		++description.index;
	}

	const uint32_t wanted[2] = {V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_NV12};
	uint32_t chosen = 0;
	for (size_t w = 0; w < 2 && chosen == 0; ++w)
	{
		for (size_t i = 0; i < offered_count; ++i)
		{
			if (offered[i] == wanted[w])
			{
				chosen = wanted[w];
				break;
			}
		}
	}
	if (chosen == 0)
	{
		char text[256];
		size_t used = (size_t)snprintf(text, sizeof text, "the camera offers neither YUYV nor NV12 video");
		for (size_t i = 0; i < offered_count && used < sizeof text; ++i)
		{
			char name[5];
			fourcc_name(offered[i], name);
			used += (size_t)snprintf(text + used, sizeof text - used, "%s%s", i == 0 ? " (only " : ", ", name);
		}
		if (offered_count != 0 && used < sizeof text)
		{
			snprintf(text + used, sizeof text - used, ")");
		}
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
	}

	struct v4l2_format format;
	memset(&format, 0, sizeof format);
	format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	format.fmt.pix.width = (uint32_t)camera->width;
	format.fmt.pix.height = (uint32_t)camera->height;
	format.fmt.pix.pixelformat = chosen;
	format.fmt.pix.field = V4L2_FIELD_NONE;
	if (retry_ioctl(camera->fd, VIDIOC_S_FMT, &format) == -1)
	{
		const int code = errno;
		return code == EBUSY ? describe_failure(error, code)
		                     : with_reason(error, "the camera would not take a video format", code);
	}

	/* Everything downstream unpacks the frame by hand, so a silent substitution would show as noise rather than as a
	   failure. */
	if (format.fmt.pix.pixelformat != chosen)
	{
		char got[5];
		char asked[5];
		char text[96];
		fourcc_name(format.fmt.pix.pixelformat, got);
		fourcc_name(chosen, asked);
		snprintf(text, sizeof text, "camera delivered %s instead of %s", got, asked);
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
	}

	const bool yuyv = chosen == V4L2_PIX_FMT_YUYV;
	const uint32_t columns = format.fmt.pix.width;
	const uint32_t rows = format.fmt.pix.height;
	const uint32_t packed = yuyv ? columns * 2 : columns;
	const uint32_t stride = format.fmt.pix.bytesperline != 0 ? format.fmt.pix.bytesperline : packed;
	if (columns < 2 || rows < 2 || columns > largest_frame_side || rows > largest_frame_side || columns % 2 != 0 ||
	    (!yuyv && rows % 2 != 0) || stride < packed || stride > (uint32_t)largest_frame_side * 4)
	{
		return dd_fail(error, DD_UNSUPPORTED,
		               dd_string_cstr("the camera chose a frame layout that cannot be converted"));
	}
	camera->layout.pixels = yuyv ? LB_CAMERA_YUYV : LB_CAMERA_NV12;
	camera->layout.width = (int32_t)columns;
	camera->layout.height = (int32_t)rows;
	camera->layout.stride = (int32_t)stride;
	return DD_OK;
}

/* The camera's own buffers, mapped into this process and queued for it to fill. */
static dd_status start_streaming(lb_webcam* camera, dd_error* error)
{
	struct v4l2_requestbuffers request;
	memset(&request, 0, sizeof request);
	request.count = camera_buffers;
	request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	request.memory = V4L2_MEMORY_MMAP;
	if (retry_ioctl(camera->fd, VIDIOC_REQBUFS, &request) == -1)
	{
		const int code = errno;
		return code == EBUSY ? describe_failure(error, code)
		                     : with_reason(error, "the camera would not share its buffers", code);
	}
	if (request.count < 2)
	{
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the camera shares too few buffers to stream"));
	}
	if (request.count > camera_buffers)
	{
		request.count = camera_buffers;
	}

	for (uint32_t index = 0; index < request.count; ++index)
	{
		struct v4l2_buffer buffer;
		memset(&buffer, 0, sizeof buffer);
		buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
		buffer.memory = V4L2_MEMORY_MMAP;
		buffer.index = index;
		if (retry_ioctl(camera->fd, VIDIOC_QUERYBUF, &buffer) == -1)
		{
			return with_reason(error, "the camera would not describe a buffer", errno);
		}

		mapped_buffer mapped;
		mapped.length = buffer.length;
		mapped.start = mmap(NULL, buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, camera->fd, buffer.m.offset);
		if (mapped.start == MAP_FAILED)
		{
			return with_reason(error, "could not map a camera buffer", errno);
		}
		camera->buffers[camera->buffer_count++] = mapped;

		if (retry_ioctl(camera->fd, VIDIOC_QBUF, &buffer) == -1)
		{
			return with_reason(error, "the camera would not take back a buffer", errno);
		}
	}

	enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	if (retry_ioctl(camera->fd, VIDIOC_STREAMON, &type) == -1)
	{
		const int code = errno;
		return code == EBUSY ? describe_failure(error, code) : with_reason(error, "the camera would not start", code);
	}
	camera->streaming = true;
	return DD_OK;
}

dd_status lb_webcam_open(int32_t width, int32_t height, const dd_allocator* alloc, lb_webcam** out, dd_error* error)
{
	*out = NULL;
	if (!lb_capture_size_ok(width, height))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("a camera is read at an even width"));
	}
	lb_webcam* camera = dd_alloc(alloc, sizeof *camera);
	if (camera == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the camera's state was refused"));
	}
	memset(camera, 0, sizeof *camera);
	camera->alloc = alloc;
	camera->fd = -1;
	camera->width = width;
	camera->height = height;
	dd_status status = open_first_camera(camera, error);
	if (status == DD_OK)
	{
		status = choose_format(camera, error);
	}
	if (status == DD_OK)
	{
		status = start_streaming(camera, error);
	}
	if (status != DD_OK)
	{
		lb_webcam_close(camera);
		return status;
	}
	*out = camera;
	return DD_OK;
}

void lb_webcam_close(lb_webcam* camera)
{
	if (camera == NULL)
	{
		return;
	}
	if (camera->streaming)
	{
		enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
		retry_ioctl(camera->fd, VIDIOC_STREAMOFF, &type);
	}
	for (uint32_t i = 0; i < camera->buffer_count; ++i)
	{
		munmap(camera->buffers[i].start, camera->buffers[i].length);
	}
	if (camera->fd >= 0)
	{
		close(camera->fd);
	}
	dd_free(camera->alloc, camera, sizeof *camera);
}

dd_status lb_webcam_read(lb_webcam* camera, lb_frame* frame, bool* got, dd_error* error)
{
	*got = false;
	if (camera == NULL || !camera->streaming)
	{
		return DD_OK;
	}

	/* A bounded wait, so a capture thread asked to stop is never stuck behind a camera that stalled. */
	struct pollfd waiting = {camera->fd, POLLIN, 0};
	const int ready = poll(&waiting, 1, frame_wait_ms);
	if (ready == 0 || (ready < 0 && errno == EINTR))
	{
		return DD_OK;
	}
	if (ready < 0)
	{
		return describe_failure(error, errno);
	}

	struct v4l2_buffer buffer;
	memset(&buffer, 0, sizeof buffer);
	buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	buffer.memory = V4L2_MEMORY_MMAP;
	if (retry_ioctl(camera->fd, VIDIOC_DQBUF, &buffer) == -1)
	{
		if (errno == EAGAIN)
		{
			return DD_OK;
		}
		return describe_failure(error, errno);
	}
	if (buffer.index >= camera->buffer_count)
	{
		return dd_fail(error, DD_MALFORMED, dd_string_cstr("the camera returned a buffer it never shared"));
	}

	const mapped_buffer* mapped = &camera->buffers[buffer.index];
	const size_t used = buffer.bytesused < mapped->length ? buffer.bytesused : mapped->length;
	*got = (buffer.flags & V4L2_BUF_FLAG_ERROR) == 0 &&
	       lb_convert_camera_frame(&camera->layout, dd_view_u8_make(mapped->start, used), camera->width, camera->height,
	                               frame);

	/* The buffer goes back to the camera whatever became of its frame. */
	if (retry_ioctl(camera->fd, VIDIOC_QBUF, &buffer) == -1)
	{
		*got = false;
		return describe_failure(error, errno);
	}
	return DD_OK;
}

bool lb_clip_writer_available(void)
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
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("Linux has no system H.264 encoder to record a clip with"));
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
		return dd_fail(error, DD_UNSUPPORTED,
		               dd_string_cstr("Linux has no system H.264 decoder to replay a recorded clip with"));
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

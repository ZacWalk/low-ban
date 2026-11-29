// Linux's capture backend: the first V4L2 capture device, streamed through memory-mapped buffers
// as YUYV or NV12 and converted by hand. Linux ships no H.264 codec, so clips are neither recorded
// nor replayed from MP4; YUV4MPEG2 replay and stills are capture.cpp's.
#include "capture.h"
#include "capture-backend.h"

#include <algorithm>
#include <cerrno>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace
{
	// Video nodes are numbered from zero; one past these is not looked for.
	constexpr int video_nodes = 64;

	// How long a read waits for a frame before handing back to its caller, which may be stopping.
	constexpr int frame_wait_ms = 500;

	constexpr uint32_t camera_buffers = 4;

	// Larger than any camera: a driver claiming more is not believed.
	constexpr uint32_t largest_frame_side = 8192;

	int retry_ioctl(const int fd, const unsigned long request, void* argument)
	{
		int result = 0;
		do result = ioctl(fd, request, argument);
		while (result == -1 && errno == EINTR);
		return result;
	}

	std::string fourcc_name(const uint32_t fourcc)
	{
		std::string name;
		for (int shift = 0; shift < 32; shift += 8)
		{
			const auto c = static_cast<char>((fourcc >> shift) & 0xff);
			name.push_back(c < 32 || c > 126 ? '?' : c);
		}
		return name;
	}

	std::string with_reason(const char* what, const int code)
	{
		return std::string(what) + " (" + std::generic_category().message(code) + ")";
	}

	// A camera's failure in the words Windows' capture uses for it.
	std::string describe_failure(const int code)
	{
		if (code == EBUSY) return "the camera is in use by another application";
		if (code == ENODEV) return "the camera was disconnected";
		return with_reason("the camera stopped delivering frames", code);
	}

	struct mapped_buffer
	{
		void* start = MAP_FAILED;
		size_t length = 0;
	};
}

bool is_mta_thread()
{
	return true;
}

// Linux has no media framework to start.
media_foundation::media_foundation() = default;

media_foundation::~media_foundation() = default;

struct webcam::impl
{
	int fd = -1;
	std::vector<mapped_buffer> buffers;
	bool streaming = false;
	camera_layout layout;
	int width = 0;
	int height = 0;

	impl() = default;
	impl(const impl&) = delete;
	impl& operator=(const impl&) = delete;

	~impl()
	{
		if (streaming)
		{
			v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
			retry_ioctl(fd, VIDIOC_STREAMOFF, &type);
		}
		for (const mapped_buffer& buffer : buffers) munmap(buffer.start, buffer.length);
		if (fd >= 0) ::close(fd);
	}

	bool open_first_camera(std::string& error);
	bool choose_format(std::string& error);
	bool start_streaming(std::string& error);
};

// The first video node that captures video and streams it, as Windows takes the first camera that
// activates.
bool webcam::impl::open_first_camera(std::string& error)
{
	int refused = 0;
	for (int n = 0; n < video_nodes; ++n)
	{
		const std::string node = "/dev/video" + std::to_string(n);
		const int candidate = ::open(node.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
		if (candidate < 0)
		{
			if (errno != ENOENT && refused == 0) refused = errno;
			continue;
		}

		v4l2_capability capability = {};
		if (retry_ioctl(candidate, VIDIOC_QUERYCAP, &capability) == 0)
		{
			const uint32_t caps = (capability.capabilities & V4L2_CAP_DEVICE_CAPS) != 0 ? capability.device_caps
			                                                                            : capability.capabilities;
			if ((caps & V4L2_CAP_VIDEO_CAPTURE) != 0 && (caps & V4L2_CAP_STREAMING) != 0)
			{
				fd = candidate;
				return true;
			}
		}
		::close(candidate);
	}

	if (refused == EBUSY) error = describe_failure(EBUSY);
	else if (refused != 0) error = with_reason("no camera could be opened", refused);
	else error = "no camera was found";
	return false;
}

// YUYV, which Windows asks for too, else NV12, at the size the driver has nearest the one wanted.
bool webcam::impl::choose_format(std::string& error)
{
	std::vector<uint32_t> offered;
	v4l2_fmtdesc description = {};
	description.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	while (offered.size() < 64 && retry_ioctl(fd, VIDIOC_ENUM_FMT, &description) == 0)
	{
		offered.push_back(description.pixelformat);
		++description.index;
	}

	uint32_t chosen = 0;
	for (const uint32_t wanted : {static_cast<uint32_t>(V4L2_PIX_FMT_YUYV), static_cast<uint32_t>(V4L2_PIX_FMT_NV12)})
	{
		if (std::find(offered.begin(), offered.end(), wanted) == offered.end()) continue;
		chosen = wanted;
		break;
	}
	if (chosen == 0)
	{
		std::string names;
		for (const uint32_t format : offered) names += (names.empty() ? "" : ", ") + fourcc_name(format);
		error = "the camera offers neither YUYV nor NV12 video";
		if (!names.empty()) error += " (only " + names + ")";
		return false;
	}

	v4l2_format format = {};
	format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	format.fmt.pix.width = static_cast<uint32_t>(width);
	format.fmt.pix.height = static_cast<uint32_t>(height);
	format.fmt.pix.pixelformat = chosen;
	format.fmt.pix.field = V4L2_FIELD_NONE;
	if (retry_ioctl(fd, VIDIOC_S_FMT, &format) == -1)
	{
		const int code = errno;
		error = code == EBUSY ? describe_failure(code) : with_reason("the camera would not take a video format", code);
		return false;
	}

	// Everything downstream unpacks the frame by hand, so a silent substitution would show as
	// noise rather than as a failure.
	if (format.fmt.pix.pixelformat != chosen)
	{
		error = "camera delivered " + fourcc_name(format.fmt.pix.pixelformat) + " instead of " + fourcc_name(chosen);
		return false;
	}

	const bool yuyv = chosen == V4L2_PIX_FMT_YUYV;
	const uint32_t columns = format.fmt.pix.width;
	const uint32_t rows = format.fmt.pix.height;
	const uint32_t packed = yuyv ? columns * 2 : columns;
	const uint32_t stride = format.fmt.pix.bytesperline != 0 ? format.fmt.pix.bytesperline : packed;
	if (columns < 2 || rows < 2 || columns > largest_frame_side || rows > largest_frame_side || columns % 2 != 0 ||
	    (!yuyv && rows % 2 != 0) || stride < packed || stride > largest_frame_side * 4)
	{
		error = "the camera chose a frame layout that cannot be converted";
		return false;
	}
	layout.pixels = yuyv ? camera_pixels::yuyv : camera_pixels::nv12;
	layout.width = static_cast<int>(columns);
	layout.height = static_cast<int>(rows);
	layout.stride = static_cast<int>(stride);
	return true;
}

// The camera's own buffers, mapped into this process and queued for it to fill.
bool webcam::impl::start_streaming(std::string& error)
{
	v4l2_requestbuffers request = {};
	request.count = camera_buffers;
	request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	request.memory = V4L2_MEMORY_MMAP;
	if (retry_ioctl(fd, VIDIOC_REQBUFS, &request) == -1)
	{
		const int code = errno;
		error = code == EBUSY ? describe_failure(code) : with_reason("the camera would not share its buffers", code);
		return false;
	}
	if (request.count < 2)
	{
		error = "the camera shares too few buffers to stream";
		return false;
	}

	for (uint32_t index = 0; index < request.count; ++index)
	{
		v4l2_buffer buffer = {};
		buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
		buffer.memory = V4L2_MEMORY_MMAP;
		buffer.index = index;
		if (retry_ioctl(fd, VIDIOC_QUERYBUF, &buffer) == -1)
		{
			error = with_reason("the camera would not describe a buffer", errno);
			return false;
		}

		mapped_buffer mapped;
		mapped.length = buffer.length;
		mapped.start = mmap(nullptr, buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buffer.m.offset);
		if (mapped.start == MAP_FAILED)
		{
			error = with_reason("could not map a camera buffer", errno);
			return false;
		}
		buffers.push_back(mapped);

		if (retry_ioctl(fd, VIDIOC_QBUF, &buffer) == -1)
		{
			error = with_reason("the camera would not take back a buffer", errno);
			return false;
		}
	}

	v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	if (retry_ioctl(fd, VIDIOC_STREAMON, &type) == -1)
	{
		const int code = errno;
		error = code == EBUSY ? describe_failure(code) : with_reason("the camera would not start", code);
		return false;
	}
	streaming = true;
	return true;
}

webcam::~webcam()
{
	close();
}

bool webcam::is_open() const
{
	return state != nullptr && state->streaming;
}

bool webcam::open(const int width, const int height, std::string& error)
{
	close();
	if (width <= 0 || height <= 0 || width % 2 != 0)
	{
		error = "a camera is read at an even width";
		return false;
	}

	auto owned = std::make_unique<impl>();
	owned->width = width;
	owned->height = height;
	if (!owned->open_first_camera(error) || !owned->choose_format(error) || !owned->start_streaming(error))
		return false;

	state = owned.release();
	return true;
}

void webcam::close()
{
	delete state;
	state = nullptr;
}

bool webcam::read(video_frame& frame, std::string& error)
{
	if (!is_open()) return false;

	// A bounded wait, so a capture thread asked to stop is never stuck behind a camera that stalled.
	pollfd waiting = {state->fd, POLLIN, 0};
	const int ready = poll(&waiting, 1, frame_wait_ms);
	if (ready == 0 || (ready < 0 && errno == EINTR)) return false;
	if (ready < 0)
	{
		error = describe_failure(errno);
		return false;
	}

	v4l2_buffer buffer = {};
	buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
	buffer.memory = V4L2_MEMORY_MMAP;
	if (retry_ioctl(state->fd, VIDIOC_DQBUF, &buffer) == -1)
	{
		if (errno == EAGAIN) return false;
		error = describe_failure(errno);
		return false;
	}
	if (buffer.index >= state->buffers.size())
	{
		error = "the camera returned a buffer it never shared";
		return false;
	}

	const mapped_buffer& mapped = state->buffers[buffer.index];
	const size_t used = std::min<size_t>(buffer.bytesused, mapped.length);
	const bool converted = (buffer.flags & V4L2_BUF_FLAG_ERROR) == 0 &&
	                       convert_camera_frame(state->layout, static_cast<const uint8_t*>(mapped.start), used,
	                                            state->width, state->height, frame);

	// The buffer goes back to the camera whatever became of its frame.
	if (retry_ioctl(state->fd, VIDIOC_QBUF, &buffer) == -1)
	{
		error = describe_failure(errno);
		return false;
	}
	return converted;
}

clip_writer::~clip_writer() = default;

bool clip_writer::available()
{
	return false;
}

bool clip_writer::is_open() const
{
	return state != nullptr;
}

int clip_writer::frames() const
{
	return 0;
}

bool clip_writer::open(const std::filesystem::path&, const int, const int, const int, std::string& error)
{
	error = "Linux has no system H.264 encoder to record a clip with";
	return false;
}

bool clip_writer::write(const video_frame&, std::string& error)
{
	error = "no clip is open";
	return false;
}

bool clip_writer::close(std::string&)
{
	return true;
}

struct clip_reader::impl
{
	y4m_stream y4m;
};

clip_reader::~clip_reader()
{
	close();
}

void clip_reader::close()
{
	delete state;
	state = nullptr;
}

bool clip_reader::open(const std::filesystem::path& path, const int width, const int height, std::string& error)
{
	close();
	if (width <= 0 || height <= 0 || width % 2 != 0)
	{
		error = "a clip is replayed at an even width";
		return false;
	}
	if (!is_y4m(path))
	{
		error = "Linux has no system H.264 decoder to replay a recorded clip with";
		return false;
	}

	auto owned = std::make_unique<impl>();
	if (!owned->y4m.open(path, width, height, error)) return false;
	state = owned.release();
	return true;
}

bool clip_reader::read(video_frame& frame, double& seconds, std::string& error)
{
	if (state == nullptr)
	{
		error = "no clip is open";
		return false;
	}
	return state->y4m.read(frame, seconds, error);
}

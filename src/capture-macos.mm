// macOS capture backend: the first AVFoundation camera, streamed as 4:2:2 YUYV or 4:2:0 NV12
// and converted by hand. YUV4MPEG2 replay and stills are capture.cpp's.

#include "capture.h"
#include "capture-backend.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace
{
	constexpr int frame_wait_ms = 500;

	struct frame_mailbox
	{
		std::mutex mutex;
		std::condition_variable ready;
		camera_layout layout;
		std::vector<uint8_t> bytes;
		uint64_t sequence = 0;
		bool stopped = false;
	};
}

@interface LowBanCaptureDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) frame_mailbox* mailbox;
@end

@implementation LowBanCaptureDelegate

- (void)captureOutput:(AVCaptureOutput*)output
	didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
		   fromConnection:(AVCaptureConnection*)connection
{
	(void)output;
	(void)connection;
	frame_mailbox* box = self.mailbox;
	if (!box) return;

	const CVImageBufferRef image = CMSampleBufferGetImageBuffer(sampleBuffer);
	if (!image) return;

	if (CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return;

	const OSType fmt = CVPixelBufferGetPixelFormatType(image);
	const int w = static_cast<int>(CVPixelBufferGetWidth(image));
	const int h = static_cast<int>(CVPixelBufferGetHeight(image));

	camera_layout layout;
	layout.width = w;
	layout.height = h;
	std::vector<uint8_t> copy;

	if (fmt == kCVPixelFormatType_422YpCbCr8_yuvs)
	{
		layout.pixels = camera_pixels::yuyv;
		layout.stride = static_cast<int>(CVPixelBufferGetBytesPerRow(image));
		const auto* src = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(image));
		if (src && layout.stride > 0 && h > 0)
		{
			const size_t total = static_cast<size_t>(layout.stride) * static_cast<size_t>(h);
			copy.assign(src, src + total);
		}
	}
	else if (fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
	         fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
	{
		layout.pixels = camera_pixels::nv12;
		const size_t y_stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0);
		const size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(image, 1);
		const auto* y_src = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(image, 0));
		const auto* uv_src = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(image, 1));
		if (y_src && uv_src && y_stride > 0 && h > 0)
		{
			layout.stride = static_cast<int>(y_stride);
			const size_t uv_rows = static_cast<size_t>((h + 1) / 2);
			copy.resize(y_stride * static_cast<size_t>(h) + y_stride * uv_rows);
			std::memcpy(copy.data(), y_src, y_stride * static_cast<size_t>(h));
			const size_t row_bytes = std::min(y_stride, uv_stride);
			uint8_t* dst_uv = copy.data() + y_stride * static_cast<size_t>(h);
			for (size_t r = 0; r < uv_rows; ++r)
			{
				std::memcpy(dst_uv + r * y_stride, uv_src + r * uv_stride, row_bytes);
			}
		}
	}

	CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);

	if (copy.empty()) return;
	{
		std::lock_guard lock(box->mutex);
		box->layout = layout;
		box->bytes = std::move(copy);
		++box->sequence;
	}
	box->ready.notify_one();
}

@end

bool is_mta_thread()
{
	return true;
}

media_foundation::media_foundation() = default;
media_foundation::~media_foundation() = default;

struct webcam::impl
{
	AVCaptureSession* session = nil;
	LowBanCaptureDelegate* delegate = nil;
	dispatch_queue_t queue = nullptr;
	std::shared_ptr<frame_mailbox> mailbox = std::make_shared<frame_mailbox>();
	uint64_t last_sequence = 0;
	int width = 0;
	int height = 0;
	bool streaming = false;

	~impl()
	{
		if (mailbox)
		{
			std::lock_guard lock(mailbox->mutex);
			mailbox->stopped = true;
			mailbox->ready.notify_all();
		}
		if (delegate) delegate.mailbox = nullptr;
		if (session)
		{
			[session stopRunning];
			session = nil;
		}
		delegate = nil;
		queue = nullptr;
	}
};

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

	@autoreleasepool
	{
		AVCaptureDevice* device = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];
		if (!device)
		{
			error = "no camera was found";
			return false;
		}

		NSError* ns_err = nil;
		AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&ns_err];
		if (!input)
		{
			error = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
			               : "the camera could not be opened";
			return false;
		}

		auto owned = std::make_unique<impl>();
		owned->width = width;
		owned->height = height;
		owned->session = [[AVCaptureSession alloc] init];
		if ([owned->session canSetSessionPreset:AVCaptureSessionPreset640x480])
			owned->session.sessionPreset = AVCaptureSessionPreset640x480;

		if (![owned->session canAddInput:input])
		{
			error = "the camera input could not be attached to the capture session";
			return false;
		}
		[owned->session addInput:input];

		AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
		output.alwaysDiscardsLateVideoFrames = YES;
		output.videoSettings = @{
			(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_422YpCbCr8_yuvs)
		};

		owned->delegate = [[LowBanCaptureDelegate alloc] init];
		owned->delegate.mailbox = owned->mailbox.get();
		owned->queue = dispatch_queue_create("low-ban.capture", DISPATCH_QUEUE_SERIAL);
		[output setSampleBufferDelegate:owned->delegate queue:owned->queue];

		if (![owned->session canAddOutput:output])
		{
			error = "the capture output could not be attached to the session";
			return false;
		}
		[owned->session addOutput:output];
		[owned->session startRunning];
		owned->streaming = [owned->session isRunning];
		if (!owned->streaming)
		{
			error = "the camera did not start streaming";
			return false;
		}
		state = owned.release();
		return true;
	}
}

void webcam::close()
{
	delete state;
	state = nullptr;
}

bool webcam::read(video_frame& frame, std::string& error)
{
	(void)error;
	if (!is_open()) return false;

	camera_layout layout;
	std::vector<uint8_t> bytes;
	{
		std::unique_lock lock(state->mailbox->mutex);
		const bool got = state->mailbox->ready.wait_for(
			lock, std::chrono::milliseconds(frame_wait_ms),
			[&] { return state->mailbox->stopped || state->mailbox->sequence != state->last_sequence; });
		if (!got || state->mailbox->stopped) return false;
		state->last_sequence = state->mailbox->sequence;
		layout = state->mailbox->layout;
		bytes = state->mailbox->bytes;
	}

	return convert_camera_frame(layout, bytes.data(), bytes.size(), state->width, state->height, frame);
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
	error = "macOS clip recording is not implemented yet";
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
		error = "macOS clip replay currently opens YUV4MPEG2 (.y4m) streams only";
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

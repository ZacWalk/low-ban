/* macOS's capture backend: the default AVFoundation camera, streamed as 4:2:2 YUYV or 4:2:0 NV12 and converted by
   hand. macOS ships no H.264 codec low-ban drives, so clips are neither recorded nor replayed from MP4; YUV4MPEG2
   replay and stills are capture.c's. It is fenced Objective-C, under ARC, as libdesktop's AppKit calls are:
   AVFoundation has no C interface. It holds its objects as retained Core Foundation references, since its state is
   the application's allocator's memory, which ARC does not manage. */
#include "capture_internal.h"

#include "libdesktop/sys/sync.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include <string.h>

enum
{
	frame_wait_ms = 500
};

struct lb_webcam
{
	const dd_allocator* alloc;
	CFTypeRef session;  /* AVCaptureSession */
	CFTypeRef delegate; /* LowBanCaptureDelegate */
	CFTypeRef queue;    /* dispatch_queue_t */
	int32_t width;
	int32_t height;
	bool streaming;

	/* What the delegate hands over, under the mutex: the newest frame's layout and bytes. */
	sys_mutex mutex;
	sys_event ready;
	lb_camera_layout layout;
	lb_bytes bytes;
	uint64_t sequence;
	bool stopped;

	/* The read side's copy, and the last sequence it took. */
	lb_bytes reading;
	uint64_t last_sequence;
};

@interface LowBanCaptureDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) lb_webcam* mailbox;
@end

@implementation LowBanCaptureDelegate

- (void)captureOutput:(AVCaptureOutput*)output
	didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
		   fromConnection:(AVCaptureConnection*)connection
{
	(void)output;
	(void)connection;
	lb_webcam* box = self.mailbox;
	if (box == NULL)
	{
		return;
	}

	const CVImageBufferRef image = CMSampleBufferGetImageBuffer(sampleBuffer);
	if (image == NULL)
	{
		return;
	}
	if (CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess)
	{
		return;
	}

	const OSType format = CVPixelBufferGetPixelFormatType(image);
	const int32_t h = (int32_t)CVPixelBufferGetHeight(image);
	lb_camera_layout layout;
	layout.pixels = LB_CAMERA_YUYV;
	layout.width = (int32_t)CVPixelBufferGetWidth(image);
	layout.height = h;
	layout.stride = 0;
	bool copied = false;

	sys_mutex_lock_exclusive(&box->mutex);
	if (format == kCVPixelFormatType_422YpCbCr8_yuvs)
	{
		const uint8_t* source = CVPixelBufferGetBaseAddress(image);
		layout.stride = (int32_t)CVPixelBufferGetBytesPerRow(image);
		if (source != NULL && layout.stride > 0 && h > 0)
		{
			const size_t total = (size_t)layout.stride * (size_t)h;
			copied = lb_bytes_assign(&box->bytes, dd_view_u8_make(source, total));
		}
	}
	else if (format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
	         format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
	{
		const size_t y_stride = CVPixelBufferGetBytesPerRowOfPlane(image, 0);
		const size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(image, 1);
		const uint8_t* y_source = CVPixelBufferGetBaseAddressOfPlane(image, 0);
		const uint8_t* uv_source = CVPixelBufferGetBaseAddressOfPlane(image, 1);
		layout.pixels = LB_CAMERA_NV12;
		if (y_source != NULL && uv_source != NULL && y_stride > 0 && h > 0)
		{
			const size_t uv_rows = (size_t)((h + 1) / 2);
			const size_t luma_bytes = y_stride * (size_t)h;
			const size_t row_bytes = y_stride < uv_stride ? y_stride : uv_stride;
			layout.stride = (int32_t)y_stride;
			copied = lb_bytes_resize(&box->bytes, luma_bytes + y_stride * uv_rows);
			if (copied)
			{
				memcpy(box->bytes.p, y_source, luma_bytes);
				for (size_t r = 0; r < uv_rows; ++r)
				{
					memcpy(box->bytes.p + luma_bytes + r * y_stride, uv_source + r * uv_stride, row_bytes);
				}
			}
		}
	}
	if (copied)
	{
		box->layout = layout;
		++box->sequence;
	}
	sys_mutex_unlock_exclusive(&box->mutex);

	CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
	if (copied)
	{
		sys_event_set(&box->ready);
	}
}

@end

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

bool lb_media_start(void)
{
	return true;
}

void lb_media_stop(bool started)
{
	(void)started;
}

static dd_status open_camera(lb_webcam* camera, dd_error* error)
{
	@autoreleasepool
	{
		AVCaptureDevice* device = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];
		if (device == nil)
		{
			return dd_fail(error, DD_NOT_FOUND, dd_string_cstr("no camera was found"));
		}

		NSError* failure = nil;
		AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:device error:&failure];
		if (input == nil)
		{
			return dd_fail(error, DD_IO,
			               dd_string_cstr(failure != nil ? [[failure localizedDescription] UTF8String]
			                                             : "the camera could not be opened"));
		}

		AVCaptureSession* session = [[AVCaptureSession alloc] init];
		camera->session = CFBridgingRetain(session);
		if ([session canSetSessionPreset:AVCaptureSessionPreset640x480])
		{
			session.sessionPreset = AVCaptureSessionPreset640x480;
		}
		if (![session canAddInput:input])
		{
			return dd_fail(error, DD_UNSUPPORTED,
			               dd_string_cstr("the camera input could not be attached to the capture session"));
		}
		[session addInput:input];

		AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
		output.alwaysDiscardsLateVideoFrames = YES;
		output.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_422YpCbCr8_yuvs)};

		LowBanCaptureDelegate* delegate = [[LowBanCaptureDelegate alloc] init];
		delegate.mailbox = camera;
		camera->delegate = CFBridgingRetain(delegate);
		dispatch_queue_t queue = dispatch_queue_create("low-ban.capture", DISPATCH_QUEUE_SERIAL);
		camera->queue = CFBridgingRetain(queue);
		[output setSampleBufferDelegate:delegate queue:queue];

		if (![session canAddOutput:output])
		{
			return dd_fail(error, DD_UNSUPPORTED,
			               dd_string_cstr("the capture output could not be attached to the session"));
		}
		[session addOutput:output];
		[session startRunning];
		camera->streaming = [session isRunning];
		if (!camera->streaming)
		{
			return dd_fail(error, DD_IO, dd_string_cstr("the camera did not start streaming"));
		}
		return DD_OK;
	}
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
	camera->width = width;
	camera->height = height;
	lb_bytes_init(&camera->bytes, alloc);
	lb_bytes_init(&camera->reading, alloc);
	dd_status status = sys_event_init(&camera->ready, false, false, error);
	if (status == DD_OK)
	{
		status = open_camera(camera, error);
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
	@autoreleasepool
	{
		if (camera->session != NULL)
		{
			AVCaptureSession* session = CFBridgingRelease(camera->session);
			[session stopRunning];
			camera->session = NULL;
		}
		if (camera->delegate != NULL)
		{
			LowBanCaptureDelegate* delegate = CFBridgingRelease(camera->delegate);
			camera->delegate = NULL;
			/* A frame already on the queue finishes before the mailbox goes. */
			if (camera->queue != NULL)
			{
				dispatch_queue_t queue = (__bridge dispatch_queue_t)camera->queue;
				dispatch_sync(queue, ^{
					delegate.mailbox = NULL;
				});
			}
			else
			{
				delegate.mailbox = NULL;
			}
		}
		if (camera->queue != NULL)
		{
			CFBridgingRelease(camera->queue);
			camera->queue = NULL;
		}
	}
	sys_mutex_lock_exclusive(&camera->mutex);
	camera->stopped = true;
	sys_mutex_unlock_exclusive(&camera->mutex);
	sys_event_destroy(&camera->ready);
	lb_bytes_free(&camera->bytes);
	lb_bytes_free(&camera->reading);
	dd_free(camera->alloc, camera, sizeof *camera);
}

dd_status lb_webcam_read(lb_webcam* camera, lb_frame* frame, bool* got, dd_error* error)
{
	(void)error;
	*got = false;
	if (camera == NULL || !camera->streaming)
	{
		return DD_OK;
	}

	lb_camera_layout layout;
	bool fresh = false;
	sys_mutex_lock_exclusive(&camera->mutex);
	fresh = !camera->stopped && camera->sequence != camera->last_sequence;
	sys_mutex_unlock_exclusive(&camera->mutex);
	if (!fresh && sys_event_wait(&camera->ready, frame_wait_ms) != DD_OK)
	{
		return DD_OK;
	}

	sys_mutex_lock_exclusive(&camera->mutex);
	fresh = !camera->stopped && camera->sequence != camera->last_sequence;
	if (fresh)
	{
		camera->last_sequence = camera->sequence;
		layout = camera->layout;
		fresh = lb_bytes_assign(&camera->reading, lb_bytes_view(&camera->bytes));
	}
	sys_mutex_unlock_exclusive(&camera->mutex);
	if (!fresh)
	{
		return DD_OK;
	}
	*got = lb_convert_camera_frame(&layout, lb_bytes_view(&camera->reading), camera->width, camera->height, frame);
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
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("macOS clip recording is not implemented yet"));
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
		               dd_string_cstr("macOS clip replay currently opens YUV4MPEG2 (.y4m) streams only"));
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

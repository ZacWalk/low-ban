/* Windows' capture backend: Media Foundation's source reader for the camera and for recorded clips, and its sink writer
   to record them, through their C interfaces. YUV4MPEG2 replay and stills are capture.c's. It is fenced: it calls COM
   and Media Foundation. */
#define COBJMACROS
#include "capture_internal.h"

#include <windows.h>
#include <objbase.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "baseline.h"

/* The selector is declared as a signed enum but the API takes a DWORD. */
static const DWORD first_video_stream = (DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM;
static const DWORD all_streams = (DWORD)MF_SOURCE_READER_ALL_STREAMS;

/* IMFMediaSource's interface, defined here so the build links no library for it. */
static const IID media_source_iid = {0x279a808d, 0xaec7, 0x40c8, {0x9c, 0x6b, 0xa6, 0xb4, 0x92, 0xc7, 0x8a, 0x66}};

enum
{
	/* High enough that a clip is a faithful source for both wires: about 0.9 bits per pixel at 640x480 and 15 frames
	   a second. */
	clip_bits_per_second = 4000000,
	/* codecapi.h's eAVEncH264VProfile_High. */
	profile_high = 100,
	/* The longest path a clip is given, in UTF-16 units. */
	longest_path = 1024
};

static void release(IUnknown* object)
{
	if (object != NULL)
	{
		IUnknown_Release(object);
	}
}

static UINT64 pack_pair(UINT32 high, UINT32 low)
{
	return ((UINT64)high << 32) | low;
}

static void unpack_pair(UINT64 packed, UINT32* high, UINT32* low)
{
	*high = (UINT32)(packed >> 32);
	*low = (UINT32)packed;
}

static dd_status failure(dd_error* error, const char* what, HRESULT hr)
{
	char text[192];
	snprintf(text, sizeof text, "%s (0x%08" PRIX32 ")", what, (uint32_t)hr);
	return dd_fail(error, DD_IO, dd_string_cstr(text));
}

/* A UTF-8 path as the wide string Media Foundation's URL calls take; false when it does not fit. */
static bool wide_path(dd_string path, WCHAR* out, int32_t capacity)
{
	if (path.len == 0 || path.len > (size_t)INT32_MAX)
	{
		return false;
	}
	const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, (const char*)path.p, (int)path.len, out,
	                                  capacity - 1);
	if (n <= 0)
	{
		return false;
	}
	out[n] = L'\0';
	return true;
}

dd_status lb_media_thread_enter(bool* entered, dd_error* error)
{
	const HRESULT hr = CoInitializeEx(NULL, COINIT_MULTITHREADED);
	*entered = SUCCEEDED(hr);
	if (SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE)
	{
		return DD_OK;
	}
	return failure(error, "COM could not be initialised on this thread", hr);
}

void lb_media_thread_leave(void)
{
	CoUninitialize();
}

bool lb_is_mta_thread(void)
{
	APTTYPE type = APTTYPE_CURRENT;
	APTTYPEQUALIFIER qualifier = APTTYPEQUALIFIER_NONE;
	return SUCCEEDED(CoGetApartmentType(&type, &qualifier)) && type == APTTYPE_MTA;
}

bool lb_media_start(void)
{
	return SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_FULL));
}

void lb_media_stop(bool started)
{
	if (started)
	{
		MFShutdown();
	}
}

struct lb_webcam
{
	const dd_allocator* alloc;
	IMFMediaSource* source;
	IMFSourceReader* reader;
	/* The size and format asked for, which every frame is delivered at, and the camera's own as it last reported. */
	int32_t width;
	int32_t height;
	UINT32 frame_width;
	UINT32 frame_height;
	INT32 frame_stride;
	GUID subtype;
	/* Set when the camera says its media type changed; the next read asks for the new format before it decodes. */
	bool format_stale;
};

/* Asks the camera for its current format: its size, its pixel format and its stride. A query that fails is the error
   that says which, rather than a decode with the format from before. */
static dd_status refresh_format(lb_webcam* camera, dd_error* error)
{
	IMFMediaType* type = NULL;
	UINT64 size = 0;
	UINT32 width = 0;
	UINT32 height = 0;
	UINT32 stride = 0;
	GUID subtype = GUID_NULL;
	HRESULT hr = IMFSourceReader_GetCurrentMediaType(camera->reader, first_video_stream, &type);
	if (FAILED(hr))
	{
		return failure(error, "the camera's video format could not be read", hr);
	}
	hr = IMFMediaType_GetUINT64(type, &MF_MT_FRAME_SIZE, &size);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_GetGUID(type, &MF_MT_SUBTYPE, &subtype);
	}
	if (FAILED(hr))
	{
		release((IUnknown*)type);
		return failure(error, "the camera's frame size or pixel format could not be read", hr);
	}
	unpack_pair(size, &width, &height);
	if (width == 0 || height == 0)
	{
		release((IUnknown*)type);
		return dd_fail(error, DD_MALFORMED, dd_string_cstr("the camera reported no frame size"));
	}
	camera->frame_width = width;
	camera->frame_height = height;
	camera->subtype = subtype;
	camera->frame_stride = SUCCEEDED(IMFMediaType_GetUINT32(type, &MF_MT_DEFAULT_STRIDE, &stride))
	                           ? (INT32)stride
	                           : (INT32)camera->frame_width * 2; /* packed YUY2 */
	release((IUnknown*)type);
	return DD_OK;
}

/* The subtype GUID's first four bytes are the FOURCC for the packed video formats. */
static void format_name(const GUID* subtype, char* name)
{
	memcpy(name, &subtype->Data1, 4);
	for (size_t i = 0; i < 4; ++i)
	{
		if (name[i] < 32 || name[i] > 126)
		{
			name[i] = '?';
		}
	}
	name[4] = '\0';
}

/* Everything downstream unpacks YUY2 by hand, so a camera delivering anything else fails with that said: a silent
   substitution would show as noise rather than as a failure. */
static dd_status require_yuy2(const lb_webcam* camera, dd_error* error)
{
	char name[5];
	char text[96];
	if (IsEqualGUID(&camera->subtype, &MFVideoFormat_YUY2))
	{
		return DD_OK;
	}
	format_name(&camera->subtype, name);
	snprintf(text, sizeof text, "camera delivered %s instead of YUY2", name);
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(text));
}

static dd_status read_failure(dd_error* error, HRESULT hr)
{
	char text[96];
	const char* what = "the camera stopped delivering frames";
	if (hr == MF_E_HW_MFT_FAILED_START_STREAMING || hr == MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED)
	{
		what = "the camera is in use by another application";
	}
	else if (hr == MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED)
	{
		what = "the camera was disconnected";
	}
	snprintf(text, sizeof text, "%s (0x%08" PRIX32 ")", what, (uint32_t)hr);
	return dd_fail(error, DD_IO, dd_string_cstr(text));
}

static IMFMediaSource* activate_first_camera(void)
{
	IMFAttributes* attributes = NULL;
	IMFActivate** devices = NULL;
	UINT32 count = 0;
	IMFMediaSource* source = NULL;
	if (FAILED(MFCreateAttributes(&attributes, 1)))
	{
		return NULL;
	}
	if (SUCCEEDED(IMFAttributes_SetGUID(attributes, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
	                                    &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)) &&
	    SUCCEEDED(MFEnumDeviceSources(attributes, &devices, &count)))
	{
		for (UINT32 i = 0; i < count; ++i)
		{
			if (source == NULL && FAILED(IMFActivate_ActivateObject(devices[i], &media_source_iid, (void**)&source)))
			{
				source = NULL;
			}
			IMFActivate_Release(devices[i]);
		}
		CoTaskMemFree(devices);
	}
	release((IUnknown*)attributes);
	return source;
}

static dd_status open_camera(lb_webcam* camera, int32_t width, int32_t height, dd_error* error)
{
	IMFAttributes* attributes = NULL;
	IMFMediaType* type = NULL;
	camera->width = width;
	camera->height = height;
	camera->source = activate_first_camera();
	if (camera->source == NULL)
	{
		return dd_fail(error, DD_NOT_FOUND, dd_string_cstr("no camera was found"));
	}

	if (FAILED(MFCreateAttributes(&attributes, 1)) ||
	    FAILED(IMFAttributes_SetUINT32(attributes, &MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE)))
	{
		release((IUnknown*)attributes);
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("could not configure the source reader"));
	}
	const HRESULT made = MFCreateSourceReaderFromMediaSource(camera->source, attributes, &camera->reader);
	release((IUnknown*)attributes);
	if (FAILED(made))
	{
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("could not create a source reader for the camera"));
	}

	if (FAILED(MFCreateMediaType(&type)))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("could not describe the wanted video format"));
	}
	IMFMediaType_SetGUID(type, &MF_MT_MAJOR_TYPE, &MFMediaType_Video);
	IMFMediaType_SetGUID(type, &MF_MT_SUBTYPE, &MFVideoFormat_YUY2);
	IMFMediaType_SetUINT64(type, &MF_MT_FRAME_SIZE, pack_pair((UINT32)width, (UINT32)height));
	const HRESULT set = IMFSourceReader_SetCurrentMediaType(camera->reader, first_video_stream, NULL, type);
	release((IUnknown*)type);
	if (FAILED(set))
	{
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the camera would not provide YUY2 video"));
	}

	const dd_status format = refresh_format(camera, error);
	return format != DD_OK ? format : require_yuy2(camera, error);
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
	const dd_status status = open_camera(camera, width, height, error);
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
	release((IUnknown*)camera->reader);
	if (camera->source != NULL)
	{
		IMFMediaSource_Shutdown(camera->source);
		IMFMediaSource_Release(camera->source);
	}
	dd_free(camera->alloc, camera, sizeof *camera);
}

dd_status lb_webcam_read(lb_webcam* camera, lb_frame* frame, bool* got, dd_error* error)
{
	DWORD stream_index = 0;
	DWORD flags = 0;
	LONGLONG timestamp = 0;
	IMFSample* sample = NULL;
	IMFMediaBuffer* buffer = NULL;
	BYTE* bytes = NULL;
	DWORD length = 0;
	*got = false;

	/* A failed read, an error flag or the end of the stream all mean the reader is finished; retrying would only spin
	   on the same failure with nothing on screen to say why. */
	const HRESULT hr = IMFSourceReader_ReadSample(camera->reader, first_video_stream, 0, &stream_index, &flags,
	                                              &timestamp, &sample);
	if (FAILED(hr))
	{
		return read_failure(error, hr);
	}
	if ((flags & MF_SOURCE_READERF_ERROR) != 0)
	{
		release((IUnknown*)sample);
		return dd_fail(error, DD_IO, dd_string_cstr("the camera reported a stream error"));
	}
	if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0)
	{
		release((IUnknown*)sample);
		return dd_fail(error, DD_IO, dd_string_cstr("the camera stream ended"));
	}
	if ((flags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED | MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED)) != 0)
	{
		camera->format_stale = true;
	}
	if (camera->format_stale)
	{
		const dd_status format = refresh_format(camera, error);
		const dd_status wanted = format != DD_OK ? format : require_yuy2(camera, error);
		if (wanted != DD_OK)
		{
			release((IUnknown*)sample);
			return wanted;
		}
		camera->format_stale = false;
	}
	if (sample == NULL)
	{
		return DD_OK;
	}

	if (SUCCEEDED(IMFSample_ConvertToContiguousBuffer(sample, &buffer)))
	{
		if (SUCCEEDED(IMFMediaBuffer_Lock(buffer, &bytes, NULL, &length)))
		{
			const lb_camera_layout layout = {LB_CAMERA_YUYV, (int32_t)camera->frame_width,
			                                 (int32_t)camera->frame_height, camera->frame_stride};
			*got = lb_convert_camera_frame(&layout, dd_view_u8_make(bytes, length), camera->width, camera->height,
			                               frame);
			IMFMediaBuffer_Unlock(buffer);
		}
		IMFMediaBuffer_Release(buffer);
	}
	IMFSample_Release(sample);
	return DD_OK;
}

static HRESULT describe_video(IMFMediaType* type, const GUID* subtype, int32_t width, int32_t height,
                              int32_t frames_per_second)
{
	HRESULT hr = IMFMediaType_SetGUID(type, &MF_MT_MAJOR_TYPE, &MFMediaType_Video);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetGUID(type, &MF_MT_SUBTYPE, subtype);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_FRAME_SIZE, pack_pair((UINT32)width, (UINT32)height));
	}
	if (SUCCEEDED(hr) && frames_per_second > 0)
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_FRAME_RATE, pack_pair((UINT32)frames_per_second, 1));
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_PIXEL_ASPECT_RATIO, pack_pair(1, 1));
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(type, &MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
	}
	return hr;
}

struct lb_clip_writer
{
	const dd_allocator* alloc;
	IMFSinkWriter* writer;
	DWORD stream;
	int32_t width;
	int32_t height;
	LONGLONG duration;
	int32_t frames;
	lb_bytes packed;
};

bool lb_clip_writer_available(void)
{
	return true;
}

bool lb_mp4_replay_available(void)
{
	return true;
}

int32_t lb_clip_writer_frames(const lb_clip_writer* clip)
{
	return clip != NULL ? clip->frames : 0;
}

static HRESULT start_clip(lb_clip_writer* clip, const WCHAR* path, int32_t frames_per_second)
{
	IMFMediaType* output = NULL;
	IMFMediaType* input = NULL;
	HRESULT hr = MFCreateSinkWriterFromURL(path, NULL, NULL, &clip->writer);
	if (FAILED(hr))
	{
		return hr;
	}
	hr = MFCreateMediaType(&output);
	if (SUCCEEDED(hr))
	{
		hr = describe_video(output, &MFVideoFormat_H264, clip->width, clip->height, frames_per_second);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(output, &MF_MT_AVG_BITRATE, clip_bits_per_second);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(output, &MF_MT_MPEG2_PROFILE, profile_high);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSinkWriter_AddStream(clip->writer, output, &clip->stream);
	}
	if (SUCCEEDED(hr))
	{
		hr = MFCreateMediaType(&input);
	}
	if (SUCCEEDED(hr))
	{
		hr = describe_video(input, &MFVideoFormat_YUY2, clip->width, clip->height, frames_per_second);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSinkWriter_SetInputMediaType(clip->writer, clip->stream, input, NULL);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSinkWriter_BeginWriting(clip->writer);
	}
	release((IUnknown*)input);
	release((IUnknown*)output);
	return hr;
}

dd_status lb_clip_writer_open(dd_string path, int32_t width, int32_t height, int32_t frames_per_second,
                              const dd_allocator* alloc, lb_clip_writer** out, dd_error* error)
{
	WCHAR wide[longest_path];
	*out = NULL;
	if (!lb_capture_size_ok(width, height) || frames_per_second <= 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("a clip needs an even frame width and a frame rate"));
	}

	/* The sink writer drives the same H.264 encoder the baseline uses, and like it never waits for the encoder's
	   test. */
	const dd_status safe = lb_h264_check(false, error);
	if (safe != DD_OK)
	{
		return safe;
	}
	if (!wide_path(path, wide, longest_path))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("could not create the clip file"));
	}

	lb_clip_writer* clip = dd_alloc(alloc, sizeof *clip);
	if (clip == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the clip's state was refused"));
	}
	memset(clip, 0, sizeof *clip);
	clip->alloc = alloc;
	clip->width = width;
	clip->height = height;
	clip->duration = 10000000LL / frames_per_second;
	lb_bytes_init(&clip->packed, alloc);

	const HRESULT hr = start_clip(clip, wide, frames_per_second);
	if (FAILED(hr))
	{
		const bool created = clip->writer != NULL;
		release((IUnknown*)clip->writer);
		lb_bytes_free(&clip->packed);
		dd_free(alloc, clip, sizeof *clip);
		return failure(error, created ? "could not start an H.264 clip" : "could not create the clip file", hr);
	}
	*out = clip;
	return DD_OK;
}

dd_status lb_clip_writer_write(lb_clip_writer* clip, const lb_frame* frame, dd_error* error)
{
	IMFMediaBuffer* buffer = NULL;
	IMFSample* sample = NULL;
	BYTE* data = NULL;
	if (clip == NULL)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("no clip is open"));
	}
	if (lb_frame_width(frame) != clip->width || lb_frame_height(frame) != clip->height)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("the frame size changed while recording"));
	}
	if (!lb_encode_yuy2(frame, &clip->packed))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("could not write a clip frame"));
	}

	const DWORD length = (DWORD)clip->packed.len;
	HRESULT hr = MFCreateMemoryBuffer(length, &buffer);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaBuffer_Lock(buffer, &data, NULL, NULL);
	}
	if (SUCCEEDED(hr))
	{
		memcpy(data, clip->packed.p, length);
		IMFMediaBuffer_Unlock(buffer);
		hr = IMFMediaBuffer_SetCurrentLength(buffer, length);
	}
	if (SUCCEEDED(hr))
	{
		hr = MFCreateSample(&sample);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSample_AddBuffer(sample, buffer);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSample_SetSampleTime(sample, clip->frames * clip->duration);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSample_SetSampleDuration(sample, clip->duration);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSinkWriter_WriteSample(clip->writer, clip->stream, sample);
	}
	release((IUnknown*)sample);
	release((IUnknown*)buffer);
	if (FAILED(hr))
	{
		return failure(error, "could not write a clip frame", hr);
	}
	++clip->frames;
	return DD_OK;
}

dd_status lb_clip_writer_close(lb_clip_writer* clip, dd_error* error)
{
	if (clip == NULL)
	{
		return DD_OK;
	}
	const HRESULT hr = clip->frames > 0 ? IMFSinkWriter_Finalize(clip->writer) : S_OK;
	release((IUnknown*)clip->writer);
	lb_bytes_free(&clip->packed);
	dd_free(clip->alloc, clip, sizeof *clip);
	if (FAILED(hr))
	{
		return failure(error, "could not finish the clip", hr);
	}
	return DD_OK;
}

struct lb_clip_reader
{
	const dd_allocator* alloc;
	IMFSourceReader* reader;
	GUID subtype;
	UINT32 width;
	UINT32 height;
	LONG stride;

	/* A YUV4MPEG2 stream instead, read straight from the file. */
	bool streaming_y4m;
	lb_y4m_stream y4m;
};

static dd_status open_media_clip(lb_clip_reader* clip, dd_string path, int32_t width, int32_t height, dd_error* error)
{
	WCHAR wide[longest_path];
	IMFAttributes* attributes = NULL;
	IMFMediaType* current = NULL;
	UINT64 size = 0;
	UINT32 stride = 0;
	bool chosen = false;
	if (!wide_path(path, wide, longest_path))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("could not open the clip"));
	}

	/* The advanced processor converts whatever the clip holds to the wanted size and format. */
	HRESULT hr = MFCreateAttributes(&attributes, 1);
	if (SUCCEEDED(hr))
	{
		hr = IMFAttributes_SetUINT32(attributes, &MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, TRUE);
	}
	if (SUCCEEDED(hr))
	{
		hr = MFCreateSourceReaderFromURL(wide, attributes, &clip->reader);
	}
	release((IUnknown*)attributes);
	if (FAILED(hr))
	{
		return failure(error, "could not open the clip", hr);
	}
	IMFSourceReader_SetStreamSelection(clip->reader, all_streams, FALSE);
	IMFSourceReader_SetStreamSelection(clip->reader, first_video_stream, TRUE);

	const GUID* subtypes[2] = {&MFVideoFormat_YUY2, &MFVideoFormat_NV12};
	for (size_t i = 0; i < 2 && !chosen; ++i)
	{
		IMFMediaType* type = NULL;
		if (SUCCEEDED(MFCreateMediaType(&type)) && SUCCEEDED(describe_video(type, subtypes[i], width, height, 0)) &&
		    SUCCEEDED(IMFSourceReader_SetCurrentMediaType(clip->reader, first_video_stream, NULL, type)))
		{
			chosen = true;
		}
		release((IUnknown*)type);
	}

	bool usable = chosen &&
	              SUCCEEDED(IMFSourceReader_GetCurrentMediaType(clip->reader, first_video_stream, &current)) &&
	              SUCCEEDED(IMFMediaType_GetGUID(current, &MF_MT_SUBTYPE, &clip->subtype)) &&
	              SUCCEEDED(IMFMediaType_GetUINT64(current, &MF_MT_FRAME_SIZE, &size));
	if (usable)
	{
		unpack_pair(size, &clip->width, &clip->height);
		usable = clip->width == (UINT32)width && clip->height == (UINT32)height;
	}
	if (usable)
	{
		const bool yuy2 = IsEqualGUID(&clip->subtype, &MFVideoFormat_YUY2) != 0;
		clip->stride = SUCCEEDED(IMFMediaType_GetUINT32(current, &MF_MT_DEFAULT_STRIDE, &stride))
		                   ? (LONG)(INT32)stride
		                   : (LONG)(yuy2 ? width * 2 : width);
	}
	release((IUnknown*)current);
	if (!usable)
	{
		return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the clip cannot be converted to the capture format"));
	}
	return DD_OK;
}

dd_status lb_clip_reader_open(dd_string path, int32_t width, int32_t height, const dd_allocator* alloc,
                              lb_clip_reader** out, dd_error* error)
{
	dd_status status = DD_OK;
	*out = NULL;
	if (!lb_capture_size_ok(width, height))
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("a clip is replayed at an even width"));
	}
	lb_clip_reader* clip = dd_alloc(alloc, sizeof *clip);
	if (clip == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the clip's state was refused"));
	}
	memset(clip, 0, sizeof *clip);
	clip->alloc = alloc;
	if (lb_is_y4m(path))
	{
		status = lb_y4m_open(&clip->y4m, path, width, height, alloc, error);
		clip->streaming_y4m = status == DD_OK;
	}
	else
	{
		status = open_media_clip(clip, path, width, height, error);
	}
	if (status != DD_OK)
	{
		lb_clip_reader_close(clip);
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
	if (clip->streaming_y4m)
	{
		return lb_y4m_read(&clip->y4m, frame, seconds, ended, error);
	}

	for (;;)
	{
		DWORD stream_index = 0;
		DWORD flags = 0;
		LONGLONG timestamp = 0;
		IMFSample* sample = NULL;
		IMFMediaBuffer* buffer = NULL;
		BYTE* bytes = NULL;
		DWORD length = 0;
		const HRESULT hr = IMFSourceReader_ReadSample(clip->reader, first_video_stream, 0, &stream_index, &flags,
		                                              &timestamp, &sample);
		if (FAILED(hr))
		{
			return failure(error, "could not read the clip", hr);
		}
		if ((flags & MF_SOURCE_READERF_ERROR) != 0)
		{
			release((IUnknown*)sample);
			return dd_fail(error, DD_IO, dd_string_cstr("the clip reported a stream error"));
		}
		if ((flags & MF_SOURCE_READERF_ENDOFSTREAM) != 0)
		{
			release((IUnknown*)sample);
			*ended = true;
			return DD_OK;
		}
		if (sample == NULL)
		{
			continue;
		}

		const bool locked = SUCCEEDED(IMFSample_ConvertToContiguousBuffer(sample, &buffer)) &&
		                    SUCCEEDED(IMFMediaBuffer_Lock(buffer, &bytes, NULL, &length));
		bool decoded = false;
		if (locked)
		{
			const bool yuy2 = IsEqualGUID(&clip->subtype, &MFVideoFormat_YUY2) != 0;
			const int32_t width = (int32_t)clip->width;
			const int32_t height = (int32_t)clip->height;
			const int32_t stride = (int32_t)clip->stride;
			const lb_camera_layout layout = {yuy2 ? LB_CAMERA_YUYV : LB_CAMERA_NV12, width, height,
			                                 !yuy2 && stride < 0 ? -stride : stride};
			decoded = lb_convert_camera_frame(&layout, dd_view_u8_make(bytes, length), width, height, frame);
			IMFMediaBuffer_Unlock(buffer);
		}
		release((IUnknown*)buffer);
		IMFSample_Release(sample);
		if (!locked)
		{
			return dd_fail(error, DD_IO, dd_string_cstr("a clip frame could not be read"));
		}
		if (!decoded)
		{
			return dd_fail(error, DD_MALFORMED, dd_string_cstr("a clip frame was not in the expected layout"));
		}
		*seconds = (double)timestamp / 10000000.0;
		return DD_OK;
	}
}

void lb_clip_reader_close(lb_clip_reader* clip)
{
	if (clip == NULL)
	{
		return;
	}
	if (clip->streaming_y4m)
	{
		lb_y4m_close(&clip->y4m);
	}
	release((IUnknown*)clip->reader);
	dd_free(clip->alloc, clip, sizeof *clip);
}

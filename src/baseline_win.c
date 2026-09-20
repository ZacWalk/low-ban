/* The H.264 baseline on Windows: Media Foundation's in-box H.264 encoder and decoder transforms, driven synchronously
   through their C interfaces. It is fenced: it calls COM and Media Foundation. */
#define COBJMACROS
#include "baseline.h"
#include "session.h"

#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mftransform.h>
#include <strmif.h>

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* The codec API's properties and the transforms' classes, defined here so the build links no library for them. */
static const GUID rate_control_mode = {0x1c0608e9, 0x370c, 0x4710, {0x8a, 0x58, 0xcb, 0x61, 0x81, 0xc4, 0x24, 0x23}};
static const GUID mean_bit_rate = {0xf7222374, 0x2144, 0x4815, {0xb5, 0x50, 0xa3, 0x7f, 0x8e, 0x12, 0xee, 0x52}};
static const GUID encode_qp = {0x2cb5696b, 0x23fb, 0x4ce1, {0xa0, 0xf9, 0xef, 0x5b, 0x90, 0xfd, 0x55, 0xca}};
static const GUID low_latency_mode = {0x9c27891a, 0xed7a, 0x40e1, {0x88, 0xe8, 0xb2, 0x27, 0x27, 0xa0, 0x24, 0xee}};
static const GUID b_picture_count = {0x8d390aac, 0xdc5c, 0x4200, {0xb5, 0x7f, 0x81, 0x4d, 0x04, 0xba, 0xba, 0xb2}};
static const GUID gop_size = {0x95f31b26, 0x95a4, 0x41aa, {0x93, 0x03, 0x24, 0x6a, 0x7f, 0xc6, 0xee, 0xf1}};
static const GUID quality_vs_speed = {0x98332df8, 0x03cd, 0x476b, {0x89, 0xfa, 0x3f, 0x9e, 0x44, 0x2d, 0xec, 0x9f}};
static const GUID cabac_enable = {0xee6cad62, 0xd305, 0x4248, {0xa5, 0x0e, 0xe1, 0xb2, 0x55, 0xf7, 0xca, 0xf8}};
static const GUID roi_enabled = {0xd74f7f18, 0x44dd, 0x4b85, {0xab, 0xa3, 0x05, 0xd9, 0xf4, 0x2a, 0x82, 0x80}};
static const GUID roi_rectangle = {0x3414a438, 0x4998, 0x4d2c, {0xbe, 0x82, 0xbe, 0x3c, 0xa0, 0xb2, 0x4d, 0x43}};
static const CLSID h264_encoder_class = {0x6ca50344, 0x051a, 0x4ded, {0x97, 0x79, 0xa4, 0x33, 0x05, 0x16, 0x5e, 0x35}};
static const CLSID h264_decoder_class = {0x62ce7e72, 0x4c71, 0x4d20, {0xb1, 0x5d, 0x45, 0x28, 0x31, 0xa8, 0x7d, 0x9d}};
static const IID transform_iid = {0xbf94c121, 0x5b05, 0x4e6f, {0x80, 0x00, 0xba, 0x59, 0x89, 0x61, 0x41, 0x4d}};
static const IID codec_api_iid = {0x901db4c7, 0x31ce, 0x41a2, {0x85, 0xdc, 0x8f, 0xa0, 0xbf, 0x41, 0xb8, 0xda}};
static const IID buffer_2d_iid = {0x7dc9d5f9, 0x9ed9, 0x44ec, {0x9b, 0xbf, 0x06, 0x00, 0xbb, 0x58, 0x9f, 0xbb}};

enum
{
	/* One key frame at the start, like low-ban's startup keyframe, and never another. */
	group_of_pictures = 1000000,
	/* A healthy round trip takes well under a second; this much is a hang. */
	probe_timeout_ms = 30000,
	/* How often a caller that waits for the probe looks at it again. */
	probe_poll_ms = 20,
	/* codecapi.h's eAVEncCommonRateControlMode_CBR and _Quality, and eAVEncH264VProfile_Main. */
	rate_constant = 0,
	rate_quality = 3,
	profile_main = 77,
	/* The probe's call: the coded size of a 640x480 capture, at the call's own settings, so it takes the same paths. */
	probe_width = 320,
	probe_height = 240,
	/* How many times the probe child is started before a failure to start it is the answer. A start that fails is no
	   verdict on the encoder, so it is tried again, and said while it is. */
	probe_start_attempts = 3
};

/* Set in the probe process itself, which must not wait on a probe of its own. */
static bool probing = false;

typedef enum probe_stage
{
	probe_unasked,  /* no one has asked, or the last start failed and may be tried again */
	probe_starting, /* the first to ask is starting the child */
	probe_running,  /* the child runs */
	probe_answered  /* probe_safe and probe_reason hold the answer, which never changes again */
} probe_stage;

/* Every thread that opens the encoder asks for the probe: a call's analysis thread, a clip's capture thread and an
   evaluation. probe_lock keeps the stage and the child's handles together, so that one caller starts the child and one
   settles it, closing its handles once; a snapshot would not do, since settling is an act. The lock is held to read or
   change them and to ask the child, without waiting, whether it has ended - never across starting it, or a wait. */
static SRWLOCK probe_lock = SRWLOCK_INIT;
static probe_stage probe_at = probe_unasked;
static HANDLE probe_process = NULL;
static HANDLE probe_job = NULL;
static ULONGLONG probe_started_ms = 0;
static bool probe_safe = false;
static uint32_t probe_start_failures = 0;
static char probe_reason[192];

struct lb_h264_wire
{
	const dd_allocator* alloc;
	lb_h264_settings settings;
	IMFTransform* encoder;
	IMFTransform* decoder;
	bool face_offset;
	bool parameter_sets_checked;
	lb_bytes sequence_header;
	lb_bytes raw;  /* what the encoder emitted for one frame */
	lb_bytes nv12; /* one input frame */
	lb_plane luma; /* the decoder's picture before it is handed out */
	LONGLONG frame_duration;
	LONGLONG encoded_frames;
	LONGLONG decoded_frames;
	UINT32 decoded_width;
	UINT32 decoded_height;
	LONG decoded_stride;
};

static dd_status failure(dd_error* error, const char* what, HRESULT hr)
{
	char text[192];
	snprintf(text, sizeof text, "%s (0x%08" PRIX32 ")", what, (uint32_t)hr);
	/* Out of memory may be this file's own allocator refusing, and the caller can try again. */
	return dd_fail(error, hr == E_OUTOFMEMORY ? DD_NO_MEMORY : DD_UNSUPPORTED, dd_string_cstr(text));
}

static void release(IUnknown* object)
{
	if (object != NULL)
	{
		IUnknown_Release(object);
	}
}

static HRESULT set_property(ICodecAPI* api, const GUID* property, VARTYPE type, ULONGLONG value)
{
	VARIANT variant;
	VariantInit(&variant);
	variant.vt = type;
	if (type == VT_BOOL)
	{
		variant.boolVal = value != 0 ? VARIANT_TRUE : VARIANT_FALSE;
	}
	else if (type == VT_UI8)
	{
		variant.ullVal = value;
	}
	else
	{
		variant.ulVal = (ULONG)value;
	}
	return ICodecAPI_SetValue(api, property, &variant);
}

static UINT64 pack_pair(UINT32 high, UINT32 low)
{
	return ((UINT64)high << 32) | low;
}

static HRESULT video_type(const GUID* subtype, const lb_h264_settings* settings, IMFMediaType** out)
{
	IMFMediaType* type = NULL;
	HRESULT hr = MFCreateMediaType(&type);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetGUID(type, &MF_MT_MAJOR_TYPE, &MFMediaType_Video);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetGUID(type, &MF_MT_SUBTYPE, subtype);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_FRAME_SIZE,
		                            pack_pair((UINT32)settings->width, (UINT32)settings->height));
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_FRAME_RATE, pack_pair((UINT32)settings->frames_per_second, 1));
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT64(type, &MF_MT_PIXEL_ASPECT_RATIO, pack_pair(1, 1));
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(type, &MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
	}
	if (FAILED(hr))
	{
		release((IUnknown*)type);
		type = NULL;
	}
	*out = type;
	return hr;
}

static HRESULT make_sample(dd_view_u8 bytes, LONGLONG time, LONGLONG duration, IMFSample** out)
{
	IMFMediaBuffer* buffer = NULL;
	IMFSample* sample = NULL;
	BYTE* data = NULL;
	HRESULT hr = MFCreateMemoryBuffer((DWORD)bytes.len, &buffer);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaBuffer_Lock(buffer, &data, NULL, NULL);
	}
	if (SUCCEEDED(hr))
	{
		memcpy(data, bytes.p, bytes.len);
		IMFMediaBuffer_Unlock(buffer);
		hr = IMFMediaBuffer_SetCurrentLength(buffer, (DWORD)bytes.len);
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
		hr = IMFSample_SetSampleTime(sample, time);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFSample_SetSampleDuration(sample, duration);
	}
	release((IUnknown*)buffer);
	if (FAILED(hr))
	{
		release((IUnknown*)sample);
		sample = NULL;
	}
	*out = sample;
	return hr;
}

/* One output from a synchronous transform: S_OK with a sample (which may be null), MF_E_TRANSFORM_NEED_MORE_INPUT when
   nothing is ready, or MF_E_TRANSFORM_STREAM_CHANGE when the output type must be set again. */
static HRESULT pull_output(IMFTransform* transform, DWORD minimum_size, IMFSample** out)
{
	*out = NULL;
	MFT_OUTPUT_STREAM_INFO info;
	memset(&info, 0, sizeof info);
	HRESULT hr = IMFTransform_GetOutputStreamInfo(transform, 0, &info);
	if (FAILED(hr))
	{
		return hr;
	}

	const bool allocates = (info.dwFlags &
	                        (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES)) != 0;
	IMFSample* provided = NULL;
	if (!allocates)
	{
		IMFMediaBuffer* buffer = NULL;
		hr = MFCreateMemoryBuffer(info.cbSize > minimum_size ? info.cbSize : minimum_size, &buffer);
		if (SUCCEEDED(hr))
		{
			hr = MFCreateSample(&provided);
		}
		if (SUCCEEDED(hr))
		{
			hr = IMFSample_AddBuffer(provided, buffer);
		}
		release((IUnknown*)buffer);
		if (FAILED(hr))
		{
			release((IUnknown*)provided);
			return hr;
		}
	}

	MFT_OUTPUT_DATA_BUFFER output;
	memset(&output, 0, sizeof output);
	output.pSample = provided;
	DWORD status = 0;
	hr = IMFTransform_ProcessOutput(transform, 0, 1, &output, &status);
	if (output.pEvents != NULL)
	{
		IMFCollection_Release(output.pEvents);
	}
	if (allocates)
	{
		*out = output.pSample;
	}
	else if (SUCCEEDED(hr))
	{
		*out = provided;
	}
	else
	{
		release((IUnknown*)provided);
	}
	return hr;
}

static HRESULT append_bytes(IMFSample* sample, lb_bytes* bytes)
{
	IMFMediaBuffer* buffer = NULL;
	BYTE* data = NULL;
	DWORD length = 0;
	HRESULT hr = IMFSample_ConvertToContiguousBuffer(sample, &buffer);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaBuffer_Lock(buffer, &data, NULL, &length);
	}
	if (SUCCEEDED(hr))
	{
		if (!lb_bytes_append(bytes, dd_view_u8_make(data, length)))
		{
			hr = E_OUTOFMEMORY;
		}
		IMFMediaBuffer_Unlock(buffer);
	}
	release((IUnknown*)buffer);
	return hr;
}

/* Whether an Annex B stream carries a sequence parameter set. */
static bool carries_parameter_sets(dd_view_u8 bytes)
{
	for (size_t i = 0; i + 3 < bytes.len; ++i)
	{
		if (bytes.p[i] == 0 && bytes.p[i + 1] == 0 && bytes.p[i + 2] == 1 && (bytes.p[i + 3] & 0x1f) == 7)
		{
			return true;
		}
	}
	return false;
}

/* The first three-byte start code at or after from, or the stream's length. */
static size_t next_start_code(dd_view_u8 stream, size_t from)
{
	for (size_t i = from; i + 2 < stream.len; ++i)
	{
		if (stream.p[i] == 0 && stream.p[i + 1] == 0 && stream.p[i + 2] == 1)
		{
			return i;
		}
	}
	return stream.len;
}

/* Drops access unit delimiters and SEI messages from an Annex B stream into kept, overwritten. The decoder needs
   neither, and charging them would handicap the baseline: this encoder opens every frame with a delimiter and its
   first frame with about 300 bytes of SEI. Every other unit keeps its own start code. */
static bool essential_units(dd_view_u8 stream, lb_bytes* kept)
{
	lb_bytes_clear(kept);
	size_t code = next_start_code(stream, 0);
	if (code == stream.len)
	{
		return lb_bytes_assign(kept, stream);
	}
	while (code < stream.len)
	{
		const size_t next = next_start_code(stream, code + 3);
		/* A unit never ends in a zero byte, so a zero just before a start code is the leading byte of a four-byte
		   start code. */
		const size_t begin = code > 0 && stream.p[code - 1] == 0 ? code - 1 : code;
		const size_t body = code + 3;
		size_t end = next;
		if (next < stream.len && end > body && stream.p[end - 1] == 0)
		{
			--end;
		}
		if (body < end)
		{
			const int32_t type = stream.p[body] & 0x1f;
			if (type != 6 && type != 9 && !lb_bytes_append(kept, dd_view_u8_make(stream.p + begin, end - begin)))
			{
				return false;
			}
		}
		code = next;
	}
	return true;
}

static dd_status open_encoder(lb_h264_wire* wire, dd_error* error)
{
	HRESULT hr = CoCreateInstance(&h264_encoder_class, NULL, CLSCTX_INPROC_SERVER, &transform_iid,
	                              (void**)&wire->encoder);
	if (FAILED(hr))
	{
		wire->encoder = NULL;
		return failure(error, "Windows has no H.264 encoder", hr);
	}

	ICodecAPI* api = NULL;
	hr = IMFTransform_QueryInterface(wire->encoder, &codec_api_iid, (void**)&api);
	if (FAILED(hr))
	{
		return failure(error, "the H.264 encoder has no settings interface", hr);
	}

	/* The encoder reads these when its output type is set, so they come first. */
	const lb_h264_settings* s = &wire->settings;
	const bool constant_rate = s->kbit_per_second > 0;
	hr = set_property(api, &rate_control_mode, VT_UI4, (ULONGLONG)(constant_rate ? rate_constant : rate_quality));
	if (SUCCEEDED(hr))
	{
		hr = constant_rate ? set_property(api, &mean_bit_rate, VT_UI4, (ULONGLONG)s->kbit_per_second * 1000u)
		                   : set_property(api, &encode_qp, VT_UI8, (ULONGLONG)s->quantizer);
	}
	if (FAILED(hr))
	{
		ICodecAPI_Release(api);
		return failure(error, "the H.264 encoder rejected its rate control settings", hr);
	}

	/* Best effort: without any of these the stream is still valid, only less efficient or later to arrive. Main
	   profile, because CABAC is worth a quarter of the bytes here, and not High, whose streams from this encoder in
	   low latency mode did not survive the in-box decoder past the first few macroblocks of each slice. */
	set_property(api, &low_latency_mode, VT_BOOL, 1);
	set_property(api, &b_picture_count, VT_UI4, 0);
	set_property(api, &gop_size, VT_UI4, group_of_pictures);
	set_property(api, &quality_vs_speed, VT_UI4, 100);
	set_property(api, &cabac_enable, VT_BOOL, 1);
	wire->face_offset = s->face_offset != 0 && SUCCEEDED(set_property(api, &roi_enabled, VT_UI4, 1));
	ICodecAPI_Release(api);

	IMFMediaType* output = NULL;
	hr = video_type(&MFVideoFormat_H264, s, &output);
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(output, &MF_MT_AVG_BITRATE,
		                            constant_rate ? (UINT32)s->kbit_per_second * 1000u : 1000000u);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFMediaType_SetUINT32(output, &MF_MT_MPEG2_PROFILE, profile_main);
	}
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_SetOutputType(wire->encoder, 0, output, 0);
	}
	release((IUnknown*)output);
	if (FAILED(hr))
	{
		return failure(error, "the H.264 encoder rejected the output format", hr);
	}

	IMFMediaType* input = NULL;
	hr = video_type(&MFVideoFormat_NV12, s, &input);
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_SetInputType(wire->encoder, 0, input, 0);
	}
	release((IUnknown*)input);
	if (FAILED(hr))
	{
		return failure(error, "the H.264 encoder rejected NV12 input", hr);
	}

	IMFMediaType* current = NULL;
	UINT32 header_size = 0;
	bool header_kept = true;
	if (SUCCEEDED(IMFTransform_GetOutputCurrentType(wire->encoder, 0, &current)))
	{
		if (SUCCEEDED(IMFMediaType_GetBlobSize(current, &MF_MT_MPEG_SEQUENCE_HEADER, &header_size)) && header_size > 0)
		{
			header_kept = lb_bytes_resize(&wire->sequence_header, header_size);
			if (header_kept && FAILED(IMFMediaType_GetBlob(current, &MF_MT_MPEG_SEQUENCE_HEADER,
			                                               wire->sequence_header.p, header_size, NULL)))
			{
				lb_bytes_clear(&wire->sequence_header);
			}
		}
		IMFMediaType_Release(current);
	}
	if (!header_kept)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for the H.264 parameter sets"));
	}

	hr = IMFTransform_ProcessMessage(wire->encoder, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_ProcessMessage(wire->encoder, MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
	}
	if (FAILED(hr))
	{
		return failure(error, "the H.264 encoder would not start", hr);
	}
	return DD_OK;
}

static dd_status choose_decoder_output(lb_h264_wire* wire, dd_error* error)
{
	for (DWORD index = 0;; ++index)
	{
		IMFMediaType* type = NULL;
		HRESULT hr = IMFTransform_GetOutputAvailableType(wire->decoder, 0, index, &type);
		if (FAILED(hr))
		{
			return failure(error, "the H.264 decoder offers no NV12 output", hr);
		}

		GUID subtype = GUID_NULL;
		if (FAILED(IMFMediaType_GetGUID(type, &MF_MT_SUBTYPE, &subtype)) || !IsEqualGUID(&subtype, &MFVideoFormat_NV12))
		{
			IMFMediaType_Release(type);
			continue;
		}
		hr = IMFTransform_SetOutputType(wire->decoder, 0, type, 0);
		if (FAILED(hr))
		{
			IMFMediaType_Release(type);
			return failure(error, "the H.264 decoder rejected NV12 output", hr);
		}

		UINT64 size = 0;
		wire->decoded_width = 0;
		wire->decoded_height = 0;
		if (SUCCEEDED(IMFMediaType_GetUINT64(type, &MF_MT_FRAME_SIZE, &size)))
		{
			wire->decoded_width = (UINT32)(size >> 32);
			wire->decoded_height = (UINT32)size;
		}
		UINT32 stride = 0;
		wire->decoded_stride = SUCCEEDED(IMFMediaType_GetUINT32(type, &MF_MT_DEFAULT_STRIDE, &stride))
		                           ? (LONG)stride
		                           : (LONG)wire->decoded_width;
		IMFMediaType_Release(type);
		return DD_OK;
	}
}

static dd_status open_decoder(lb_h264_wire* wire, dd_error* error)
{
	HRESULT hr = CoCreateInstance(&h264_decoder_class, NULL, CLSCTX_INPROC_SERVER, &transform_iid,
	                              (void**)&wire->decoder);
	if (FAILED(hr))
	{
		wire->decoder = NULL;
		return failure(error, "Windows has no H.264 decoder", hr);
	}

	/* Otherwise the decoder holds frames back for a reordering this stream never uses. This decoder reads the setting
	   from its attribute store; its codec interface rejects it. */
	IMFAttributes* attributes = NULL;
	if (SUCCEEDED(IMFTransform_GetAttributes(wire->decoder, &attributes)))
	{
		IMFAttributes_SetUINT32(attributes, &low_latency_mode, TRUE);
		IMFAttributes_Release(attributes);
	}

	IMFMediaType* input = NULL;
	hr = video_type(&MFVideoFormat_H264, &wire->settings, &input);
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_SetInputType(wire->decoder, 0, input, 0);
	}
	release((IUnknown*)input);
	if (FAILED(hr))
	{
		return failure(error, "the H.264 decoder rejected the stream format", hr);
	}
	const dd_status status = choose_decoder_output(wire, error);
	if (status != DD_OK)
	{
		return status;
	}

	hr = IMFTransform_ProcessMessage(wire->decoder, MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_ProcessMessage(wire->decoder, MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
	}
	if (FAILED(hr))
	{
		return failure(error, "the H.264 decoder would not start", hr);
	}
	return DD_OK;
}

static HRESULT drain_encoder(lb_h264_wire* wire, lb_bytes* bytes)
{
	for (;;)
	{
		IMFSample* sample = NULL;
		HRESULT hr = pull_output(wire->encoder, (DWORD)wire->settings.width * (DWORD)wire->settings.height * 2,
		                         &sample);
		if (hr == MF_E_TRANSFORM_NEED_MORE_INPUT)
		{
			return S_OK;
		}
		if (hr == MF_E_TRANSFORM_STREAM_CHANGE)
		{
			IMFMediaType* type = NULL;
			hr = IMFTransform_GetOutputAvailableType(wire->encoder, 0, 0, &type);
			if (SUCCEEDED(hr))
			{
				hr = IMFTransform_SetOutputType(wire->encoder, 0, type, 0);
			}
			release((IUnknown*)type);
			if (FAILED(hr))
			{
				return hr;
			}
			continue;
		}
		if (FAILED(hr))
		{
			release((IUnknown*)sample);
			return hr;
		}
		if (sample != NULL)
		{
			hr = append_bytes(sample, bytes);
			IMFSample_Release(sample);
			if (FAILED(hr))
			{
				return hr;
			}
		}
	}
}

static void copy_rows(lb_plane* luma, const BYTE* data, LONG pitch, int32_t width, int32_t height)
{
	for (int32_t y = 0; y < height; ++y)
	{
		memcpy(lb_plane_row(luma, y), data + (ptrdiff_t)y * pitch, (size_t)width);
	}
}

static HRESULT copy_luma(lb_h264_wire* wire, IMFSample* sample, lb_plane* picture)
{
	IMFMediaBuffer* buffer = NULL;
	HRESULT hr = IMFSample_ConvertToContiguousBuffer(sample, &buffer);
	if (FAILED(hr))
	{
		return hr;
	}

	const int32_t width = lb_min(wire->settings.width, (int32_t)wire->decoded_width);
	const int32_t height = lb_min(wire->settings.height, (int32_t)wire->decoded_height);
	if (width <= 0 || height <= 0)
	{
		IMFMediaBuffer_Release(buffer);
		return MF_E_INVALIDMEDIATYPE;
	}

	lb_plane* luma = &wire->luma;
	if (!lb_plane_resize(luma, wire->settings.width, wire->settings.height))
	{
		IMFMediaBuffer_Release(buffer);
		return E_OUTOFMEMORY;
	}
	lb_plane_fill(luma, 128);
	IMF2DBuffer* planes = NULL;
	BYTE* data = NULL;
	LONG pitch = 0;
	if (SUCCEEDED(IMFMediaBuffer_QueryInterface(buffer, &buffer_2d_iid, (void**)&planes)) &&
	    SUCCEEDED(IMF2DBuffer_Lock2D(planes, &data, &pitch)))
	{
		copy_rows(luma, data, pitch, width, height);
		IMF2DBuffer_Unlock2D(planes);
	}
	else
	{
		DWORD length = 0;
		hr = IMFMediaBuffer_Lock(buffer, &data, NULL, &length);
		if (SUCCEEDED(hr))
		{
			pitch = wire->decoded_stride > 0 ? wire->decoded_stride : (LONG)wire->decoded_width;
			if ((size_t)length < (size_t)pitch * (size_t)height)
			{
				hr = MF_E_BUFFERTOOSMALL;
			}
			else
			{
				copy_rows(luma, data, pitch, width, height);
			}
			IMFMediaBuffer_Unlock(buffer);
		}
	}
	release((IUnknown*)planes);
	IMFMediaBuffer_Release(buffer);
	if (SUCCEEDED(hr) && !lb_plane_copy(picture, luma))
	{
		hr = E_OUTOFMEMORY;
	}
	return hr;
}

static HRESULT drain_decoder(lb_h264_wire* wire, lb_plane* picture, dd_error* error, bool* described)
{
	for (;;)
	{
		IMFSample* sample = NULL;
		HRESULT hr = pull_output(wire->decoder, (DWORD)wire->settings.width * (DWORD)wire->settings.height * 3 / 2,
		                         &sample);
		if (hr == MF_E_TRANSFORM_NEED_MORE_INPUT)
		{
			return S_OK;
		}
		if (hr == MF_E_TRANSFORM_STREAM_CHANGE)
		{
			if (choose_decoder_output(wire, error) != DD_OK)
			{
				*described = true;
				return E_FAIL;
			}
			continue;
		}
		if (FAILED(hr))
		{
			release((IUnknown*)sample);
			return hr;
		}
		if (sample != NULL)
		{
			hr = copy_luma(wire, sample, picture);
			IMFSample_Release(sample);
			if (FAILED(hr))
			{
				return hr;
			}
		}
	}
}

lb_h264_settings lb_h264_default_settings(void)
{
	lb_h264_settings s =
		{.width = 0, .height = 0, .frames_per_second = 15, .kbit_per_second = 0, .quantizer = 28, .face_offset = 0};
	return s;
}

dd_status lb_h264_open(const lb_h264_settings* settings, const dd_allocator* alloc, lb_h264_wire** out, dd_error* error)
{
	*out = NULL;
	if (settings->width <= 0 || settings->height <= 0 || settings->width % 2 != 0 || settings->height % 2 != 0 ||
	    settings->frames_per_second <= 0)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT,
		               dd_string_cstr("the H.264 wire needs an even frame size and a frame rate"));
	}
	const dd_status safe = lb_h264_check(false, error);
	if (safe != DD_OK)
	{
		return safe;
	}

	lb_h264_wire* wire = (lb_h264_wire*)dd_alloc(alloc, sizeof(lb_h264_wire));
	if (wire == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for the H.264 wire"));
	}
	memset(wire, 0, sizeof *wire);
	wire->alloc = alloc;
	wire->settings = *settings;
	wire->frame_duration = 10000000 / settings->frames_per_second;
	lb_bytes_init(&wire->sequence_header, alloc);
	lb_bytes_init(&wire->raw, alloc);
	lb_bytes_init(&wire->nv12, alloc);
	lb_plane_init(&wire->luma, alloc);
	dd_status status = open_encoder(wire, error);
	if (status == DD_OK)
	{
		status = open_decoder(wire, error);
	}
	if (status != DD_OK)
	{
		lb_h264_close(wire);
		return status;
	}
	*out = wire;
	return DD_OK;
}

void lb_h264_close(lb_h264_wire* wire)
{
	if (wire == NULL)
	{
		return;
	}
	release((IUnknown*)wire->encoder);
	release((IUnknown*)wire->decoder);
	lb_bytes_free(&wire->sequence_header);
	lb_bytes_free(&wire->raw);
	lb_bytes_free(&wire->nv12);
	lb_plane_free(&wire->luma);
	dd_free(wire->alloc, wire, sizeof *wire);
}

bool lb_h264_face_offset_active(const lb_h264_wire* wire)
{
	return wire != NULL && wire->face_offset;
}

static HRESULT mark_faces(const lb_h264_wire* wire, IMFSample* sample, const lb_rect* faces, int32_t face_count)
{
	/* The encoder takes one rectangle per frame, so several faces share their union. */
	lb_rect area = faces[0];
	for (int32_t i = 1; i < face_count; ++i)
	{
		area.left = lb_min(area.left, faces[i].left);
		area.top = lb_min(area.top, faces[i].top);
		area.right = lb_max(area.right, faces[i].right);
		area.bottom = lb_max(area.bottom, faces[i].bottom);
	}
	area.left = lb_max(area.left, 0);
	area.top = lb_max(area.top, 0);
	area.right = lb_min(area.right, wire->settings.width - 1);
	area.bottom = lb_min(area.bottom, wire->settings.height - 1);
	if (lb_rect_empty(area))
	{
		return S_OK;
	}
	ROI_AREA roi;
	memset(&roi, 0, sizeof roi);
	roi.rect.left = area.left;
	roi.rect.top = area.top;
	roi.rect.right = area.right + 1;
	roi.rect.bottom = area.bottom + 1;
	roi.QPDelta = wire->settings.face_offset;
	return IMFSample_SetBlob(sample, &roi_rectangle, (const UINT8*)&roi, sizeof roi);
}

dd_status lb_h264_encode(lb_h264_wire* wire, const lb_plane* luma, const lb_rect* faces, int32_t face_count,
                         lb_bytes* bytes, dd_error* error)
{
	lb_bytes_clear(bytes);
	const int32_t width = wire->settings.width;
	const int32_t height = wire->settings.height;
	if (luma->width != width || luma->height != height)
	{
		return dd_fail(error, DD_INVALID_ARGUMENT, dd_string_cstr("the frame does not match the H.264 wire's size"));
	}

	const size_t luma_bytes = (size_t)width * (size_t)height;
	if (!lb_bytes_resize(&wire->nv12, luma_bytes * 3 / 2))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for an H.264 input frame"));
	}
	memcpy(wire->nv12.p, luma->pixels, luma_bytes);
	memset(wire->nv12.p + luma_bytes, 128, wire->nv12.len - luma_bytes);

	IMFSample* sample = NULL;
	HRESULT hr = make_sample(lb_bytes_view(&wire->nv12), wire->encoded_frames * wire->frame_duration,
	                         wire->frame_duration, &sample);
	if (SUCCEEDED(hr) && wire->face_offset && face_count > 0)
	{
		hr = mark_faces(wire, sample, faces, face_count);
	}
	if (FAILED(hr))
	{
		release((IUnknown*)sample);
		return failure(error, "could not prepare an H.264 input frame", hr);
	}
	++wire->encoded_frames;

	lb_bytes_clear(&wire->raw);
	hr = IMFTransform_ProcessInput(wire->encoder, 0, sample, 0);
	if (hr == MF_E_NOTACCEPTING)
	{
		hr = drain_encoder(wire, &wire->raw);
		if (SUCCEEDED(hr))
		{
			hr = IMFTransform_ProcessInput(wire->encoder, 0, sample, 0);
		}
	}
	if (SUCCEEDED(hr))
	{
		hr = drain_encoder(wire, &wire->raw);
	}
	IMFSample_Release(sample);
	if (FAILED(hr))
	{
		return failure(error, "the H.264 encoder failed", hr);
	}

	/* The decoder cannot start without the parameter sets. If the encoder kept them out of band they still have to
	   cross the wire, so they are charged to the first frame. */
	bool ok = true;
	if (!wire->parameter_sets_checked && wire->raw.len > 0)
	{
		wire->parameter_sets_checked = true;
		if (!carries_parameter_sets(lb_bytes_view(&wire->raw)))
		{
			ok = lb_bytes_assign(bytes, lb_bytes_view(&wire->sequence_header));
		}
	}
	if (ok)
	{
		lb_bytes kept;
		lb_bytes_init(&kept, wire->alloc);
		ok = essential_units(lb_bytes_view(&wire->raw), &kept) && lb_bytes_append(bytes, lb_bytes_view(&kept));
		lb_bytes_free(&kept);
	}
	if (!ok)
	{
		lb_bytes_clear(bytes);
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("no memory for an H.264 frame"));
	}
	return DD_OK;
}

dd_status lb_h264_decode(lb_h264_wire* wire, dd_view_u8 bytes, lb_plane* picture, dd_error* error)
{
	if (bytes.len == 0)
	{
		return DD_OK;
	}

	IMFSample* sample = NULL;
	bool described = false;
	HRESULT hr = make_sample(bytes, wire->decoded_frames * wire->frame_duration, wire->frame_duration, &sample);
	++wire->decoded_frames;
	if (SUCCEEDED(hr))
	{
		hr = IMFTransform_ProcessInput(wire->decoder, 0, sample, 0);
	}
	if (hr == MF_E_NOTACCEPTING)
	{
		hr = drain_decoder(wire, picture, error, &described);
		if (SUCCEEDED(hr))
		{
			hr = IMFTransform_ProcessInput(wire->decoder, 0, sample, 0);
		}
	}
	if (SUCCEEDED(hr))
	{
		hr = drain_decoder(wire, picture, error, &described);
	}
	release((IUnknown*)sample);
	if (FAILED(hr))
	{
		return described ? DD_UNSUPPORTED : failure(error, "the H.264 decoder failed", hr);
	}
	return DD_OK;
}

static void say_why(char* why, size_t why_cap, const char* what, HRESULT hr)
{
	snprintf(why, why_cap, "%s (0x%08" PRIX32 ")", what, (uint32_t)hr);
}

/* Starts this executable with /probe-h264, suspended until it is in a job that ends it with this process, so a child
   that hangs never outlives the program that asked. A job that cannot be made or joined leaves the child to the probe's
   time limit alone. False, with why written, when the child could not be started. */
static bool start_probe(HANDLE* process_out, HANDLE* job_out, char* why, size_t why_cap)
{
	wchar_t path[MAX_PATH];
	const DWORD length = GetModuleFileNameW(NULL, path, MAX_PATH);
	if (length == 0 || length >= MAX_PATH)
	{
		snprintf(why, why_cap, "could not find this program to test Windows' H.264 encoder");
		return false;
	}

	static const wchar_t switch_text[] = L"\" /probe-h264";
	wchar_t command[MAX_PATH + 32];
	command[0] = L'"';
	memcpy(command + 1, path, length * sizeof(wchar_t));
	memcpy(command + 1 + length, switch_text, sizeof switch_text);

	HANDLE job = CreateJobObjectW(NULL, NULL);
	if (job != NULL)
	{
		JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits;
		memset(&limits, 0, sizeof limits);
		limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
		if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof limits))
		{
			CloseHandle(job);
			job = NULL;
		}
	}

	STARTUPINFOW startup;
	memset(&startup, 0, sizeof startup);
	startup.cb = sizeof startup;
	PROCESS_INFORMATION process;
	memset(&process, 0, sizeof process);
	if (!CreateProcessW(path, command, NULL, NULL, FALSE, CREATE_SUSPENDED, NULL, NULL, &startup, &process))
	{
		say_why(why, why_cap, "could not start a process to test Windows' H.264 encoder",
		        HRESULT_FROM_WIN32(GetLastError()));
		if (job != NULL)
		{
			CloseHandle(job);
		}
		return false;
	}
	if (job != NULL && !AssignProcessToJobObject(job, process.hProcess))
	{
		CloseHandle(job);
		job = NULL;
	}
	ResumeThread(process.hThread);
	CloseHandle(process.hThread);
	*process_out = process.hProcess;
	*job_out = job;
	return true;
}

/* Answers from a child that has ended, or ends one that has run out of time. Under probe_lock. */
static void settle_probe(bool ended)
{
	DWORD code = 0;
	if (!ended)
	{
		(void)TerminateProcess(probe_process, 1);
		snprintf(probe_reason, sizeof probe_reason, "Windows' H.264 encoder hung in a test process");
	}
	else if (GetExitCodeProcess(probe_process, &code) && code != 0)
	{
		say_why(probe_reason, sizeof probe_reason, "Windows' H.264 encoder crashed in a test process", (HRESULT)code);
	}
	else
	{
		probe_safe = true;
	}
	CloseHandle(probe_process);
	probe_process = NULL;
	if (probe_job != NULL)
	{
		CloseHandle(probe_job);
		probe_job = NULL;
	}
	probe_at = probe_answered;
}

/* One look at the probe, never waiting: starts it if no one has, and settles it once the child has ended or run out of
   time. DD_TIMEOUT until it is answered. */
static dd_status look_at_probe(void)
{
	AcquireSRWLockExclusive(&probe_lock);
	if (probe_at == probe_unasked)
	{
		HANDLE process = NULL;
		HANDLE job = NULL;
		char why[sizeof probe_reason];
		why[0] = 0;
		probe_at = probe_starting;
		ReleaseSRWLockExclusive(&probe_lock);
		const bool started = start_probe(&process, &job, why, sizeof why);
		AcquireSRWLockExclusive(&probe_lock);
		if (started)
		{
			probe_process = process;
			probe_job = job;
			probe_started_ms = GetTickCount64();
			probe_at = probe_running;
		}
		else
		{
			/* A child that could not be started says nothing about the encoder, so the start is tried again; only the
			   last failure, after probe_start_attempts, is the answer. */
			memcpy(probe_reason, why, sizeof probe_reason);
			++probe_start_failures;
			probe_at = probe_start_failures < probe_start_attempts ? probe_unasked : probe_answered;
		}
	}
	if (probe_at == probe_running)
	{
		const bool ended = WaitForSingleObject(probe_process, 0) == WAIT_OBJECT_0;
		if (ended || GetTickCount64() - probe_started_ms >= probe_timeout_ms)
		{
			settle_probe(ended);
		}
	}
	const dd_status status = probe_at != probe_answered ? DD_TIMEOUT : probe_safe ? DD_OK : DD_UNSUPPORTED;
	ReleaseSRWLockExclusive(&probe_lock);
	return status;
}

dd_status lb_h264_check(bool wait, dd_error* reason)
{
	if (probing)
	{
		return DD_OK;
	}
	dd_status status = look_at_probe();
	while (wait && status == DD_TIMEOUT)
	{
		Sleep(probe_poll_ms);
		status = look_at_probe();
	}
	if (status == DD_TIMEOUT)
	{
		return dd_fail(reason, status, dd_string_cstr("Windows' H.264 encoder is being tested"));
	}
	/* An answer never changes, so its reason is read outside the lock. */
	return status == DD_OK ? DD_OK : dd_fail(reason, status, dd_string_cstr(probe_reason));
}

int lb_h264_run_probe(const dd_allocator* alloc)
{
	/* A crash is the failure being looked for, and must not stop on an error dialog. */
	SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
	probing = true;

	const HRESULT com = CoInitializeEx(NULL, COINIT_MULTITHREADED);
	const bool started = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_FULL));
	lb_h264_settings settings = lb_h264_default_settings();
	settings.width = probe_width;
	settings.height = probe_height;
	settings.frames_per_second = LB_PACKET_HZ;
	settings.kbit_per_second = LB_CALL_KBIT_PER_SECOND;
	settings.face_offset = LB_BASELINE_FACE_OFFSET;

	lb_plane frame;
	lb_plane picture;
	lb_bytes bytes;
	lb_plane_init(&frame, alloc);
	lb_plane_init(&picture, alloc);
	lb_bytes_init(&bytes, alloc);
	/* Errors are ordinary unavailability, which the caller meets and reports itself; only a crash or a hang changes
	   the outcome. */
	lb_h264_wire* wire = NULL;
	if (lb_plane_resize(&frame, settings.width, settings.height) &&
	    lb_h264_open(&settings, alloc, &wire, NULL) == DD_OK)
	{
		for (int32_t y = 0; y < frame.height; ++y)
		{
			for (int32_t x = 0; x < frame.width; ++x)
			{
				lb_plane_row(&frame, y)[x] = (uint8_t)((x * 3 + y * 5) & 0xff);
			}
		}
		const lb_rect face = lb_rect_from_size(100, 60, 120, 120);
		for (int32_t i = 0; i < 3; ++i)
		{
			if (lb_h264_encode(wire, &frame, &face, 1, &bytes, NULL) != DD_OK ||
			    lb_h264_decode(wire, lb_bytes_view(&bytes), &picture, NULL) != DD_OK)
			{
				break;
			}
		}
	}
	lb_h264_close(wire);
	lb_bytes_free(&bytes);
	lb_plane_free(&picture);
	lb_plane_free(&frame);
	if (started)
	{
		MFShutdown();
	}
	if (SUCCEEDED(com))
	{
		CoUninitialize();
	}
	return 0;
}

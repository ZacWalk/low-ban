/* The H.264 baseline where there is none: Linux and macOS. The baseline is the H.264 codec the operating system ships,
   and low-ban links no codec library of its own, so there the wire never opens and says why - as it does on a Windows
   machine whose encoder is missing - and what needs it is skipped. */
#include "baseline.h"

struct lb_h264_wire
{
	int32_t unused;
};

static const char unavailable[] = "this system has no H.264 codec low-ban can drive";

lb_h264_settings lb_h264_default_settings(void)
{
	lb_h264_settings s =
		{.width = 0, .height = 0, .frames_per_second = 15, .kbit_per_second = 0, .quantizer = 28, .face_offset = 0};
	return s;
}

dd_status lb_h264_open(const lb_h264_settings* settings, const dd_allocator* alloc, lb_h264_wire** out, dd_error* error)
{
	(void)settings;
	(void)alloc;
	*out = NULL;
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr(unavailable));
}

void lb_h264_close(lb_h264_wire* wire)
{
	(void)wire;
}

bool lb_h264_face_offset_active(const lb_h264_wire* wire)
{
	(void)wire;
	return false;
}

dd_status lb_h264_encode(lb_h264_wire* wire, const lb_plane* luma, const lb_rect* faces, int32_t face_count,
                         lb_bytes* bytes, dd_error* error)
{
	(void)wire;
	(void)luma;
	(void)faces;
	(void)face_count;
	lb_bytes_clear(bytes);
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the H.264 wire is not open"));
}

dd_status lb_h264_decode(lb_h264_wire* wire, dd_view_u8 bytes, lb_plane* picture, dd_error* error)
{
	(void)wire;
	(void)bytes;
	(void)picture;
	return dd_fail(error, DD_UNSUPPORTED, dd_string_cstr("the H.264 wire is not open"));
}

dd_status lb_h264_check(bool wait, dd_error* reason)
{
	(void)wait;
	return dd_fail(reason, DD_UNSUPPORTED, dd_string_cstr(unavailable));
}

int lb_h264_run_probe(const dd_allocator* alloc)
{
	(void)alloc;
	return 0;
}

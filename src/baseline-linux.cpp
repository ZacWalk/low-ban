// Linux's H.264 baseline: there is none. The baseline is the H.264 codec the operating system
// ships, and low-ban links no codec library of its own, so on Linux the wire never opens and says
// why - as it does on a Windows machine whose encoder is missing - and what needs it is skipped.
#include "baseline.h"

namespace
{
#ifdef __APPLE__
	constexpr const char* unavailable = "macOS H.264 baseline is not wired yet";
#else
	constexpr const char* unavailable = "Linux has no system H.264 codec";
#endif
}

struct h264_wire::impl
{
};

h264_wire::~h264_wire()
{
	close();
}

bool h264_wire::open(const h264_settings&, std::string& error)
{
	close();
	return h264_safe_to_use(error);
}

void h264_wire::close()
{
	delete state;
	state = nullptr;
}

bool h264_wire::is_open() const
{
	return state != nullptr;
}

bool h264_wire::face_offset_active() const
{
	return false;
}

bool h264_wire::encode(const image_u8&, const std::vector<rect_i>&, std::vector<uint8_t>& bytes, std::string& error)
{
	bytes.clear();
	error = "the H.264 wire is not open";
	return false;
}

bool h264_wire::decode(const std::vector<uint8_t>&, image_u8&, std::string& error)
{
	error = "the H.264 wire is not open";
	return false;
}

bool h264_safe_to_use(std::string& reason)
{
	reason = unavailable;
	return false;
}

int run_h264_probe()
{
	return 0;
}

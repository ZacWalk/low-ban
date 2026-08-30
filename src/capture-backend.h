// What capture.cpp shares with the platforms' capture backends, capture-windows.cpp and
// capture-linux.cpp. Like capture.h, it names no platform API.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "image.h"

// A YUV4MPEG2 stream with 4:2:0 chroma - the format the standard video test sequences are
// published in - read straight from its file a frame at a time, the same on every platform. Each
// stream is opened once.
class y4m_stream
{
public:
	y4m_stream() = default;

	y4m_stream(const y4m_stream&) = delete;
	y4m_stream& operator=(const y4m_stream&) = delete;

	bool open(const std::filesystem::path& path, int width, int height, std::string& error);

	// False at the end of the stream; `error` is set only when something went wrong.
	bool read(video_frame& frame, double& seconds, std::string& error);

private:
	std::ifstream file;
	int source_width = 0;
	int source_height = 0;
	int target_width = 0;
	int target_height = 0;
	double frame_seconds = 0.0;
	int frames = 0;
	std::vector<uint8_t> buffer;
};

// Whether a clip is a YUV4MPEG2 stream, by its extension.
bool is_y4m(const std::filesystem::path& path);

// What every platform's capture shares: YUV4MPEG2 replay, the scaling that frames a stream or a
// camera at the capture's shape, the conversion of camera buffers into planes, stills, which
// libdesktop decodes, and the thread console modes run their media work on.
#include "capture.h"
#include "capture-backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

#include "libdesktop/platform/image.h"
#include "libdesktop/platform/threads.h"

namespace
{
	bool read_line(std::istream& file, std::string& line)
	{
		line.clear();
		for (int c = file.get(); c != std::char_traits<char>::eof(); c = file.get())
		{
			if (c == '\n') return true;
			if (line.size() >= 1024) return false;
			line.push_back(static_cast<char>(c));
		}
		return !line.empty();
	}

	// Where each output sample along one axis reads from: the footprint it covers when
	// shrinking, so nothing aliases, or its two nearest neighbours when enlarging.
	struct resample_taps
	{
		std::vector<int> first;
		std::vector<std::vector<float>> weights;
	};

	resample_taps make_resample_taps(const int source, const int target)
	{
		resample_taps taps;
		taps.first.resize(static_cast<size_t>(target));
		taps.weights.resize(static_cast<size_t>(target));
		const double ratio = static_cast<double>(source) / target;
		for (int i = 0; i < target; ++i)
		{
			auto& weights = taps.weights[static_cast<size_t>(i)];
			if (ratio > 1.0)
			{
				const double start = i * ratio;
				const double end = start + ratio;
				const int first = static_cast<int>(std::floor(start));
				taps.first[static_cast<size_t>(i)] = first;
				for (int s = first; s < end && s < source; ++s)
					weights.push_back(
						static_cast<float>((std::min<double>(s + 1, end) - std::max<double>(s, start)) / ratio));
			}
			else
			{
				const double centre = std::max(0.0, (i + 0.5) * ratio - 0.5);
				const int first = std::min(static_cast<int>(centre), source - 1);
				const auto t = static_cast<float>(centre - first);
				taps.first[static_cast<size_t>(i)] = first;
				weights = {1.0f - t, t};
			}
		}
		return taps;
	}

	// The middle of a picture at another shape, on even pixels, as a camera of that shape would
	// frame it.
	struct frame_crop
	{
		int left = 0;
		int top = 0;
		int width = 0;
		int height = 0;
	};

	frame_crop centre_crop(const int sw, const int sh, const int tw, const int th)
	{
		int crop_width = sw;
		int crop_height = sh;
		if (static_cast<int64_t>(sw) * th > static_cast<int64_t>(sh) * tw)
			crop_width = static_cast<int>(static_cast<int64_t>(sh) * tw / th) & ~1;
		else crop_height = static_cast<int>(static_cast<int64_t>(sw) * th / tw) & ~1;
		return {(sw - crop_width) / 2 & ~1, (sh - crop_height) / 2 & ~1, crop_width, crop_height};
	}

	// A window of a plane scaled to fill `out`: each output sample averages the footprint it covers
	// where the window shrinks, so nothing aliases, and its two nearest samples where it grows.
	void resample_plane(const uint8_t* plane, const int stride, const int left, const int top, const int width,
	                    const int height, image_u8& out)
	{
		const resample_taps columns = make_resample_taps(width, out.width());
		const resample_taps rows = make_resample_taps(height, out.height());
		std::vector<float> horizontal(static_cast<size_t>(out.width()) * height);
		for (int y = 0; y < height; ++y)
		{
			const uint8_t* in = plane + static_cast<size_t>(top + y) * stride + left;
			for (int x = 0; x < out.width(); ++x)
			{
				const auto& weights = columns.weights[static_cast<size_t>(x)];
				const int first = columns.first[static_cast<size_t>(x)];
				float sum = 0.0f;
				for (size_t k = 0; k < weights.size(); ++k)
					sum += weights[k] * in[std::min(first + static_cast<int>(k), width - 1)];
				horizontal[static_cast<size_t>(y) * out.width() + x] = sum;
			}
		}
		for (int y = 0; y < out.height(); ++y)
		{
			const auto& weights = rows.weights[static_cast<size_t>(y)];
			const int first = rows.first[static_cast<size_t>(y)];
			for (int x = 0; x < out.width(); ++x)
			{
				float sum = 0.0f;
				for (size_t k = 0; k < weights.size(); ++k)
					sum += weights[k] *
					       horizontal[static_cast<size_t>(std::min(first + static_cast<int>(k), height - 1)) *
					                      out.width() +
					                  x];
				out(x, y) = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(sum)), 0, 255));
			}
		}
	}

	// Top-down BGRA pixels at the frame's size as the planes the camera delivers: BT.601 at video
	// range, chroma half width. `width` must be even.
	void frame_from_bgra(const uint8_t* pixels, const size_t stride, const int width, const int height,
	                     video_frame& frame)
	{
		const auto clamp_byte = [](const int value)
		{
			return static_cast<uint8_t>(std::clamp(value, 0, 255));
		};
		frame.luma.resize(width, height);
		frame.cb.resize(width / 2, height);
		frame.cr.resize(width / 2, height);
		for (int y = 0; y < height; ++y)
			for (int x = 0; x < width; x += 2)
			{
				int cb_sum = 0;
				int cr_sum = 0;
				for (int offset = 0; offset < 2; ++offset)
				{
					const uint8_t* pixel = pixels + static_cast<size_t>(y) * stride +
					                       static_cast<size_t>(x + offset) * 4;
					const int blue = pixel[0];
					const int green = pixel[1];
					const int red = pixel[2];
					frame.luma(x + offset, y) = clamp_byte(16 + ((66 * red + 129 * green + 25 * blue + 128) >> 8));
					cb_sum += 128 + ((-38 * red - 74 * green + 112 * blue + 128) >> 8);
					cr_sum += 128 + ((112 * red - 94 * green - 18 * blue + 128) >> 8);
				}
				frame.cb(x / 2, y) = clamp_byte(cb_sum / 2);
				frame.cr(x / 2, y) = clamp_byte(cr_sum / 2);
			}
	}
}

// A plain thread rather than one of libdesktop's long-running loops: it makes one call and is
// joined at once, with nothing to stop, wait for or wake.
int run_on_mta(const std::function<int()>& callback)
{
	int result = 1;
	std::exception_ptr callback_error;
	std::thread worker([&]
	{
		const platform::thread_init media(platform::thread_purpose::worker);
		if (!media.ready())
		{
			std::fprintf(stderr, "could not initialise the console MTA\n");
			return;
		}

		try
		{
			result = callback();
		}
		catch (...)
		{
			callback_error = std::current_exception();
		}
	});
	worker.join();
	if (callback_error) std::rethrow_exception(callback_error);
	return result;
}

bool is_y4m(const std::filesystem::path& path)
{
	const auto extension = path.extension().native();
	constexpr char wanted[] = ".y4m";
	if (extension.size() != sizeof(wanted) - 1) return false;
	for (size_t i = 0; i < extension.size(); ++i)
	{
		const auto c = extension[i];
		if ((c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c) != wanted[i]) return false;
	}
	return true;
}

// The stream's header: its size, its frame rate and 4:2:0 chroma, the only layout read here.
bool y4m_stream::open(const std::filesystem::path& path, const int width, const int height, std::string& error)
{
	file.open(path, std::ios::binary);
	if (!file.is_open())
	{
		error = "could not open the clip";
		return false;
	}

	std::string header;
	if (!read_line(file, header) || header.rfind("YUV4MPEG2 ", 0) != 0)
	{
		error = "the clip is not a YUV4MPEG2 stream";
		return false;
	}
	long rate = 0;
	long scale = 0;
	bool four_two_zero = true;
	for (size_t start = 10; start < header.size();)
	{
		size_t end = header.find(' ', start);
		if (end == std::string::npos) end = header.size();
		const std::string field = header.substr(start, end - start);
		if (!field.empty())
		{
			const char* value = field.c_str() + 1;
			if (field[0] == 'W') source_width = std::atoi(value);
			else if (field[0] == 'H') source_height = std::atoi(value);
			else if (field[0] == 'F')
			{
				char* colon = nullptr;
				rate = std::strtol(value, &colon, 10);
				scale = colon != nullptr && *colon == ':' ? std::strtol(colon + 1, nullptr, 10) : 0;
			}
			else if (field[0] == 'C') four_two_zero = field.rfind("C420", 0) == 0;
		}
		start = end + 1;
	}
	if (source_width <= 0 || source_height <= 0 || source_width % 2 != 0 || source_height % 2 != 0 ||
	    source_width > 8192 || source_height > 8192 || rate <= 0 || scale <= 0 || !four_two_zero)
	{
		error = "the clip is not an even-sized 4:2:0 stream with a frame rate";
		return false;
	}

	target_width = width;
	target_height = height;
	frame_seconds = static_cast<double>(scale) / static_cast<double>(rate);
	buffer.resize(static_cast<size_t>(source_width) * source_height * 3 / 2);
	return true;
}

bool y4m_stream::read(video_frame& frame, double& seconds, std::string& error)
{
	std::string marker;
	if (!read_line(file, marker)) return false;
	if (marker.rfind("FRAME", 0) != 0)
	{
		error = "a frame of the clip has no FRAME marker";
		return false;
	}
	if (!file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size())))
	{
		error = "the clip's last frame is cut short";
		return false;
	}

	// The middle of the frame at the capture's shape, as a camera of that shape would frame it.
	const int sw = source_width;
	const int sh = source_height;
	const int tw = target_width;
	const int th = target_height;
	const frame_crop crop = centre_crop(sw, sh, tw, th);

	const uint8_t* luma = buffer.data();
	const uint8_t* cb = luma + static_cast<size_t>(sw) * sh;
	const uint8_t* cr = cb + static_cast<size_t>(sw / 2) * (sh / 2);
	frame.luma.resize(tw, th);
	frame.cb.resize(tw / 2, th);
	frame.cr.resize(tw / 2, th);
	resample_plane(luma, sw, crop.left, crop.top, crop.width, crop.height, frame.luma);
	resample_plane(cb, sw / 2, crop.left / 2, crop.top / 2, crop.width / 2, crop.height / 2, frame.cb);
	resample_plane(cr, sw / 2, crop.left / 2, crop.top / 2, crop.width / 2, crop.height / 2, frame.cr);
	seconds = frames++ * frame_seconds;
	return true;
}

bool convert_camera_frame(const camera_layout& layout, const uint8_t* bytes, const size_t length, const int width,
                          const int height, video_frame& frame)
{
	if (width <= 0 || height <= 0 || width % 2 != 0) return false;

	// At the wanted size the buffer only has to be unpacked.
	const bool scaled = layout.width != width || layout.height != height;
	video_frame native;
	video_frame& unpacked = scaled ? native : frame;
	const bool decoded = layout.pixels == camera_pixels::yuyv
	                         ? decode_yuy2(unpacked, bytes, length, layout.width, layout.height, layout.stride)
	                         : decode_nv12(unpacked, bytes, length, layout.width, layout.height, layout.stride,
	                                       layout.height);
	if (!decoded || !scaled) return decoded;

	const frame_crop crop = centre_crop(layout.width, layout.height, width, height);
	if (crop.width < 2 || crop.height < 1) return false;
	frame.luma.resize(width, height);
	frame.cb.resize(width / 2, height);
	frame.cr.resize(width / 2, height);
	resample_plane(native.luma.data(), native.luma.width(), crop.left, crop.top, crop.width, crop.height, frame.luma);
	resample_plane(native.cb.data(), native.cb.width(), crop.left / 2, crop.top, crop.width / 2, crop.height, frame.cb);
	resample_plane(native.cr.data(), native.cr.width(), crop.left / 2, crop.top, crop.width / 2, crop.height, frame.cr);
	return true;
}

still_result load_still(const std::filesystem::path& path, const int width, const int height, video_frame& frame,
                        std::string& error)
{
	if (width <= 0 || height <= 0 || width % 2 != 0)
	{
		error = "a still is read at an even width";
		return still_result::failed;
	}

	// libdesktop names files in UTF-8 on every platform.
	const auto utf8 = path.lexically_normal().u8string();
	const core::file_path file{std::string(utf8.begin(), utf8.end())};
	const platform::image_load_result loaded = platform::load_image_file(file, platform::image_load_options{});
	if (!loaded.success())
	{
		error = loaded.diagnostic.empty() ? std::string("the picture could not be decoded") : loaded.diagnostic;
		return loaded.error == platform::image_load_error::unavailable ? still_result::unsupported
		                                                               : still_result::failed;
	}

	// Its blue, green and red at its own size, each then scaled to the frame's: eight bits a channel,
	// or the high byte of a wide picture's sixteen.
	const core::surface& picture = *loaded.image;
	const int source_width = static_cast<int>(picture.width());
	const int source_height = static_cast<int>(picture.height());
	const bool wide = core::is_wide(picture.format());
	if (source_width <= 0 || source_height <= 0 || (!wide && !core::is_packed(picture.format())))
	{
		error = "the picture decoded to pixels that cannot be converted";
		return still_result::failed;
	}

	std::array<image_u8, 3> channels;
	for (image_u8& channel : channels) channel.resize(source_width, source_height);
	for (int y = 0; y < source_height; ++y)
	{
		const uint8_t* row = picture.pixels_line(y);
		for (int x = 0; x < source_width; ++x)
		{
			if (wide)
			{
				// Red, green and blue in sixteen bits each, of which the high byte is kept.
				uint16_t rgb[3] = {};
				std::memcpy(rgb, row + static_cast<size_t>(x) * 8, sizeof(rgb));
				for (size_t c = 0; c < channels.size(); ++c)
					channels[c](x, y) = static_cast<uint8_t>(rgb[channels.size() - 1 - c] >> 8);
			}
			else
			{
				for (size_t c = 0; c < channels.size(); ++c) channels[c](x, y) = row[static_cast<size_t>(x) * 4 + c];
			}
		}
	}

	std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
	image_u8 scaled(width, height);
	for (size_t c = 0; c < channels.size(); ++c)
	{
		resample_plane(channels[c].data(), source_width, 0, 0, source_width, source_height, scaled);
		for (size_t i = 0; i < scaled.size(); ++i) pixels[i * 4 + c] = scaled.data()[i];
	}
	frame_from_bgra(pixels.data(), static_cast<size_t>(width) * 4, width, height, frame);
	return still_result::loaded;
}

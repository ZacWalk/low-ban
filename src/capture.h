// Webcam capture, recording and replay of short clips, and the stills the offline evaluation
// scores. Windows captures, records and replays through Media Foundation (capture-windows.cpp).
// Linux captures through V4L2, but ships no H.264 codec, so it neither records clips nor replays
// MP4 (capture-linux.cpp). Stills, which libdesktop decodes on both, YUV4MPEG2 replay and the
// conversions both backends share are capture.cpp's. YUY2 is requested because it is what
// webcams natively produce.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

#include "image.h"

// Runs backend-owned Media Foundation work on a fresh thread readied as libdesktop readies a
// worker's - on Windows, COM's multithreaded apartment, as the engine's threads are. The GUI
// entry point is STA, so console modes use this boundary rather than trying to change the
// apartment of the UI thread. Linux has no apartments: the callback still runs on a fresh
// thread, and every thread counts as an MTA.
int run_on_mta(const std::function<int()>& callback);
bool is_mta_thread();

// Process-wide Media Foundation lifetime. One instance must outlive every webcam. Nothing on Linux.
class media_foundation
{
public:
	media_foundation();
	// NOLINTNEXTLINE(performance-trivially-destructible): Windows' shuts Media Foundation down
	~media_foundation();

	media_foundation(const media_foundation&) = delete;
	media_foundation& operator=(const media_foundation&) = delete;

private:
	bool started = false;
};

// The first camera: the first to activate on Windows, the first V4L2 capture device on Linux.
class webcam
{
public:
	webcam() = default;
	~webcam();

	webcam(const webcam&) = delete;
	webcam& operator=(const webcam&) = delete;

	// Fails with "no camera was found" when there is none.
	bool open(int width, int height, std::string& error);
	void close();
	bool is_open() const;

	// Blocks until the next frame is available - on Linux for half a second at most. Returns false
	// on a dropped or malformed sample, or none; the caller should simply try again. When the
	// camera has stopped for good - taken by another application, unplugged - it also sets `error`
	// to say why, and every later read would fail the same way.
	bool read(video_frame& frame, std::string& error);

private:
	struct impl;
	impl* state = nullptr;
};

// Records frames to an MP4 file for `evaluate` to replay. The caller decides which frames to
// write and they are stamped at even intervals, so a clip always plays back at exactly
// `frames_per_second`. The H.264 inside is at a rate high enough to be a faithful source.
class clip_writer
{
public:
	clip_writer() = default;
	// NOLINTNEXTLINE(performance-trivially-destructible): Windows' finishes the file
	~clip_writer();

	clip_writer(const clip_writer&) = delete;
	clip_writer& operator=(const clip_writer&) = delete;

	// Whether this platform can record clips at all. Windows can, through Media Foundation's H.264
	// encoder, though open still fails where that encoder is unusable; Linux ships no H.264 encoder.
	static bool available();

	bool open(const std::filesystem::path& path, int width, int height, int frames_per_second, std::string& error);
	bool write(const video_frame& frame, std::string& error);

	// Finishes the file; one that is never closed cannot be played back.
	bool close(std::string& error);
	bool is_open() const;
	int frames() const;

private:
	struct impl;
	impl* state = nullptr;
};

// Plays a clip back as captured frames, each with its time in seconds: a clip recorded here, or
// a YUV4MPEG2 (.y4m) stream such as the standard video-conferencing test sequences, cropped to
// the capture's shape about its centre.
class clip_reader
{
public:
	clip_reader() = default;
	~clip_reader();

	clip_reader(const clip_reader&) = delete;
	clip_reader& operator=(const clip_reader&) = delete;

	// Frames come out at `width` x `height` whatever size the clip was recorded at. Linux has no
	// H.264 decoder to replay a recorded MP4, so it opens YUV4MPEG2 streams alone.
	bool open(const std::filesystem::path& path, int width, int height, std::string& error);

	// False at the end of the clip; `error` is set only when something went wrong.
	bool read(video_frame& frame, double& seconds, std::string& error);
	void close();

private:
	struct impl;
	impl* state = nullptr;
};

enum class still_result
{
	loaded,
	failed,      // missing, damaged or not a picture
	unsupported, // this platform cannot decode pictures at all
};

// A still picture - a PNG in samples/, or anything else the platform can decode - scaled to
// `width` x `height` and converted to planes as the camera delivers them: BT.601 at video range,
// chroma half width. libdesktop decodes it, through WIC on Windows, on any thread, and the whole
// picture, whatever its shape, is resampled to that size as a camera's frames are, averaging
// where it shrinks. `error` says why a picture was not loaded.
still_result load_still(const std::filesystem::path& path, int width, int height, video_frame& frame,
                        std::string& error);

// How a camera that hands over its own buffers - Linux's V4L2 - lays out a frame.
enum class camera_pixels
{
	yuyv, // packed Y0 Cb Y1 Cr, Windows' YUY2
	nv12, // a luma plane, then Cb Cr interleaved at half size in both directions
};

struct camera_layout
{
	camera_pixels pixels = camera_pixels::yuyv;
	int width = 0;
	int height = 0;
	int stride = 0; // bytes from one row to the next, in both of NV12's planes
};

// One camera buffer as the frame capture delivers: `width` x `height`, chroma half width. A
// camera that would not deliver that size has the middle of its picture at that shape scaled to
// it, as a y4m stream is. False when the buffer is too short for its layout.
bool convert_camera_frame(const camera_layout& layout, const uint8_t* bytes, size_t length, int width, int height,
                          video_frame& frame);

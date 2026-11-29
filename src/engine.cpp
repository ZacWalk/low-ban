#include "engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <system_error>

#include "libdesktop/platform.h"

#include "capture.h"

namespace
{
	// Exponential moving average over frame intervals.
	class frame_rate
	{
		std::chrono::steady_clock::time_point previous;
		bool primed = false;
		double interval_ms = 0.0;

	public:
		double tick()
		{
			const auto now = std::chrono::steady_clock::now();
			if (!primed)
			{
				previous = now;
				primed = true;
				return 0.0;
			}

			const double delta = std::chrono::duration<double, std::milli>(now - previous).count();
			previous = now;
			if (delta <= 0.0) return interval_ms > 0.0 ? 1000.0 / interval_ms : 0.0;

			interval_ms = interval_ms == 0.0 ? delta : interval_ms * 0.9 + delta * 0.1;
			return 1000.0 / interval_ms;
		}
	};

	double seconds_since(const std::chrono::steady_clock::time_point start)
	{
		return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	}

	// A new samples/clip-<local time>.mp4, beside the PNGs `evaluate` scores.
	std::filesystem::path new_clip_path(std::string& name)
	{
		const std::filesystem::path folder = samples_folder();
		std::error_code ignored;
		std::filesystem::create_directory(folder, ignored);

		const auto local = platform::utc_to_local(core::utc_now()).date();
		char file[96] = {};
		std::snprintf(file, sizeof(file), "clip-%04d%02d%02d-%02d%02d%02d.mp4", local.year, local.month, local.day,
		              local.hour, local.minute, local.second);
		name = file;
		return folder / name;
	}

	// What the status line calls a clip in samples/.
	std::string sample_name(const std::string& name)
	{
		return (std::filesystem::path("samples") / name).string();
	}

	// Whether a file is replayed as a clip rather than decoded as a still: a YUV4MPEG2 sequence or a recorded MP4.
	bool is_clip(const std::filesystem::path& path)
	{
		auto extension = path.extension().string();
		for (auto& c : extension) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		return extension == ".y4m" || extension == ".mp4";
	}
}

std::filesystem::path samples_folder()
{
	return platform::to_stream_path(platform::known_path(platform::known_folder::running_app_folder)) / ".." /
	       "samples";
}

engine::~engine()
{
	stop();
}

std::string engine::status() const
{
	std::lock_guard<std::mutex> guard(status_mutex);
	return status_text;
}

void engine::set_status(std::string text)
{
	{
		std::lock_guard<std::mutex> guard(status_mutex);
		status_text = std::move(text);
	}
	generation_.fetch_add(1);
}

std::shared_ptr<const render_state> engine::latest() const
{
	std::lock_guard<std::mutex> guard(output_mutex);
	return output;
}

void engine::start(const int width, const int height)
{
	begin([this, width, height](platform::worker_thread& self, platform::worker_thread* analysis)
	{ capture_loop(self, analysis, width, height); });
}

void engine::start_replay(const std::filesystem::path& source, const int width, const int height)
{
	begin([this, source, width, height](platform::worker_thread& self, platform::worker_thread* analysis)
	{ replay_loop(self, analysis, source, width, height); });
	std::lock_guard<std::mutex> guard(status_mutex);
	replay_text = source.filename().string();
}

std::string engine::replay_name() const
{
	std::lock_guard<std::mutex> guard(status_mutex);
	return replay_text;
}

void engine::begin(const std::function<void(platform::worker_thread&, platform::worker_thread*)>& source)
{
	// A pipeline already running stops first, so no capture thread outlives the analysis thread it wakes, and what it
	// showed and said goes with it.
	stop();
	{
		std::lock_guard<std::mutex> guard(output_mutex);
		output.reset();
	}
	{
		std::lock_guard<std::mutex> guard(source_mutex);
		source_frame.reset();
	}
	{
		std::lock_guard<std::mutex> guard(status_mutex);
		status_text.clear();
		replay_text.clear();
	}
	source_fps_.store(0.0);
	processed_fps_.store(0.0);
	generation_.fetch_add(1);

	// Each is a worker's thread, which on Windows is in COM's multithreaded apartment: Media Foundation's
	// synchronous reader and the H.264 baseline's transforms ask that of the thread that drives them.
	constexpr auto purpose = platform::thread_purpose::worker;
	analysis_thread = platform::start_thread("analysis", [this](platform::worker_thread& self) { analysis_loop(self); },
	                                         purpose);
	platform::worker_thread* const analysis = analysis_thread.get();
	capture_thread = platform::start_thread("capture", [source, analysis](platform::worker_thread& self)
	{ source(self, analysis); }, purpose);
	if (!analysis_thread || !capture_thread) set_status("the camera's threads could not be started");
}

void engine::stop()
{
	// Letting a thread go stops and joins it. The capture thread goes first: it wakes the analysis thread.
	capture_thread.reset();
	analysis_thread.reset();
}

void engine::capture_loop(platform::worker_thread& self, platform::worker_thread* const analysis, const int width,
                          const int height)
{
	webcam camera;
	clip_writer clip;
	std::string clip_name;
	double next_clip_frame = 0.0;
	std::string error;
	const auto started = std::chrono::steady_clock::now();

	const auto finish_clip = [&]
	{
		if (!clip.is_open()) return;
		const int frames = clip.frames();
		std::string clip_error;
		if (clip.close(clip_error))
			set_status("saved " + sample_name(clip_name) + " (" + std::to_string(frames) + " frames)");
		else set_status("clip not saved: " + clip_error);
	};

	if (camera.open(width, height, error))
	{
		frame_rate rate;
		filming_.store(true);

		while (!self.stopping())
		{
			auto frame = std::make_shared<video_frame>();
			if (!camera.read(*frame, error))
			{
				if (!error.empty()) break;
				self.wait(std::chrono::milliseconds(5));
				continue;
			}

			source_fps_.store(rate.tick());

			const double seconds = seconds_since(started);
			if (recording_.load() && !clip.is_open())
			{
				std::string clip_error;
				if (clip.open(new_clip_path(clip_name), frame->width(), frame->height(), packet_hz, clip_error))
				{
					next_clip_frame = seconds;
					set_status("recording " + sample_name(clip_name) + " - press Record clip again to stop");
				}
				else
				{
					recording_.store(false);
					set_status("could not record a clip: " + clip_error);
				}
			}
			else if (!recording_.load())
			{
				finish_clip();
			}

			// Written on an even cadence, so the clip replays at exactly its frame rate.
			if (clip.is_open() && seconds + 0.008 >= next_clip_frame)
			{
				std::string clip_error;
				if (!clip.write(*frame, clip_error))
				{
					std::string ignored;
					clip.close(ignored);
					recording_.store(false);
					set_status("recording stopped: " + clip_error);
				}
				next_clip_frame += 1.0 / packet_hz;
				if (next_clip_frame <= seconds) next_clip_frame = seconds + 1.0 / packet_hz;
			}

			publish(std::move(frame), analysis);
		}
	}

	// A clip that is never finished cannot be played back, so a camera that stops
	// mid-recording still leaves a usable file.
	filming_.store(false);
	finish_clip();
	recording_.store(false);

	if (!error.empty())
	{
		source_fps_.store(0.0);
		set_status("camera unavailable: " + error);
	}
}

void engine::publish(std::shared_ptr<video_frame> frame, platform::worker_thread* const analysis)
{
	{
		std::lock_guard<std::mutex> guard(source_mutex);
		source_frame = std::move(frame);
	}
	if (analysis != nullptr) analysis->wake();
}

void engine::replay_loop(platform::worker_thread& self, platform::worker_thread* const analysis,
                         const std::filesystem::path& source, const int width, const int height)
{
	frame_rate rate;
	std::string error;
	const std::string name = source.filename().string();

	if (!is_clip(source))
	{
		// A still is shown as a camera pointed at it would show it: the same picture, a call's packet rate.
		video_frame still;
		if (load_still(source, width, height, still, error) != still_result::loaded)
		{
			set_status("cannot replay " + name + ": " + error);
			return;
		}
		while (!self.stopping())
		{
			source_fps_.store(rate.tick());
			publish(std::make_shared<video_frame>(still), analysis);
			self.wait(std::chrono::milliseconds(1000 / packet_hz));
		}
		return;
	}

	// A clip plays at its own rate, each frame at its time, and from its start again whenever it ends.
	while (!self.stopping())
	{
		clip_reader reader;
		if (!reader.open(source, width, height, error))
		{
			set_status("cannot replay " + name + ": " + error);
			return;
		}
		const auto started = std::chrono::steady_clock::now();
		video_frame frame;
		double seconds = 0.0;
		double first = -1.0;
		int frames = 0;
		while (!self.stopping() && reader.read(frame, seconds, error))
		{
			if (first < 0.0) first = seconds;
			const auto due = started + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
										   std::chrono::duration<double>(seconds - first));
			while (!self.stopping() && std::chrono::steady_clock::now() < due)
				self.wait(
					std::chrono::duration_cast<std::chrono::milliseconds>(due - std::chrono::steady_clock::now()) +
					std::chrono::milliseconds(1));
			source_fps_.store(rate.tick());
			publish(std::make_shared<video_frame>(frame), analysis);
			++frames;
		}
		if (!error.empty() || frames == 0)
		{
			set_status("cannot replay " + name + ": " + (error.empty() ? std::string("it holds no frames") : error));
			return;
		}
	}
}

void engine::analysis_loop(platform::worker_thread& self)
{
	// The H.264 baseline's transforms are COM objects, created and used on this thread only.
	frame_rate rate;
	call_session session;
	std::shared_ptr<const video_frame> previous;
	std::string baseline_status;
	const auto started = std::chrono::steady_clock::now();

	while (!self.stopping())
	{
		std::shared_ptr<const video_frame> frame;
		{
			std::lock_guard<std::mutex> guard(source_mutex);
			frame = source_frame;
		}

		// Nothing new until the capture thread publishes a frame, which wakes this one.
		if (!frame || frame == previous)
		{
			self.wait(std::chrono::milliseconds::max());
			continue;
		}
		previous = frame;

		const double seconds = seconds_since(started);
		face_analysis faces;
		if (show_faces()) faces = analyse_faces(detector, frame->luma);

		auto state = std::make_shared<render_state>();
		yuv_to_bgra(*frame, state->source_bgra);
		session_options options;
		session.process(*frame, seconds, faces, &detector, options, *state);

		// A missing baseline is worth one status line, not one per frame.
		if (state->baseline_status != baseline_status)
		{
			baseline_status = state->baseline_status;
			if (!baseline_status.empty()) set_status(baseline_status);
		}

		processed_fps_.store(rate.tick());

		{
			std::lock_guard<std::mutex> guard(output_mutex);
			output = std::move(state);
		}
		generation_.fetch_add(1);
	}
}

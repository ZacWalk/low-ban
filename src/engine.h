// The processing pipeline.
//
// Three participants, each with one job:
//   capture thread  - pulls frames from the camera, and records them to a clip on request; or replays a
//                     clip or a still in its place
//   analysis thread - finds faces and their landmarks, and runs both wires of the call session
//   UI thread       - only ever blits the most recent finished result
// The capture and analysis threads are libdesktop's long-running loops (platform::start_thread). The threads
// exchange whole immutable frames through `engine::latest`, so no partially updated state can ever reach the screen.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "libdesktop/platform/tasks.h"

#include "face.h"
#include "image.h"
#include "session.h"

class engine
{
public:
	engine() = default;
	~engine();

	engine(const engine&) = delete;
	engine& operator=(const engine&) = delete;

	// Starts the capture and analysis threads. Failures (no camera) are reported through
	// `status` rather than preventing the window from running.
	void start(int width, int height);
	// Starts them with a clip - a .y4m sequence, or a recorded .mp4 where the platform replays one -
	// or a still picture in place of the camera, played from its start again whenever it ends: what
	// an agent session, which films no one, shows. The camera stays off and nothing is recorded.
	void start_replay(const std::filesystem::path& source, int width, int height);
	// Stops and joins both threads, the capture thread first, so a clip being recorded is finished.
	void stop();

	void set_show_faces(const bool v) { show_faces_.store(v); }
	bool show_faces() const { return show_faces_.load(); }

	// Records the camera to samples/clip-<time>.mp4 until switched off again.
	void set_recording(const bool v) { recording_.store(v); }
	bool recording() const { return recording_.load(); }
	// Whether a camera is open and filming, which is what a clip records.
	bool filming() const { return filming_.load(); }
	// The file a replay shows, by its name; empty while the camera is the source.
	std::string replay_name() const;

	std::shared_ptr<const render_state> latest() const;
	// Changes whenever there is something new to paint: a published frame or a new status.
	// The window repaints on a change, so a status reported while no frames arrive - the
	// camera unavailable - still reaches the screen.
	uint64_t generation() const { return generation_.load(); }

	double source_fps() const { return source_fps_.load(); }
	double processed_fps() const { return processed_fps_.load(); }

	std::string status() const;

private:
	// `analysis` is woken for each frame published; the capture thread stops before it does.
	void capture_loop(platform::worker_thread& self, platform::worker_thread* analysis, int width, int height);
	void replay_loop(platform::worker_thread& self, platform::worker_thread* analysis,
	                 const std::filesystem::path& source, int width, int height);
	void analysis_loop(platform::worker_thread& self);
	// Hands a frame to the analysis thread and wakes it.
	void publish(std::shared_ptr<video_frame> frame, platform::worker_thread* analysis);
	// Clears what was shown and said, then starts the analysis thread and the source's.
	void begin(const std::function<void(platform::worker_thread&, platform::worker_thread*)>& source);
	void set_status(std::string text);

	std::atomic<bool> show_faces_{true};
	std::atomic<bool> recording_{false};
	std::atomic<bool> filming_{false};

	std::atomic<double> source_fps_{0.0};
	std::atomic<double> processed_fps_{0.0};
	std::atomic<uint64_t> generation_{0};

	mutable std::mutex source_mutex;
	std::shared_ptr<const video_frame> source_frame;

	mutable std::mutex output_mutex;
	std::shared_ptr<const render_state> output;

	mutable std::mutex status_mutex;
	std::string status_text;
	std::string replay_text;

	// Used only by the analysis thread: the source's faces, then the receivers' to measure them.
	face_detector detector;

	platform::worker_thread_ptr capture_thread;
	platform::worker_thread_ptr analysis_thread;
};

// The samples folder, beside the folder the executable is in: the stills and clips `evaluate`
// scores, and where the Record clip button saves.
std::filesystem::path samples_folder();

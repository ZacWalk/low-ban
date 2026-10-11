/* The processing pipeline.

   Three participants, each with one job:
     capture thread  - pulls frames from the camera, and records them to a clip on request; or replays a clip or a
                       still in its place
     analysis thread - finds faces and their landmarks, and runs both wires of the call session
     UI thread       - only ever shows the most recent finished result
   The capture thread hands each frame to the analysis thread by swapping it into one slot under a lock, and the
   analysis thread swaps each finished result whole into another, which the UI copies out into room it reserved
   first: no partly updated state can reach the screen, and no lock is held across a decode or an allocation. */
#ifndef LB_ENGINE_H
#define LB_ENGINE_H

#include "session.h"
#include "libdesktop/sys/tasks.h"

#ifdef __cplusplus
extern "C"
{
#endif

enum
{
	/* The longest path the engine replays or records to, in bytes. */
	LB_PATH_CAP = 1024,
	/* The longest status line, in bytes. */
	LB_STATUS_CAP = 512
};

typedef struct lb_engine lb_engine;

/* The engine and its face detector, from alloc, which every buffer the engine holds comes from too. Nothing runs until
   a start. */
dd_status lb_engine_create(sys_tasks* tasks, const dd_allocator* alloc, lb_engine** out, dd_error* error);
/* Stops the threads first. Call after the UI loop, before destroying tasks. Null is ignored. */
void lb_engine_destroy(lb_engine* engine);

/* Starts the capture and analysis threads at width by height. Failures - no camera - are reported through the status
   rather than preventing the window from running. */
dd_status lb_engine_start(lb_engine* engine, int32_t width, int32_t height);
/* Starts them with a clip - a .y4m sequence, or a recorded .mp4 where the platform replays one - or a still picture in
   place of the camera, played from its start again whenever it ends: what an agent session, which films no one,
   shows. The camera stays off and nothing is recorded. */
dd_status lb_engine_start_replay(lb_engine* engine, dd_string source, int32_t width, int32_t height);
/* Source requests return without waiting. While a source retires, only the newest request is kept. */
dd_status lb_engine_stop(lb_engine* engine);
bool lb_engine_transitioning(const lb_engine* engine);
/* Apply a completed stop or switch on the UI thread. */
void lb_engine_poll(lb_engine* engine);

/* Face priority: whether the analysis thread finds faces and spends the call's bits on them. The UI thread owns it -
   the Face priority command, from the window or an agent, sets it there - and the analysis thread only reads it, once
   a frame, so a frame keeps the setting it was begun with and the next takes the new one. */
void lb_engine_set_show_faces(lb_engine* engine, bool show);
bool lb_engine_show_faces(const lb_engine* engine);

/* Records the camera to clip-<time>.mp4 in the clips folder until switched off again; while Windows' H.264 encoder is still being
   tested, from the first frame after it is answered. */
void lb_engine_set_recording(lb_engine* engine, bool recording);
bool lb_engine_recording(const lb_engine* engine);
/* Whether a camera is open and filming, which is what a clip records. */
bool lb_engine_filming(const lb_engine* engine);
/* Whether camera capture failed and can be restarted, until the source is stopped or started again. */
bool lb_engine_camera_failed(const lb_engine* engine);

/* The file a replay shows, by its name, written into storage; empty while the camera is the source. */
dd_string lb_engine_replay_name(lb_engine* engine, dd_slice_u8 storage);
/* What the pipeline last said, written into storage; empty when it has said nothing. */
dd_string lb_engine_status(lb_engine* engine, dd_slice_u8 storage);

/* Copies the latest finished result into out, which must have been initialised. DD_OK when it was copied; DD_NOT_FOUND
   when there is none yet, or while the source retires; DD_NO_MEMORY when out's room was refused, which is not the same
   as there being no picture, and what out held stays as it was. */
dd_status lb_engine_latest(lb_engine* engine, lb_render_state* out);
/* Whether there is a finished result, without copying it. */
bool lb_engine_has_output(lb_engine* engine);
/* Changes whenever there is something new to show: a published result or a new status. The window repaints on a
   change, so a status reported while no frames arrive - the camera unavailable - still reaches the screen. */
uint64_t lb_engine_generation(const lb_engine* engine);

double lb_engine_source_fps(lb_engine* engine);
double lb_engine_processed_fps(lb_engine* engine);

/* The folder an executable's folder stands for: the one holding the app's bundle when the executable is inside one, as
   macOS's <name>.app/Contents/MacOS is, and otherwise the folder itself. A view into folder. */
dd_string lb_outside_bundle(dd_string folder);

/* The samples folder, beside the folder the executable is in - the stills and clips the evaluation scores -
   written into storage. Empty when the executable's folder cannot be found. */
dd_string lb_samples_folder(dd_slice_u8 storage);
/* low-ban in the user's Videos folder, where the Record clip button saves, written into storage. It may not exist yet.
   Empty when the system names no Videos folder. */
dd_string lb_clips_folder(dd_slice_u8 storage);

/* Whether a file is replayed as a clip rather than decoded as a still: a YUV4MPEG2 sequence or a recorded MP4. */
bool lb_is_clip(dd_string path);

#ifdef __cplusplus
}
#endif

#endif

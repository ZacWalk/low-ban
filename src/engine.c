#include "engine.h"

#include "capture.h"

#include "libdesktop/platform/app.h"
#include "libdesktop/sys/atomic.h"
#include "libdesktop/sys/known.h"
#include "libdesktop/sys/log.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/sync.h"
#include "libdesktop/sys/thread.h"
#include "libdesktop/sys/time.h"
#include "libdesktop/sys/transfer.h"
#include "libdesktop/text/compare.h"
#include "libdesktop/text/date.h"
#include "libdesktop/text/strings.h"

#include <stdio.h>
#include <string.h>

enum
{
	NAME_CAP = 256,
	/* How long the capture thread waits for a camera that has no frame yet. */
	CAMERA_RETRY_MS = 5,
	CAMERA_STALL_SECONDS = 5
};

typedef struct lb_source_request
{
	bool start;
	int32_t width;
	int32_t height;
	char path[LB_PATH_CAP]; /* Empty for the camera. */
} lb_source_request;

/* A newest-wins slot: one value that a producer and a consumer on two threads share under one lock. The producer swaps its
   value in, which moves the sequence on, and gets back what the slot held to overwrite next, so nothing is copied and
   nothing queues. A consumer takes the value only when the sequence has moved past the one it last took, so a value that
   waits is replaced by a newer one, never handed on late. A sequence of zero is an empty slot. */
typedef struct lb_slot
{
	sys_mutex lock;
	uint64_t sequence;
} lb_slot;

struct lb_engine
{
	const dd_allocator* alloc;
	/* Used only by the analysis thread: the source's faces, then the receivers' to measure them. */
	lb_face_detector* detector;

	sys_thread capture;
	sys_thread analysis;
	bool capture_running;
	bool analysis_running;
	uint32_t stopping;    /* atomic: set while the threads are asked to end */
	sys_event wake;       /* auto-reset: a frame published, or the threads asked to end */
	sys_event stop_event; /* manual-reset: the capture thread's waits end at it */

	/* The UI owns source requests; a single strand joins the old source and publishes retired. */
	sys_task retire_slot;
	sys_queue retire_queue;
	sys_queue* retire_queues[1];
	sys_strand retire_strand;
	lb_source_request pending;
	uint32_t retiring; /* atomic: set and cleared by the UI thread, read by any */
	uint32_t retired;

	uint32_t show_faces;    /* atomic: set by the UI thread, read by the analysis thread once a frame */
	uint32_t recording;     /* atomic: set by the UI thread, read and cleared by the capture thread */
	uint32_t filming;       /* atomic: set by the capture thread while a camera is open */
	uint32_t camera_failed; /* atomic: set by the capture thread, cleared by a stop */
	uintptr_t generation;   /* atomic: moved by every thread that changes what a pane shows */

	/* Set by the UI thread while the media threads are stopped, and read-only while they run. */
	int32_t width;
	int32_t height;
	bool replay;
	char source_path[LB_PATH_CAP];

	/* The source slot, between the capture thread, which swaps each frame in, and the analysis thread, which takes the
	   newest. Frames move whole rather than being shared, and only the swap runs under the lock, so neither side ever
	   waits on the other's work. */
	lb_slot source_slot;
	lb_frame source;

	/* The output slot, between the analysis thread, which swaps each finished result in, and the UI thread, which
	   copies it out into room it reserved first. The UI thread copies rather than takes the result, since the window and
	   the agent's tools each keep the one they show. */
	lb_slot output_slot;
	lb_render_state output;

	/* What the pipeline says, written by any of the three threads and read by the UI thread, a line at a time. */
	sys_mutex status_lock;
	char status[LB_STATUS_CAP];
	char replay_name[NAME_CAP];
	double source_fps;
	double processed_fps;
};

/* ---- Small things ---------------------------------------------------------------------------------------------- */

/* An exponential moving average over frame intervals. */
typedef struct frame_rate
{
	uint64_t previous;
	bool primed;
	double interval_ms;
} frame_rate;

static double frame_rate_tick(frame_rate* r)
{
	const uint64_t now = sys_monotonic_ns();
	double delta;
	if (!r->primed)
	{
		r->previous = now;
		r->primed = true;
		return 0.0;
	}
	delta = (double)(now - r->previous) / 1e6;
	r->previous = now;
	if (delta <= 0.0)
	{
		return r->interval_ms > 0.0 ? 1000.0 / r->interval_ms : 0.0;
	}
	r->interval_ms = r->interval_ms == 0.0 ? delta : r->interval_ms * 0.9 + delta * 0.1;
	return 1000.0 / r->interval_ms;
}

static double seconds_since(uint64_t start_ns)
{
	return (double)(sys_monotonic_ns() - start_ns) / 1e9;
}

static dd_string copy_out(dd_string text, dd_slice_u8 storage)
{
	if (storage.len == 0)
	{
		return dd_string_make(NULL, 0);
	}
	const size_t n = text.len < storage.len ? text.len : storage.len - 1;
	if (n != 0)
	{
		memcpy(storage.p, text.p, n);
	}
	storage.p[n] = '\0';
	return dd_string_make(storage.p, n);
}

static void copy_into(char* dst, size_t cap, dd_string text)
{
	const size_t n = text.len < cap ? text.len : cap - 1;
	if (n != 0)
	{
		memcpy(dst, text.p, n);
	}
	dst[n] = 0;
}

dd_string lb_outside_bundle(dd_string folder)
{
	static const char inside[] = "/Contents/MacOS";
	const size_t n = sizeof inside - 1;
	dd_string bundle;
	if (folder.len <= n || memcmp(folder.p + folder.len - n, inside, n) != 0)
	{
		return folder;
	}
	bundle = dd_string_make(folder.p, folder.len - n);
	return txt_icmp(sys_path_extension(bundle), dd_string_cstr(".app")) == 0 ? sys_path_folder(bundle) : folder;
}

dd_string lb_samples_folder(dd_slice_u8 storage)
{
	uint8_t folder[LB_PATH_CAP];
	dd_string exe;
	int n;
	if (sys_folder_path(SYS_FOLDER_EXECUTABLE, dd_slice_u8_make(folder, sizeof folder), &exe, NULL) != DD_OK ||
	    storage.len == 0)
	{
		return dd_string_make(NULL, 0);
	}
	exe = lb_outside_bundle(exe);
	n = snprintf((char*)storage.p, storage.len, "%.*s/../samples", (int)exe.len, (const char*)exe.p);
	if (n <= 0 || (size_t)n >= storage.len)
	{
		storage.p[0] = 0;
		return dd_string_make(NULL, 0);
	}
	return dd_string_make(storage.p, (size_t)n);
}

dd_string lb_clips_folder(dd_slice_u8 storage)
{
	uint8_t folder[LB_PATH_CAP];
	dd_string videos;
	int n;
	if (sys_known_folder_path(SYS_KNOWN_VIDEO, dd_slice_u8_make(folder, sizeof folder), &videos, NULL) != DD_OK ||
	    videos.len == 0 || storage.len == 0)
	{
		return dd_string_make(NULL, 0);
	}
	n = snprintf((char*)storage.p, storage.len, "%.*s/low-ban", (int)videos.len, (const char*)videos.p);
	if (n <= 0 || (size_t)n >= storage.len)
	{
		storage.p[0] = 0;
		return dd_string_make(NULL, 0);
	}
	return dd_string_make(storage.p, (size_t)n);
}

bool lb_is_clip(dd_string path)
{
	const dd_string extension = sys_path_extension(path);
	return txt_icmp(extension, dd_string_cstr(".y4m")) == 0 || txt_icmp(extension, dd_string_cstr(".mp4")) == 0;
}

/* A new clip-<local time>.mp4 in the clips folder, which is made if need be: its path, and its name. */
static bool new_clip_path(char* path, size_t path_cap, char* name, size_t name_cap)
{
	uint8_t folder_storage[LB_PATH_CAP];
	const dd_string folder = lb_clips_folder(dd_slice_u8_make(folder_storage, sizeof folder_storage));
	int64_t local = 0;
	txt_date date;
	txt_day day;
	int n;
	if (folder.len == 0)
	{
		return false;
	}
	(void)sys_dir_create_chain(folder, NULL);
	if (sys_utc_to_local(sys_utc_now(), &local) != DD_OK)
	{
		local = sys_utc_now();
	}
	date.intervals = (uint64_t)local;
	day = txt_date_to_day(date);
	n = snprintf(name, name_cap, "clip-%04d%02d%02d-%02d%02d%02d.mp4", (int)day.year, (int)day.month, (int)day.day,
	             (int)day.hour, (int)day.minute, (int)day.second);
	if (n <= 0 || (size_t)n >= name_cap)
	{
		return false;
	}
	n = snprintf(path, path_cap, "%.*s/%s", (int)folder.len, (const char*)folder.p, name);
	return n > 0 && (size_t)n < path_cap;
}

static void bump(lb_engine* e)
{
	(void)sys_atomic_add_uptr(&e->generation, 1);
}

static void set_status(lb_engine* e, const char* text)
{
	sys_mutex_lock_exclusive(&e->status_lock);
	const bool failed = sys_atomic_load_u32(&e->camera_failed) != 0;
	if (!failed)
	{
		copy_into(e->status, sizeof e->status, dd_string_cstr(text));
	}
	sys_mutex_unlock_exclusive(&e->status_lock);
	if (!failed)
	{
		bump(e);
	}
}

/* Clears the status where it still says text, which has stopped being true; anything said since stays. */
static void withdraw_status(lb_engine* e, const char* text)
{
	sys_mutex_lock_exclusive(&e->status_lock);
	const bool withdrawn = sys_atomic_load_u32(&e->camera_failed) == 0 && strcmp(e->status, text) == 0;
	if (withdrawn)
	{
		e->status[0] = 0;
	}
	sys_mutex_unlock_exclusive(&e->status_lock);
	if (withdrawn)
	{
		bump(e);
	}
}

static void fail_camera(lb_engine* e, const char* reason)
{
	sys_mutex_lock_exclusive(&e->status_lock);
	(void)snprintf(e->status, sizeof e->status, "camera unavailable: %s", reason);
	e->source_fps = 0.0;
	sys_atomic_store_u32(&e->camera_failed, 1);
	sys_mutex_unlock_exclusive(&e->status_lock);
	bump(e);
}

static void set_fps(lb_engine* e, double* field, double fps)
{
	sys_mutex_lock_exclusive(&e->status_lock);
	*field = fps;
	sys_mutex_unlock_exclusive(&e->status_lock);
}

static bool stopping(const lb_engine* e)
{
	return sys_atomic_load_u32(&e->stopping) != 0;
}

static bool retiring(const lb_engine* e)
{
	return sys_atomic_load_u32(&e->retiring) != 0;
}

static void signal_stop(lb_engine* e)
{
	sys_atomic_store_u32(&e->stopping, 1);
	sys_event_set(&e->stop_event);
	sys_event_set(&e->wake);
}

/* Waits up to ms, or until the threads are asked to end. */
static void pause_for(lb_engine* e, uint32_t ms)
{
	(void)sys_event_wait(&e->stop_event, ms);
}

/* Swaps the bytes of two values of the same type, size bytes each: a slot's value and the caller's trade places whole. */
static void swap_bytes(void* a, void* b, size_t size)
{
	uint8_t* p = (uint8_t*)a;
	uint8_t* q = (uint8_t*)b;
	for (size_t i = 0; i < size; ++i)
	{
		const uint8_t t = p[i];
		p[i] = q[i];
		q[i] = t;
	}
}

/* Swaps value into shared under the slot's lock: value comes back holding what the slot held, for the producer to
   overwrite next, and the sequence moves on. */
static void slot_put(lb_slot* slot, void* shared, void* value, size_t size)
{
	sys_mutex_lock_exclusive(&slot->lock);
	swap_bytes(shared, value, size);
	slot->sequence += 1;
	sys_mutex_unlock_exclusive(&slot->lock);
}

/* Swaps shared into held when the slot holds something newer than seen, and moves seen on to it. False, nothing
   swapped, when the consumer has taken everything there is. */
static bool slot_take(lb_slot* slot, void* shared, void* held, size_t size, uint64_t* seen)
{
	bool fresh;
	sys_mutex_lock_exclusive(&slot->lock);
	fresh = slot->sequence != *seen;
	if (fresh)
	{
		swap_bytes(shared, held, size);
		*seen = slot->sequence;
	}
	sys_mutex_unlock_exclusive(&slot->lock);
	return fresh;
}

/* Hands a frame to the analysis thread by swapping it into the slot, and wakes it. frame comes back holding whatever
   the slot held - the frame the analysis thread last finished with, or one it never took - for the next read to
   overwrite. */
static void publish(lb_engine* e, lb_frame* frame)
{
	slot_put(&e->source_slot, &e->source, frame, sizeof *frame);
	sys_event_set(&e->wake);
}

/* ---- The capture thread ---------------------------------------------------------------------------------------- */

typedef struct recording
{
	lb_clip_writer* clip;
	char name[96];
	double next_frame;
	bool waiting; /* asked for while the encoder is still being tested, so the clip opens on a later frame */
} recording;

static void finish_clip(lb_engine* e, recording* r)
{
	char text[LB_STATUS_CAP];
	dd_error error;
	int32_t frames;
	if (r->clip == NULL)
	{
		return;
	}
	frames = lb_clip_writer_frames(r->clip);
	memset(&error, 0, sizeof error);
	if (lb_clip_writer_close(r->clip, &error) == DD_OK)
	{
		(void)snprintf(text, sizeof text, "saved Videos/low-ban/%s (%d frames)", r->name, (int)frames);
	}
	else
	{
		(void)snprintf(text, sizeof text, "clip not saved: %s", error.text);
		/* A switch or close may hide this source's status before the writer finishes. */
		sys_log_write(pf_log(), SYS_LOG_MESSAGE, dd_string_cstr("recording"), dd_string_cstr(text));
	}
	r->clip = NULL;
	set_status(e, text);
}

static void record_frame(lb_engine* e, recording* r, const lb_frame* frame, double seconds)
{
	char text[LB_STATUS_CAP];
	dd_error error;
	memset(&error, 0, sizeof error);
	if (sys_atomic_load_u32(&e->recording) != 0 && r->clip == NULL)
	{
		char path[LB_PATH_CAP];
		dd_status status = DD_NOT_FOUND;
		if (new_clip_path(path, sizeof path, r->name, sizeof r->name))
		{
			status = lb_clip_writer_open(dd_string_cstr(path), lb_frame_width(frame), lb_frame_height(frame),
			                             LB_PACKET_HZ, e->alloc, &r->clip, &error);
		}
		else
		{
			(void)dd_fail(&error, DD_NOT_FOUND, dd_string_cstr("the Videos folder could not be found"));
		}
		if (status == DD_OK)
		{
			r->waiting = false;
			r->next_frame = seconds;
			(void)snprintf(text, sizeof text, "recording Videos/low-ban/%s - press Record clip again to stop", r->name);
			set_status(e, text);
		}
		else if (status == DD_TIMEOUT)
		{
			if (!r->waiting)
			{
				r->waiting = true;
				(void)snprintf(text, sizeof text, "recording waits: %s", error.text);
				set_status(e, text);
			}
		}
		else
		{
			r->waiting = false;
			r->clip = NULL;
			sys_atomic_store_u32(&e->recording, 0);
			(void)snprintf(text, sizeof text, "could not record a clip: %s", error.text);
			set_status(e, text);
		}
	}
	else if (sys_atomic_load_u32(&e->recording) == 0)
	{
		if (r->waiting)
		{
			r->waiting = false;
			set_status(e, "no clip recorded");
		}
		finish_clip(e, r);
	}

	/* Written on an even cadence, so the clip replays at exactly its frame rate. */
	if (r->clip != NULL && seconds + 0.008 >= r->next_frame)
	{
		if (lb_clip_writer_write(r->clip, frame, &error) != DD_OK)
		{
			dd_error ignored;
			(void)lb_clip_writer_close(r->clip, &ignored);
			r->clip = NULL;
			sys_atomic_store_u32(&e->recording, 0);
			(void)snprintf(text, sizeof text, "recording stopped: %s", error.text);
			set_status(e, text);
		}
		r->next_frame += 1.0 / LB_PACKET_HZ;
		if (r->next_frame <= seconds)
		{
			r->next_frame = seconds + 1.0 / LB_PACKET_HZ;
		}
	}
}

static void capture_loop(lb_engine* e)
{
	lb_webcam* camera = NULL;
	recording r;
	lb_frame frame;
	dd_error error;
	bool failed = false;
	const uint64_t started = sys_monotonic_ns();
	memset(&r, 0, sizeof r);
	memset(&error, 0, sizeof error);
	lb_frame_init(&frame, e->alloc);

	if (stopping(e))
	{
		lb_frame_free(&frame);
		return;
	}
	if (lb_webcam_open(e->width, e->height, e->alloc, &camera, &error) == DD_OK)
	{
		frame_rate rate;
		double last_frame = seconds_since(started);
		memset(&rate, 0, sizeof rate);
		sys_atomic_store_u32(&e->filming, 1);
		while (!stopping(e))
		{
			bool got = false;
			double seconds;
			if (lb_webcam_read(camera, &frame, &got, &error) != DD_OK)
			{
				failed = true;
				break;
			}
			if (stopping(e))
			{
				break;
			}
			if (!got)
			{
				if (seconds_since(started) - last_frame >= CAMERA_STALL_SECONDS)
				{
					(void)dd_fail(&error, DD_IO, dd_string_cstr("the camera stopped delivering frames"));
					failed = true;
					break;
				}
				pause_for(e, CAMERA_RETRY_MS);
				continue;
			}
			set_fps(e, &e->source_fps, frame_rate_tick(&rate));
			seconds = seconds_since(started);
			last_frame = seconds;
			record_frame(e, &r, &frame, seconds);
			publish(e, &frame);
		}
	}
	else
	{
		failed = true;
	}

	/* A clip that is never finished cannot be played back, so a camera that stops mid-recording still leaves a usable
	   file. */
	sys_atomic_store_u32(&e->filming, 0);
	finish_clip(e, &r);
	sys_atomic_store_u32(&e->recording, 0);
	if (camera != NULL)
	{
		lb_webcam_close(camera);
	}
	lb_frame_free(&frame);

	if (failed)
	{
		fail_camera(e, error.text);
	}
}

static void cannot_replay(lb_engine* e, const char* name, const char* why)
{
	uint8_t text[LB_STATUS_CAP];
	txt_str_out out = txt_str_out_make(dd_slice_u8_make(text, sizeof text - 1));
	txt_str_out_add(&out, dd_string_cstr("cannot replay "));
	txt_str_out_add(&out, dd_string_cstr(name));
	txt_str_out_add(&out, dd_string_cstr(": "));
	txt_str_out_add(&out, dd_string_cstr(why));
	text[txt_str_out_text(&out).len] = '\0';
	set_status(e, (const char*)text);
}

/* Either thread's failure ends the whole source: both threads are asked to stop, so a camera is closed rather than
   left filming with nothing to code its frames, and the reason is said the way the source's own failure would be. */
static void fail_source(lb_engine* e, const char* why)
{
	signal_stop(e);
	if (e->replay)
	{
		char name[NAME_CAP];
		copy_into(name, sizeof name, sys_path_file_name(dd_string_cstr(e->source_path)));
		cannot_replay(e, name, why);
	}
	else
	{
		fail_camera(e, why);
	}
}

static void replay_still(lb_engine* e, const char* name)
{
	frame_rate rate;
	lb_frame still;
	lb_frame sent;
	dd_error error;
	memset(&rate, 0, sizeof rate);
	memset(&error, 0, sizeof error);
	lb_frame_init(&still, e->alloc);
	lb_frame_init(&sent, e->alloc);
	/* A still is shown as a camera pointed at it would show it: the same picture, a call's packet rate. Each tick hands
	   on a copy of it, since the slot takes the frame it is given. */
	if (lb_load_still(dd_string_cstr(e->source_path), e->width, e->height, &still, &error) != LB_STILL_LOADED)
	{
		cannot_replay(e, name, error.text);
	}
	else
	{
		while (!stopping(e))
		{
			set_fps(e, &e->source_fps, frame_rate_tick(&rate));
			if (lb_frame_copy(&sent, &still))
			{
				publish(e, &sent);
			}
			else
			{
				set_status(e, "out of memory: the still could not be handed on to be coded");
			}
			pause_for(e, 1000 / LB_PACKET_HZ);
		}
	}
	lb_frame_free(&sent);
	lb_frame_free(&still);
}

/* A clip plays at its own rate, each frame at its time, and from its start again whenever it ends. */
static void replay_clip(lb_engine* e, const char* name)
{
	frame_rate rate;
	lb_frame frame;
	memset(&rate, 0, sizeof rate);
	lb_frame_init(&frame, e->alloc);
	while (!stopping(e))
	{
		lb_clip_reader* reader = NULL;
		dd_error error;
		const uint64_t started = sys_monotonic_ns();
		bool has_first = false;
		double first = 0.0;
		int32_t frames = 0;
		bool failed = false;
		memset(&error, 0, sizeof error);
		if (lb_clip_reader_open(dd_string_cstr(e->source_path), e->width, e->height, e->alloc, &reader, &error) !=
		    DD_OK)
		{
			cannot_replay(e, name, error.text);
			break;
		}
		while (!stopping(e))
		{
			double seconds = 0.0;
			bool ended = false;
			uint64_t due;
			if (lb_clip_reader_read(reader, &frame, &seconds, &ended, &error) != DD_OK)
			{
				failed = true;
				break;
			}
			if (ended)
			{
				break;
			}
			if (!has_first)
			{
				first = seconds;
				has_first = true;
			}
			due = started + (seconds > first ? (uint64_t)((seconds - first) * 1e9) : 0u);
			while (!stopping(e) && sys_monotonic_ns() < due)
			{
				pause_for(e, (uint32_t)((due - sys_monotonic_ns()) / 1000000u) + 1u);
			}
			set_fps(e, &e->source_fps, frame_rate_tick(&rate));
			publish(e, &frame);
			frames += 1;
		}
		lb_clip_reader_close(reader);
		if (failed || (frames == 0 && !stopping(e)))
		{
			cannot_replay(e, name, failed ? error.text : "it holds no frames");
			break;
		}
	}
	lb_frame_free(&frame);
}

static void capture_thread(void* ctx)
{
	lb_engine* e = (lb_engine*)ctx;
	bool media = false;
	dd_error error;
	memset(&error, 0, sizeof error);
	sys_thread_set_name(dd_string_cstr("capture"));
	if (lb_media_thread_enter(&media, &error) != DD_OK)
	{
		fail_source(e, error.text);
	}
	else if (!e->replay)
	{
		capture_loop(e);
	}
	else
	{
		char name[NAME_CAP];
		copy_into(name, sizeof name, sys_path_file_name(dd_string_cstr(e->source_path)));
		if (lb_is_clip(dd_string_cstr(e->source_path)))
		{
			replay_clip(e, name);
		}
		else
		{
			replay_still(e, name);
		}
	}
	if (media)
	{
		lb_media_thread_leave();
	}
}

/* ---- The analysis thread --------------------------------------------------------------------------------------- */

/* Says why a picture was not coded. The status stays until a picture codes again, which withdraws it. */
static void fail_frame(lb_engine* e, char* failed, const char* text)
{
	copy_into(failed, LB_STATUS_CAP, dd_string_cstr(text));
	set_status(e, failed);
}

/* The H.264 baseline's transforms are COM objects, created and used on this thread only. */
static void analysis_loop(lb_engine* e)
{
	frame_rate rate;
	lb_call_session* session = NULL;
	lb_frame frame;
	lb_render_state state;
	lb_session_options options;
	lb_face_analysis faces;
	char baseline_status[sizeof state.baseline_status];
	char said[sizeof state.baseline_status];
	char failed[LB_STATUS_CAP];
	uint64_t seen = 0;
	dd_error error;
	const uint64_t started = sys_monotonic_ns();
	memset(&rate, 0, sizeof rate);
	memset(&error, 0, sizeof error);
	baseline_status[0] = 0;
	said[0] = 0;
	failed[0] = 0;
	if (lb_call_session_create(e->alloc, &session, &error) != DD_OK)
	{
		char text[LB_STATUS_CAP];
		(void)snprintf(text, sizeof text, "the call could not be set up: %s", error.text);
		fail_source(e, text);
		return;
	}
	lb_frame_init(&frame, e->alloc);
	lb_render_state_init(&state, e->alloc);
	options.baseline_face_offset = true;

	while (!stopping(e))
	{
		bool baseline_changed;
		double seconds;
		/* The newest frame is taken from the slot, which takes the one this thread finished with in its place. */
		const bool fresh = slot_take(&e->source_slot, &e->source, &frame, sizeof frame, &seen);

		/* Nothing new until the capture thread publishes a frame, which wakes this one. */
		if (!fresh)
		{
			(void)sys_event_wait(&e->wake, SYS_WAIT_INFINITE);
			continue;
		}

		seconds = seconds_since(started);
		memset(&faces, 0, sizeof faces);
		if (sys_atomic_load_u32(&e->show_faces) != 0)
		{
			const dd_status found = lb_analyse_faces(e->detector, &frame.luma, &faces, &error);
			if (found != DD_OK)
			{
				char text[LB_STATUS_CAP];
				(void)snprintf(text, sizeof text, "face detection failed, so the picture was not coded: %s",
				               error.text);
				fail_frame(e, failed, text);
				continue;
			}
		}
		if (!lb_yuv_to_bgra(&frame, &state.source_bgra))
		{
			fail_frame(e, failed, "out of memory: the picture could not be converted for display");
			continue;
		}
		const dd_status coded = lb_call_session_process(session, &frame, seconds, &faces, e->detector, &options, &state,
		                                                &error);
		if (coded != DD_OK)
		{
			char text[LB_STATUS_CAP];
			(void)snprintf(text, sizeof text, "the picture was not coded: %s", error.text);
			fail_frame(e, failed, text);
			continue;
		}

		set_fps(e, &e->processed_fps, frame_rate_tick(&rate));

		/* A missing baseline is worth one status line, not one per frame, and a baseline that opens after waiting
		   for its encoder's test takes back the line that said so. */
		baseline_changed = strcmp(state.baseline_status, baseline_status) != 0;
		if (baseline_changed)
		{
			copy_into(said, sizeof said, dd_string_cstr(baseline_status));
			copy_into(baseline_status, sizeof baseline_status, dd_string_cstr(state.baseline_status));
		}

		/* The finished result is swapped into the output slot, which gives back the one before it to be written over
		   next. The picture is there before anything is said about it: camera_start and replay_start answer once
		   there is a picture or a status, and a status said first would answer for a picture not there yet. */
		slot_put(&e->output_slot, &e->output, &state, sizeof state);
		if (failed[0] != 0)
		{
			withdraw_status(e, failed);
			failed[0] = 0;
		}

		if (baseline_changed && baseline_status[0] != 0)
		{
			set_status(e, baseline_status);
		}
		else if (baseline_changed)
		{
			withdraw_status(e, said);
		}
		bump(e);
	}

	lb_render_state_free(&state);
	lb_frame_free(&frame);
	lb_call_session_destroy(session);
}

static void analysis_thread(void* ctx)
{
	lb_engine* e = (lb_engine*)ctx;
	bool media = false;
	dd_error error;
	memset(&error, 0, sizeof error);
	sys_thread_set_name(dd_string_cstr("analysis"));
	if (lb_media_thread_enter(&media, &error) != DD_OK)
	{
		char text[LB_STATUS_CAP];
		(void)snprintf(text, sizeof text, "the call could not be set up: %s", error.text);
		fail_source(e, text);
	}
	else
	{
		analysis_loop(e);
	}
	if (media)
	{
		lb_media_thread_leave();
	}
}

/* ---- The engine ------------------------------------------------------------------------------------------------ */

dd_status lb_engine_create(sys_tasks* tasks, const dd_allocator* alloc, lb_engine** out, dd_error* error)
{
	lb_engine* e;
	dd_status status;
	*out = NULL;
	e = (lb_engine*)dd_alloc(alloc, sizeof *e);
	if (e == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("the engine was refused memory"));
	}
	memset(e, 0, sizeof *e);
	e->alloc = alloc;
	e->show_faces = 1;
	lb_frame_init(&e->source, alloc);
	lb_render_state_init(&e->output, alloc);
	status = sys_event_init(&e->wake, false, false, error);
	if (status != DD_OK)
	{
		dd_free(alloc, e, sizeof *e);
		return status;
	}
	status = sys_event_init(&e->stop_event, true, false, error);
	if (status != DD_OK)
	{
		sys_event_destroy(&e->wake);
		dd_free(alloc, e, sizeof *e);
		return status;
	}
	status = lb_face_detector_create(alloc, &e->detector, error);
	if (status == DD_OK)
	{
		sys_queue_init(&e->retire_queue, tasks, (sys_task_slice){&e->retire_slot, 1});
		e->retire_queues[0] = &e->retire_queue;
		status = sys_strand_start(tasks, (sys_queue_list){e->retire_queues, 1}, NULL, &e->retire_strand);
		if (status != DD_OK)
		{
			(void)dd_fail(error, status, dd_string_cstr("the source shutdown strand could not start"));
			lb_face_detector_destroy(e->detector);
			sys_queue_close(&e->retire_queue);
		}
	}
	if (status != DD_OK)
	{
		sys_event_destroy(&e->stop_event);
		sys_event_destroy(&e->wake);
		dd_free(alloc, e, sizeof *e);
		return status;
	}
	*out = e;
	return DD_OK;
}

static void join_source(lb_engine* e)
{
	/* Both handles are zero when absent or already joined. */
	sys_thread_join(&e->capture);
	sys_event_set(&e->wake);
	sys_thread_join(&e->analysis);
}

void lb_engine_destroy(lb_engine* e)
{
	if (e == NULL)
	{
		return;
	}
	signal_stop(e);
	sys_strand_stop(&e->retire_strand);
	sys_queue_close(&e->retire_queue);
	join_source(e);
	lb_face_detector_destroy(e->detector);
	lb_render_state_free(&e->output);
	lb_frame_free(&e->source);
	sys_event_destroy(&e->stop_event);
	sys_event_destroy(&e->wake);
	dd_free(e->alloc, e, sizeof *e);
}

static void retire_source(void* ctx, dd_view_u8 payload)
{
	lb_engine* e = ctx;
	(void)payload;
	join_source(e);
	sys_atomic_store_u32(&e->retired, 1);
}

static void clear_source(lb_engine* e)
{
	sys_mutex_lock_exclusive(&e->output_slot.lock);
	e->output_slot.sequence = 0;
	sys_mutex_unlock_exclusive(&e->output_slot.lock);
	sys_mutex_lock_exclusive(&e->source_slot.lock);
	e->source_slot.sequence = 0;
	sys_mutex_unlock_exclusive(&e->source_slot.lock);
	sys_mutex_lock_exclusive(&e->status_lock);
	e->status[0] = 0;
	e->replay_name[0] = 0;
	e->source_fps = 0.0;
	e->processed_fps = 0.0;
	sys_atomic_store_u32(&e->camera_failed, 0);
	sys_mutex_unlock_exclusive(&e->status_lock);
	bump(e);
}

static void begin(lb_engine* e, bool replay, dd_string source, int32_t width, int32_t height)
{
	dd_error error;
	if (replay)
	{
		sys_mutex_lock_exclusive(&e->status_lock);
		copy_into(e->replay_name, sizeof e->replay_name, sys_path_file_name(source));
		sys_mutex_unlock_exclusive(&e->status_lock);
	}
	e->replay = replay;
	copy_into(e->source_path, sizeof e->source_path, replay ? source : dd_string_make(NULL, 0));
	e->width = width;
	e->height = height;
	sys_atomic_store_u32(&e->stopping, 0);
	sys_event_reset(&e->stop_event);
	sys_event_reset(&e->wake);

	/* Each thread enters COM's multithreaded apartment on Windows: Media Foundation's synchronous reader and the H.264
	   baseline's transforms ask that of the thread that drives them. */
	memset(&error, 0, sizeof error);
	e->analysis_running = sys_thread_start(&e->analysis, analysis_thread, e, &error) == DD_OK;
	e->capture_running = e->analysis_running && sys_thread_start(&e->capture, capture_thread, e, &error) == DD_OK;
	if (!e->capture_running)
	{
		signal_stop(e);
		if (replay)
		{
			cannot_replay(e, e->replay_name, error.text);
		}
		else
		{
			fail_camera(e, error.text);
		}
	}
}

void lb_engine_poll(lb_engine* e)
{
	if (!retiring(e) || sys_atomic_load_u32(&e->retired) == 0)
	{
		return;
	}
	sys_atomic_store_u32(&e->retiring, 0);
	e->capture_running = false;
	e->analysis_running = false;
	clear_source(e);
	if (e->pending.start)
	{
		begin(e, e->pending.path[0] != 0, dd_string_cstr(e->pending.path), e->pending.width, e->pending.height);
	}
}

static dd_status request_source(lb_engine* e, bool start, dd_string path, int32_t width, int32_t height)
{
	if (path.len >= LB_PATH_CAP)
	{
		return DD_TOO_LARGE;
	}
	if (!retiring(e) && (e->capture_running || e->analysis_running))
	{
		sys_atomic_store_u32(&e->retired, 0);
		const dd_status status = sys_queue_post(&e->retire_queue, retire_source, e, (dd_view_u8){0});
		if (status != DD_OK)
		{
			return status;
		}
		sys_atomic_store_u32(&e->retiring, 1);
		signal_stop(e);
		bump(e);
	}
	if (retiring(e))
	{
		e->pending.start = start;
		e->pending.width = width;
		e->pending.height = height;
		copy_into(e->pending.path, sizeof e->pending.path, path);
	}
	else
	{
		clear_source(e);
		if (start)
		{
			begin(e, path.len != 0, path, width, height);
		}
	}
	return DD_OK;
}

dd_status lb_engine_start(lb_engine* e, int32_t width, int32_t height)
{
	return request_source(e, true, (dd_string){0}, width, height);
}

dd_status lb_engine_start_replay(lb_engine* e, dd_string source, int32_t width, int32_t height)
{
	return source.len != 0 ? request_source(e, true, source, width, height) : DD_INVALID_ARGUMENT;
}

dd_status lb_engine_stop(lb_engine* e)
{
	return request_source(e, false, (dd_string){0}, 0, 0);
}

bool lb_engine_transitioning(const lb_engine* e)
{
	return retiring(e);
}

void lb_engine_set_show_faces(lb_engine* e, bool show)
{
	sys_atomic_store_u32(&e->show_faces, show ? 1u : 0u);
}

bool lb_engine_show_faces(const lb_engine* e)
{
	return sys_atomic_load_u32(&e->show_faces) != 0;
}

void lb_engine_set_recording(lb_engine* e, bool on)
{
	sys_atomic_store_u32(&e->recording, on ? 1u : 0u);
}

bool lb_engine_recording(const lb_engine* e)
{
	return !retiring(e) && sys_atomic_load_u32(&e->recording) != 0;
}

bool lb_engine_filming(const lb_engine* e)
{
	return !retiring(e) && sys_atomic_load_u32(&e->filming) != 0;
}

bool lb_engine_camera_failed(const lb_engine* e)
{
	return !retiring(e) && sys_atomic_load_u32(&e->camera_failed) != 0;
}

dd_string lb_engine_replay_name(lb_engine* e, dd_slice_u8 storage)
{
	dd_string name;
	if (retiring(e))
	{
		return copy_out(sys_path_file_name(dd_string_cstr(e->pending.path)), storage);
	}
	sys_mutex_lock_exclusive(&e->status_lock);
	name = copy_out(dd_string_cstr(e->replay_name), storage);
	sys_mutex_unlock_exclusive(&e->status_lock);
	return name;
}

dd_string lb_engine_status(lb_engine* e, dd_slice_u8 storage)
{
	dd_string status;
	if (retiring(e))
	{
		return dd_string_make(NULL, 0);
	}
	sys_mutex_lock_exclusive(&e->status_lock);
	status = copy_out(dd_string_cstr(e->status), storage);
	sys_mutex_unlock_exclusive(&e->status_lock);
	return status;
}

dd_status lb_engine_latest(lb_engine* e, lb_render_state* out)
{
	if (retiring(e))
	{
		return DD_NOT_FOUND;
	}
	/* out's room is reserved outside the lock, so the copy under it allocates nothing. A result that outgrows the room
	   in between, at a new size, is reserved for again; sizes change only at a start, so a third miss is a refusal. */
	for (int attempt = 0; attempt < 3; ++attempt)
	{
		sys_mutex_lock_exclusive(&e->output_slot.lock);
		const bool has = e->output_slot.sequence != 0;
		const lb_render_room room = lb_render_state_room(&e->output);
		const bool copied = has && lb_render_state_copy_reserved(out, &e->output);
		sys_mutex_unlock_exclusive(&e->output_slot.lock);
		if (!has)
		{
			return DD_NOT_FOUND;
		}
		if (copied)
		{
			return DD_OK;
		}
		if (!lb_render_state_reserve(out, room))
		{
			return DD_NO_MEMORY;
		}
	}
	return DD_NO_MEMORY;
}

bool lb_engine_has_output(lb_engine* e)
{
	if (retiring(e))
	{
		return false;
	}
	bool has;
	sys_mutex_lock_exclusive(&e->output_slot.lock);
	has = e->output_slot.sequence != 0;
	sys_mutex_unlock_exclusive(&e->output_slot.lock);
	return has;
}

uint64_t lb_engine_generation(const lb_engine* e)
{
	return (uint64_t)sys_atomic_load_uptr(&e->generation);
}

/* Read as zero while the source is retiring, like lb_engine_status and lb_engine_latest: the old source's rates stay
   until lb_engine_poll clears them, and a stop must read as stopped at once. */
double lb_engine_source_fps(lb_engine* e)
{
	double fps = 0.0;
	if (retiring(e))
	{
		return 0.0;
	}
	sys_mutex_lock_exclusive(&e->status_lock);
	fps = e->source_fps;
	sys_mutex_unlock_exclusive(&e->status_lock);
	return fps;
}

double lb_engine_processed_fps(lb_engine* e)
{
	double fps = 0.0;
	if (retiring(e))
	{
		return 0.0;
	}
	sys_mutex_lock_exclusive(&e->status_lock);
	fps = e->processed_fps;
	sys_mutex_unlock_exclusive(&e->status_lock);
	return fps;
}

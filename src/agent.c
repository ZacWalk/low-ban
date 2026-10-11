/* low-ban - what it tells an agent's session beside libdesktop's generic tools (docs/mcp.md).

   Its six tools, as a table: the camera and a replay, each answered once its first picture is coded, stopping either,
   the samples, the latest frame's metrics, and the offline evaluation, run as a child of the program's own. And what
   status, snapshot and the tools that act say the window shows. */

#include "app.h"
#include "capture.h"
#include "samples.h"

#include "libdesktop/sys/atomic.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/program.h"
#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	/* How long camera_start and replay_start wait for a first picture. */
	FIRST_PICTURE_MS = 30000,
	/* How long evaluate_samples waits for the child's answer before saying it is still running, by default. */
	EVALUATE_WAIT_S = 50,
	/* How long the child may take, after which it is killed. */
	EVALUATE_TIMEOUT_MS = 30 * 60 * 1000,
	/* How often the evaluation's thread looks for a stop while it waits on the child. */
	EVALUATE_POLL_MS = 200,
	/* What the child's output pipe may still give once the child has ended: a process it started that keeps writing is
	   not waited for. */
	AFTER_EXIT_BYTES = 1024 * 1024,
	LINE_CAP = 8192,
	READ_CAP = 4096
};

static dd_string cstr(const char* s)
{
	return dd_string_cstr(s);
}

static void say(ui_agent_result* r, const char* text)
{
	ui_agent_result_say(r, cstr(text));
}

static void add_text(ld_string_buf* text, const char* s)
{
	ld_string_buf_add(text, cstr(s));
}

static void json_text(txt_json_writer* j, const char* key, dd_string value)
{
	txt_json_writer_member_text(j, cstr(key), value);
}

static void json_int(txt_json_writer* j, const char* key, int64_t value)
{
	txt_json_writer_member_integer(j, cstr(key), value);
}

static void json_number(txt_json_writer* j, const char* key, double value)
{
	txt_json_writer_member_number(j, cstr(key), value);
}

static void json_bool(txt_json_writer* j, const char* key, bool value)
{
	txt_json_writer_member_boolean(j, cstr(key), value);
}

static void json_key(txt_json_writer* j, const char* key)
{
	txt_json_writer_key(j, cstr(key));
}

/* The latest result, which the tools that read it copy here rather than into what the window shows. */
static lb_render_state latest;
static bool latest_ready;

/* DD_OK when latest holds the newest result; DD_NOT_FOUND when there is none yet, and DD_NO_MEMORY when it could not be
   copied. */
static dd_status take_latest(void)
{
	lb_app* a = lb_app_state();
	if (a->engine == NULL || !a->started || a->closing)
	{
		return DD_NOT_FOUND;
	}
	if (!latest_ready)
	{
		lb_render_state_init(&latest, a->alloc);
		latest_ready = true;
	}
	return lb_engine_latest(a->engine, &latest);
}

/* ---- What the window shows --------------------------------------------------------------------------------------- */

/* The source, and what the last coded picture measured, which moves with every frame and so is the view's status. */
static void write_view(txt_json_writer* json, ld_string_buf* text)
{
	lb_app* a = lb_app_state();
	uint8_t name_storage[LB_NAME_CAP];
	uint8_t said_storage[LB_STATUS_CAP];
	const char* kind = lb_source_kind();
	const dd_string replay = a->engine != NULL
	                             ? lb_engine_replay_name(a->engine, dd_slice_u8_make(name_storage, sizeof name_storage))
	                             : dd_string_make(NULL, 0);
	const dd_string said = lb_source_status(dd_slice_u8_make(said_storage, sizeof said_storage));
	char line[512];
	json_text(json, "source", cstr(kind));
	if (replay.len != 0)
	{
		json_text(json, "replaying", replay);
	}
	json_bool(json, "face_priority", a->engine != NULL && lb_engine_show_faces(a->engine));
	json_bool(json, "recording", a->engine != NULL && lb_engine_recording(a->engine));
	if (strcmp(kind, "off") == 0)
	{
		add_text(text, "The camera is off");
	}
	else if (replay.len == 0)
	{
		add_text(text, "Filming");
	}
	else
	{
		add_text(text, "Replaying ");
		ld_string_buf_add(text, replay);
	}
	if (take_latest() == DD_OK)
	{
		json_key(json, "status");
		txt_json_writer_object(json);
		json_int(json, "faces", latest.face_count);
		json_number(json, "lowban_kbit_per_second", latest.lowban.payload_kbit_per_second);
		json_number(json, "lowban_psnr", latest.lowban.quality.psnr);
		json_number(json, "h264_kbit_per_second", latest.baseline.payload_kbit_per_second);
		json_number(json, "h264_psnr", latest.baseline.quality.psnr);
		json_text(json, "said", said);
		txt_json_writer_end_object(json);
		(void)snprintf(line, sizeof line,
		               ": %d faces; low-ban %.1f kbit/s, PSNR %.1f dB; H.264 %.1f kbit/s, PSNR %.1f dB",
		               (int)latest.face_count, latest.lowban.payload_kbit_per_second, latest.lowban.quality.psnr,
		               latest.baseline.payload_kbit_per_second, latest.baseline.quality.psnr);
		add_text(text, line);
	}
	else if (said.len != 0)
	{
		json_key(json, "status");
		txt_json_writer_object(json);
		json_text(json, "said", said);
		txt_json_writer_end_object(json);
	}
	if (said.len != 0)
	{
		add_text(text, "\n");
		ld_string_buf_add(text, said);
	}
}

/* ---- camera_start and replay_start ------------------------------------------------------------------------------- */

static bool coded(void* ctx)
{
	lb_app* a = lb_app_state();
	uint8_t storage[LB_STATUS_CAP];
	if ((uintptr_t)ctx != a->source_request || a->engine == NULL || !a->started || a->closing)
	{
		return true;
	}
	return lb_engine_has_output(a->engine) ||
	       lb_engine_status(a->engine, dd_slice_u8_make(storage, sizeof storage)).len != 0;
}

/* What camera_start and replay_start answer with once the first picture is coded, or why there is none. */
static void first_picture(void* ctx, bool ready, ui_agent_result* r)
{
	lb_app* a = lb_app_state();
	uint8_t storage[LB_STATUS_CAP];
	char line[LB_NAME_CAP + 96];
	dd_string status;
	(void)ready;
	if ((uintptr_t)ctx != a->source_request)
	{
		ui_agent_result_fail(r, cstr("The source request was replaced"));
		return;
	}
	if (!a->started || a->closing)
	{
		ui_agent_result_fail(r, cstr("The source was stopped"));
		return;
	}
	const dd_status copied = take_latest();
	if (copied == DD_OK)
	{
		(void)snprintf(line, sizeof line, "%s: %d %s, best confidence %d%%", a->answer_doing, (int)latest.face_count,
		               latest.face_count == 1 ? "face" : "faces", (int)latest.confidence);
		say(r, line);
		return;
	}
	if (copied == DD_NO_MEMORY)
	{
		ui_agent_result_fail(r, cstr("There was not the memory to copy the first picture: call the tool again"));
		return;
	}
	status = a->engine != NULL ? lb_engine_status(a->engine, dd_slice_u8_make(storage, sizeof storage))
	                           : dd_string_make(NULL, 0);
	ui_agent_result_fail(r, status.len != 0 ? status : cstr(a->answer_none));
}

static void answer_first_picture(ui_agent_call* call, const char* none)
{
	lb_app* a = lb_app_state();
	(void)snprintf(a->answer_none, sizeof a->answer_none, "%s", none);
	void* request = (void*)a->source_request;
	ui_agent_call_answer_when(call, coded, request, 0, FIRST_PICTURE_MS, false, first_picture, request);
}

static bool source_request_accepted(ui_agent_call* call, dd_status status)
{
	if (status == DD_OK)
	{
		return true;
	}
	uint8_t storage[LB_STATUS_CAP];
	ui_agent_result_fail(ui_agent_call_result(call), lb_source_status(dd_slice_u8_make(storage, sizeof storage)));
	return false;
}

static void tool_camera_start(void* ctx, ui_agent_call* call)
{
	lb_app* a = lb_app_state();
	(void)ctx;
	if (!source_request_accepted(call, lb_start_camera()))
	{
		return;
	}
	(void)snprintf(a->answer_doing, sizeof a->answer_doing, "Filming");
	answer_first_picture(call, "The camera gave no picture in time");
}

static bool is_file(dd_string path)
{
	sys_file_info info;
	return sys_path_info(path, &info, NULL) == DD_OK && info.kind == SYS_KIND_FILE;
}

static bool exists(dd_string path)
{
	sys_file_info info;
	return sys_path_info(path, &info, NULL) == DD_OK;
}

static void tool_replay_start(void* ctx, ui_agent_call* call)
{
	lb_app* a = lb_app_state();
	ui_agent_result* r = ui_agent_call_result(call);
	const dd_string given = ui_agent_arg_text(call, cstr("path"), dd_string_make(NULL, 0));
	uint8_t samples_storage[LB_PATH_CAP];
	uint8_t clips_storage[LB_PATH_CAP];
	uint8_t path_storage[LB_PATH_CAP];
	dd_string source = given;
	dd_string name;
	char line[LB_PATH_CAP + 96];
	(void)ctx;
	/* A name that is not found where the program runs is looked for in samples/ and then among the recorded clips, as a
	   plain file name there and never as a path that leaves those folders. */
	if (!lb_path_is_absolute(given) && !exists(given))
	{
		const dd_string folders[] = {lb_samples_folder(dd_slice_u8_make(samples_storage, sizeof samples_storage)),
		                             lb_clips_folder(dd_slice_u8_make(clips_storage, sizeof clips_storage))};
		const dd_status resolved = lb_samples_lookup(dd_view_string_make(folders, 2), given,
		                                             dd_slice_u8_make(path_storage, sizeof path_storage), &source);
		if (resolved == DD_INVALID_ARGUMENT && given.len != 0)
		{
			(void)
				snprintf(line, sizeof line,
			             "%.*s is not a plain file name in samples/ or Videos/low-ban: it names a folder or leaves it",
			             (int)given.len, (const char*)given.p);
			ui_agent_result_fail(r, cstr(line));
			return;
		}
		if (resolved != DD_OK)
		{
			source = given;
		}
	}
	if (!is_file(source))
	{
		(void)snprintf(line, sizeof line, "There is no file %.*s", (int)given.len, (const char*)given.p);
		ui_agent_result_fail(r, cstr(line));
		return;
	}
	if (lb_is_mp4(source) && !lb_mp4_replay_available())
	{
		ui_agent_result_fail(r,
		                     cstr("MP4 clips replay on Windows only: here replay a YUV4MPEG2 (.y4m) clip or a still"));
		return;
	}
	if (!source_request_accepted(call, lb_start_replay(source)))
	{
		return;
	}
	name = sys_path_file_name(source);
	(void)snprintf(a->answer_doing, sizeof a->answer_doing, "Replaying %.*s", (int)name.len, (const char*)name.p);
	answer_first_picture(call, "The clip gave no picture in time");
}

/* ---- source_stop ------------------------------------------------------------------------------------------------- */

static void tool_source_stop(void* ctx, ui_agent_call* call)
{
	ui_agent_result* r = ui_agent_call_result(call);
	txt_json_writer* json;
	(void)ctx;
	if (!source_request_accepted(call, lb_stop_source()))
	{
		return;
	}
	json = ui_agent_result_json(r);
	txt_json_writer_object(json);
	write_view(json, &r->text);
	txt_json_writer_end_object(json);
}

/* ---- samples_list ------------------------------------------------------------------------------------------------ */

static void tool_samples_list(void* ctx, ui_agent_call* call)
{
	static const dd_string extensions[] = {DD_STR(".png"), DD_STR(".jpg"), DD_STR(".jpeg"), DD_STR(".y4m"),
	                                       DD_STR(".mp4")};
	lb_app* a = lb_app_state();
	ui_agent_result* r = ui_agent_call_result(call);
	txt_json_writer* json;
	lb_samples samples;
	char line[LB_PATH_CAP + 64];
	(void)ctx;
	if (lb_samples_find_own(a->alloc, dd_view_string_make(extensions, sizeof extensions / sizeof extensions[0]),
	                        &samples) != DD_OK)
	{
		lb_samples_free(&samples);
		ui_agent_result_fail(r, cstr("There was not the memory to list the samples"));
		return;
	}
	json = ui_agent_result_json(r);
	txt_json_writer_object(json);
	json_text(json, "folder", dd_string_make((const uint8_t*)samples.folder, samples.folder_len));
	json_bool(json, "mp4_replay", lb_mp4_replay_available());
	json_key(json, "samples");
	txt_json_writer_array(json);
	(void)snprintf(line, sizeof line, "%zu sample%s in %s:", samples.count, samples.count == 1 ? "" : "s",
	               samples.folder);
	add_text(&r->text, line);
	for (size_t i = 0; i < samples.count; ++i)
	{
		uint8_t path_storage[LB_PATH_CAP];
		const lb_sample* s = &samples.items[i];
		const dd_string name = cstr(s->name);
		const char* kind = lb_sample_is_clip(name) ? "clip" : "still";
		const bool playable = !lb_is_mp4(name) || lb_mp4_replay_available();
		txt_json_writer_object(json);
		json_text(json, "name", name);
		json_text(json, "path", lb_samples_path(&samples, i, dd_slice_u8_make(path_storage, sizeof path_storage)));
		json_text(json, "kind", cstr(kind));
		json_bool(json, "playable", playable);
		json_int(json, "bytes", (int64_t)s->bytes);
		txt_json_writer_end_object(json);
		(void)snprintf(line, sizeof line, "\n  %s (%s, %" PRIu64 " bytes%s)", s->name, kind, s->bytes,
		               playable ? "" : ", not replayable on this system");
		add_text(&r->text, line);
	}
	txt_json_writer_end_array(json);
	txt_json_writer_end_object(json);
	lb_samples_free(&samples);
}

/* ---- codec_metrics ----------------------------------------------------------------------------------------------- */

static void write_receiver(txt_json_writer* json, const lb_receiver_view* view)
{
	json_number(json, "payload_kbit_per_second", view->payload_kbit_per_second);
	if (view == &latest.lowban)
	{
		json_number(json, "geometry_kbit_per_second", latest.lowban_geometry_kbit_per_second);
	}
	json_number(json, "link_kbit_per_second", view->link_kbit_per_second);
	json_number(json, "psnr", view->quality.psnr);
	json_number(json, "face_psnr", view->quality.weighted_psnr);
	json_bool(json, "expression_measured", view->expression_measured);
	json_number(json, "landmark_error_percent", view->expression.overall * 100.0);
}

static void tool_codec_metrics(void* ctx, ui_agent_call* call)
{
	lb_app* a = lb_app_state();
	ui_agent_result* r = ui_agent_call_result(call);
	txt_json_writer* json;
	uint8_t name_storage[LB_NAME_CAP];
	const char* kind = lb_source_kind();
	const dd_string replay = a->engine != NULL
	                             ? lb_engine_replay_name(a->engine, dd_slice_u8_make(name_storage, sizeof name_storage))
	                             : dd_string_make(NULL, 0);
	char line[768];
	const dd_status copied = take_latest();
	(void)ctx;
	if (copied == DD_NO_MEMORY)
	{
		ui_agent_result_fail(r, cstr("There was not the memory to copy the latest frame: call codec_metrics again"));
		return;
	}
	json = ui_agent_result_json(r);
	txt_json_writer_object(json);
	json_text(json, "source", cstr(kind));
	json_text(json, "replaying", replay);
	json_bool(json, "face_priority", a->engine != NULL && lb_engine_show_faces(a->engine));
	json_bool(json, "recording", a->engine != NULL && lb_engine_recording(a->engine));
	json_number(json, "source_fps", a->engine != NULL ? lb_engine_source_fps(a->engine) : 0.0);
	json_number(json, "processed_fps", a->engine != NULL ? lb_engine_processed_fps(a->engine) : 0.0);
	if (copied == DD_OK)
	{
		const int32_t boxes = latest.face_count < LB_MAX_DETECTED ? latest.face_count : LB_MAX_DETECTED;
		const char* packet = latest.lowban_keyframe ? "startup_keyframe"
		                     : latest.lowban_warped ? "warped_face"
		                                            : "delta";
		const bool h264 = !lb_plane_empty(&latest.baseline.picture) || latest.baseline_status[0] == 0;
		char lowban_expression[32];
		char baseline_expression[32];
		json_bool(json, "has_frame", true);
		json_int(json, "face_count", latest.face_count);
		json_int(json, "confidence", latest.confidence);
		json_key(json, "faces");
		txt_json_writer_array(json);
		for (int32_t i = 0; i < boxes; ++i)
		{
			txt_json_writer_object(json);
			json_int(json, "left", latest.faces[i].left);
			json_int(json, "top", latest.faces[i].top);
			json_int(json, "right", latest.faces[i].right);
			json_int(json, "bottom", latest.faces[i].bottom);
			txt_json_writer_end_object(json);
		}
		txt_json_writer_end_array(json);

		json_key(json, "lowban");
		txt_json_writer_object(json);
		write_receiver(json, &latest.lowban);
		json_text(json, "packet_kind", cstr(packet));
		json_int(json, "updated_blocks", latest.lowban_updated_blocks);
		json_number(json, "background_quantiser", 4.0 * exp2((double)latest.lowban_quality / 6.0));
		txt_json_writer_end_object(json);

		json_key(json, "baseline");
		txt_json_writer_object(json);
		json_bool(json, "available", h264);
		json_text(json, "status", cstr(latest.baseline_status));
		write_receiver(json, &latest.baseline);
		json_bool(json, "face_offset", latest.baseline_face_offset);
		txt_json_writer_end_object(json);

		lb_expression_text(&latest.lowban, lowban_expression, sizeof lowban_expression);
		lb_expression_text(&latest.baseline, baseline_expression, sizeof baseline_expression);
		(void)snprintf(line, sizeof line,
		               "%s (%d faces, %d%%): low-ban %.1f kbit/s, PSNR %.1f dB, face %.1f dB, landmark %s; "
		               "H.264 %.1f kbit/s, PSNR %.1f dB, face %.1f dB, landmark %s",
		               kind, (int)latest.face_count, (int)latest.confidence, latest.lowban.payload_kbit_per_second,
		               latest.lowban.quality.psnr, latest.lowban.quality.weighted_psnr, lowban_expression,
		               latest.baseline.payload_kbit_per_second, latest.baseline.quality.psnr,
		               latest.baseline.quality.weighted_psnr, baseline_expression);
	}
	else
	{
		uint8_t said_storage[LB_STATUS_CAP];
		const dd_string said = lb_source_status(dd_slice_u8_make(said_storage, sizeof said_storage));
		json_bool(json, "has_frame", false);
		(void)snprintf(line, sizeof line, "No frame coded yet (%.*s).", (int)said.len, (const char*)said.p);
	}
	txt_json_writer_end_object(json);
	say(r, line);
}

/* ---- evaluate_samples -------------------------------------------------------------------------------------------- */

/* Keeps a line the child wrote. A line refused memory, like one too long to keep, would leave a hole in the report, so
   the run is failed. */
static void on_child_line(void* ctx, dd_view_u8 line)
{
	lb_evaluation* ev = (lb_evaluation*)ctx;
	if (!lb_bytes_append(&ev->output, line) || !lb_bytes_push(&ev->output, (uint8_t)'\n'))
	{
		ev->lost = true;
	}
}

/* Takes a finished read: its bytes, or at the end of the pipe the last line. */
static void take_read(lb_evaluation* ev, sys_line_splitter* splitter, const sys_read* read, bool ended,
                      size_t* after_exit, bool* open)
{
	if (read->done == 0)
	{
		*open = false;
		sys_line_flush(splitter, on_child_line, ev);
		return;
	}
	if (ended)
	{
		*after_exit += read->done;
	}
	sys_line_feed(splitter, dd_view_u8_make(read->buffer.p, read->done), on_child_line, ev);
}

/* Why the run must end now: lb_agent_stop asked, or its time is up. DD_OK while it may go on. */
static dd_status evaluation_stop(const lb_evaluation* ev, uint64_t deadline, dd_error* error)
{
	if (sys_atomic_load_u32(&ev->cancel) != 0)
	{
		return dd_fail(error, DD_CANCELLED, cstr("the evaluation was stopped"));
	}
	if (sys_monotonic_ns() >= deadline)
	{
		return dd_fail(error, DD_TIMEOUT, cstr("low-ban /evaluate ran past its 30 minutes and was ended"));
	}
	return DD_OK;
}

/* Reads the child's standard output a line at a time until its pipe ends, the child has ended and AFTER_EXIT_BYTES
   more have been read, or the run must stop; then waits for the child. One stopped early - asked to, out of time, or
   its pipe failed - is killed with the processes it started. buffer holds the line being read, LINE_CAP bytes, then
   what the pipe gives, READ_CAP. */
static dd_status read_evaluation(lb_evaluation* ev, sys_process* proc, uint8_t* buffer, dd_error* error)
{
	const uint64_t deadline = sys_monotonic_ns() + (uint64_t)EVALUATE_TIMEOUT_MS * 1000000u;
	sys_line_splitter splitter;
	sys_read read;
	dd_error ignored;
	size_t after_exit = 0;
	bool ended = false;
	bool open;
	dd_status status;
	memset(&read, 0, sizeof read);
	memset(&ignored, 0, sizeof ignored);
	sys_line_splitter_init(&splitter, dd_slice_u8_make(buffer, LINE_CAP));
	status = sys_read_init(&read, &proc->out, dd_slice_u8_make(buffer + LINE_CAP, READ_CAP), error);
	open = status == DD_OK;
	while (open && status == DD_OK)
	{
		sys_read* reads[1];
		sys_read_list list;
		size_t index = 0;
		dd_status waited;
		if (ended && after_exit >= AFTER_EXIT_BYTES)
		{
			break;
		}
		status = evaluation_stop(ev, deadline, error);
		if (status != DD_OK)
		{
			break;
		}
		if (!read.pending)
		{
			status = sys_read_start(&read, error);
			if (status != DD_OK)
			{
				break;
			}
			if (!read.pending)
			{
				take_read(ev, &splitter, &read, ended, &after_exit, &open);
				continue;
			}
		}
		/* The wait is short so that a stop is seen; once the child has ended, what its pipe holds is taken at once. */
		reads[0] = &read;
		list.p = reads;
		list.len = 1;
		waited = sys_read_wait(list, ended ? NULL : proc, ended ? 0 : EVALUATE_POLL_MS, &index, error);
		if (waited == DD_TIMEOUT)
		{
			if (ended)
			{
				/* A read still waiting after the child ended has no more to give, unless a process it started
				   writes. */
				(void)sys_read_cancel(&read, &ignored);
				take_read(ev, &splitter, &read, ended, &after_exit, &open);
			}
			continue;
		}
		if (waited != DD_OK)
		{
			status = waited;
			break;
		}
		if (index == list.len)
		{
			ended = true;
			continue;
		}
		waited = sys_read_finish(&read, error);
		if (waited == DD_TIMEOUT)
		{
			continue;
		}
		if (waited != DD_OK)
		{
			status = waited;
			break;
		}
		take_read(ev, &splitter, &read, ended, &after_exit, &open);
	}
	/* Reading stopped at the limit once the child had ended: the line held is the report's last. */
	if (status == DD_OK && open)
	{
		sys_line_flush(&splitter, on_child_line, ev);
	}
	/* The pipe can end a moment before the child does: it is waited for, unless the run must stop. */
	while (status == DD_OK && !proc->finished)
	{
		uint32_t code = 0;
		const dd_status waited = sys_process_wait(proc, EVALUATE_POLL_MS, &code, error);
		if (waited == DD_TIMEOUT)
		{
			status = evaluation_stop(ev, deadline, error);
		}
		else if (waited != DD_OK)
		{
			status = waited;
		}
	}
	if (!proc->finished)
	{
		uint32_t code = 0;
		(void)sys_process_kill(proc, &ignored);
		(void)sys_process_wait(proc, 10000, &code, &ignored);
	}
	sys_read_destroy(&read);
	if (splitter.discarded != 0)
	{
		ev->lost = true;
	}
	if (status == DD_OK)
	{
		ev->exit_code = proc->exit_code;
	}
	return status;
}

/* The worker: low-ban /evaluate as a child, its standard output kept a line at a time and its standard error
   discarded. */
static void run_evaluation(void* ctx, dd_view_u8 payload)
{
	lb_evaluation* ev = (lb_evaluation*)ctx;
	uint8_t exe_storage[LB_PATH_CAP];
	uint8_t* buffer = (uint8_t*)dd_alloc(lb_app_state()->alloc, LINE_CAP + READ_CAP);
	dd_error error;
	dd_string exe = dd_string_make(NULL, 0);
	(void)payload;
	memset(&error, 0, sizeof error);
	ev->exit_code = 0;
	ev->status = buffer == NULL ? DD_NO_MEMORY
	                            : sys_executable_path(dd_slice_u8_make(exe_storage, sizeof exe_storage), &exe, &error);
	if (ev->status == DD_OK && sys_atomic_load_u32(&ev->cancel) != 0)
	{
		ev->status = dd_fail(&error, DD_CANCELLED, cstr("evaluation was cancelled"));
	}
	if (ev->status == DD_OK)
	{
		dd_string argv[2] = {{NULL, 0}, DD_STR("/evaluate")};
		sys_process_options options;
		sys_process proc;
		dd_arena scratch;
		argv[0] = exe;
		memset(&options, 0, sizeof options);
		memset(&proc, 0, sizeof proc);
		options.argv = dd_view_string_make(argv, 2);
		options.in = SYS_STDIO_NULL;
		options.out = SYS_STDIO_PIPE;
		options.err = SYS_STDIO_NULL;
		options.async_output = true;
		options.no_window = true;
		options.kill_tree = true;
		dd_arena_init_growable(&scratch, lb_app_state()->alloc, 64 * 1024);
		ev->status = sys_process_spawn(options, &scratch, &proc, &error);
		dd_arena_free(&scratch);
		if (ev->status == DD_OK)
		{
			ev->status = read_evaluation(ev, &proc, buffer, &error);
			sys_process_close(&proc);
		}
	}
	if (buffer != NULL)
	{
		dd_free(lb_app_state()->alloc, buffer, LINE_CAP + READ_CAP);
	}
	if (ev->status != DD_OK)
	{
		(void)snprintf(ev->why, sizeof ev->why, "%s",
		               error.text[0] != 0 ? error.text : "low-ban /evaluate could not be run");
	}
	sys_atomic_store_u32(&ev->done, 1);
}

static bool evaluation_done(void* ctx)
{
	lb_evaluation* ev = (lb_evaluation*)ctx;
	return sys_atomic_load_u32(&ev->done) != 0;
}

static void answer_evaluation(void* ctx, bool ready, ui_agent_result* r)
{
	lb_evaluation* ev = (lb_evaluation*)ctx;
	txt_json_writer* json;
	dd_string csv;
	char line[320];
	if (!ready)
	{
		say(r, "low-ban /evaluate is still running: call evaluate_samples again to wait for the same run's report");
		return;
	}
	ev->running = false;
	if (ev->status != DD_OK)
	{
		ui_agent_result_fail(r, cstr(ev->why));
		return;
	}
	if (ev->lost)
	{
		ui_agent_result_fail(r, cstr("the evaluation's report is not whole: a line was too long or refused memory"));
		return;
	}
	csv = dd_string_make(ev->output.p, ev->output.len);
	json = ui_agent_result_json(r);
	txt_json_writer_object(json);
	json_int(json, "exit_code", (int64_t)(int32_t)ev->exit_code);
	json_text(json, "csv", csv);
	txt_json_writer_end_object(json);
	if (csv.len != 0)
	{
		ld_string_buf_add(&r->text, csv);
	}
	else
	{
		(void)snprintf(line, sizeof line, "evaluate exited with code %d", (int)(int32_t)ev->exit_code);
		add_text(&r->text, line);
	}
	r->is_error = ev->exit_code != 0;
}

static void tool_evaluate_samples(void* ctx, ui_agent_call* call)
{
	lb_evaluation* ev = &lb_app_state()->evaluation;
	double wait_s = EVALUATE_WAIT_S;
	(void)ctx;
	if (lb_app_state()->closing)
	{
		ui_agent_result_fail(ui_agent_call_result(call), cstr("Low Ban is closing"));
		return;
	}
	(void)ui_agent_arg_number(call, cstr("wait_s"), &wait_s);
	if (wait_s < 0.0)
	{
		wait_s = 0.0;
	}
	if (wait_s > 600.0)
	{
		wait_s = 600.0;
	}
	/* A run still going is waited on again; one that has ended, its report taken, gives way to a new one. */
	if (!ev->running)
	{
		lb_bytes_clear(&ev->output);
		ev->lost = false;
		ev->why[0] = 0;
		ev->status = DD_OK;
		sys_atomic_store_u32(&ev->done, 0);
		sys_atomic_store_u32(&ev->cancel, 0);
		if (sys_queue_post(&ev->queue, run_evaluation, ev, (dd_view_u8){0}) != DD_OK)
		{
			ui_agent_result_fail(ui_agent_call_result(call), cstr("The evaluation could not be queued"));
			return;
		}
		ev->running = true;
	}
	ui_agent_call_answer_when(call, evaluation_done, ev, 0, (uint32_t)(wait_s * 1000.0), false, answer_evaluation, ev);
}

/* ---- The tables -------------------------------------------------------------------------------------------------- */

static const ui_agent_tool tools[] = {
	{.name = DD_STR("camera_start"),
     .title = DD_STR("Start the camera"),
     .description = DD_STR("Starts filming through the first camera, which an agent session leaves off until asked, "
                           "and answers once the first picture has been coded or the camera has said why it cannot "
                           "film."),
     .input_schema = DD_STR("{\"type\":\"object\",\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_CAPTURE,
     .flags = UI_AGENT_TOOL_NEEDS_WINDOW,
     .run = tool_camera_start},
	{.name = DD_STR("replay_start"),
     .title = DD_STR("Replay a clip"),
     .description = DD_STR(
		 "Shows a clip - a .y4m sequence, or on Windows a recorded .mp4 - or a still picture in place "
		 "of the camera, which stays off, from its start again whenever it ends, and answers once its "
		 "first picture has been coded or with why it cannot be played. A path that is not found is "
		 "looked for by its file name in samples/ and then among the recorded clips, and an MP4 is replayed "
		 "on Windows only."),
     .input_schema = DD_STR(
		 "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"The "
		 "clip or picture: a path, or the name of a sample or a recorded clip\"}},\"required\":[\"path\"],"
		 "\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_CAPTURE,
     .flags = UI_AGENT_TOOL_NEEDS_WINDOW,
     .run = tool_replay_start},
	{.name = DD_STR("source_stop"),
     .title = DD_STR("Stop camera or replay"),
     .description = DD_STR("Requests a stop and clears the camera or replay pictures; status reports any pending "
                           "shutdown or recording finalization."),
     .input_schema = DD_STR("{\"type\":\"object\",\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_READ,
     .flags = UI_AGENT_TOOL_NEEDS_WINDOW,
     .run = tool_source_stop},
	{.name = DD_STR("samples_list"),
     .title = DD_STR("List sample clips and stills"),
     .description = DD_STR("Lists sample stills (.png, .jpg) and clips (.y4m, .mp4) in low-ban's samples/ folder that "
                           "replay_start and evaluate_samples can use. playable says whether this system replays each "
                           "one; mp4_replay says whether MP4 clips replay here at all (Windows only)."),
     .input_schema = DD_STR("{\"type\":\"object\",\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_READ,
     .flags = UI_AGENT_TOOL_READ_ONLY | UI_AGENT_TOOL_IDEMPOTENT,
     .run = tool_samples_list},
	{.name = DD_STR("codec_metrics"),
     .title = DD_STR("Read detailed codec and face metrics"),
     .description = DD_STR(
		 "Returns full metrics for the latest coded frame: source/processed FPS, detected face count, "
		 "confidence and bounding boxes, low-ban payload/geometry/link kbit/s, PSNR, face-weighted "
		 "PSNR, landmark error, packet type, updated blocks and background quantiser, and H.264 "
		 "baseline counterparts."),
     .input_schema = DD_STR("{\"type\":\"object\",\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_READ,
     .flags = UI_AGENT_TOOL_READ_ONLY | UI_AGENT_TOOL_NEEDS_WINDOW,
     .run = tool_codec_metrics},
	{.name = DD_STR("evaluate_samples"),
     .title = DD_STR("Run offline codec evaluation"),
     .description = DD_STR("Runs low-ban /evaluate in a child process to score all stills and clips in samples/ "
                           "against H.264 and returns the CSV metrics report."),
     .input_schema = DD_STR("{\"type\":\"object\",\"properties\":{\"wait_s\":{\"type\":\"number\",\"minimum\":0,"
                            "\"maximum\":600,\"description\":\"How long to wait for the report before answering that "
                            "the run goes on (default 50)\"}},\"additionalProperties\":false}"),
     .tier = UI_AGENT_TIER_READ,
     .flags = UI_AGENT_TOOL_READ_ONLY,
     .run = tool_evaluate_samples},
};

static const ui_agent_topic topics[] = {
	{DD_STR("overview"),
     DD_STR("Controlling and evaluating low-ban over MCP:\n"
            "- samples_list lists stills (.png/.jpg) and clips (.y4m/.mp4) in samples/.\n"
            "- replay_start plays a still or clip in place of the camera (requires capture).\n"
            "- camera_start films from the first camera (requires capture); source_stop stops either.\n"
            "- codec_metrics reads detailed payload/geometry/link bitrates, PSNR, face-weighted PSNR, landmark error, "
            "face bounding boxes and packet stats for both low-ban and H.264.\n"
            "- run_command face_priority toggles face weighting (ablation); run_command requires write.\n"
            "- evaluate_samples runs /evaluate offline over samples/ and returns CSV comparison output.")},
};

/* ---- The hooks --------------------------------------------------------------------------------------------------- */

static void agent_update(void* ctx)
{
	(void)ctx;
	(void)lb_sync_commands();
}

static void agent_status(void* ctx, ui_agent_out* out)
{
	(void)ctx;
	ld_string_buf_add(out->text, cstr("\n"));
	write_view(out->json, out->text);
}

static void agent_view(void* ctx, ui_agent_out* out, size_t listed)
{
	(void)ctx;
	(void)listed;
	write_view(out->json, out->text);
}

static const ui_agent_app agent_app = {
	.name = DD_STR("low-ban"),
	.version = DD_STR("1.1.0"),
	.instructions = DD_STR(
		"low-ban codes a camera or replay picture at 20 kbit/s two ways, spending its bits on faces and as H.264 does, "
		"and shows the source and both receivers side by side with rates, PSNR and landmark error. A session starts "
		"with the camera off: samples_list finds available clips/stills, replay_start plays one, camera_start films "
		"(both need -mcp-allow:capture), source_stop stops the pipeline, codec_metrics reads full quality/face "
		"metrics, run_command face_priority toggles face priority, and evaluate_samples runs offline CSV "
		"benchmarking."),
	.topics = topics,
	.topic_count = sizeof topics / sizeof topics[0],
	.tools = tools,
	.tool_count = sizeof tools / sizeof tools[0],
	.update = agent_update,
	.status = agent_status,
	.view = agent_view,
};

const ui_agent_app* lb_agent_app(void)
{
	return &agent_app;
}

dd_status lb_agent_start(sys_tasks* tasks)
{
	lb_evaluation* ev = &lb_app_state()->evaluation;
	sys_queue_init(&ev->queue, tasks, (sys_task_slice){&ev->slot, 1});
	ev->queues[0] = &ev->queue;
	return sys_strand_start(tasks, (sys_queue_list){ev->queues, 1}, NULL, &ev->strand);
}

void lb_agent_cancel(void)
{
	sys_atomic_store_u32(&lb_app_state()->evaluation.cancel, 1);
}

bool lb_agent_idle(void)
{
	lb_evaluation* ev = &lb_app_state()->evaluation;
	return !ev->running || evaluation_done(ev);
}

void lb_agent_stop(void)
{
	lb_evaluation* ev = &lb_app_state()->evaluation;
	if (ev->queue.owner != NULL)
	{
		sys_strand_stop(&ev->strand);
		sys_queue_close(&ev->queue);
	}
	if (latest_ready)
	{
		lb_render_state_free(&latest);
		latest_ready = false;
	}
}

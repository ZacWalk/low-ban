/* low-ban - low bandwidth video that spends its bits on faces.

   The program: its state, its commands, the console modes the command line asks for, and the platform's run, whose
   start opens the window and starts the pipeline. An agent's session (-mcp) films only when asked to. */

#include "app.h"
#include "capture.h"
#include "codec.h"

#include "libdesktop/sys/heap.h"

#include <string.h>

static lb_app app;

const char lb_camera_off_status[] =
	"camera off: an agent session films with camera_start, or plays a clip with replay_start";

lb_app* lb_app_state(void)
{
	return &app;
}

/* ---- The commands ------------------------------------------------------------------------------------------------ */

/* The window's buttons: recording while filming, face priority for the ablation, and retry after camera failure. */
static const ui_command commands[LB_CMD_COUNT] = {
	{.id = LB_CMD_RECORD_CLIP,
     .text = DD_STR("Record clip"),
     .name = DD_STR("record_clip"),
     .tooltip = DD_STR("Record the camera to low-ban\\clip-<time>.mp4 in your Videos folder until pressed again"),
     .flags = UI_COMMAND_CHECKABLE | UI_COMMAND_TEXT,
     .group = LB_GROUP_BAR,
     .tier = UI_AGENT_TIER_WRITE},
	{.id = LB_CMD_FACE_PRIORITY,
     .text = DD_STR("Face priority"),
     .name = DD_STR("face_priority"),
     .tooltip = DD_STR("Find faces and spend the scarce bits on them"),
     .flags = UI_COMMAND_CHECKABLE | UI_COMMAND_TEXT,
     .group = LB_GROUP_BAR,
     .tier = UI_AGENT_TIER_WRITE},
	{.id = LB_CMD_RETRY_CAMERA,
     .text = DD_STR("Retry camera"),
     .name = DD_STR("retry_camera"),
     .tooltip = DD_STR("Try to open the camera again"),
     .flags = UI_COMMAND_TEXT,
     .group = LB_GROUP_BAR,
     .tier = UI_AGENT_TIER_CAPTURE},
};

static const ui_app_def tables = {
	.name = DD_STR("low-ban"),
	.commands = commands,
	.command_count = LB_CMD_COUNT,
	.command_states = app.command_states,
};

static bool can_retry_camera(void)
{
	return !app.closing && !app.agent && app.engine != NULL && lb_engine_camera_failed(app.engine);
}

bool lb_sync_commands(void)
{
	uint8_t states[LB_CMD_COUNT];
	memset(states, 0, sizeof states);
	if (app.engine != NULL)
	{
		const bool recording = lb_engine_recording(app.engine);
		if (!lb_clip_writer_available())
		{
			states[LB_CMD_RECORD_CLIP - 1] = (uint8_t)(UI_COMMAND_HIDDEN | UI_COMMAND_DISABLED);
		}
		else
		{
			if (recording)
			{
				states[LB_CMD_RECORD_CLIP - 1] |= (uint8_t)UI_COMMAND_CHECKED;
			}
			if (!lb_engine_filming(app.engine) && !recording)
			{
				states[LB_CMD_RECORD_CLIP - 1] |= (uint8_t)UI_COMMAND_DISABLED;
			}
		}
		if (lb_engine_show_faces(app.engine))
		{
			states[LB_CMD_FACE_PRIORITY - 1] = (uint8_t)UI_COMMAND_CHECKED;
		}
	}
	if (!can_retry_camera())
	{
		states[LB_CMD_RETRY_CAMERA - 1] = (uint8_t)(UI_COMMAND_HIDDEN | UI_COMMAND_DISABLED);
	}
	if (memcmp(states, app.command_states, sizeof states) == 0)
	{
		return false;
	}
	memcpy(app.command_states, states, sizeof states);
	{
		ui_window* w = pf_window_ui(LB_WINDOW);
		if (w != NULL)
		{
			ui_commands_changed(w);
		}
	}
	return true;
}

bool lb_run_command(const uint32_t id)
{
	if (app.closing || app.engine == NULL)
	{
		return false;
	}
	switch (id)
	{
	case LB_CMD_RECORD_CLIP:
		if (lb_clip_writer_available() && (lb_engine_filming(app.engine) || lb_engine_recording(app.engine)))
		{
			lb_engine_set_recording(app.engine, !lb_engine_recording(app.engine));
		}
		(void)lb_sync_commands();
		lb_views_refresh(true);
		return true;
	case LB_CMD_FACE_PRIORITY:
		lb_engine_set_show_faces(app.engine, !lb_engine_show_faces(app.engine));
		(void)lb_sync_commands();
		lb_views_refresh(true);
		return true;
	case LB_CMD_RETRY_CAMERA:
		if (!can_retry_camera())
		{
			return false;
		}
		/* On refusal the window shows source_error. */
		(void)lb_start_camera();
		return true;
	default: return false;
	}
}

/* ---- The pipeline ------------------------------------------------------------------------------------------------ */

static bool replaying(void)
{
	uint8_t storage[LB_NAME_CAP];
	return lb_engine_replay_name(app.engine, dd_slice_u8_make(storage, sizeof storage)).len != 0;
}

static dd_status source_requested(dd_status status, bool started)
{
	app.source_error = status;
	if (status == DD_OK)
	{
		app.started = started;
		app.source_request += 1;
	}
	(void)lb_sync_commands();
	lb_views_refresh(true);
	return status;
}

dd_status lb_start_camera(void)
{
	if (app.closing || app.engine == NULL)
	{
		return DD_CANCELLED;
	}
	if (app.started && !replaying() && !lb_engine_camera_failed(app.engine))
	{
		return DD_OK;
	}
	return source_requested(lb_engine_start(app.engine, LB_VIDEO_WIDTH, LB_VIDEO_HEIGHT), true);
}

dd_status lb_start_replay(const dd_string path)
{
	if (app.closing || app.engine == NULL)
	{
		return DD_CANCELLED;
	}
	return source_requested(lb_engine_start_replay(app.engine, path, LB_VIDEO_WIDTH, LB_VIDEO_HEIGHT), true);
}

dd_status lb_stop_source(void)
{
	return source_requested(app.engine != NULL ? lb_engine_stop(app.engine) : DD_OK, false);
}

static bool source_changing(void)
{
	return app.engine != NULL && lb_engine_transitioning(app.engine);
}

bool lb_close_requested(void)
{
	if (!app.closing)
	{
		if (lb_stop_source() != DD_OK)
		{
			return false;
		}
		app.closing = true;
		lb_agent_cancel();
	}
	return !source_changing() && lb_agent_idle();
}

bool lb_poll(void)
{
	if (app.engine != NULL)
	{
		lb_engine_poll(app.engine);
	}
	if (app.closing && !source_changing() && lb_agent_idle())
	{
		pf_quit(0);
		return false;
	}
	return true;
}

dd_string lb_source_status(const dd_slice_u8 storage)
{
	if (app.closing)
	{
		return dd_string_cstr("Closing: waiting for background work to finish");
	}
	if (app.source_error != DD_OK)
	{
		return app.source_error == DD_TOO_LARGE ? dd_string_cstr("The replay path is too long")
		                                        : dd_string_cstr("The source request could not be queued");
	}
	if (source_changing())
	{
		return app.started ? dd_string_cstr("Switching sources: waiting for the previous source to finish")
		                   : dd_string_cstr("Stopping: waiting for the source to finish");
	}
	if (app.engine != NULL && app.started)
	{
		return lb_engine_status(app.engine, storage);
	}
	return dd_string_cstr(lb_camera_off_status);
}

const char* lb_source_kind(void)
{
	if (app.engine == NULL || !app.started)
	{
		return "off";
	}
	return replaying() ? "replay" : "camera";
}

/* ---- The run ----------------------------------------------------------------------------------------------------- */

static dd_status open_window(void)
{
	pf_window_desc desc;
	memset(&desc, 0, sizeof desc);
	desc.title = dd_string_cstr("low-ban");
	/* Three panes at the video's size side by side, with room for the title, the buttons, the captions and the status
	   line. */
	desc.size.width = LB_VIDEO_WIDTH * 3 + 96;
	desc.size.height = LB_VIDEO_HEIGHT + 240 + 60;
	desc.min_size.width = desc.size.width / 2;
	desc.min_size.height = desc.size.height / 2;
	return pf_window_open(LB_WINDOW, &desc);
}

static dd_status app_start(void* ctx, const pf_start* start)
{
	dd_status status;
	(void)ctx;
	app.agent = start->agent;
	lb_codec_init();
	lb_render_state_init(&app.shown, app.alloc);
	for (size_t i = 0; i < (size_t)LB_PANE_COUNT; ++i)
	{
		lb_bytes_init(&app.pictures[i].bgra, app.alloc);
	}
	lb_bytes_init(&app.evaluation.output, app.alloc);
	const sys_tasks_config tasks_config = {.threads = 2, .max_strands = 2};
	status = sys_tasks_create(&tasks_config, app.alloc, &app.tasks, &app.engine_error);
	if (status == DD_OK)
	{
		status = lb_engine_create(app.tasks, app.alloc, &app.engine, &app.engine_error);
	}
	if (status == DD_OK)
	{
		status = lb_agent_start(app.tasks);
	}
	if (status != DD_OK)
	{
		return status;
	}
	status = open_window();
	if (status != DD_OK)
	{
		return status;
	}
	(void)lb_sync_commands();
	status = lb_views_open(pf_window_ui(LB_WINDOW));
	if (status != DD_OK)
	{
		return status;
	}
	app.media_started = lb_media_start();
	if (!app.agent)
	{
		/* On refusal the window shows source_error. */
		(void)lb_start_camera();
	}
	return DD_OK;
}

static void app_stop(void* ctx)
{
	(void)ctx;
	lb_agent_cancel();
	lb_engine_destroy(app.engine);
	app.engine = NULL;
	lb_agent_stop();
	sys_tasks_destroy(app.tasks, app.alloc);
	app.tasks = NULL;
	lb_media_stop(app.media_started);
	app.media_started = false;
	lb_views_close();
	lb_render_state_free(&app.shown);
	lb_bytes_free(&app.evaluation.output);
}

/* Whether the command line asks for a run nobody sees: an agent's session or tool that does not ask to be seen. Such a
   run has no name, so its log and settings stay in memory and it writes no file. */
static bool unseen_run(const dd_view_string args)
{
	ui_agent_command_line line;
	ui_agent_options options;
	ui_agent_command_line_parse(args, &line);
	ui_agent_command_line_options(&line, &options);
	return ui_agent_command_line_wanted(&line) && options.presence != (uint32_t)UI_AGENT_PRESENCE_VISIBLE;
}

int main(int argc, char** argv)
{
	dd_string parts[64];
	size_t count = 0;
	pf_config config;
	pf_app callbacks;
	lb_mode mode;
	for (int i = 0; i < argc && count < sizeof parts / sizeof parts[0]; ++i)
	{
		parts[count] = dd_string_cstr(argv[i]);
		count += 1;
	}
	memset(&app, 0, sizeof app);
	app.alloc = sys_heap_allocator();
	mode = count > 1 ? lb_parse_mode(dd_view_string_make(parts + 1, count - 1)) : LB_MODE_GUI;
	if (mode != LB_MODE_GUI)
	{
		return lb_run_console_mode(mode, app.alloc);
	}
	app.mode = mode;
	memset(&config, 0, sizeof config);
	config.alloc = app.alloc;
	config.render = PF_RENDER_SOFTWARE_DEFAULT;
	config.ui = &tables;
	config.agent = lb_agent_app();
	if (!unseen_run(dd_view_string_make(parts, count)))
	{
		config.name = tables.name;
	}
	memset(&callbacks, 0, sizeof callbacks);
	callbacks.ctx = &app;
	callbacks.start = app_start;
	callbacks.stop = app_stop;
	return pf_run(&config, &callbacks);
}

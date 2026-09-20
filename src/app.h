/* low-ban - low bandwidth video that spends its bits on faces.

   The application: its state, which is static and defined once (main.c), the window's one view (views.c), what it
   tells an agent beside libdesktop's generic tools (agent.c), the console modes (console.c) and the offline
   evaluation (evaluate.c). None of it does image processing; that is engine, session and the modules below them.

   Command line:
     /test         check the console runtime and exit with a non-zero code on failure; the cases are low_ban_tests'
     /evaluate     score samples/ (.png, .mp4 and .y4m) offline and print CSV
     /probe-h264   one H.264 round trip, run as a child to find out whether it crashes
     -mcp          serve the window to an agent, camera off until camera_start or replay_start (docs/mcp.md and
                   libdesktop's docs/mcp.md) */
#ifndef LB_APP_H
#define LB_APP_H

#include "engine.h"
#include "mode.h"

#include "libdesktop/draw/textures.h"
#include "libdesktop/platform.h"
#include "libdesktop/ui.h"

enum
{
	LB_WINDOW = 1,
	LB_SLOT_MAIN = 1,
	LB_VIDEO_WIDTH = 640,
	LB_VIDEO_HEIGHT = 480,
	LB_CAPTION_CAP = 192,
	LB_NAME_CAP = 256,
	/* The window's tick, at which a newly published result reaches the panes. */
	LB_FRAME_MS = 16
};

/* The commands: the buttons over the panes, a command bar of their group, which the agent's run_command reaches by
   name. */
enum
{
	LB_CMD_RECORD_CLIP = 1,
	LB_CMD_FACE_PRIORITY,
	LB_CMD_RETRY_CAMERA,
	LB_CMD_COUNT = LB_CMD_RETRY_CAMERA,
	LB_GROUP_BAR = 1
};

typedef enum lb_pane
{
	LB_PANE_SOURCE,
	LB_PANE_LOWBAN,
	LB_PANE_BASELINE,
	LB_PANE_COUNT
} lb_pane;

/* The window's view: the buttons, the title, the three panes - each a canvas over its caption lines - and the status
   line. */
typedef struct lb_main_view
{
	ui_view view;
	ui_box_state root;
	ui_commands_state bar;
	ui_label_state title;
	ui_box_state panes;

	ui_box_state source_column;
	ui_canvas_state source;
	ui_label_state source_rate;
	ui_label_state source_faces;
	char source_rate_text[LB_CAPTION_CAP];
	char source_faces_text[LB_CAPTION_CAP];

	ui_box_state lowban_column;
	ui_canvas_state lowban;
	ui_label_state lowban_rate;
	ui_label_state lowban_quality;
	ui_label_state lowban_packet;
	char lowban_rate_text[LB_CAPTION_CAP];
	char lowban_quality_text[LB_CAPTION_CAP];
	char lowban_packet_text[LB_CAPTION_CAP];

	ui_box_state baseline_column;
	ui_canvas_state baseline;
	ui_label_state baseline_rate;
	ui_label_state baseline_quality;
	ui_label_state baseline_settings;
	char baseline_rate_text[LB_CAPTION_CAP];
	char baseline_quality_text[LB_CAPTION_CAP];
	char baseline_settings_text[LB_CAPTION_CAP];

	ui_label_state status;
	char status_text[LB_STATUS_CAP];
} lb_main_view;

/* What one pane shows: its picture as BGRA, and the texture that holds a copy of it. */
typedef struct lb_pane_picture
{
	lb_bytes bgra;
	int32_t width;
	int32_t height;
	draw_texture_ref texture;
} lb_pane_picture;

/* evaluate_samples' child process, run from its own strand, which ends it when asked to stop. */
typedef struct lb_evaluation
{
	sys_task slot;
	sys_queue queue;
	sys_queue* queues[1];
	sys_strand strand;
	bool running;    /* a run has been posted and its result has not been read */
	uint32_t done;   /* atomic: the worker has closed the child and published its result */
	uint32_t cancel; /* atomic: the UI asks the worker to cancel the child */
	uint32_t exit_code;
	dd_status status; /* DD_OK when the child ran to its end */
	char why[256];    /* why it did not */
	lb_bytes output;  /* what it wrote to its standard output, a line at a time */
	bool lost;        /* a line was too long to keep or refused memory, so output is not whole */
} lb_evaluation;

typedef struct lb_app
{
	const dd_allocator* alloc;
	lb_mode mode;
	bool agent;         /* an agent's session: the camera stays off until asked */
	bool media_started; /* lb_media_start succeeded */
	bool started;       /* the newest source request is camera or replay */
	bool closing;
	sys_tasks* tasks;
	lb_engine* engine;
	dd_error engine_error;
	dd_status source_error;

	uint8_t command_states[LB_CMD_COUNT];

	/* The latest result the window shows, and the generation it was taken at. */
	lb_render_state shown;
	bool has_shown;
	uint64_t shown_generation;
	lb_pane_picture pictures[LB_PANE_COUNT];

	/* What camera_start and replay_start answer with once a picture is coded. */
	uintptr_t source_request;
	char answer_doing[LB_NAME_CAP + 16];
	char answer_none[64];

	lb_evaluation evaluation;
	lb_main_view main;
} lb_app;

lb_app* lb_app_state(void);

/* What the status line says in an agent session until it is given something to show. */
extern const char lb_camera_off_status[];

/* A console mode, on a thread readied for media work: /test's runtime check, /evaluate or the probe. 0 on success. */
int lb_run_console_mode(lb_mode mode, const dd_allocator* alloc);

/* Writes text to standard output. */
void lb_print(dd_string text);
void lb_print_c(const char* text);

/* The pipeline, from the camera or a replay, and stopped: each brings the panes up to date. */
dd_status lb_start_camera(void);
dd_status lb_start_replay(dd_string path);
dd_status lb_stop_source(void);
bool lb_close_requested(void);
bool lb_poll(void);
/* What the pipeline last said, or the camera-off line while it is not running, into storage. */
dd_string lb_source_status(dd_slice_u8 storage);
/* "off", "camera" or "replay". */
const char* lb_source_kind(void);

/* The command states from the pipeline's: recording while filming, and retry only after a desktop camera failure.
   True when one changed. */
bool lb_sync_commands(void);
/* Runs a command as its button does: true when it is the app's. */
bool lb_run_command(uint32_t id);

/* The view: shown in the window's slot, and brought up to date with the latest result. */
dd_status lb_views_open(ui_window* w);
void lb_views_refresh(bool force);
void lb_views_close(void);
/* A receiver's landmark error as its captions say it: a percentage, or "-" where it was not measured. */
void lb_expression_text(const lb_receiver_view* view, char* out, size_t cap);

/* What low-ban tells an agent's session. */
const ui_agent_app* lb_agent_app(void);
dd_status lb_agent_start(sys_tasks* tasks);
void lb_agent_cancel(void);
bool lb_agent_idle(void);
void lb_agent_stop(void);

/* /evaluate: scores the samples and prints CSV; on a thread readied for media work. 0 on success. */
int lb_run_sample_evaluation(const dd_allocator* alloc);

#endif

/* low-ban's application suite: command-line mode selection, camera failure recovery, what the engine says about the
   pictures it codes, and where the samples are found. */

#include "low_ban_test.h"

#include "engine.h"
#include "mode.h"
#include "session.h"

#include "libdesktop/sys/sync.h"
#include "libdesktop/sys/thread.h"
#include "libdesktop/sys/time.h"

#include <string.h>

static sys_mutex tally_lock;

static void lock_tally(void* ctx)
{
	sys_mutex_lock_exclusive((sys_mutex*)ctx);
}

static void unlock_tally(void* ctx)
{
	sys_mutex_unlock_exclusive((sys_mutex*)ctx);
}

/* The engine's threads allocate from the test's tally too, so its counts are locked while they can run. */
static void share_tally(dd_test* t)
{
	t->tally.lock = lock_tally;
	t->tally.unlock = unlock_tally;
	t->tally.lock_ctx = &tally_lock;
}

static void unshare_tally(dd_test* t)
{
	t->tally.lock = NULL;
	t->tally.unlock = NULL;
	t->tally.lock_ctx = NULL;
}

static bool create_engine(dd_test* t, sys_tasks** tasks, lb_engine** engine)
{
	const sys_tasks_config config = {.threads = 1, .max_strands = 2};
	share_tally(t);
	if (DD_EXPECT_OK(t, sys_tasks_create(&config, t->alloc, tasks, NULL)) &&
	    DD_EXPECT_OK(t, lb_engine_create(*tasks, t->alloc, engine, NULL)))
	{
		return true;
	}
	sys_tasks_destroy(*tasks, t->alloc);
	unshare_tally(t);
	return false;
}

static void destroy_engine(dd_test* t, sys_tasks* tasks, lb_engine* engine)
{
	lb_engine_destroy(engine);
	sys_tasks_destroy(tasks, t->alloc);
	unshare_tally(t);
}

static bool await_transition(lb_engine* engine)
{
	const uint64_t deadline = sys_monotonic_ns() + UINT64_C(3000000000);
	while (lb_engine_transitioning(engine) && sys_monotonic_ns() < deadline)
	{
		lb_engine_poll(engine);
		sys_sleep_ms(1);
	}
	return !lb_engine_transitioning(engine);
}

static void parse_mode(dd_test* t)
{
	static const dd_string test_mixed[] = {DD_STR("/TeSt")};
	static const dd_string evaluate_upper[] = {DD_STR("/EVALUATE")};
	static const dd_string probe[] = {DD_STR("/probe-h264")};
	static const dd_string camera[] = {DD_STR("camera")};
	static const dd_string both[] = {DD_STR("/evaluate"), DD_STR("/test")};

	DD_EXPECT(t, lb_parse_mode(dd_view_string_make(test_mixed, 1)) == LB_MODE_TEST);
	DD_EXPECT(t, lb_parse_mode(dd_view_string_make(evaluate_upper, 1)) == LB_MODE_EVALUATE &&
	                 lb_parse_mode(dd_view_string_make(probe, 1)) == LB_MODE_PROBE_H264 &&
	                 lb_parse_mode(dd_view_string_make(camera, 1)) == LB_MODE_GUI);
	DD_EXPECT(t, lb_parse_mode(dd_view_string_make(both, 2)) == LB_MODE_TEST);
}

static void camera_retry(dd_test* t)
{
	sys_tasks* tasks = NULL;
	lb_engine* engine = NULL;
	if (!create_engine(t, &tasks, &engine))
	{
		return;
	}
	DD_EXPECT(t, !lb_engine_camera_failed(engine));
	for (int i = 0; i < 2; ++i)
	{
		const uint64_t generation = lb_engine_generation(engine);
		/* Every backend rejects an odd width before opening a device. */
		DD_EXPECT_OK(t, lb_engine_start(engine, 1, 2));
		DD_EXPECT(t, await_transition(engine));
		for (int wait = 0; wait < 300 && !lb_engine_camera_failed(engine); ++wait)
		{
			sys_sleep_ms(10);
		}
		uint8_t storage[LB_STATUS_CAP];
		const dd_string status = lb_engine_status(engine, dd_slice_u8_make(storage, sizeof storage));
		DD_EXPECT(t, lb_engine_camera_failed(engine) && !lb_engine_filming(engine));
		DD_EXPECT(t, lb_engine_generation(engine) > generation);
		DD_EXPECT_STR(t, "camera unavailable: a camera is read at an even width", status);
	}
	DD_EXPECT_OK(t, lb_engine_stop(engine));
	DD_EXPECT(t, await_transition(engine));
	uint8_t storage[LB_STATUS_CAP];
	DD_EXPECT(t, !lb_engine_camera_failed(engine));
	DD_EXPECT(t, lb_engine_status(engine, dd_slice_u8_make(storage, sizeof storage)).len == 0);
	destroy_engine(t, tasks, engine);
}

typedef struct shutdown_gate
{
	sys_event entered;
	sys_event release;
} shutdown_gate;

static void hold_shutdown_worker(void* ctx, dd_view_u8 payload)
{
	shutdown_gate* gate = ctx;
	(void)payload;
	sys_event_set(&gate->entered);
	(void)sys_event_wait(&gate->release, SYS_WAIT_INFINITE);
}

/* #121: A delayed retirement hides old output and does not prevent applying newer source requests. */
static void source_switch_does_not_wait(dd_test* t)
{
	sys_tasks* tasks = NULL;
	lb_engine* engine = NULL;
	if (!create_engine(t, &tasks, &engine))
	{
		return;
	}

	shutdown_gate gate = {0};
	sys_task slot;
	sys_queue queue;
	sys_queue* queues[] = {&queue};
	sys_strand strand = {0};
	const bool entered = DD_EXPECT_OK(t, sys_event_init(&gate.entered, true, false, NULL));
	const bool release = entered && DD_EXPECT_OK(t, sys_event_init(&gate.release, true, false, NULL));
	if (release)
	{
		sys_queue_init(&queue, tasks, (sys_task_slice){&slot, 1});
		if (DD_EXPECT_OK(t, sys_strand_start(tasks, (sys_queue_list){queues, 1}, NULL, &strand)))
		{
			if (DD_EXPECT_OK(t, sys_queue_post(&queue, hold_shutdown_worker, &gate, (dd_view_u8){0}, NULL)) &&
			    DD_EXPECT_OK(t, sys_event_wait(&gate.entered, 3000)))
			{
				uint8_t storage[LB_STATUS_CAP];
				const dd_slice_u8 text = dd_slice_u8_make(storage, sizeof storage);
				DD_EXPECT_OK(t, lb_engine_start(engine, 1, 2)); /* No device opens at an odd width. */
				for (int wait = 0; wait < 300 && !lb_engine_camera_failed(engine); ++wait)
				{
					sys_sleep_ms(10);
				}
				DD_EXPECT(t, lb_engine_camera_failed(engine));
				DD_EXPECT_OK(t, lb_engine_start_replay(engine, dd_string_cstr("superseded.png"), 2, 2));
				lb_engine_poll(engine);
				DD_EXPECT(t, lb_engine_transitioning(engine));
				DD_EXPECT(t, !lb_engine_camera_failed(engine) && lb_engine_status(engine, text).len == 0);
				DD_EXPECT_STR(t, "superseded.png", lb_engine_replay_name(engine, text));
				DD_EXPECT_OK(t, lb_engine_stop(engine));
				lb_engine_poll(engine);
				DD_EXPECT(t, lb_engine_transitioning(engine) && lb_engine_replay_name(engine, text).len == 0);
			}
			sys_event_set(&gate.release);
			sys_strand_stop(&strand);
		}
		sys_queue_close(&queue);
		DD_EXPECT(t, await_transition(engine));
		uint8_t storage[LB_STATUS_CAP];
		DD_EXPECT(t, !lb_engine_has_output(engine) && !lb_engine_camera_failed(engine) &&
		                 lb_engine_status(engine, dd_slice_u8_make(storage, sizeof storage)).len == 0);
		sys_event_destroy(&gate.release);
	}
	if (entered)
	{
		sys_event_destroy(&gate.entered);
	}
	destroy_engine(t, tasks, engine);
}

/* camera_start and replay_start wait, as this does, for the engine to have a picture or a status, then answer with the
   picture: a status said ahead of its picture would answer for a camera that works with why it failed. A still coded
   at 81x61, an odd size H.264 refuses on every platform, has its baseline said to be missing once a start, and each
   start is another chance for the status to run ahead. */
static void status_follows_picture(dd_test* t)
{
	static const char missing[] = "H.264 baseline unavailable";
	uint8_t path_storage[LB_PATH_CAP];
	const dd_string still = lbt_sample_path(t, "samp01.png", dd_slice_u8_make(path_storage, sizeof path_storage));
	sys_tasks* tasks = NULL;
	lb_engine* engine = NULL;
	lb_render_state shown;
	if (still.len == 0)
	{
		dd_test_skip(t, "samples/samp01.png is not given");
		return;
	}
	if (!create_engine(t, &tasks, &engine))
	{
		return;
	}
	lb_render_state_init(&shown, t->alloc);
	for (int start = 0; start < 20; ++start)
	{
		uint8_t storage[LB_STATUS_CAP];
		dd_string status = dd_string_make(NULL, 0);
		const uint64_t deadline = sys_monotonic_ns() + UINT64_C(10000000000);
		DD_EXPECT_OK(t, lb_engine_start_replay(engine, still, 162, 122));
		DD_EXPECT(t, await_transition(engine));
		while (!lb_engine_has_output(engine) &&
		       lb_engine_status(engine, dd_slice_u8_make(storage, sizeof storage)).len == 0 &&
		       sys_monotonic_ns() < deadline)
		{
		}
		if (!DD_EXPECT(t, lb_engine_latest(engine, &shown)))
		{
			break;
		}
		while (status.len == 0 && sys_monotonic_ns() < deadline)
		{
			status = lb_engine_status(engine, dd_slice_u8_make(storage, sizeof storage));
		}
		if (!DD_EXPECT(t, status.len >= sizeof missing - 1 && memcmp(status.p, missing, sizeof missing - 1) == 0))
		{
			break;
		}
	}
	lb_render_state_free(&shown);
	destroy_engine(t, tasks, engine);
}

/* On macOS the executable is inside the app's bundle, and the samples sit beside the bundle rather than inside it. */
static void samples_outside_bundle(dd_test* t)
{
	DD_EXPECT_STR(t, "/repo/exe", lb_outside_bundle(dd_string_cstr("/repo/exe/low-ban-64.app/Contents/MacOS")));
	DD_EXPECT_STR(t, "/repo/exe", lb_outside_bundle(dd_string_cstr("/repo/exe")));
	DD_EXPECT_STR(t, "/repo/Contents/MacOS", lb_outside_bundle(dd_string_cstr("/repo/Contents/MacOS")));
}

static const dd_test_case app_cases[] = {
	{"parse_mode", parse_mode},
	{"camera_retry", camera_retry},
	{"source_switch_does_not_wait", source_switch_does_not_wait},
	{"status_follows_picture", status_follows_picture},
	{"samples_outside_bundle", samples_outside_bundle},
};

const dd_test_suite lbt_app_suite = {"app", app_cases, sizeof app_cases / sizeof app_cases[0]};

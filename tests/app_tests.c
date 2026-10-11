/* low-ban's application suite: command-line mode selection, camera failure recovery, what the engine says about the
   pictures it codes, and where the samples are found. */

#include "low_ban_test.h"

#include "capture.h"
#include "codec.h"
#include "engine.h"
#include "mode.h"
#include "samples.h"
#include "score.h"
#include "session.h"

#include "libdesktop/sys/sync.h"
#include "libdesktop/sys/thread.h"
#include "libdesktop/sys/time.h"

#include <math.h>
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
			if (DD_EXPECT_OK(t, sys_queue_post(&queue, hold_shutdown_worker, &gate, (dd_view_u8){0})) &&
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
		if (!DD_EXPECT_OK(t, lb_engine_latest(engine, &shown)))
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

/* What the copy of the latest result says: no result yet is DD_NOT_FOUND, and a copy that memory refused is DD_NO_MEMORY,
   which is never answered as though there were no picture. */
static void latest_refusal(dd_test* t)
{
	uint8_t path_storage[LB_PATH_CAP];
	const dd_string still = lbt_sample_path(t, "samp01.png", dd_slice_u8_make(path_storage, sizeof path_storage));
	sys_tasks* tasks = NULL;
	lb_engine* engine = NULL;
	lbt_gate refusing = {t->alloc, false};
	const dd_allocator gated = lbt_gate_allocator(&refusing);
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
	lb_render_state_init(&shown, &gated);
	DD_EXPECT_STATUS(t, DD_NOT_FOUND, lb_engine_latest(engine, &shown));
	DD_EXPECT_OK(t, lb_engine_start_replay(engine, still, 162, 122));
	DD_EXPECT(t, await_transition(engine));
	const uint64_t deadline = sys_monotonic_ns() + UINT64_C(10000000000);
	while (!lb_engine_has_output(engine) && sys_monotonic_ns() < deadline)
	{
		sys_sleep_ms(1);
	}
	refusing.refuse = true;
	DD_EXPECT_STATUS(t, DD_NO_MEMORY, lb_engine_latest(engine, &shown));
	refusing.refuse = false;
	DD_EXPECT_OK(t, lb_engine_latest(engine, &shown));
	lb_render_state_free(&shown);
	DD_EXPECT_OK(t, lb_engine_stop(engine));
	DD_EXPECT(t, await_transition(engine));
	destroy_engine(t, tasks, engine);
}

/* A name looked up in samples/ is a plain file name: one that names a folder, or leaves it, is refused, so a replay can
   show only what the folder holds. A path that is absolute is not a name in the folder at all. */
static void samples_resolve(dd_test* t)
{
	static const dd_string folder = DD_STR("/repo/exe/../samples");
	static const char* const refused[] = {"",          ".",          "..",      "../secret.png", "..\\secret.png",
	                                      "sub/x.png", "sub\\x.png", "C:x.png", "C:\\x.png"};
	uint8_t storage[256];
	uint8_t small[16];
	dd_string path = dd_string_make(NULL, 0);
	DD_EXPECT_STATUS(t, DD_OK,
	                 lb_samples_resolve(folder, dd_string_cstr("samp01.png"), dd_slice_u8_make(storage, sizeof storage),
	                                    &path));
	DD_EXPECT_STR(t, "/repo/exe/../samples/samp01.png", path);
	for (size_t i = 0; i < sizeof refused / sizeof refused[0]; ++i)
	{
		dd_string none = dd_string_make(NULL, 0);
		DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT,
		                 lb_samples_resolve(folder, dd_string_cstr(refused[i]),
		                                    dd_slice_u8_make(storage, sizeof storage), &none));
		DD_EXPECT(t, none.len == 0);
	}
	DD_EXPECT_STATUS(t, DD_TOO_LARGE,
	                 lb_samples_resolve(folder, dd_string_cstr("samp01.png"), dd_slice_u8_make(small, sizeof small),
	                                    &path));
	DD_EXPECT(t, lb_path_is_absolute(dd_string_cstr("/x.png")) && lb_path_is_absolute(dd_string_cstr("C:\\x.png")) &&
	                 !lb_path_is_absolute(dd_string_cstr("x.png")));
}

/* A name is looked for in each folder in turn, so a clip outside samples/ is found by its name; the refusals hold. */
static void samples_lookup(dd_test* t)
{
	uint8_t sample_storage[1024];
	uint8_t storage[1024];
	dd_string path;
	const dd_string sample = lbt_sample_path(t, "samp01.png", dd_slice_u8_make(sample_storage, sizeof sample_storage));
	if (sample.len == 0)
	{
		dd_test_skip(t, "samples/samp01.png is not given");
		return;
	}
	const dd_string held = dd_string_make(sample.p, sample.len - strlen("/samp01.png"));
	const dd_string folders[] = {dd_string_make(NULL, 0), DD_STR("no-such-folder"), held};
	const dd_view_string all = dd_view_string_make(folders, 3);
	const dd_slice_u8 room = dd_slice_u8_make(storage, sizeof storage);
	DD_EXPECT_STATUS(t, DD_OK, lb_samples_lookup(all, dd_string_cstr("samp01.png"), room, &path));
	DD_EXPECT(t, path.len == sample.len && path.p[held.len] == '/');
	DD_EXPECT_STATUS(t, DD_NOT_FOUND, lb_samples_lookup(all, dd_string_cstr("no-such.png"), room, &path));
	DD_EXPECT(t, path.len == 0);
	DD_EXPECT_STATUS(t, DD_NOT_FOUND,
	                 lb_samples_lookup(dd_view_string_make(folders, 2), dd_string_cstr("samp01.png"), room, &path));
	DD_EXPECT_STATUS(t, DD_INVALID_ARGUMENT, lb_samples_lookup(all, dd_string_cstr("../samp01.png"), room, &path));
}

/* Clip extensions are matched the way Windows matches them - without regard to case - and only where a name has a dot. */
static void clip_names(dd_test* t)
{
	DD_EXPECT(t, lb_is_mp4(dd_string_cstr("clip.MP4")) && lb_is_y4m(dd_string_cstr("sequence.y4m")) &&
	                 lb_is_clip(dd_string_cstr("sequence.y4m")));
	DD_EXPECT(t, !lb_is_mp4(dd_string_cstr(".mp4")) && !lb_is_mp4(dd_string_cstr("folder/.mp4")) &&
	                 !lb_is_mp4(dd_string_cstr("folder\\.mp4")) && !lb_is_y4m(dd_string_cstr("clip.mp4")));
}

/* The evaluation's means divide each sum by the pictures that sum took: a picture without a landmark measurement counts in
   PSNR and not in the landmark error, and identical pictures score the PSNR ceiling, so every mean stays finite. */
static void score_means(dd_test* t)
{
	const lb_reconstruction_quality quality = {0.0, 30.0, 0.0, 28.0};
	const lb_reconstruction_quality higher = {0.0, 40.0, 0.0, 42.0};
	const lb_landmark_error error = {0.02, 0.05};
	lb_score scores;
	lb_score joined;
	lb_score empty;
	lb_plane picture;
	lb_plane nearly;
	lb_plane edited;
	memset(&scores, 0, sizeof scores);
	memset(&joined, 0, sizeof joined);
	memset(&empty, 0, sizeof empty);
	lb_score_add(&scores, quality, 3.0, &error);
	lb_score_add(&scores, higher, 5.0, NULL);
	/* both pictures count in PSNR and in the rate, and only the measured one in the landmark error */
	DD_EXPECT(t, lb_score_mean_psnr(&scores) == 35.0 && lb_score_mean_face_psnr(&scores) == 35.0 &&
	                 lb_score_mean_kbit(&scores) == 4.0);
	DD_EXPECT_NEAR(t, 2.0, lb_score_mean_expression(&scores), 1e-9);
	DD_EXPECT_NEAR(t, 5.0, lb_score_mean_mouth(&scores), 1e-9);
	lb_score_join(&joined, &scores);
	lb_score_join(&joined, &scores);
	DD_EXPECT(t, joined.pictures == 4 && joined.measured == 2 && lb_score_mean_psnr(&joined) == 35.0);
	DD_EXPECT(t, lb_score_mean_psnr(&empty) == 0.0 && lb_score_mean_expression(&empty) == -1.0);

	lb_plane_init(&picture, t->alloc);
	lb_plane_init(&nearly, t->alloc);
	lb_plane_init(&edited, t->alloc);
	if (DD_EXPECT(t, lbt_textured_scene(&picture, 64, 48)))
	{
		const lb_reconstruction_quality same = lb_measure_quality(&picture, &picture, NULL);
		lb_score identical;
		memset(&identical, 0, sizeof identical);
		lb_score_add(&identical, same, 0.0, NULL);
		DD_EXPECT(t, same.psnr == lb_psnr_ceiling_db && same.weighted_psnr == lb_psnr_ceiling_db &&
		                 isfinite(lb_score_mean_psnr(&identical)) &&
		                 lb_score_mean_psnr(&identical) == lb_psnr_ceiling_db);
	}
	/* one sample one level off in 512 x 512 is an RMS error of 1/512, about 102 dB, so it is held to the ceiling too */
	if (DD_EXPECT(t, lbt_textured_scene(&nearly, 512, 512) && lb_plane_copy(&edited, &nearly)))
	{
		edited.pixels[0] = edited.pixels[0] < 255 ? (uint8_t)(edited.pixels[0] + 1) : (uint8_t)(edited.pixels[0] - 1);
		const lb_reconstruction_quality near = lb_measure_quality(&nearly, &edited, NULL);
		DD_EXPECT(t, near.psnr == lb_psnr_ceiling_db && near.weighted_psnr == lb_psnr_ceiling_db);
	}
	lb_plane_free(&picture);
	lb_plane_free(&nearly);
	lb_plane_free(&edited);
}

static const dd_test_case app_cases[] = {
	{"parse_mode", parse_mode},
	{"camera_retry", camera_retry},
	{"source_switch_does_not_wait", source_switch_does_not_wait},
	{"status_follows_picture", status_follows_picture},
	{"latest_refusal", latest_refusal},
	{"samples_outside_bundle", samples_outside_bundle},
	{"samples_resolve", samples_resolve},
	{"samples_lookup", samples_lookup},
	{"clip_names", clip_names},
	{"score_means", score_means},
};

const dd_test_suite lbt_app_suite = {"app", app_cases, sizeof app_cases / sizeof app_cases[0]};

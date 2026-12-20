/* low-ban - the console modes: what the command line asks for, and the runs that print to standard output instead of
   opening a window. */

#include "app.h"
#include "baseline.h"
#include "capture.h"

#include "libdesktop/sys/console.h"

#include <string.h>

void lb_print(const dd_string text)
{
	dd_error ignored;
	memset(&ignored, 0, sizeof ignored);
	(void)sys_stream_write(SYS_STREAM_OUT, dd_string_bytes(text), &ignored);
}

void lb_print_c(const char* text)
{
	lb_print(dd_string_cstr(text));
}

typedef struct console_run
{
	lb_mode mode;
	const dd_allocator* alloc;
} console_run;

/* /test checks only what needs the program's own runtime - that its console thread is an MTA; low_ban_tests holds
   every other case. */
static int run_test_mode(void)
{
	const bool mta = lb_is_mta_thread();
	const bool started = lb_media_start();
	lb_print_c(mta ? "  [pass] /test console runtime is an MTA\n" : "  [FAIL] /test console runtime is an MTA\n");
	lb_media_stop(started);
	return mta ? 0 : 1;
}

static int run_on_media_thread(void* ctx)
{
	const console_run* run = (const console_run*)ctx;
	switch (run->mode)
	{
	case LB_MODE_EVALUATE: return lb_run_sample_evaluation(run->alloc);
	case LB_MODE_PROBE_H264: return lb_h264_run_probe(run->alloc);
	case LB_MODE_TEST: return run_test_mode();
	case LB_MODE_GUI: break;
	}
	return 1;
}

int lb_run_console_mode(const lb_mode mode, const dd_allocator* alloc)
{
	console_run run;
	run.mode = mode;
	run.alloc = alloc;
	return lb_run_on_mta(run_on_media_thread, &run);
}

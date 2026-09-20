/* low-ban's test suites, run headless: low_ban_tests --data samples [suite.case patterns]. */

#include "low_ban_test.h"

#include "baseline.h"
#include "capture.h"
#include "codec.h"

#include "libdesktop/sys/heap.h"

#include <string.h>

static int probe_wrapper(void* ctx)
{
	(void)ctx;
	return lb_h264_run_probe(sys_heap_allocator());
}

int main(int argc, char** argv)
{
	static const dd_test_suite* const suites[] = {
		&lbt_image_suite, &lbt_codec_suite, &lbt_warp_suite, &lbt_media_suite, &lbt_face_suite, &lbt_app_suite,
	};
	for (int i = 1; i < argc; ++i)
	{
		if (strcmp(argv[i], "/probe-h264") == 0)
		{
			return lb_run_on_mta(probe_wrapper, NULL);
		}
	}
	lb_codec_init();
	{
		const int status = dd_test_main(argc, argv, suites, sizeof suites / sizeof suites[0]);
		if (!lbt_end())
		{
			return 1;
		}
		return status;
	}
}

/* The crash handlers, which need the system's headers. */
#define DD_TEST_MAIN 1
#include "dd_test.h"

/* The command-line modes: GUI, /test, /evaluate and /probe-h264. */
#ifndef LB_MODE_H
#define LB_MODE_H

#include "dd.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef enum lb_mode
{
	LB_MODE_GUI,
	LB_MODE_TEST,
	LB_MODE_EVALUATE,
	LB_MODE_PROBE_H264
} lb_mode;

/* The mode the command line's parameters ask for: /test, /evaluate or /probe-h264, matched without regard to case.
   Where more than one is given, the probe comes first, then /test, then /evaluate. */
lb_mode lb_parse_mode(dd_view_string params);

#ifdef __cplusplus
}
#endif

#endif

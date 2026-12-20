/* low-ban - command-line mode selection. */

#include "mode.h"

#include "libdesktop/text/compare.h"

lb_mode lb_parse_mode(const dd_view_string params)
{
	bool test = false;
	bool evaluate = false;
	for (size_t i = 0; i < params.len; ++i)
	{
		if (txt_icmp(params.p[i], (dd_string)DD_STR("/probe-h264")) == 0)
		{
			return LB_MODE_PROBE_H264;
		}
		if (txt_icmp(params.p[i], (dd_string)DD_STR("/test")) == 0)
		{
			test = true;
		}
		else if (txt_icmp(params.p[i], (dd_string)DD_STR("/evaluate")) == 0)
		{
			evaluate = true;
		}
	}
	if (test)
	{
		return LB_MODE_TEST;
	}
	return evaluate ? LB_MODE_EVALUATE : LB_MODE_GUI;
}

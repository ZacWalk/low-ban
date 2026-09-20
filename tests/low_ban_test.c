/* low-ban's suites: the synthetic pictures and faces the cases share, and the run's own folder. */

#include "low_ban_test.h"

#include "face.h"

#include "libdesktop/sys/file.h"
#include "libdesktop/sys/path.h"
#include "libdesktop/sys/time.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum
{
	PATH_CAP = 4096
};

bool lbt_face_frame(lb_frame* frame, const int32_t width, const int32_t height, const int32_t cx, const int32_t cy,
                    const int32_t rx, const int32_t ry)
{
	if (!lb_plane_resize(&frame->luma, width, height) || !lb_plane_resize(&frame->cb, width / 2, height) ||
	    !lb_plane_resize(&frame->cr, width / 2, height))
	{
		return false;
	}
	lb_plane_fill(&frame->luma, 90);
	lb_plane_fill(&frame->cb, 128);
	lb_plane_fill(&frame->cr, 128);
	for (int32_t y = 0; y < height; ++y)
	{
		for (int32_t x = 0; x < width; ++x)
		{
			const float dx = (float)(x - cx) / (float)rx;
			const float dy = (float)(y - cy) / (float)ry;
			if (dx * dx + dy * dy > 1.0f)
			{
				continue;
			}
			lb_plane_row(&frame->luma, y)[x] = 170;
			lb_plane_row(&frame->cb, y)[x / 2] = 105;
			lb_plane_row(&frame->cr, y)[x / 2] = 155;
		}
	}
	return true;
}

void lbt_synthetic_face(const int32_t cx, const int32_t cy, const int32_t size, const int32_t smile, lb_point out[5])
{
	/* The template's landmarks about its centre, in 112ths of the face. */
	static const double template_points[5][2] = {{-17.74, -20.20},
	                                             {17.50, -20.40},
	                                             {0.0, -0.16},
	                                             {-14.48, 20.47},
	                                             {14.70, 20.30}};
	const double s = (double)size / 112.0;
	for (int32_t i = 0; i < LB_FACE_POINT_COUNT; ++i)
	{
		double x = template_points[i][0] * s;
		double y = template_points[i][1] * s;
		if (i == LB_MOUTH_LEFT || i == LB_MOUTH_RIGHT)
		{
			x += (double)(i == LB_MOUTH_LEFT ? -smile : smile) / 2.0;
			y -= (double)smile / 3.0;
		}
		out[i].x = cx + (int32_t)lround(x);
		out[i].y = cy + (int32_t)lround(y);
	}
}

bool lbt_textured_scene(lb_plane* img, const int32_t width, const int32_t height)
{
	if (!lb_plane_resize(img, width, height))
	{
		return false;
	}
	for (int32_t y = 0; y < height; ++y)
	{
		for (int32_t x = 0; x < width; ++x)
		{
			const double value = 128.0 + 50.0 * sin((double)x * 0.21) * cos((double)y * 0.17) +
			                     30.0 * sin((double)(x + 2 * y) * 0.07) + (double)((x * 7 + y * 13) % 17) - 8.0;
			lb_plane_row(img, y)[x] = lb_clamp_u8((int32_t)lround(value));
		}
	}
	return true;
}

bool lbt_grey_frame(lb_frame* frame, const lb_plane* luma)
{
	if (!lb_plane_copy(&frame->luma, luma) || !lb_plane_resize(&frame->cb, luma->width / 2, luma->height) ||
	    !lb_plane_resize(&frame->cr, luma->width / 2, luma->height))
	{
		return false;
	}
	lb_plane_fill(&frame->cb, 128);
	lb_plane_fill(&frame->cr, 128);
	return true;
}

int64_t lbt_doubled_area(const lb_point a, const lb_point b, const lb_point c)
{
	return (int64_t)(b.x - a.x) * (c.y - a.y) - (int64_t)(b.y - a.y) * (c.x - a.x);
}

lb_geometry* lbt_geometry(dd_test* t)
{
	lb_geometry* g = (lb_geometry*)dd_alloc(t->alloc, sizeof *g);
	if (!DD_EXPECT(t, g != NULL))
	{
		return NULL;
	}
	memset(g, 0, sizeof *g);
	return g;
}

void lbt_geometry_free(dd_test* t, lb_geometry* g)
{
	if (g != NULL)
	{
		dd_free(t->alloc, g, sizeof *g);
	}
}

static void* gate_alloc(void* ctx, size_t size)
{
	lbt_gate* gate = (lbt_gate*)ctx;
	return gate->refuse ? NULL : dd_alloc(gate->inner, size);
}

static void gate_free(void* ctx, void* p, size_t size)
{
	dd_free(((lbt_gate*)ctx)->inner, p, size);
}

dd_allocator lbt_gate_allocator(lbt_gate* gate)
{
	const dd_allocator alloc = {gate_alloc, gate_free, gate};
	return alloc;
}

/* name in folder, written NUL-terminated into storage; empty when it does not fit. */
static dd_string path_in(const dd_string folder, const char* name, const dd_slice_u8 storage)
{
	const int n = storage.len != 0 ? snprintf((char*)storage.p, storage.len, "%.*s/%s", (int)folder.len,
	                                          folder.p != NULL ? (const char*)folder.p : "", name)
	                               : -1;
	return n > 0 && (size_t)n < storage.len ? dd_string_make(storage.p, (size_t)n) : dd_string_make(NULL, 0);
}

dd_string lbt_sample_path(dd_test* t, const char* name, const dd_slice_u8 storage)
{
	return t->data_dir != NULL ? path_in(dd_string_cstr(t->data_dir), name, storage) : dd_string_make(NULL, 0);
}

/* ---- The run's own folder ---------------------------------------------------------------------------------------- */

/* The files the suites write lie in a folder of the run's own in the system's temporary folder, low-ban-test-<time>,
   made when a case first asks for it and removed, with what is left in it, after the last case. A run that is killed
   leaves its folder, so making one first removes those that runs left a day ago or more. The folders hold files
   alone. */
static const char run_prefix[] = "low-ban-test-";
static const int64_t stale_age = INT64_C(864000000000); /* a day, in sys's 100 ns units */
static uint8_t run_text[PATH_CAP];
static dd_string run_folder;

/* Removes the files in folder, then the folder: DD_OK when it is gone, as when it was never there. */
static dd_status remove_folder(const dd_string folder)
{
	for (;;)
	{
		sys_dir_iter it;
		sys_dir_entry entry;
		uint8_t name[1024];
		uint8_t path[PATH_CAP];
		size_t count = 0;
		dd_string file;
		dd_status status;
		memset(&it, 0, sizeof it);
		status = sys_dir_open(folder, &it, NULL);
		if (status == DD_NOT_FOUND)
		{
			return DD_OK;
		}
		if (status != DD_OK)
		{
			return status;
		}
		status = sys_dir_next(&it, (sys_dir_entries){&entry, 1}, dd_slice_u8_make(name, sizeof name), &count, NULL);
		file = status == DD_OK && count == 1
		           ? path_in(folder, (const char*)entry.name.p, dd_slice_u8_make(path, sizeof path))
		           : dd_string_make(NULL, 0);
		sys_dir_close(&it);
		if (status != DD_OK)
		{
			return status;
		}
		if (count == 0)
		{
			return sys_dir_remove(folder, NULL);
		}
		status = file.len != 0 ? sys_path_delete(file, NULL) : DD_TOO_LARGE;
		if (status != DD_OK)
		{
			return status;
		}
	}
}

/* Removes the folders of runs a day old or more that were killed before they could remove their own. */
static void remove_stale_runs(const dd_string temp)
{
	const int64_t now = sys_utc_now();
	sys_dir_iter it;
	memset(&it, 0, sizeof it);
	if (sys_dir_open(temp, &it, NULL) != DD_OK)
	{
		return;
	}
	for (;;)
	{
		sys_dir_entry entry;
		uint8_t name[1024];
		uint8_t path[PATH_CAP];
		size_t count = 0;
		if (sys_dir_next(&it, (sys_dir_entries){&entry, 1}, dd_slice_u8_make(name, sizeof name), &count, NULL) !=
		        DD_OK ||
		    count == 0)
		{
			break;
		}
		if (entry.info.kind == SYS_KIND_DIRECTORY && entry.name.len > sizeof run_prefix - 1 &&
		    memcmp(entry.name.p, run_prefix, sizeof run_prefix - 1) == 0 && entry.info.modified != SYS_TIME_UNSET &&
		    now - entry.info.modified >= stale_age)
		{
			const dd_string stale = path_in(temp, (const char*)entry.name.p, dd_slice_u8_make(path, sizeof path));
			/* A folder that cannot go now is left for a later run. */
			(void)remove_folder(stale);
		}
	}
	sys_dir_close(&it);
}

/* The run's folder, made when a case first asks for it; empty, with the case failed, when it cannot be made. */
static dd_string run_folder_for(dd_test* t)
{
	uint8_t temp_text[PATH_CAP];
	uint8_t leaf[64];
	dd_string temp;
	if (run_folder.len != 0)
	{
		return run_folder;
	}
	if (!DD_EXPECT_OK(t, sys_folder_path(SYS_FOLDER_TEMP, dd_slice_u8_make(temp_text, sizeof temp_text), &temp, NULL)))
	{
		return run_folder;
	}
	remove_stale_runs(temp);
	(void)snprintf((char*)leaf, sizeof leaf, "%s%" PRId64, run_prefix, sys_utc_now());
	run_folder = path_in(temp, (const char*)leaf, dd_slice_u8_make(run_text, sizeof run_text));
	if (!DD_EXPECT(t, run_folder.len != 0) || !DD_EXPECT_OK(t, sys_dir_create(run_folder, NULL)))
	{
		run_folder = dd_string_make(NULL, 0);
	}
	return run_folder;
}

dd_string lbt_temp_path(dd_test* t, const char* name, const dd_slice_u8 storage)
{
	const dd_string folder = run_folder_for(t);
	const dd_string path = folder.len != 0 ? path_in(folder, name, storage) : dd_string_make(NULL, 0);
	(void)DD_EXPECT(t, path.len != 0);
	return path;
}

bool lbt_end(void)
{
	const bool removed = run_folder.len == 0 || remove_folder(run_folder) == DD_OK;
	if (!removed)
	{
		(void)printf("the run's folder %.*s could not be removed\n", (int)run_folder.len, (const char*)run_folder.p);
	}
	run_folder = dd_string_make(NULL, 0);
	return removed;
}

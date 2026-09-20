/* low-ban - the window's one view: the buttons, a title, the three panes - the source with the faces found in it, and
   what low-ban's and H.264's receivers decoded - each over its caption lines, and the status line. A timer brings it up
   to date whenever the pipeline publishes something new. */

#include "app.h"

#include "libdesktop/draw/color.h"
#include "libdesktop/draw/list.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

enum
{
	ID_BAR = 1,
	ID_TITLE,
	ID_SOURCE,
	ID_SOURCE_RATE,
	ID_SOURCE_FACES,
	ID_LOWBAN,
	ID_LOWBAN_RATE,
	ID_LOWBAN_QUALITY,
	ID_LOWBAN_PACKET,
	ID_BASELINE,
	ID_BASELINE_RATE,
	ID_BASELINE_QUALITY,
	ID_BASELINE_SETTINGS,
	ID_STATUS,
	TIMER_FRAME = 1
};

static const ui_def main_def[] = {
	{.kind = UI_COLUMN, .children = 4, .pad = 8, .gap = 8, .state = offsetof(lb_main_view, root)},
	{.kind = UI_COMMANDS,
     .id = ID_BAR,
     .group = LB_GROUP_BAR,
     .style = UI_COMMANDS_TEXT,
     .state = offsetof(lb_main_view, bar)},
	{.kind = UI_LABEL,
     .id = ID_TITLE,
     .align = UI_ALIGN_CENTRE,
     .style = UI_TEXT_HEADING,
     .text = DD_STR("Low bandwidth video that spends its bits on faces"),
     .state = offsetof(lb_main_view, title)},
	{.kind = UI_ROW, .children = 3, .grow = 1, .gap = 16, .state = offsetof(lb_main_view, panes)},

	{.kind = UI_COLUMN,
     .children = 3,
     .grow = 1,
     .gap = 2,
     .align = UI_ALIGN_STRETCH,
     .state = offsetof(lb_main_view, source_column)},
	{.kind = UI_CANVAS,
     .id = ID_SOURCE,
     .grow = 1,
     .text = DD_STR("Original"),
     .state = offsetof(lb_main_view, source)},
	{.kind = UI_LABEL,
     .id = ID_SOURCE_RATE,
     .state = offsetof(lb_main_view, source_rate),
     .buffer = offsetof(lb_main_view, source_rate_text),
     .capacity = LB_CAPTION_CAP},
	{.kind = UI_LABEL,
     .id = ID_SOURCE_FACES,
     .state = offsetof(lb_main_view, source_faces),
     .buffer = offsetof(lb_main_view, source_faces_text),
     .capacity = LB_CAPTION_CAP},

	{.kind = UI_COLUMN,
     .children = 4,
     .grow = 1,
     .gap = 2,
     .align = UI_ALIGN_STRETCH,
     .state = offsetof(lb_main_view, lowban_column)},
	{.kind = UI_CANVAS,
     .id = ID_LOWBAN,
     .grow = 1,
     .text = DD_STR("low-ban receiver"),
     .state = offsetof(lb_main_view, lowban)},
	{.kind = UI_LABEL,
     .id = ID_LOWBAN_RATE,
     .state = offsetof(lb_main_view, lowban_rate),
     .buffer = offsetof(lb_main_view, lowban_rate_text),
     .capacity = LB_CAPTION_CAP},
	{.kind = UI_LABEL,
     .id = ID_LOWBAN_QUALITY,
     .state = offsetof(lb_main_view, lowban_quality),
     .buffer = offsetof(lb_main_view, lowban_quality_text),
     .capacity = LB_CAPTION_CAP},
	{.kind = UI_LABEL,
     .id = ID_LOWBAN_PACKET,
     .state = offsetof(lb_main_view, lowban_packet),
     .buffer = offsetof(lb_main_view, lowban_packet_text),
     .capacity = LB_CAPTION_CAP},

	{.kind = UI_COLUMN,
     .children = 4,
     .grow = 1,
     .gap = 2,
     .align = UI_ALIGN_STRETCH,
     .state = offsetof(lb_main_view, baseline_column)},
	{.kind = UI_CANVAS,
     .id = ID_BASELINE,
     .grow = 1,
     .text = DD_STR("H.264 receiver"),
     .state = offsetof(lb_main_view, baseline)},
	{.kind = UI_LABEL,
     .id = ID_BASELINE_RATE,
     .state = offsetof(lb_main_view, baseline_rate),
     .buffer = offsetof(lb_main_view, baseline_rate_text),
     .capacity = LB_CAPTION_CAP},
	{.kind = UI_LABEL,
     .id = ID_BASELINE_QUALITY,
     .state = offsetof(lb_main_view, baseline_quality),
     .buffer = offsetof(lb_main_view, baseline_quality_text),
     .capacity = LB_CAPTION_CAP},
	{.kind = UI_LABEL,
     .id = ID_BASELINE_SETTINGS,
     .state = offsetof(lb_main_view, baseline_settings),
     .buffer = offsetof(lb_main_view, baseline_settings_text),
     .capacity = LB_CAPTION_CAP},

	{.kind = UI_LABEL,
     .id = ID_STATUS,
     .align = UI_ALIGN_CENTRE,
     .style = UI_TEXT_ERROR,
     .state = offsetof(lb_main_view, status),
     .buffer = offsetof(lb_main_view, status_text),
     .capacity = LB_STATUS_CAP},
};

static const ui_slot window_slots[] = {
	{.slot = LB_SLOT_MAIN, .dock = UI_FILL},
};

/* ---- The pictures --------------------------------------------------------------------------------------------- */

static dd_image_view bgrx_view(const uint8_t* pixels, const int32_t width, const int32_t height)
{
	dd_image_view view;
	memset(&view, 0, sizeof view);
	view.pixels = pixels;
	view.stride = (ptrdiff_t)width * 4;
	view.width = width;
	view.height = height;
	view.format = DD_PIXEL_BGRX8;
	return view;
}

static bool grey_to_bgrx(const lb_plane* plane, lb_bytes* out)
{
	if (!lb_bytes_resize(out, (size_t)plane->width * (size_t)plane->height * 4))
	{
		return false;
	}
	for (int32_t y = 0; y < plane->height; ++y)
	{
		const uint8_t* row = lb_plane_row(plane, y);
		uint8_t* to = out->p + (size_t)y * (size_t)plane->width * 4;
		for (int32_t x = 0; x < plane->width; ++x)
		{
			to[0] = row[x];
			to[1] = row[x];
			to[2] = row[x];
			to[3] = 255;
			to += 4;
		}
	}
	return true;
}

static void forget_picture(lb_pane_picture* picture)
{
	draw_textures* textures = pf_textures();
	if (textures != NULL && picture->texture.generation != 0)
	{
		draw_textures_remove(textures, picture->texture);
	}
	memset(&picture->texture, 0, sizeof picture->texture);
	picture->width = 0;
	picture->height = 0;
}

/* The pane's texture holds pixels: replaced in place where it is that size already, made again where it is not. */
static void show_picture(lb_pane_picture* picture, ui_canvas_state* canvas, const uint8_t* pixels, const int32_t width,
                         const int32_t height)
{
	draw_textures* textures = pf_textures();
	const dd_image_view view = bgrx_view(pixels, width, height);
	if (textures == NULL || pixels == NULL || width <= 0 || height <= 0)
	{
		forget_picture(picture);
		return;
	}
	if (picture->texture.generation != 0 && picture->width == width && picture->height == height &&
	    draw_textures_replace(textures, picture->texture, view) == DD_OK)
	{
		canvas->updates += 1;
		return;
	}
	forget_picture(picture);
	if (draw_textures_put(textures, view, &picture->texture) == DD_OK)
	{
		picture->width = width;
		picture->height = height;
	}
}

static void show_grey(lb_pane_picture* picture, ui_canvas_state* canvas, const lb_plane* plane)
{
	if (lb_plane_empty(plane) || !grey_to_bgrx(plane, &picture->bgra))
	{
		forget_picture(picture);
		return;
	}
	show_picture(picture, canvas, picture->bgra.p, plane->width, plane->height);
}

/* ---- The captions --------------------------------------------------------------------------------------------- */

/* A caption's buffer takes text, and the label is updated, only where it changed. */
static void set_caption(lb_main_view* v, const uint32_t id, char* buffer, const size_t cap, const char* text)
{
	const size_t len = strlen(text);
	const size_t n = len < cap ? len : cap - 1;
	if (strlen(buffer) == n && memcmp(buffer, text, n) == 0)
	{
		return;
	}
	memcpy(buffer, text, n);
	buffer[n] = '\0';
	ui_update(&v->view, id);
}

void lb_expression_text(const lb_receiver_view* view, char* out, const size_t cap)
{
	if (!view->expression_measured)
	{
		(void)snprintf(out, cap, "-");
		return;
	}
	(void)snprintf(out, cap, "%0.1f%%", view->expression.overall * 100.0);
}

static void write_captions(lb_app* a)
{
	lb_main_view* v = &a->main;
	const lb_render_state* s = &a->shown;
	char text[LB_CAPTION_CAP];
	char expression[32];
	uint8_t name_storage[LB_NAME_CAP];
	if (!a->has_shown)
	{
		set_caption(v, ID_SOURCE_RATE, v->source_rate_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_SOURCE_FACES, v->source_faces_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_LOWBAN_RATE, v->lowban_rate_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_LOWBAN_QUALITY, v->lowban_quality_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_LOWBAN_PACKET, v->lowban_packet_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_BASELINE_RATE, v->baseline_rate_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_BASELINE_QUALITY, v->baseline_quality_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_BASELINE_SETTINGS, v->baseline_settings_text, LB_CAPTION_CAP, "");
		return;
	}
	{
		const dd_string replay = lb_engine_replay_name(a->engine, dd_slice_u8_make(name_storage, sizeof name_storage));
		if (replay.len == 0)
		{
			(void)snprintf(text, sizeof text, "Original: %0.1f fps camera, %0.1f fps analysed",
			               lb_engine_source_fps(a->engine), lb_engine_processed_fps(a->engine));
		}
		else
		{
			(void)snprintf(text, sizeof text, "Original: %.*s at %0.1f fps, %0.1f fps analysed", (int)replay.len,
			               (const char*)replay.p, lb_engine_source_fps(a->engine), lb_engine_processed_fps(a->engine));
		}
		set_caption(v, ID_SOURCE_RATE, v->source_rate_text, LB_CAPTION_CAP, text);
	}
	if (lb_engine_show_faces(a->engine))
	{
		(void)snprintf(text, sizeof text, "%d %s (best confidence %d%%)", (int)s->face_count,
		               s->face_count == 1 ? "face" : "faces", (int)s->confidence);
	}
	else
	{
		(void)snprintf(text, sizeof text, "Face priority off: no faces are looked for");
	}
	set_caption(v, ID_SOURCE_FACES, v->source_faces_text, LB_CAPTION_CAP, text);

	(void)snprintf(text, sizeof text, "low-ban: %0.1f kbit/s (%0.1f landmarks), link %0.1f kbit/s",
	               s->lowban.payload_kbit_per_second, s->lowban_geometry_kbit_per_second,
	               s->lowban.link_kbit_per_second);
	set_caption(v, ID_LOWBAN_RATE, v->lowban_rate_text, LB_CAPTION_CAP, text);
	lb_expression_text(&s->lowban, expression, sizeof expression);
	(void)snprintf(text, sizeof text, "PSNR %0.1f dB, face %0.1f dB, landmark error %s", s->lowban.quality.psnr,
	               s->lowban.quality.weighted_psnr, expression);
	set_caption(v, ID_LOWBAN_QUALITY, v->lowban_quality_text, LB_CAPTION_CAP, text);
	(void)snprintf(text, sizeof text, "last packet: %s, %d blocks, background quantiser %0.0f",
	               s->lowban_keyframe ? "startup keyframe"
	               : s->lowban_warped ? "warped face"
	                                  : "delta",
	               (int)s->lowban_updated_blocks, 4.0 * exp2((double)s->lowban_quality / 6.0));
	set_caption(v, ID_LOWBAN_PACKET, v->lowban_packet_text, LB_CAPTION_CAP, text);

	if (lb_plane_empty(&s->baseline.picture) && s->baseline_status[0] != 0)
	{
		set_caption(v, ID_BASELINE_RATE, v->baseline_rate_text, LB_CAPTION_CAP, s->baseline_status);
		set_caption(v, ID_BASELINE_QUALITY, v->baseline_quality_text, LB_CAPTION_CAP, "");
		set_caption(v, ID_BASELINE_SETTINGS, v->baseline_settings_text, LB_CAPTION_CAP, "");
		return;
	}
	(void)snprintf(text, sizeof text, "H.264 baseline: %0.1f kbit/s, link %0.1f kbit/s",
	               s->baseline.payload_kbit_per_second, s->baseline.link_kbit_per_second);
	set_caption(v, ID_BASELINE_RATE, v->baseline_rate_text, LB_CAPTION_CAP, text);
	lb_expression_text(&s->baseline, expression, sizeof expression);
	(void)snprintf(text, sizeof text, "PSNR %0.1f dB, face %0.1f dB, landmark error %s", s->baseline.quality.psnr,
	               s->baseline.quality.weighted_psnr, expression);
	set_caption(v, ID_BASELINE_QUALITY, v->baseline_quality_text, LB_CAPTION_CAP, text);
	(void)snprintf(text, sizeof text, "%d kbit/s constant rate, %d fps, face offset %s", (int)LB_CALL_KBIT_PER_SECOND,
	               (int)LB_PACKET_HZ, s->baseline_face_offset ? "on" : "off");
	set_caption(v, ID_BASELINE_SETTINGS, v->baseline_settings_text, LB_CAPTION_CAP, text);
}

static void write_status(lb_app* a)
{
	uint8_t storage[LB_STATUS_CAP];
	const dd_string said = lb_source_status(dd_slice_u8_make(storage, sizeof storage));
	const size_t n = said.len < (size_t)LB_STATUS_CAP - 1 ? said.len : (size_t)LB_STATUS_CAP - 1;
	if (strlen(a->main.status_text) == n && (n == 0 || memcmp(a->main.status_text, said.p, n) == 0))
	{
		return;
	}
	(void)ui_set_text(&a->main.view, ID_STATUS, dd_string_make(said.p, n));
}

/* ---- Bringing it up to date ----------------------------------------------------------------------------------- */

void lb_views_refresh(const bool force)
{
	lb_app* a = lb_app_state();
	uint64_t generation;
	if (a->engine == NULL || !ui_view_shown(&a->main.view))
	{
		return;
	}
	generation = lb_engine_generation(a->engine);
	if (force || generation != a->shown_generation)
	{
		const dd_status copied = lb_engine_latest(a->engine, &a->shown);
		/* A copy that memory refused keeps the pictures on screen, and the generation unmoved, so the next refresh asks
		   again. */
		if (copied == DD_NO_MEMORY)
		{
			return;
		}
		a->shown_generation = generation;
		a->has_shown = copied == DD_OK;
		if (a->has_shown)
		{
			show_picture(&a->pictures[LB_PANE_SOURCE], &a->main.source, a->shown.source_bgra.p, a->shown.width,
			             a->shown.height);
			show_grey(&a->pictures[LB_PANE_LOWBAN], &a->main.lowban, &a->shown.lowban.picture);
			show_grey(&a->pictures[LB_PANE_BASELINE], &a->main.baseline, &a->shown.baseline.picture);
		}
		else
		{
			for (size_t i = 0; i < (size_t)LB_PANE_COUNT; ++i)
			{
				forget_picture(&a->pictures[i]);
			}
		}
		write_captions(a);
		ui_update(&a->main.view, ID_SOURCE);
		ui_update(&a->main.view, ID_LOWBAN);
		ui_update(&a->main.view, ID_BASELINE);
	}
	write_status(a);
}

/* ---- Painting ------------------------------------------------------------------------------------------------- */

/* The picture's rectangle in the pane: as large as fits, centred, its shape kept. */
static ld_rect fit_picture(const ld_rect pane, const int32_t width, const int32_t height, double* scale)
{
	const double room_x = (double)(pane.right - pane.left);
	const double room_y = (double)(pane.bottom - pane.top);
	const double sx = room_x / (double)width;
	const double sy = room_y / (double)height;
	const double s = sx < sy ? sx : sy;
	const int32_t w = (int32_t)((double)width * s);
	const int32_t h = (int32_t)((double)height * s);
	ld_rect r;
	r.left = pane.left + (int32_t)((room_x - (double)w) / 2.0);
	r.top = pane.top + (int32_t)((room_y - (double)h) / 2.0);
	r.right = r.left + w;
	r.bottom = r.top + h;
	*scale = s;
	return r;
}

/* A face's box, found in the picture's pixels, over the source drawn at the pane's scale: so detection can be judged
   apart from what reached the receivers. */
static void paint_face_box(const ui_paint_event* p, const ld_rect picture, const double scale, const lb_rect face)
{
	const draw_color colour = draw_color_rgba8(0, 220, 0, 255);
	const float width = 2.0f * p->scale;
	const ld_pointf a = {(float)((double)picture.left + (double)face.left * scale),
	                     (float)((double)picture.top + (double)face.top * scale)};
	const ld_pointf b = {(float)((double)picture.left + (double)(face.right + 1) * scale),
	                     (float)((double)picture.top + (double)(face.bottom + 1) * scale)};
	const ld_pointf ab = {b.x, a.y};
	const ld_pointf ba = {a.x, b.y};
	draw_list_line(p->rec, a, ab, width, colour);
	draw_list_line(p->rec, ab, b, width, colour);
	draw_list_line(p->rec, b, ba, width, colour);
	draw_list_line(p->rec, ba, a, width, colour);
}

static void paint_pane(lb_app* a, const lb_pane pane, const ui_paint_event* p)
{
	const lb_pane_picture* picture = &a->pictures[pane];
	const ld_rect whole = {0, 0, 0, 0};
	double scale = 1.0;
	ld_rect at;
	draw_list_fill_rect(p->rec, p->pixels, draw_color_rgba8(0, 0, 0, 255));
	if (picture->texture.generation == 0 || picture->width <= 0 || picture->height <= 0)
	{
		return;
	}
	at = fit_picture(p->pixels, picture->width, picture->height, &scale);
	draw_list_image(p->rec, picture->texture, at, whole, 0, 1.0f, DRAW_SAMPLER_BILINEAR);
	if (pane == LB_PANE_SOURCE && a->has_shown)
	{
		for (int32_t i = 0; i < a->shown.face_count; ++i)
		{
			paint_face_box(p, at, scale, a->shown.faces[i]);
		}
	}
}

static bool pane_of(const uint32_t id, lb_pane* out)
{
	switch (id)
	{
	case ID_SOURCE: *out = LB_PANE_SOURCE; return true;
	case ID_LOWBAN: *out = LB_PANE_LOWBAN; return true;
	case ID_BASELINE: *out = LB_PANE_BASELINE; return true;
	default: return false;
	}
}

/* What a pane shows, for the agent's snapshot: its name and its first caption. */
static void answer_snapshot(lb_app* a, const lb_pane pane, ui_reply* reply)
{
	static const char* const names[LB_PANE_COUNT] = {"Original", "low-ban receiver", "H.264 receiver"};
	const ui_canvas_state* canvases[LB_PANE_COUNT] = {&a->main.source, &a->main.lowban, &a->main.baseline};
	const char* values[LB_PANE_COUNT] = {a->main.source_rate_text, a->main.lowban_rate_text,
	                                     a->main.baseline_rate_text};
	ui_access_node node;
	memset(&node, 0, sizeof node);
	node.key = (uint64_t)pane + 1;
	node.name = dd_string_cstr(names[pane]);
	node.value = dd_string_cstr(values[pane]);
	node.bounds.width = canvases[pane]->control.bounds.width;
	node.bounds.height = canvases[pane]->control.bounds.height;
	node.role = UI_ROLE_IMAGE;
	node.parent = UINT32_MAX;
	(void)ui_reply_node(reply, &node);
}

static uint32_t main_heard(void* ctx, ui_view* view, const ui_event* e, ui_reply* reply)
{
	lb_app* a = (lb_app*)ctx;
	lb_pane pane;
	switch (e->type)
	{
	case UI_EV_OPENED:
		(void)ui_view_timer(view, TIMER_FRAME, LB_FRAME_MS);
		lb_views_refresh(true);
		return UI_DONE;
	case UI_EV_TIMER:
		if (e->id != TIMER_FRAME)
		{
			return UI_DEFAULT;
		}
		if (lb_poll())
		{
			(void)lb_sync_commands();
			lb_views_refresh(false);
		}
		return UI_DONE;
	case UI_Q_CLOSE: ui_reply_bool(reply, lb_close_requested()); return UI_ANSWERED;
	case UI_EV_PAINT:
		if (!pane_of(e->id, &pane))
		{
			return UI_DEFAULT;
		}
		paint_pane(a, pane, &e->in.paint);
		return UI_DONE;
	case UI_Q_SNAPSHOT:
		if (!pane_of(e->id, &pane))
		{
			return UI_DEFAULT;
		}
		answer_snapshot(a, pane, reply);
		return UI_ANSWERED;
	case UI_Q_WHY:
		if (e->id != LB_CMD_RECORD_CLIP)
		{
			return UI_DEFAULT;
		}
		(void)ui_reply_text(reply, (dd_string)DD_STR("No camera is filming"));
		return UI_ANSWERED;
	case UI_EV_COMMAND: return lb_run_command(e->id) ? UI_DONE : UI_DEFAULT;
	default: return UI_DEFAULT;
	}
}

/* ---- Showing it ----------------------------------------------------------------------------------------------- */

dd_status lb_views_open(ui_window* w)
{
	lb_app* a = lb_app_state();
	if (w == NULL)
	{
		return DD_INVALID_ARGUMENT;
	}
	ui_window_set_slots(w, (ui_slot_list){window_slots, sizeof window_slots / sizeof window_slots[0]});
	a->main.source.wants = (uint32_t)UI_CANVAS_SNAPSHOT;
	a->main.lowban.wants = (uint32_t)UI_CANVAS_SNAPSHOT;
	a->main.baseline.wants = (uint32_t)UI_CANVAS_SNAPSHOT;
	a->main.view.def = main_def;
	a->main.view.count = (uint32_t)(sizeof main_def / sizeof main_def[0]);
	a->main.view.size = (uint32_t)sizeof a->main;
	a->main.view.name = dd_string_cstr("main");
	return ui_window_set_view(w, LB_SLOT_MAIN, &a->main.view, main_heard, a);
}

void lb_views_close(void)
{
	lb_app* a = lb_app_state();
	for (size_t i = 0; i < (size_t)LB_PANE_COUNT; ++i)
	{
		forget_picture(&a->pictures[i]);
		lb_bytes_free(&a->pictures[i].bgra);
	}
	a->has_shown = false;
}

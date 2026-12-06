// low-ban - low bandwidth video that spends its bits on faces.
//
// The window is deliberately thin: a libdesktop ui::shell owns the frame and event loop, this
// file adds its buttons over the presentation, and none of it does image processing. Everything
// else lives in engine/session and the modules below.
//
// Command line:
//   /test         run the headless self test and exit with a non-zero code on failure
//   /evaluate     score samples/*.png, samples/*.mp4 and samples/*.y4m offline and print CSV
//   /probe-h264   one H.264 round trip, run as a child to find out whether it crashes
//   -mcp          serve the window to an agent, camera off until camera_start or replay_start (docs/mcp.md and
//                 libdesktop's docs/mcp.md)
#include "libdesktop/core/json_writer.h"
#include "libdesktop/ui/shell.h"
#include "libdesktop/ui/test_support.h"
#include "libdesktop/render/software.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "baseline.h"
#include "capture.h"
#include "engine.h"

int run_self_test();
int run_sample_evaluation();

namespace
{
	constexpr int video_width = 640;
	constexpr int video_height = 480;
	constexpr int layout_padding = 12;
	constexpr int title_height = 48;
	// Each pane has three caption lines - rate, quality, packets - so no figure has to share a
	// line long enough to run into the next pane's caption.
	constexpr int label_height = 24;
	constexpr int caption_lines = 3;
	// The buttons above the panes consume client pixels; their fixed extent and the bar's padding
	// scale with the opening display, unlike the physical pane dimensions below.
	constexpr int button_width_96 = 128;
	constexpr int button_height_96 = 28;
	constexpr int button_bar_padding_96 = 4;
	// What the status line says in an agent session until it is given something to show.
	constexpr std::string_view camera_off_status =
		"camera off: an agent session films with camera_start, or plays a clip with replay_start";

	// The title sits a third of the way down the space above the panes and the status line
	// three paddings above the bottom. This much space above the panes keeps the title clear
	// of them and the status line clear of the captions.
	constexpr int minimum_pane_y = std::max(title_height * 3 / 2, layout_padding * 4 + label_height * caption_lines);
	// What the panes and their captions take at full size, a pixel of the picture to a pixel of the
	// screen. A window too small for that - a 1920-pixel screen is - shows all of it scaled to fit,
	// down to half size, and a larger one centres it at full size.
	constexpr core::sizei full_content{video_width * 3 + layout_padding * 4, video_height + minimum_pane_y * 2};
	constexpr double minimum_pane_scale = 0.5;

	enum class command_mode
	{
		gui,
		test,
		evaluate,
		probe_h264,
	};

	struct pane_layout
	{
		int left_x = 0;
		int lowban_x = 0;
		int baseline_x = 0;
		int pane_y = 0;
		// What the panes, their captions and the space between them are drawn at: 1 is full size.
		double scale = 1.0;
		int pane_width = video_width;
		int pane_height = video_height;
		int padding = layout_padding;
		int line_height = label_height;
	};

	struct render_cache
	{
		std::shared_ptr<const render_state> state;
		core::surface_ptr source;
		core::surface_ptr lowban;
		core::surface_ptr baseline;
	};

	struct render_snapshot
	{
		uint64_t generation = 0;
		std::shared_ptr<const render_state> state;
	};

	std::unique_ptr<media_foundation> media;
	engine pipeline;
	std::unique_ptr<render_cache> cache;
	uint64_t cached_generation = 0;
	uint64_t painted_generation = 0;
	render::font_face title_font = render::font_face::title;
	render::font_face label_font = render::font_face::dialog;

	int button_bar_height_for_scale(const double scale)
	{
		return core::round(button_height_96 * scale) + 2 * core::round(button_bar_padding_96 * scale);
	}

	core::sizei minimum_client_size(const double bar_scale = 1.0)
	{
		return {core::round(full_content.cx * minimum_pane_scale),
		        core::round(full_content.cy * minimum_pane_scale) + button_bar_height_for_scale(bar_scale)};
	}

	core::sizei initial_client_size()
	{
		// These are the old content dimensions plus the same spare title/status margin used by
		// the native window. The frame owns the non-client title bar.
		return {video_width * 3 + layout_padding * 8, video_height + minimum_pane_y * 2 + 60};
	}

	// The initial client size where it fits nine tenths of the work area, which leaves room for the
	// window's frame; otherwise as much as does, never less than the minimum.
	core::sizei fitted_client_size(const core::sizei work_area, const double bar_scale)
	{
		const auto initial = initial_client_size();
		const auto minimum = minimum_client_size(bar_scale);
		if (work_area.cx <= 0 || work_area.cy <= 0) return initial;
		return {std::max(minimum.cx, std::min(initial.cx, work_area.cx * 9 / 10)),
		        std::max(minimum.cy, std::min(initial.cy, work_area.cy * 9 / 10))};
	}

	// The shell takes sizes at 100% and scales them with the display, as the button bar grows, but
	// the panes stay one pixel to a pixel; a physical size is divided by the scale, rounded up so
	// the shell's rounding cannot lose a pixel of it.
	core::sizei shell_size(const core::sizei physical, const double scale)
	{
		return {static_cast<int>(std::ceil(physical.cx / scale)), static_cast<int>(std::ceil(physical.cy / scale))};
	}

	ui::shell_options make_options(const bool offscreen)
	{
		// The scale the shell applies, which minimum_client_size gives the button bar.
		const double scale = std::max(96, platform::primary_screen_dpi()) / 96.0;
		ui::shell_options options;
		options.client_size = shell_size(fitted_client_size(platform::desktop_bounds(true).extent(), scale), scale);
		options.minimum_client = shell_size(minimum_client_size(scale), scale);
		// A window out of sight, an agent session's, is drawn by the software renderer, whose pictures a screenshot
		// captures.
		options.offscreen = offscreen;
		options.gpu = !offscreen;
		// The frame's own dialog palette; the shell's default is the view's.
		options.colors = render::color_style{ui::style::colors.dialog_background, ui::style::colors.dialog_text,
		                                     ui::style::colors.dialog_selected_background};
		return options;
	}

	pane_layout compute_layout(const core::sizei extent)
	{
		pane_layout layout;
		layout.scale = std::clamp(std::min(static_cast<double>(extent.cx) / full_content.cx,
		                                   static_cast<double>(extent.cy) / full_content.cy),
		                          minimum_pane_scale, 1.0);
		layout.pane_width = core::round(video_width * layout.scale);
		layout.pane_height = core::round(video_height * layout.scale);
		layout.padding = std::max(1, core::round(layout_padding * layout.scale));
		layout.line_height = core::round(label_height * layout.scale);
		const int panes_width = layout.pane_width * 3 + layout.padding * 2;
		layout.left_x = (extent.cx - panes_width) / 2;
		layout.lowban_x = layout.left_x + layout.pane_width + layout.padding;
		layout.baseline_x = layout.lowban_x + layout.pane_width + layout.padding;
		layout.pane_y = (extent.cy - layout.pane_height) / 2;
		return layout;
	}

	// A presentation font at a layout's scale: the one made at start where the panes are at full size.
	render::font_face scaled_font(const render::font_face full, const int full_height, const double scale)
	{
		if (scale >= 1.0) return full;
		render::font_desc desc;
		desc.family = "Segoe UI";
		desc.size = std::max(1, core::round(full_height * scale));
		desc.cell_size = true;
		return render::make_font(desc);
	}

	command_mode parse_mode(const std::span<const std::string_view> params)
	{
		bool test = false;
		bool evaluate = false;
		bool probe = false;
		for (const auto param : params)
		{
			if (core::icmp(param, "/test") == 0) test = true;
			else if (core::icmp(param, "/evaluate") == 0) evaluate = true;
			else if (core::icmp(param, "/probe-h264") == 0) probe = true;
		}

		// Keep the old command-line precedence when a caller supplies more than one
		// mode: the probe was checked first, then /test, then /evaluate.
		if (probe) return command_mode::probe_h264;
		if (test) return command_mode::test;
		if (evaluate) return command_mode::evaluate;
		return command_mode::gui;
	}

	// The source pane: rows of packed blue, green, red and alpha bytes, as yuv_to_bgra writes them. None where there
	// are fewer bytes than the size needs.
	core::surface_ptr make_bgra_surface(const int width, const int height, const std::vector<uint8_t>& bgra)
	{
		if (width <= 0 || height <= 0 || bgra.size() < static_cast<size_t>(width) * height * 4) return {};

		auto result = std::make_shared<core::surface>();
		// A vector's block is aligned for any scalar, so its bytes read as 32-bit pixels.
		const auto* const pixels = reinterpret_cast<const uint32_t*>(bgra.data());
		if (!result->assign(core::packed_view(pixels, width, height, core::pixel_format::bgra8))) return {};
		return result;
	}

	core::surface_ptr make_grey_surface(const image_u8& image)
	{
		if (image.empty()) return {};

		auto result = std::make_shared<core::surface>();
		auto* const pixels = result->alloc(image.width(), image.height(), core::pixel_format::bgra8);
		if (!pixels) return {};

		for (int y = 0; y < image.height(); ++y)
		{
			auto* const row = reinterpret_cast<uint32_t*>(pixels + static_cast<size_t>(y) * result->stride());
			for (int x = 0; x < image.width(); ++x)
			{
				const uint32_t grey = image(x, y);
				row[x] = core::rgba(grey, grey, grey);
			}
		}
		return result;
	}

	template <typename GenerationReader, typename StateReader>
	render_snapshot read_snapshot(GenerationReader&& read_generation, StateReader&& read_latest)
	{
		const uint64_t generation = read_generation();
		return {generation, read_latest()};
	}

	void refresh_cache()
	{
		const render_snapshot snapshot = read_snapshot([] { return pipeline.generation(); },
		                                               [] { return pipeline.latest(); });
		auto next = std::make_unique<render_cache>();
		next->state = snapshot.state;
		if (next->state)
		{
			next->source = make_bgra_surface(next->state->width, next->state->height, next->state->source_bgra);
			next->lowban = make_grey_surface(next->state->lowban.picture);
			next->baseline = make_grey_surface(next->state->baseline.picture);
		}
		cache = std::move(next);
		cached_generation = snapshot.generation;
	}

	void ensure_cache()
	{
		if (cached_generation != pipeline.generation()) refresh_cache();
	}

	template <typename EnsureCache>
	bool queue_cached_repaint(const uint64_t requested_generation, uint64_t& painted, uint64_t& cached,
	                          EnsureCache&& ensure)
	{
		if (requested_generation == painted && cached == painted) return false;
		ensure();
		if (cached == painted) return false;
		painted = cached;
		return true;
	}

	// The application frame tick: a generation published since the last one repaints the frame.
	void tick_presentation(ui::frame& frame)
	{
		const uint64_t requested_generation = pipeline.generation();
		if (queue_cached_repaint(requested_generation, painted_generation, cached_generation, [] { ensure_cache(); }))
		{
			frame.invalidate();
		}
	}

	void destroy_fonts()
	{
		title_font = render::font_face::title;
		label_font = render::font_face::dialog;
	}

	bool create_fonts()
	{
		render::font_desc title;
		title.family = "Segoe UI";
		title.size = title_height;
		title.cell_size = true;

		render::font_desc label;
		label.family = "Segoe UI";
		label.size = label_height;
		label.cell_size = true;

		title_font = render::make_font(title);
		label_font = render::make_font(label);
		return true;
	}

	std::string expression_text(const receiver_view& view)
	{
		if (!view.expression_measured) return "-";
		char text[32] = {};
		std::snprintf(text, sizeof(text), "%0.1f%%", view.expression.overall * 100.0);
		return text;
	}

	void draw_centred(render::draw_context& draw, const core::recti& bounds, const int y, const std::string_view text,
	                  const render::font_face font, const core::color colour)
	{
		const core::sizei extent = draw.measure_text(text, font, render::text_style::single_line, bounds.width());
		const int x = std::max(bounds.left, (bounds.right - extent.cx) / 2);
		const int bottom = std::max(y + 1, y + extent.cy);
		const core::recti text_bounds{x, y, std::min(bounds.right, x + extent.cx), bottom};
		draw.draw_rect(text_bounds, core::color(core::rgba(0, 0, 0)));
		draw.draw_text(text, text_bounds, font, render::text_style::single_line, colour, {});
	}

	void draw_caption(render::draw_context& draw, const pane_layout& layout, const int x, const int line,
	                  const std::string_view text, const render::font_face font)
	{
		const int y = layout.pane_y + layout.pane_height + layout.padding + line * layout.line_height;
		const core::recti bounds{x, y, x + layout.pane_width, y + layout.line_height};
		draw.draw_rect(bounds, core::color(core::rgba(0, 0, 0)));
		draw.draw_text(text, bounds, font, render::text_style::single_line, core::color(core::rgba(200, 200, 200)), {});
	}

	// A face's box, found in the picture's pixels, over a pane drawn at the layout's scale.
	void draw_face_box(render::draw_context& draw, const pane_layout& layout, const int left, const rect_i& face)
	{
		const core::color colour(core::rgba(0, 220, 0));
		const auto at = [&layout](const int origin, const int pixel)
		{
			return origin + pixel * layout.scale;
		};
		const core::pointd a{at(left, face.left), at(layout.pane_y, face.top)};
		const core::pointd b{at(left, face.right + 1), at(layout.pane_y, face.bottom + 1)};
		draw.draw_line(a, {b.X, a.Y}, colour, 2.0);
		draw.draw_line({b.X, a.Y}, b, colour, 2.0);
		draw.draw_line(b, {a.X, b.Y}, colour, 2.0);
		draw.draw_line({a.X, b.Y}, a, colour, 2.0);
	}

	void draw_frame(render::draw_context& draw, const core::recti& bounds, const std::string_view status)
	{
		draw.draw_rect(bounds, core::color(core::rgba(0, 0, 0)));

		auto layout = compute_layout(bounds.extent());
		const int title_y = bounds.top + std::max(layout.padding, layout.pane_y / 3);
		layout.left_x += bounds.left;
		layout.lowban_x += bounds.left;
		layout.baseline_x += bounds.left;
		layout.pane_y += bounds.top;
		const auto title = scaled_font(title_font, title_height, layout.scale);
		const auto label = scaled_font(label_font, label_height, layout.scale);
		draw_centred(draw, bounds, title_y, "Low bandwidth video that spends its bits on faces", title,
		             core::color(core::rgba(200, 200, 200)));

		ensure_cache();
		if (cache && cache->state)
		{
			const auto& state = *cache->state;
			const auto pane = [&layout](const int x)
			{
				return core::recti{x, layout.pane_y, x + layout.pane_width, layout.pane_y + layout.pane_height};
			};
			render::draw_surface(draw, cache->source, pane(layout.left_x));
			render::draw_surface(draw, cache->lowban, pane(layout.lowban_x));
			render::draw_surface(draw, cache->baseline, pane(layout.baseline_x));

			// Drawn over the source so detection can be judged separately from what reached the receivers.
			for (const auto& face : state.faces) draw_face_box(draw, layout, layout.left_x, face);

			char text[192] = {};
			const auto replay = pipeline.replay_name();
			if (replay.empty())
				std::snprintf(text, sizeof(text), "Original: %0.1f fps camera, %0.1f fps analysed",
				              pipeline.source_fps(), pipeline.processed_fps());
			else
				std::snprintf(text, sizeof(text), "Original: %s at %0.1f fps, %0.1f fps analysed", replay.c_str(),
				              pipeline.source_fps(), pipeline.processed_fps());
			draw_caption(draw, layout, layout.left_x, 0, text, label);
			if (pipeline.show_faces())
				std::snprintf(text, sizeof(text), "%d %s (best confidence %d%%)", state.face_count,
				              state.face_count == 1 ? "face" : "faces", state.confidence);
			else std::snprintf(text, sizeof(text), "Face priority off: no faces are looked for");
			draw_caption(draw, layout, layout.left_x, 1, text, label);

			const receiver_view& lowban = state.lowban;
			std::snprintf(text, sizeof(text), "low-ban: %0.1f kbit/s (%0.1f landmarks), link %0.1f kbit/s",
			              lowban.payload_kbit_per_second, state.lowban_geometry_kbit_per_second,
			              lowban.link_kbit_per_second);
			draw_caption(draw, layout, layout.lowban_x, 0, text, label);
			const std::string lowban_expression = expression_text(lowban);
			std::snprintf(text, sizeof(text), "PSNR %0.1f dB, face %0.1f dB, landmark error %s", lowban.quality.psnr,
			              lowban.quality.weighted_psnr, lowban_expression.c_str());
			draw_caption(draw, layout, layout.lowban_x, 1, text, label);
			std::snprintf(text, sizeof(text), "last packet: %s, %d blocks, background quantiser %0.0f",
			              state.lowban_keyframe ? "startup keyframe"
			              : state.lowban_warped ? "warped face"
			                                    : "delta",
			              state.lowban_updated_blocks, 4.0 * std::exp2(state.lowban_quality / 6.0));
			draw_caption(draw, layout, layout.lowban_x, 2, text, label);

			const receiver_view& baseline = state.baseline;
			if (baseline.picture.empty() && !state.baseline_status.empty())
			{
				draw_caption(draw, layout, layout.baseline_x, 0, state.baseline_status, label);
			}
			else
			{
				std::snprintf(text, sizeof(text), "H.264 baseline: %0.1f kbit/s, link %0.1f kbit/s",
				              baseline.payload_kbit_per_second, baseline.link_kbit_per_second);
				draw_caption(draw, layout, layout.baseline_x, 0, text, label);
				const std::string baseline_expression = expression_text(baseline);
				std::snprintf(text, sizeof(text), "PSNR %0.1f dB, face %0.1f dB, landmark error %s",
				              baseline.quality.psnr, baseline.quality.weighted_psnr, baseline_expression.c_str());
				draw_caption(draw, layout, layout.baseline_x, 1, text, label);
				std::snprintf(text, sizeof(text), "%d kbit/s constant rate, %d fps, face offset %s",
				              call_kbit_per_second, packet_hz, state.baseline_face_offset ? "on" : "off");
				draw_caption(draw, layout, layout.baseline_x, 2, text, label);
			}
		}

		if (!status.empty())
		{
			draw_centred(draw, bounds, bounds.bottom - 3 * layout.padding, status, label,
			             core::color(core::rgba(220, 120, 120)));
		}
	}

	// A button that flips a pipeline setting and shows as pressed while it is on. Its update reads
	// the setting, so the button can follow changes it did not make, and `available`, where there is
	// one, whether it can be pressed now, with why not; `refresh` redraws whatever shows it.
	ui::command_ptr make_toggle_command(const std::string_view id, const std::string_view text,
	                                    const std::string_view tooltip, const std::function<bool()>& read,
	                                    const std::function<void()>& toggle, const std::function<void()>& refresh,
	                                    const std::function<bool()>& available = {},
	                                    const std::string_view unavailable = {})
	{
		auto command = std::make_shared<ui::command>();
		command->id = id;
		command->text = text;
		command->toolbar_text = text;
		command->tooltip_text = tooltip;
		command->checkable = true;
		command->checked = read();
		command->update = [read, available, why = std::string(unavailable)](ui::command& c)
		{
			c.checked = read();
			c.enable = !available || available();
			c.disabled_reason = c.enable ? std::string() : why;
		};
		ui::update_command(*command);
		command->invoke = [weak = std::weak_ptr<ui::command>(command), toggle, refresh]
		{
			toggle();
			if (const auto self = weak.lock()) ui::update_command(*self);
			refresh();
		};
		return command;
	}

	// The window's buttons: recording a clip, which is what measures motion, where the platform
	// can record one - pressed only while a camera films, as a clip records the camera - and face
	// priority, whose absence is the ablation - no faces, so no face weighting, no landmarks, no warp
	// and no face offset for H.264.
	std::vector<ui::command_ptr> make_buttons(const std::function<void()>& refresh)
	{
		std::vector<ui::command_ptr> buttons;
		if (clip_writer::available())
			buttons.push_back(make_toggle_command("record_clip", "Record clip",
			                                      "Record the camera to samples\\clip-<time>.mp4 until pressed again",
			                                      [] { return pipeline.recording(); }, [] {
				pipeline.set_recording(!pipeline.recording());
			}, refresh, [] { return pipeline.filming() || pipeline.recording(); }, "No camera is filming"));
		buttons.push_back(make_toggle_command("face_priority", "Face priority",
		                                      "Find faces and spend the scarce bits on them", []
		{ return pipeline.show_faces(); }, [] { pipeline.set_show_faces(!pipeline.show_faces()); }, refresh));
		return buttons;
	}

	// Brings the buttons up to date through their updates: recording stops on its own after a
	// camera or file error, and can be pressed only while a camera films. True when a button changed.
	bool sync_buttons(const std::vector<ui::command_ptr>& buttons)
	{
		bool changed = false;
		for (const auto& button : buttons)
		{
			const bool was = button->checked;
			const bool was_enabled = button->enable;
			ui::update_command(*button);
			changed = changed || button->checked != was || button->enable != was_enabled;
		}
		return changed;
	}

	ui::toolbar_ptr make_button_bar(const std::vector<ui::command_ptr>& buttons)
	{
		ui::toolbar_styles style;
		style.button_extent = {button_width_96, button_height_96};
		return ui::make_toolbar(style, buttons);
	}

	class recording_frame final : public ui::null_frame
	{
	public:
		int invalidates = 0;

		void invalidate(core::recti = {}, bool = false) override { ++invalidates; }
	};

	class recording_texture final : public render::texture
	{
	public:
		render::texture_update_result update(const render::video_frame_ptr&) override
		{
			return render::texture_update_result::tex_updated;
		}

		render::texture_update_result update(const core::const_surface_ptr&) override
		{
			return render::texture_update_result::tex_updated;
		}

		render::texture_update_result update(core::sizei, core::pixel_format, core::orientation, const uint8_t*, size_t,
		                                     size_t) override
		{
			return render::texture_update_result::tex_updated;
		}

		bool is_valid() const override { return true; }
	};

	class recording_draw_context final : public ui::test::fake_draw_context
	{
	public:
		int texture_calls = 0;

		explicit recording_draw_context(const core::recti clip) : ui::test::fake_draw_context(clip)
		{
			bind_resources(*this);
			set_command_observer(this, &recording_draw_context::observe);
		}

		render::texture_ptr create_texture() { return std::make_shared<recording_texture>(); }

	private:
		static void observe(void* state, const render::draw_list& list, const size_t index)
		{
			auto& self = *static_cast<recording_draw_context*>(state);
			self.record_base_command(list, index);
			if (list.cmds[index].op == render::draw_op::texture_rect) ++self.texture_calls;
		}
	};

	std::shared_ptr<render_state> make_recorded_state()
	{
		auto state = std::make_shared<render_state>();
		state->width = 1;
		state->height = 1;
		state->source_bgra = {80, 80, 80, 255};
		state->lowban.picture.resize(1, 1);
		state->lowban.picture(0, 0) = 96;
		state->baseline_status = "H.264 unavailable";
		state->faces.push_back(rect_i::from_size(0, 0, 1, 1));
		state->face_count = 1;
		state->confidence = 90;
		return state;
	}

	void set_recorded_cache(const std::shared_ptr<const render_state>& state)
	{
		cache = std::make_unique<render_cache>();
		cache->state = state;
		cache->source = make_bgra_surface(state->width, state->height, state->source_bgra);
		cache->lowban = make_grey_surface(state->lowban.picture);
		cache->baseline = make_grey_surface(state->baseline.picture);
		cached_generation = pipeline.generation();
	}

	bool has_recorded_text(const ui::test::fake_draw_context& draw, const std::string_view needle)
	{
		return std::any_of(draw.texts.begin(), draw.texts.end(),
		                   [needle](const ui::test::fake_draw_context::text_draw& text)
		{ return text.text.contains(needle); });
	}

	void gui_check(const bool condition, const char* description, int& failures)
	{
		if (!condition) ++failures;
		std::printf("  [%s] %s\n", condition ? "pass" : "FAIL", description);
	}

	int run_gui_self_test()
	{
		std::printf("GUI sizing and command modes\n");
		int failures = 0;
		const bool presentation_fonts_ready = create_fonts();
		auto measure_surface = std::make_shared<core::surface>();
		measure_surface->alloc(1, 1, core::pixel_format::bgra8);
		const auto measure_context = render::create_surface_context(measure_surface);
		render::font_metrics title_font_metrics;
		render::font_metrics label_font_metrics;
		if (presentation_fonts_ready && measure_context)
		{
			auto& mc = *measure_context;
			title_font_metrics = render::metrics(mc, title_font);
			label_font_metrics = render::metrics(mc, label_font);
		}
		// DirectWrite measures the line each cell request asks for, as the original GDI font laid it out.
		gui_check(presentation_fonts_ready && measure_context && title_font_metrics.height == title_height &&
		              label_font_metrics.height == label_height,
		          "Segoe UI cell fonts retain the old 48/24 pixel cell requests and measured line heights", failures);

		const core::sizei minimum = minimum_client_size();
		gui_check(minimum == core::sizei(984, 360 + button_bar_height_for_scale(1.0)) &&
		              button_bar_height_for_scale(1.0) == 36,
		          "minimum client size leaves room for the buttons and all captions at half size at 100%", failures);
		const core::sizei scaled_minimum = minimum_client_size(1.5);
		gui_check(scaled_minimum == core::sizei(984, 360 + button_bar_height_for_scale(1.5)) &&
		              button_bar_height_for_scale(1.5) == 54,
		          "minimum client size grows with a scaled button bar", failures);
		gui_check(fitted_client_size({3840, 2100}, 1.0) == initial_client_size() &&
		              fitted_client_size({1920, 1040}, 1.0) == core::sizei(1728, 780) &&
		              fitted_client_size({800, 600}, 1.0) == core::sizei(minimum.cx, 540),
		          "the window opens at full size where the work area holds it, and otherwise as large as fits",
		          failures);

		// The shell multiplies the sizes it is given by the display scale and rounds.
		bool shell_sizes_kept = true;
		for (const double scale : {1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0})
		{
			for (const core::sizei physical : {initial_client_size(), minimum_client_size(scale)})
			{
				const core::sizei given = shell_size(physical, scale);
				shell_sizes_kept = shell_sizes_kept && core::round(given.cx * scale) >= physical.cx &&
				                   core::round(given.cy * scale) >= physical.cy;
			}
		}
		gui_check(shell_sizes_kept, "the shell's display scaling keeps every physical pixel of the client sizes",
		          failures);

		const pane_layout full_layout = compute_layout(full_content);
		gui_check(full_layout.scale == 1.0 && full_layout.left_x == layout_padding && full_layout.lowban_x == 664 &&
		              full_layout.baseline_x == 1316 && full_layout.pane_y == minimum_pane_y &&
		              full_layout.pane_width == video_width && full_layout.line_height == label_height,
		          "a window that holds the panes at full size lays them out a pixel to a pixel", failures);

		const core::sizei content_minimum{minimum.cx, minimum.cy - button_bar_height_for_scale(1.0)};
		const pane_layout minimum_layout = compute_layout(content_minimum);
		gui_check(minimum_layout.scale == minimum_pane_scale && minimum_layout.pane_width == 320 &&
		              minimum_layout.pane_height == 240 && minimum_layout.left_x == 6 &&
		              minimum_layout.baseline_x + minimum_layout.pane_width + minimum_layout.padding == minimum.cx &&
		              minimum_layout.pane_y == minimum_pane_y / 2,
		          "the minimum window shows the panes and captions at half size, centred", failures);

		const pane_layout fitted_layout = compute_layout({1280, 764});
		gui_check(fitted_layout.scale < 1.0 && fitted_layout.left_x >= fitted_layout.padding &&
		              fitted_layout.baseline_x + fitted_layout.pane_width + fitted_layout.padding <= 1280 &&
		              fitted_layout.pane_y + fitted_layout.pane_height + fitted_layout.padding +
		                      caption_lines * fitted_layout.line_height <=
		                  764,
		          "a smaller window shows the panes and their captions scaled to fit", failures);

		const pane_layout larger_layout = compute_layout({2016, 780});
		gui_check(larger_layout.scale == 1.0 && larger_layout.left_x >= layout_padding &&
		              larger_layout.pane_y >= minimum_pane_y,
		          "larger windows retain the pane margins", failures);

		auto second_state = make_recorded_state();
		uint64_t source_generation = 0;
		int generation_reads = 0;
		int latest_calls = 0;
		const render_snapshot snapshot = read_snapshot(
			[&]
		{
			++generation_reads;
			return ++source_generation;
		}, [&]() -> std::shared_ptr<const render_state>
		{
			++latest_calls;
			return second_state;
		});
		uint64_t repaint_painted = 1;
		uint64_t repaint_cached = 1;
		const std::array<uint64_t, 2> cached_updates{2, 3};
		size_t cached_update_index = 0;
		std::vector<uint64_t> repaint_tokens;
		const auto ensure_repaint_cache = [&]
		{
			repaint_cached = cached_updates[cached_update_index++];
		};
		if (queue_cached_repaint(3, repaint_painted, repaint_cached, ensure_repaint_cache))
			repaint_tokens.push_back(repaint_painted);
		if (queue_cached_repaint(3, repaint_painted, repaint_cached, ensure_repaint_cache))
			repaint_tokens.push_back(repaint_painted);
		gui_check(snapshot.generation == 1 && snapshot.state == second_state && generation_reads == 1 &&
		              latest_calls == 1 && repaint_tokens == std::vector<uint64_t>{2, 3} && cached_update_index == 2,
		          "bounded snapshot freshness and cached-token repaint catch the final generation", failures);

		painted_generation = UINT64_MAX;
		cached_generation = pipeline.generation();
		cache.reset();
		recording_frame tick_frame;
		tick_presentation(tick_frame);
		gui_check(tick_frame.invalidates == 1 && cached_generation == pipeline.generation(),
		          "the application frame tick caches a generation and invalidates the frame", failures);

		set_recorded_cache(second_state);
		painted_generation = cached_generation;
		recording_draw_context draw({0, 0, 1968, 720});
		draw_frame(draw, draw.clip_bounds(), "camera unavailable");
		// The H.264 pane has no picture while its encoder is unavailable, so two panes draw one.
		gui_check(draw.texture_calls == 2 && draw.lines.size() >= 4 && has_recorded_text(draw, "low-ban:") &&
		              has_recorded_text(draw, "H.264 unavailable") && has_recorded_text(draw, "camera unavailable"),
		          "captions, face boxes and status share one render draw_context paint", failures);

		// The buttons are commands the toolbar shows; pressing one flips its setting and the
		// button follows the setting, not the press. Recording is offered only where the platform
		// can record a clip.
		int refreshes = 0;
		const auto buttons = make_buttons([&refreshes] { ++refreshes; });
		const auto shown = make_button_bar(buttons)->buttons();
		const bool records = clip_writer::available();
		const size_t faces_button = records ? 1 : 0;
		gui_check(shown.size() == faces_button + 1 &&
		              (!records || (shown[0].text == "Record clip" && shown[0].checked == pipeline.recording())) &&
		              shown[faces_button].text == "Face priority" &&
		              shown[faces_button].checked == pipeline.show_faces(),
		          records ? "the window offers recording and face priority as buttons that show their state"
		                  : "the window offers face priority as a button that shows its state, and no recording",
		          failures);
		const bool faces_before = pipeline.show_faces();
		buttons[faces_button]->invoke();
		const bool flipped = pipeline.show_faces() != faces_before &&
		                     buttons[faces_button]->checked == pipeline.show_faces();
		pipeline.set_show_faces(faces_before);
		const bool followed = sync_buttons(buttons) && buttons[faces_button]->checked == faces_before &&
		                      !sync_buttons(buttons);
		gui_check(flipped && followed && refreshes == 1,
		          "a button flips its setting and follows changes it did not make", failures);

		const std::array<std::string_view, 1> test_params{"/TeSt"};
		const std::array<std::string_view, 1> evaluate_params{"/EVALUATE"};
		const std::array<std::string_view, 1> probe_params{"/probe-h264"};
		const std::array<std::string_view, 1> gui_params{"camera"};
		gui_check(parse_mode(test_params) == command_mode::test, "mode parsing accepts /test case-insensitively",
		          failures);
		gui_check(parse_mode(evaluate_params) == command_mode::evaluate &&
		              parse_mode(probe_params) == command_mode::probe_h264 &&
		              parse_mode(gui_params) == command_mode::gui,
		          "mode parsing keeps evaluate, probe and GUI modes distinct", failures);

		const std::array<std::string_view, 2> mixed_params{"/evaluate", "/test"};
		gui_check(parse_mode(mixed_params) == command_mode::test,
		          "mode parsing preserves the existing /test precedence", failures);
		cache.reset();
		destroy_fonts();
		return failures == 0 ? 0 : 1;
	}

	int run_console_mode(const command_mode mode, const std::function<int()>& gui_self_test)
	{
		platform::attach_console();
		setvbuf(stdout, nullptr, _IONBF, 0);

		// The GUI checks measure and draw, which belongs to the thread platform::run named; the media
		// checks need an MTA of their own.
		const int gui_result = gui_self_test ? gui_self_test() : 0;
		return run_on_mta([mode, gui_result]
		{
			if (mode == command_mode::evaluate) return run_sample_evaluation();
			if (mode == command_mode::probe_h264) return run_h264_probe();

			const bool mta = is_mta_thread();
			std::printf("  [%s] /test console runtime is an MTA\n", mta ? "pass" : "FAIL");
			const media_foundation media_lifetime;
			const int self_test_result = run_self_test();
			return mta && gui_result == 0 && self_test_result == 0 ? 0 : 1;
		});
	}

	class low_ban_app final : public ui::shell
	{
		command_mode _mode = command_mode::gui;
		bool _pipeline_started = false;
		std::vector<ui::command_ptr> _buttons;
		// The toolbar the content holds, which is found by this id as it is used.
		ui::element_id _button_bar = 0;

		// The toolbar over the panes: null before the content is made and once it has gone.
		ui::toolbar* button_bar() const
		{
			ui::toolbar* found = nullptr;
			if (auto* const root = content())
				ui::walk_tree(*root, {}, true, [this, &found](ui::element& e, core::pointi, bool, bool)
				{
					if (e.id() == _button_bar) found = static_cast<ui::toolbar*>(&e);
				});
			return found;
		}

		void refresh_buttons()
		{
			// The toolbar brings each button up to date through its update as it takes their state.
			if (auto* const bar = button_bar()) bar->update_button_state(false, false);
			frame().invalidate();
		}

		void start_camera()
		{
			if (_pipeline_started && pipeline.replay_name().empty()) return;
			pipeline.start(video_width, video_height);
			_pipeline_started = true;
			frame().invalidate();
		}

		void start_replay(const std::filesystem::path& source)
		{
			pipeline.start_replay(source, video_width, video_height);
			_pipeline_started = true;
			frame().invalidate();
		}

		void stop_source()
		{
			if (_pipeline_started)
			{
				pipeline.stop();
				_pipeline_started = false;
			}
			cache.reset();
			cached_generation = 0;
			painted_generation = 0;
			frame().invalidate();
		}

		// What camera_start and replay_start answer with once the first picture is coded, or why there is none.
		static core::mcp::tool_result first_picture(const std::string& doing, const std::string& none)
		{
			if (const auto state = pipeline.latest())
				return core::mcp::tool_result::text(
					std::format("{}: {} {}, best confidence {}%", doing, state->face_count,
				                state->face_count == 1 ? "face" : "faces", state->confidence));
			const auto status = pipeline.status();
			return core::mcp::tool_result::error(status.empty() ? none : status);
		}

		// An agent session films only when asked to, and can be shown a clip instead.
		void add_agent_tools()
		{
			const auto coded = []
			{
				return pipeline.latest() || !pipeline.status().empty();
			};

			core::mcp::tool camera;
			camera.name = "camera_start";
			camera.title = "Start the camera";
			camera.description = "Starts filming through the first camera, which an agent session leaves off until "
								 "asked, and answers once the first picture has been coded or the camera has said why "
								 "it cannot film.";
			camera.handler = [this, coded](const core::mcp::call_ptr& call)
			{
				start_camera();
				agent()->answer_when(call, "camera_start", coded, 0.0, 30.0, false, [](bool)
				{ return first_picture("Filming", "The camera gave no picture in time"); });
			};
			agent()->add(std::move(camera), ui::agent_tier::capture, true);

			core::mcp::tool replay;
			replay.name = "replay_start";
			replay.title = "Replay a clip";
			replay.description =
				"Shows a clip - a .y4m sequence, or on Windows a recorded .mp4 - or a still picture in place of the "
				"camera, which stays off, from its start again whenever it ends, and answers once its first picture "
				"has been coded or with why it cannot be played. A path that is not found is looked for in samples/.";
			replay.input_schema =
				R"({"type":"object","properties":{"path":{"type":"string","description":"The clip or picture: a path, or a name in samples/"}},"required":["path"],"additionalProperties":false})";
			replay.handler = [this, coded](const core::mcp::call_ptr& call)
			{
				const auto given = call->text("path");
				std::filesystem::path source{std::u8string(given.begin(), given.end())};
				std::error_code ignored;
				if (source.is_relative() && !std::filesystem::exists(source, ignored))
					source = samples_folder() / source;
				if (!std::filesystem::is_regular_file(source, ignored))
				{
					call->finish(core::mcp::tool_result::error(std::format("There is no file {}", given)));
					return;
				}
				start_replay(source);
				const auto name = source.filename().string();
				agent()->answer_when(call, "replay_start", coded, 0.0, 30.0, false, [name](bool)
				{ return first_picture("Replaying " + name, "The clip gave no picture in time"); });
			};
			agent()->add(std::move(replay), ui::agent_tier::capture, true);

			{
				core::mcp::tool stop_tool;
				stop_tool.name = "source_stop";
				stop_tool.title = "Stop camera or replay";
				stop_tool.description =
					"Stops the active camera or replay pipeline and returns the window to the camera-off state.";
				stop_tool.input_schema = R"json({"type":"object","additionalProperties":false})json";
				stop_tool.handler = [this](const core::mcp::call_ptr& call)
				{
					stop_source();
					core::json::writer json;
					json.object();
					auto text = agent_view(json, 0);
					json.end_object();
					call->finish(core::mcp::structured_result(std::move(text), json.str()));
				};
				agent()->add(std::move(stop_tool), ui::agent_tier::read, true);
			}

			{
				core::mcp::tool samples;
				samples.name = "samples_list";
				samples.title = "List sample clips and stills";
				samples.description =
					"Lists sample stills (.png, .jpg) and clips (.y4m, .mp4) in low-ban's samples/ folder that "
					"replay_start and evaluate_samples can use.";
				samples.input_schema = R"json({"type":"object","additionalProperties":false})json";
				samples.annotations.read_only = true;
				samples.annotations.idempotent = true;
				samples.handler = [](const core::mcp::call_ptr& call)
				{
					const auto dir = samples_folder();
					std::vector<std::filesystem::path> entries;
					std::error_code ec;
					if (std::filesystem::is_directory(dir, ec))
					{
						for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
						{
							if (!entry.is_regular_file(ec)) continue;
							const auto ext = core::to_lower(entry.path().extension().string());
							if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".y4m" || ext == ".mp4")
								entries.push_back(entry.path());
						}
					}
					std::ranges::sort(entries);

					core::json::writer json;
					json.object().text("folder", dir.string()).key("samples").array();
					std::string text = std::format("{} sample{} in {}:", entries.size(), entries.size() == 1 ? "" : "s",
					                               dir.string());
					for (const auto& p : entries)
					{
						const auto ext = core::to_lower(p.extension().string());
						const std::string_view kind = (ext == ".y4m" || ext == ".mp4") ? "clip" : "still";
						const auto bytes = std::filesystem::file_size(p, ec);
						const auto name = p.filename().string();
						json.object()
							.text("name", name)
							.text("path", p.string())
							.text("kind", kind)
							.integer("bytes", ec ? 0 : static_cast<int64_t>(bytes))
							.end_object();
						text += std::format("\n  {} ({}, {} bytes)", name, kind, ec ? 0u : bytes);
					}
					json.end_array().end_object();
					call->finish(core::mcp::structured_result(std::move(text), json.str()));
				};
				agent()->add(std::move(samples), ui::agent_tier::read, false);
			}

			{
				core::mcp::tool metrics;
				metrics.name = "codec_metrics";
				metrics.title = "Read detailed codec and face metrics";
				metrics.description =
					"Returns full metrics for the latest coded frame: source/processed FPS, detected face count, "
					"confidence and bounding boxes, low-ban payload/geometry/link kbit/s, PSNR, face-weighted PSNR, "
					"landmark error, packet type, updated blocks and background quantiser, and H.264 baseline "
					"counterparts.";
				metrics.input_schema = R"json({"type":"object","additionalProperties":false})json";
				metrics.annotations.read_only = true;
				metrics.handler = [this](const core::mcp::call_ptr& call)
				{
					const auto replay = pipeline.replay_name();
					const auto source = !_pipeline_started ? "off" : replay.empty() ? "camera" : "replay";
					core::json::writer json;
					json.object()
						.text("source", source)
						.text("replaying", replay)
						.boolean("face_priority", pipeline.show_faces())
						.boolean("recording", pipeline.recording())
						.number("source_fps", pipeline.source_fps())
						.number("processed_fps", pipeline.processed_fps());

					std::string text;
					if (const auto state = pipeline.latest())
					{
						json.boolean("has_frame", true)
							.integer("face_count", state->face_count)
							.integer("confidence", state->confidence)
							.key("faces")
							.array();
						for (const auto& f : state->faces)
						{
							json.object()
								.integer("left", f.left)
								.integer("top", f.top)
								.integer("right", f.right)
								.integer("bottom", f.bottom)
								.end_object();
						}
						json.end_array();

						const char* pkt = state->lowban_keyframe ? "startup_keyframe"
						                  : state->lowban_warped ? "warped_face"
						                                         : "delta";
						const double bg_q = 4.0 * std::exp2(state->lowban_quality / 6.0);
						json.key("lowban")
							.object()
							.number("payload_kbit_per_second", state->lowban.payload_kbit_per_second)
							.number("geometry_kbit_per_second", state->lowban_geometry_kbit_per_second)
							.number("link_kbit_per_second", state->lowban.link_kbit_per_second)
							.number("psnr", state->lowban.quality.psnr)
							.number("face_psnr", state->lowban.quality.weighted_psnr)
							.boolean("expression_measured", state->lowban.expression_measured)
							.number("landmark_error_percent", state->lowban.expression.overall * 100.0)
							.text("packet_kind", pkt)
							.integer("updated_blocks", state->lowban_updated_blocks)
							.number("background_quantiser", bg_q)
							.end_object();

						const bool h264_ok = !state->baseline.picture.empty() || state->baseline_status.empty();
						json.key("baseline")
							.object()
							.boolean("available", h264_ok)
							.text("status", state->baseline_status)
							.number("payload_kbit_per_second", state->baseline.payload_kbit_per_second)
							.number("link_kbit_per_second", state->baseline.link_kbit_per_second)
							.number("psnr", state->baseline.quality.psnr)
							.number("face_psnr", state->baseline.quality.weighted_psnr)
							.boolean("expression_measured", state->baseline.expression_measured)
							.number("landmark_error_percent", state->baseline.expression.overall * 100.0)
							.boolean("face_offset", state->baseline_face_offset)
							.end_object();

						text = std::format(
							"{} ({} faces, {}%): low-ban {:.1f} kbit/s, PSNR {:.1f} dB, face {:.1f} dB, landmark {}; "
							"H.264 {:.1f} kbit/s, PSNR {:.1f} dB, face {:.1f} dB, landmark {}",
							source, state->face_count, state->confidence, state->lowban.payload_kbit_per_second,
							state->lowban.quality.psnr, state->lowban.quality.weighted_psnr,
							expression_text(state->lowban), state->baseline.payload_kbit_per_second,
							state->baseline.quality.psnr, state->baseline.quality.weighted_psnr,
							expression_text(state->baseline));
					}
					else
					{
						json.boolean("has_frame", false);
						text = std::format("No frame coded yet ({}).",
						                   _pipeline_started ? pipeline.status() : std::string(camera_off_status));
					}
					json.end_object();
					call->finish(core::mcp::structured_result(std::move(text), json.str()));
				};
				agent()->add(std::move(metrics), ui::agent_tier::read, true);
			}

			{
				core::mcp::tool eval_tool;
				eval_tool.name = "evaluate_samples";
				eval_tool.title = "Run offline codec evaluation";
				eval_tool.description =
					"Runs low-ban /evaluate in a child process to score all stills and clips in samples/ against "
					"H.264 and returns the CSV metrics report.";
				eval_tool.input_schema =
					R"json({"type":"object","properties":{"wait_s":{"type":"number","minimum":0,"maximum":600,"description":"How long to wait before returning a job id (default 50)"}},"additionalProperties":false})json";
				eval_tool.annotations.read_only = true;
				eval_tool.handler = [this](const core::mcp::call_ptr& call)
				{
					agent()->run_child(call, "evaluate_samples", {"/evaluate"},
					                   [](const int exit_code, const std::string& out, const ui::agent_job&)
					{
						core::json::writer json;
						json.object().integer("exit_code", exit_code).text("csv", out).end_object();
						return core::mcp::structured_result(out.empty()
						                                        ? std::format("evaluate exited with code {}", exit_code)
						                                        : out,
						                                    json.str(), exit_code != 0);
					});
				};
				agent()->add(std::move(eval_tool), ui::agent_tier::read, false);
			}
		}

	public:
		low_ban_app() : shell(ui::shell_options{}) {}

		bool parse_command_line(const std::string_view command_line) override
		{
			const auto params = core::split(command_line, true);
			_mode = parse_mode(params);
			if (_mode != command_mode::gui) return true;
			const bool console = serve_agent(command_line);
			if (agent()) add_agent_tools();
			return console;
		}

		int run_console_mode() override
		{
			// A -tool: call, which the agent mode answers.
			if (_mode == command_mode::gui) return shell::run_console_mode();
			if (_mode != command_mode::test) return ::run_console_mode(_mode, {});
			return ::run_console_mode(_mode, run_gui_self_test);
		}

		core::mcp::server_info agent_info() override
		{
			return {.name = "low-ban",
			        .version = "1.0.0",
			        .instructions =
			            "low-ban codes a camera or replay picture at 20 kbit/s two ways, spending its bits on faces "
			            "and as H.264 does, and shows the source and both receivers side by side with rates, PSNR "
			            "and landmark error. A session starts with the camera off: samples_list finds available "
			            "clips/stills, replay_start plays one, camera_start films (both need -mcp-allow:capture), "
			            "source_stop stops the pipeline, codec_metrics reads full quality/face metrics, "
			            "command_run face_priority toggles face priority, and evaluate_samples runs offline CSV "
			            "benchmarking."};
		}

		std::vector<std::pair<std::string, std::string>> agent_help() override
		{
			return {
				{"overview",
			     "Controlling and evaluating low-ban over MCP:\n"
			     "- samples_list lists stills (.png/.jpg) and clips (.y4m/.mp4) in samples/.\n"
			     "- replay_start plays a still or clip in place of the camera (requires capture).\n"
			     "- camera_start films from the first camera (requires capture); source_stop stops either.\n"
			     "- codec_metrics reads detailed payload/geometry/link bitrates, PSNR, face-weighted PSNR, "
			     "landmark error, face bounding boxes and packet stats for both low-ban and H.264.\n"
			     "- command_run face_priority toggles face weighting (ablation); record_clip requires write.\n"
			     "- evaluate_samples runs /evaluate offline over samples/ and returns CSV comparison output."},
			};
		}

		// What the panes show, for ui_state: the source, and what the last coded picture measured, which moves with
		// every frame and so is the view's status.
		std::string agent_view(core::json::writer& json, size_t) override
		{
			const auto replay = pipeline.replay_name();
			const auto source = !_pipeline_started ? "off" : replay.empty() ? "camera" : "replay";
			json.text("source", source);
			if (!replay.empty()) json.text("replaying", replay);
			json.boolean("face_priority", pipeline.show_faces());
			json.boolean("recording", pipeline.recording());
			const auto said = _pipeline_started ? pipeline.status() : std::string(camera_off_status);
			auto text = !_pipeline_started ? std::string("The camera is off")
			            : replay.empty()   ? std::string("Filming")
			                               : "Replaying " + replay;
			if (const auto state = pipeline.latest())
			{
				json.key("status")
					.object()
					.integer("faces", state->face_count)
					.number("lowban_kbit_per_second", state->lowban.payload_kbit_per_second)
					.number("lowban_psnr", state->lowban.quality.psnr)
					.number("h264_kbit_per_second", state->baseline.payload_kbit_per_second)
					.number("h264_psnr", state->baseline.quality.psnr)
					.text("said", said)
					.end_object();
				text += std::format(": {} faces; low-ban {:.1f} kbit/s, PSNR {:.1f} dB; H.264 {:.1f} kbit/s, PSNR "
				                    "{:.1f} dB",
				                    state->face_count, state->lowban.payload_kbit_per_second,
				                    state->lowban.quality.psnr, state->baseline.payload_kbit_per_second,
				                    state->baseline.quality.psnr);
			}
			else if (!said.empty()) json.key("status").object().text("said", said).end_object();
			if (!said.empty()) text += "\n" + said;
			return text;
		}

		// The buttons over the panes, by their ids: face_priority changes nothing outside the window, and record_clip
		// writes a clip.
		std::vector<ui::agent_command> agent_commands() override
		{
			std::vector<ui::agent_command> commands;
			for (const auto& button : _buttons)
			{
				if (button->id == "record_clip")
					commands.push_back({.name = button->id,
					                    .command = button,
					                    .need = ui::agent_tier::write,
					                    .why = "records the camera to a clip in samples"});
				else commands.push_back({.name = button->id, .command = button});
			}
			return commands;
		}

		bool init(const std::string_view command_line) override
		{
			if (_mode != command_mode::gui) return false;
			if (!create_fonts())
			{
				platform::show_error("Could not create the Segoe UI presentation fonts.");
				return false;
			}

			// Settled here, once platform::run has made the process DPI aware and ui::app has installed the palette;
			// an agent session's window stays out of sight, as serve_agent settled it.
			initial_options() = make_options(initial_options().offscreen);
			if (shell::init(command_line)) return true;

			platform::show_error("Could not create the low-ban presentation window.");
			quit(1);
			return false;
		}

		ui::element_ptr make_content() override
		{
			_buttons = make_buttons([this] { refresh_buttons(); });
			auto toolbar = make_button_bar(_buttons);
			_button_bar = toolbar->id();

			auto bar = std::make_unique<ui::elements>();
			bar->padding(button_bar_padding_96, button_bar_padding_96);
			bar->flex_container.direction = ui::flex_direction::row;
			bar->flex_container.wrap = ui::flex_wrap::no_wrap;
			bar->add(std::move(toolbar));

			auto content = std::make_unique<ui::elements>();
			content->padding(0);
			content->flex_container.direction = ui::flex_direction::column;
			content->flex_container.wrap = ui::flex_wrap::no_wrap;
			content->flex_container.align_items = ui::flex_align::stretch;
			content->add(std::move(bar));
			content->add(std::make_unique<ui::canvas_element>([this](render::draw_context& dc, const core::recti bounds)
			{ draw_frame(dc, bounds, _pipeline_started ? pipeline.status() : std::string(camera_off_status)); }));
			return content;
		}

		bool start(std::string_view) override
		{
			platform::set_frame_delay(std::chrono::milliseconds(16));
			media = std::make_unique<media_foundation>();
			if (!agent()) start_camera();
			return true;
		}

		void frame_tick() override
		{
			if (sync_buttons(_buttons))
				if (auto* const bar = button_bar()) bar->update_button_state(false, false);
			tick_presentation(frame());
		}

		void stop() override
		{
			// The fast callback belongs to this app instance; leaving it armed would tick a
			// destroyed frame while platform::run is tearing down.
			platform::set_frame_delay(std::chrono::milliseconds(0));
			if (_pipeline_started)
			{
				pipeline.stop();
				_pipeline_started = false;
			}
			media.reset();
			cache.reset();
			destroy_fonts();
		}
	};
}

int main(int argc, char** argv)
{
	core::set_app_name("low-ban");
	for (int i = 1; i < argc; ++i)
	{
		if (core::icmp(std::string_view(argv[i]), "/probe-h264") == 0)
			return run_on_mta([] { return run_h264_probe(); });
	}
	low_ban_app app;
	return platform::run(app, argc, argv);
}

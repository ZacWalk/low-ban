# low-ban

low-ban is a C17 app (`lb_`) for Windows, Linux and macOS on libdesktop. It compares its face-prioritised 20 kbit/s
codec with Windows H.264 and uses libmug for detection only. Shared rules: [dd's docs](../dd/README.md).

## Commands

Run from the repository root: `.\dd.ps1 <command>` in PowerShell on Windows, `./dd <command>` on Linux and macOS.

| Task | Command |
| --- | --- |
| Build Debug and Release | `.\dd.ps1 build` (`debug` or `release` for one) |
| Test, headless | `.\dd.ps1 test-debug` (`test-release`, `test` for both) |
| One suite | `.\dd.ps1 test-debug -R low_ban-codec` (`image`, `codec`, `warp`, `media`, `face`, `app`) |
| One case | `.\exe\low_ban_testsd.exe --data samples "codec.loop_filter"` (`--list` names the cases) |
| Sanitizers | `.\dd.ps1 asan` |
| Format | `.\dd.ps1 fmt`, with clang-format on `PATH` |
| Launch | `.\dd.ps1 run` (starts the camera; CPU rendering unless `-gpu`) |
| Score `samples/` against H.264 | `.\dd.ps1 evaluate`: a CSV on the console |
| Static analysis | `..\tools\analyze.ps1 -Project low-ban` (`-Tidy` adds clang-tidy), after a Debug build |
| Relearn the expression prior | `python tools\learn_expression_prior.py`, in a venv from `tools\requirements.txt` |
| Regenerate the icons | `python tools\generate_icon.py` (`--check` compares, writing nothing) |
| Remove the build folders | `.\dd.ps1 clean` (`build\debug`, `build\release` and `build\asan`) |
| MSVC in this shell | `.\dd.ps1 env` (Windows only) |

All CTests carry `low-ban` and `headless`; use this filter to exclude the app self-test, agent and MCP processes:

```powershell
.\dd.ps1 test-debug -R '^(low_ban-(image|codec|warp|media|face|app)|dd-h|alloc-sites|low_ban_manifest)$'
```

## Layout

- `low_ban_core` is shared by the app and `low_ban_tests`; `session.c` runs both wires on one clock, driven live by
  `engine.c` and offline by `evaluate.c`. See [the source map](docs/design.md#the-parts).
- Binaries go to `exe\`: `low-ban-64` and `low_ban_tests`, with `d` in Debug and `-asan` under sanitizers.
- `samples/` sits beside `exe/`; `samp01.png` through `samp09.png` are tracked, but MP4 and Y4M recordings are ignored.

## Rules

- **Keep the ends apart.** Every packet goes from `lb_wire_encode` to `lb_wire_decode`; a rejected decode changes
  nothing, entropy models included ([wire invariants](docs/design.md#what-a-change-must-keep)).
- **Keep the ends equal.** Use identical predictors and model decisions, integer warp from the receiver's landmarks,
  and the same loop filter at both ends; `run_warped` in `tests/warp_tests.c` checks `lb_wire_in_sync`.
- **Startup is whole and exact.** The uncapped keyframe keeps every level and matches `lb_intra_picture` pixel for
  pixel; later packets fit `LB_PACKET_CAP_BYTES` ([the call](docs/design.md#the-call)).
- **Faces cannot starve the background.** Importance is bounded; serve macroblocks left 16 coding ticks first
  (`codec_vacated_region` in `tests/codec_tests.c`).
- **Landmarks guide, not decorate.** Filter them only at the sender; use raw landmarks for importance and error, and
  never draw them on received pictures ([faces and importance](docs/design.md#faces-and-importance)).
- **Keep the two wires comparable.** H.264 gets the same face boxes and `LB_CALL_KBIT_PER_SECOND`
  ([baseline](docs/design.md#the-h264-baseline)); quote payload, quality and landmark error together, separating
  startup, steady rate and link estimate, and use a clip for claims about motion ([evaluation](docs/design.md#the-evaluation)).
- **Fence OS calls in platform files.** Use `SUCCEEDED`/`FAILED` for Media Foundation and a capability query such as
  `lb_clip_writer_available` for missing features ([C rules](../dd/docs/c.md#the-operating-system-and-fenced-files)).
- **Keep image processing off the UI thread.** Capture and analysis use dedicated threads; the detector, session and
  wires each serve one thread, and `lb_codec_init` runs before any thread codes ([threads](docs/design.md#threads)).
- **Keep tests camera-free.** `camera_retry` must fail on an odd width before device open; never call `camera_start`
  in an agent test, use tracked stills or generated fixtures, and never touch the user's state or recordings
  ([test isolation](../dd/docs/testing.md#what-a-test-may-touch), [MCP tests](docs/mcp.md#testing)).
- **Separate process checks.** Even the C media suite can spawn `/probe-h264`; encoder cases skip if it crashes or
  hangs or there is no encoder ([Windows-only baseline](docs/design.md#the-h264-baseline)).
- **Keep the allocator boundary.** `alloc-sites` checks production C sources and headers with no exemptions;
  `dd-h` checks the vendored [dd headers](../dd/docs/dd-h.md#changing-it).

## Boundaries

- **Always:** update [MCP docs](docs/mcp.md) for tool, command or tier changes and [design](docs/design.md) for wire,
  session or thread changes.
- **Ask first:** changing the wire's format or version, the call's constants in `session.h`, the evaluation's CSV
  columns, a tier, a pinned dependency, or dd.h.
- **Never:** edit `src/expression_prior.c` by hand; rerun its tool and quote its report (faces, people, the five
  points' share, each feature's share of the rest).
- **Never:** commit a clip, which shows whoever the camera filmed; they are recorded to the user's Videos
  folder, and git ignores any copied into `samples/`.
- **Never:** weaken the H.264 baseline, or show a picture the decoder did not make; improve low-ban's own wire, and
  quote what each wire spent.

## Before finishing

1. Build: `.\dd.ps1 build`. Warnings are errors.
2. Test what the change touches: `.\dd.ps1 test-debug -R low_ban-<suite>`; then `.\dd.ps1 test` in an isolated test environment.
3. Format: `.\dd.ps1 fmt`.
4. A change that may move a rate, a quality or a landmark error: `.\dd.ps1 evaluate` before and after. A change to
   memory or threads: `.\dd.ps1 asan` and `..\tools\analyze.ps1 -Project low-ban`.
5. Report commands, failures, H.264 runs or skips, and unchecked platforms (CI builds Windows
   Release only).

## Documents

| Read | When |
| --- | --- |
| [docs/design.md](docs/design.md) | before changing the wire, the session, the threads or the evaluation |
| [docs/mcp.md](docs/mcp.md) | before changing a tool, a command or a tier |
| [README.md](README.md) | for what a person builds, runs and sees |
| [../dd/docs/memory.md](../dd/docs/memory.md) | before allocating, or handing data to another thread |
| [../dd/docs/threads.md](../dd/docs/threads.md) | before moving work between threads |
| [../dd/docs/apps.md](../dd/docs/apps.md) | before changing the view, a command or the run |
| [../dd/docs/testing.md](../dd/docs/testing.md) | before adding a test |
| [../dd/docs/build.md](../dd/docs/build.md) | before changing CMake, a preset or a pin |
| [../libmug/README.md](../libmug/README.md) | before changing how faces are found |

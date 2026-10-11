# low-ban MCP server

`low-ban-64 -mcp` serves low-ban over the Model Context Protocol (MCP) on stdin
and stdout so an agent can replay stills or clips (or start the camera when
permitted), toggle face priority, read detailed bitrate/PSNR/landmark-error/face
metrics, run offline `/evaluate` benchmarks and take side-by-side screenshots.
The shared protocol, switches, generic window tools, `-tool:` mode and Python
client belong to
[libdesktop's docs/mcp.md](../../libdesktop/docs/mcp.md).

## Configuration

Register `low-ban-64.exe` on Windows, `./exe/low-ban-64` on Linux or
`./exe/low-ban-64.app/Contents/MacOS/low-ban-64` on macOS as a stdio MCP
server. A session always starts with the **camera off** so no one is filmed
automatically; grant `capture` to enable `replay_start`, `camera_start` and
`screenshot`.

**VS Code (`.vscode/mcp.json`):**

```json
{
  "servers": {
    "low-ban": {
      "type": "stdio",
      "command": "C:\\path\\to\\low-ban-64.exe",
      "args": ["-mcp", "-mcp-allow:capture"]
    }
  }
}
```

**GitHub Copilot CLI (`%USERPROFILE%\.copilot\mcp-config.json`), Claude Desktop or Cursor:**

```json
{
  "mcpServers": {
    "low-ban": {
      "type": "stdio",
      "command": "C:\\path\\to\\low-ban-64.exe",
      "args": ["-mcp", "-mcp-allow:capture"]
    }
  }
}
```

## Permission tiers

| Tier | Allows in low-ban |
|------|-------------------|
| (none) | `status`, `diagnostics`, `help`, `list_windows`, `snapshot`, `wait_until_idle`, `log_read`, `job_wait`, `job_cancel`, `source_stop`, `samples_list`, `codec_metrics`, `evaluate_samples` |
| `capture` | `camera_start`, `replay_start`, `screenshot` |
| `write` | `act`, `press`, `set_text`, `run_command`, `keys`, `type_text`, `resize_window`, `window_command`, saving a `screenshot` to a file, and the `face_priority` and `record_clip` commands |

The window's commands run by name through `run_command` or `press`, which need
`write`. `face_priority` toggles face detection and weighting. `record_clip`
records the camera to `low-ban` in the user's Videos folder while it films, on Windows only. `retry_camera`
is hidden in a session: `camera_start` starts a camera that failed again.

## Application tools

| Tool | Tier | Window needed | Purpose |
|------|------|---------------|---------|
| `camera_start` | `capture` | Yes | Starts filming from the first camera, or again after it failed, and answers once the first picture is coded or with why the camera cannot film |
| `replay_start` | `capture` | Yes | Shows a clip (`.y4m`, or `.mp4` on Windows) or a still in place of the camera, from its start again whenever it ends, and answers once its first picture is coded or with why it cannot be played; a relative `path` not found where the program runs is looked for as a plain file name in `samples/` and then among the recorded clips (a name with a folder part, a drive or only dots is refused), and an `.mp4` is refused where MP4 does not replay |
| `source_stop` | `read` | Yes | Requests a stop and immediately clears the pictures and metrics. `status` reports when the source is still finishing, including when an open recording is being finalized. |
| `samples_list` | `read` | No | Lists the stills (`.png`, `.jpg`, `.jpeg`) and clips (`.y4m`, `.mp4`) in `samples/` as `{folder, samples, mp4_replay}`, each sample with its `name`, `path`, `kind` (`still` or `clip`), `bytes` and `playable`; `mp4_replay` says whether MP4 clips replay on this system at all (Windows only) |
| `codec_metrics` | `read` | Yes | The latest coded frame (`has_frame`): source and processed frame rates, the face count, confidence and boxes; for each receiver its payload and link kbit/s, PSNR, face PSNR and landmark error; low-ban's geometry kbit/s, `packet_kind` (`startup_keyframe`, `warped_face` or `delta`), updated blocks and background quantiser; H.264's availability, status and face offset. A frame that cannot be copied for lack of memory fails the call and asks for another try, rather than reporting no frame |
| `evaluate_samples` | `read` | No | Runs `/evaluate` in a child process on a worker thread (optional `wait_s` from 0 to 600, default 50) and answers `{exit_code, csv}`, an error when `exit_code` is not 0, or says `"low-ban /evaluate is still running: call evaluate_samples again to wait for the same run's report"` while it continues |

`status` reports `source` (`off`, `camera`, `replay`), `replaying` (the name, while
replaying), `face_priority`, `recording` and a `status` object: `faces`,
`lowban_kbit_per_second`, `lowban_psnr`, `h264_kbit_per_second`, `h264_psnr`
and `said`, the status line, or `said` alone before a picture is coded.
`source_stop` answers with the same, and `act`, `press` and `set_text` with it
under `view`.

## Example workflows

**Compare face priority on and off on a sample still or clip** (grant `write`
and `capture`):

1. Call `samples_list`, then `replay_start` with a sample's name.
2. Call `codec_metrics` and `screenshot` with face priority on, then call `run_command` with
   `command: "face_priority"` and compare `codec_metrics` and `screenshot` again.
3. Call `source_stop` when finished.

**Run the offline evaluation from the command line:**

```powershell
& .\exe\low-ban-64.exe -tool:evaluate_samples wait_s=600 2>&1 | Out-Host
```

It prints one line of JSON, `{exit_code, csv}`. `.\dd.ps1 evaluate` builds
Release and prints `/evaluate`'s report directly.

## Testing

```powershell
.\dd.ps1 test -L low-ban
```

This selector runs the C suites, `dd-h`, `alloc-sites`, the console self-test,
the manifest check, and the agent tests. `low_ban_agent` runs
[libdesktop's agent smoke test](../../libdesktop/docs/mcp.md#tests)
with the camera off. `low_ban_mcp` ([tests/test_mcp_session.py](../tests/test_mcp_session.py)),
registered where Python 3.9 or later is found, grants `write` and `capture` and
exercises `samples_list`, `status`, `snapshot`, `replay_start` (on a generated
PNG), `codec_metrics`, `wait_until_idle`, `screenshot`, `face_priority` and
`source_stop` without ever opening a camera. The manifest test runs on Windows
alone.

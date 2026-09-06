# low-ban MCP server

`low-ban-64 -mcp` serves low-ban over the Model Context Protocol (MCP) on stdin
and stdout so an agent can replay stills or clips (or start the camera when
permitted), toggle face priority, read detailed bitrate/PSNR/landmark-error/face
metrics, run offline `/evaluate` benchmarks and take side-by-side screenshots.
The shared protocol, switches, generic window tools, `-tool:` mode and Python
client belong to
[libdesktop's docs/mcp.md](https://github.com/ZacWalk/libdesktop/blob/main/docs/mcp.md).

## Configuration

Register `low-ban-64.exe` (or `./exe/low-ban-64` on Linux/macOS) as a stdio MCP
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
| (none) | `status`, `help`, `ui_state`, `ui_controls`, `command_list`, `command_run face_priority`, `source_stop`, `samples_list`, `codec_metrics`, `evaluate_samples`, `diagnostics`, `log_read` |
| `capture` | `camera_start`, `replay_start`, `screenshot` |
| `write` | `command_run record_clip`, `ui_act`, `ui_input` |

## Application tools

| Tool | Tier | Window needed | Purpose |
|------|------|---------------|---------|
| `camera_start` | `capture` | Yes | Starts filming from the first camera and answers once the first frame is coded |
| `replay_start` | `capture` | Yes | Replays a clip (`.y4m`, or `.mp4` on Windows) or still picture (`path`, searched in `samples/` if relative) |
| `source_stop` | `read` | Yes | Stops the active camera or replay pipeline |
| `samples_list` | `read` | No | Lists available stills and clips in `samples/` with kind and file size |
| `codec_metrics` | `read` | Yes | Detailed metrics for the latest frame: FPS, face boxes/confidence, low-ban and H.264 payload/geometry/link bitrates, PSNR, face PSNR, landmark error and packet stats |
| `evaluate_samples` | `read` | No | Runs `/evaluate` in a child process and returns the offline CSV comparison report |

`ui_state` reports `source` (`off`, `camera`, `replay`), `replaying`,
`face_priority`, `recording` and latest summary `status`.

## Example workflows

**Compare face-priority on vs off on a sample still or clip:**

1. Call `samples_list`, then `replay_start` with a sample filename.
2. Call `codec_metrics` and `screenshot` with face priority on, then call `command_run face_priority` and compare `codec_metrics` and `screenshot` again.
3. Call `source_stop` when finished.

**Run offline evaluation from an agent or CLI:**

```powershell
& .\exe\low-ban-64.exe -tool:samples_list 2>&1 | Out-Host
```

## Testing

```powershell
.\dd.ps1 test -L low-ban                 # runs unit, selftest, manifest, low_ban_agent and low_ban_mcp
```

`low_ban_agent` runs libdesktop's smoke test (camera stays off) and
`low_ban_mcp` ([tests/test_mcp_session.py](../tests/test_mcp_session.py))
exercises `samples_list`, `replay_start` (on a generated PNG), `codec_metrics`,
`face_priority` and `source_stop` without ever opening a camera.

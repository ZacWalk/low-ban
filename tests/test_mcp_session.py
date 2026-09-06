#!/usr/bin/env python3
"""End-to-end headless MCP session test for low-ban: exercises samples_list, replay_start (on a generated PNG,
never opening a camera), codec_metrics, face_priority toggle and source_stop."""

import os
import struct
import sys
import tempfile
import zlib

sys.dont_write_bytecode = True


def write_test_png(path, width=64, height=48):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend((int(x * 255 / width), int(y * 255 / height), 128))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows))) +
                chunk(b"IEND", b""))


def main():
    if len(sys.argv) < 3:
        print("usage: test_mcp_session.py <libdesktop_tools_dir> <low_ban_exe>", file=sys.stderr)
        return 2

    tools_dir, exe = sys.argv[1], sys.argv[2]
    sys.path.insert(0, tools_dir)
    from mcp_client import McpError, Session, ToolError  # noqa: E402

    failures = []

    def check(ok, what):
        print(("PASS  " if ok else "FAIL  ") + what, flush=True)
        if not ok:
            failures.append(what)

    with tempfile.TemporaryDirectory() as root:
        still = os.path.join(root, "gradient.png")
        write_test_png(still)

        try:
            with Session(exe, allow="capture", timeout=60) as session:
                info = session.server.get("serverInfo", {})
                check(info.get("name") == "low-ban", f"serverInfo names low-ban ({info.get('name')})")
                check("codec_metrics" in session.server.get("instructions", ""), "instructions describe low-ban tools")

                tools = set(session.tools())
                expected = {"camera_start", "replay_start", "source_stop", "samples_list", "codec_metrics",
                            "evaluate_samples"}
                check(expected.issubset(tools), f"low-ban tools offered ({sorted(expected & tools)})")

                sl = session.call("samples_list", {}, check=True)["structuredContent"]
                check(isinstance(sl.get("samples"), list), f"samples_list returns samples list ({len(sl.get('samples', []))})")

                state0 = session.call("ui_state", {}, check=True)["structuredContent"]
                check(state0.get("source") == "off", "session starts with camera off")

                session.call("replay_start", {"path": still}, check=True)
                metrics = session.call("codec_metrics", {}, check=True)["structuredContent"]
                check(metrics.get("source") == "replay" and metrics.get("has_frame") is True and
                      "lowban" in metrics and "baseline" in metrics,
                      f"replay_start + codec_metrics reports coded frame metrics (PSNR {metrics.get('lowban', {}).get('psnr')})")

                toggled = session.call("command_run", {"command": "face_priority"}, check=True)["structuredContent"]
                check(toggled.get("face_priority") is False, "command_run face_priority toggles ablation")

                stopped = session.call("source_stop", {}, check=True)["structuredContent"]
                check(stopped.get("source") == "off", "source_stop stops replay cleanly")

                code = session.close()
                check(code == 0, f"session closes cleanly (exit code {code})")
        except (McpError, ToolError, ValueError, OSError) as e:
            check(False, f"low-ban MCP session ran: {e}")

    print(f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

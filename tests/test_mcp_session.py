#!/usr/bin/env python3
"""End-to-end headless MCP session test for low-ban: exercises samples_list, replay_start (on a generated PNG,
never opening a camera), codec_metrics, face_priority toggle and source_stop, and ends the session while
evaluate_samples still runs."""

import os
import struct
import sys
import tempfile
import time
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


def pane_contrast(path):
    from mcp_client import _unfilter, png_chunks

    with open(path, "rb") as f:
        chunks = png_chunks(f.read())
    header = next(data for kind, data in chunks if kind == b"IHDR")
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", header)
    if depth != 8 or colour not in (2, 6) or interlace:
        raise ValueError(f"unexpected screenshot format: {depth=}, {colour=}, {interlace=}")
    stride = 3 if colour == 2 else 4
    row_bytes = width * stride
    pixels = _unfilter(zlib.decompress(b"".join(data for kind, data in chunks if kind == b"IDAT")),
                       height, row_bytes, stride)
    for pane in range(3):
        x = (2 * pane + 1) * width // 6
        # Sample the middle of each pane, away from the caption and letterboxing.
        rows = [pixels[y * row_bytes + dx * stride] for y in range(height * 4 // 10, height * 6 // 10, 4)
                for dx in range(x - width // 18, x + width // 18, 4)]
        yield max(rows) - min(rows)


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
            with Session(exe, allow="write,capture", timeout=60) as session:
                info = session.server.get("serverInfo", {})
                check(info.get("name") == "low-ban", f"serverInfo names low-ban ({info.get('name')})")
                check("codec_metrics" in session.server.get("instructions", ""), "instructions describe low-ban tools")

                tools = set(session.tools())
                expected = {"camera_start", "replay_start", "source_stop", "samples_list", "codec_metrics",
                            "evaluate_samples"}
                check(expected.issubset(tools), f"low-ban tools offered ({sorted(expected & tools)})")

                sl = session.call("samples_list", {}, check=True)["structuredContent"]
                check(isinstance(sl.get("samples"), list), f"samples_list returns samples list ({len(sl.get('samples', []))})")

                state0 = session.call("status", {}, check=True)["structuredContent"]
                check(state0.get("source") == "off", "session starts with camera off")
                nodes = session.call("snapshot", {}, check=True)["structuredContent"]["nodes"]
                check(not any(node.get("name") == "Retry camera" for node in nodes),
                      "agent session does not show a desktop camera retry button")

                session.call("replay_start", {"path": still}, check=True)
                metrics = session.call("codec_metrics", {}, check=True)["structuredContent"]
                check(metrics.get("source") == "replay" and metrics.get("has_frame") is True and
                      "lowban" in metrics and "baseline" in metrics,
                      f"replay_start + codec_metrics reports coded frame metrics (PSNR {metrics.get('lowban', {}).get('psnr')})")

                # Windows tests its H.264 encoder in a child process when a call first asks, which answers within
                # the test's 30 seconds; the call goes on meanwhile, and its baseline waits for the answer.
                def baseline_waits(m):
                    return "baseline waits" in m.get("baseline", {}).get("status", "")

                deadline = time.monotonic() + 40
                while baseline_waits(metrics) and time.monotonic() < deadline:
                    time.sleep(0.25)
                    metrics = session.call("codec_metrics", {}, check=True)["structuredContent"]
                check(not baseline_waits(metrics),
                      f"the H.264 baseline stops waiting for its encoder's test "
                      f"({metrics.get('baseline', {}).get('status')})")

                session.call("wait_until_idle", {"quiet_ms": 150}, check=True)
                screenshot = os.path.join(root, "replay.png")
                session.screenshot(screenshot, optimize=False)
                original, decoded, baseline = pane_contrast(screenshot)
                check(original > 12 and decoded > 12, f"both replay panes show the gradient ({original}, {decoded})")
                if metrics.get("baseline", {}).get("available"):
                    check(baseline > 12, f"the H.264 pane shows the gradient ({baseline})")

                session.call("run_command", {"command": "face_priority"}, check=True)
                toggled = session.call("status", {}, check=True)["structuredContent"]
                check(toggled.get("face_priority") is False, "run_command face_priority toggles ablation")

                stopped = session.call("source_stop", {}, check=True)["structuredContent"]
                check(stopped.get("source") == "off" and "replaying" not in stopped and
                      "faces" not in stopped.get("status", {}), "source_stop clears the active replay and its summary")
                stopped_metrics = session.call("codec_metrics", {}, check=True)["structuredContent"]
                check(stopped_metrics.get("has_frame") is False and
                      stopped_metrics.get("source_fps") == stopped_metrics.get("processed_fps") == 0,
                      "codec_metrics has no frame or frame rates after stop")
                session.screenshot(screenshot, optimize=False)
                check(list(pane_contrast(screenshot)) == [0, 0, 0], "source_stop clears all three rendered panes")

                # An evaluation still running when the session ends is ended with it, not waited out.
                session.call("evaluate_samples", {"wait_s": 0}, check=True)
                started = time.monotonic()
                code = session.close(timeout=20)
                elapsed = time.monotonic() - started
                check(code == 0, f"session closes cleanly (exit code {code})")
                check(elapsed < 10, f"session ends without waiting out the evaluation ({elapsed:.1f} s)")
        except (McpError, ToolError, ValueError, OSError) as e:
            check(False, f"low-ban MCP session ran: {e}")

    print(f"{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

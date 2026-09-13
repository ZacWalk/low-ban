# low-ban

[![Build](https://github.com/ZacWalk/low-ban/actions/workflows/build.yml/badge.svg)](https://github.com/ZacWalk/low-ban/actions/workflows/build.yml)

Low bandwidth video experiment: a face-prioritised codec that spends a 20 kbit/s
call's scarce bits on faces, side by side with H.264 at the same rate and given
the same face boxes, so that expressions - non-verbal communication - survive
heavy compression. Five landmarks a face move the face the receiver holds, and
the picture's bits go where a face moves beyond what those points say - mouth,
brows and eyes - learned offline as an
[expression prior](docs/design.md#the-expression-prior). On standard
video-conferencing sequences at 20 kbit/s, low-ban's faces keep about two fifths of
H.264's landmark error, and its whole picture needs about as many bits as H.264's for
the same PSNR ([figures](docs/design.md#quality-evaluation)).

![low-ban replaying a sample still: the source with its face box, then low-ban and the H.264 baseline, each with its rate, quality and landmark error](screenshot.png)

## How it works

Three panes show the camera, low-ban and the H.264 baseline, each received from
serialized payloads, with rate, quality and landmark error under it. Both codecs
code luma only, and packets are decoded in memory, never sent over a network,
assuming every one arrives; the [known limitations](docs/design.md#known-limitations)
list the rest. The panes are 640x480, a pixel to a pixel in a window at least
1,968 pixels wide, scaled to fit a smaller one down to half size. Above them are
Record clip, where the system has an H.264 encoder and while a camera films, and
Face priority, which switches face detection off to show what it buys.

`low-ban-64 -mcp` serves the window, out of sight, over MCP
([docs/mcp.md](docs/mcp.md) and
[libdesktop's docs/mcp.md](https://github.com/ZacWalk/libdesktop/blob/main/docs/mcp.md)).
A session leaves the camera off: `camera_start` films, `replay_start` plays a
clip or picture (both need `-mcp-allow:capture`), `source_stop` stops playback,
and `samples_list`, `codec_metrics` and `evaluate_samples` inspect samples and
quality metrics.

## Building

Windows (x64), Linux (x64) or macOS, with Python 3, which [libmug](https://github.com/ZacWalk/libmug)
runs as it builds to convert the face detector's weights. libdesktop and libmug
build at the revisions pinned in `cmake/dd-dependencies.json`, or from sibling
`../libdesktop` and `../libmug` checkouts.

### Windows

Visual Studio with the Desktop C++ workload; `dd.ps1` finds it and the CMake and Ninja it ships.

```powershell
.\dd.ps1 build             # both configurations
.\dd.ps1 test -L low-ban   # headless checks, no camera needed (-L headless: the same)
.\dd.ps1 run               # build Release, then wait for the app to exit
.\dd.ps1 evaluate          # build Release and score samples offline against H.264
```

The checks are the self test (`/test`) in both configurations, which prints its
check, failure and skip counts, the manifest check, `low_ban_agent`,
libdesktop's smoke test of the agent session, and `low_ban_mcp`, which drives
low-ban's own tools on a generated still; neither starts the camera.
`ctest --preset debug -L headless -V --no-tests=error` reruns them without
building (`release` for Release). Run the self test directly with its output
piped: `& .\exe\low-ban-64.exe /test 2>&1 | Out-Host; $LASTEXITCODE`.

### Linux and macOS

Linux (GCC 13, CMake 3.21+, Ninja and the development packages libdesktop's
Linux backend builds against — [its README](https://github.com/ZacWalk/libdesktop#building-and-testing);
`<linux/videodev2.h>` comes with the kernel headers) and macOS (Xcode Command
Line Tools, CMake and Ninja, using AVFoundation for camera capture) build with
`./dd` or CMake's presets (`linux-debug`, `linux-release`, `macos-debug`,
`macos-release`), linking `exe/low-ban-64d` and `exe/low-ban-64`:

```bash
./dd build                                  # or cmake --preset linux-debug / macos-debug
./dd test -L low-ban                        # headless checks, no camera or display needed
./dd run                                    # start the app
./dd evaluate                               # build Release and score samples offline
```

Linux ships no H.264 codec, and low-ban uses only the system's: the H.264 pane
says the baseline is unavailable, there is no Record clip button, `evaluate`
leaves the H.264 columns unscored and replays `.y4m` sequences but not recorded
clips, and the self test skips what needs H.264, saying why. The macOS build is
the same, as low-ban does not use the H.264 codec macOS ships. The camera is the
first V4L2 capture device, and stills decode through libdesktop as they do on
Windows; [design.md](docs/design.md#platforms) has the details.

### Samples and tools

`evaluate` scores the stills in `samples/` and replays any clips there:
`clip-*.mp4` recorded with Record clip, or YUV4MPEG2 sequences such as Xiph's
[video-conferencing set](https://media.xiph.org/video/derf/) (`Johnny`,
`KristenAndSara`, `akiyo`, `mother_daughter`, `news`). Clips are not kept in git:
recordings show whoever made them, and the sequences are hundreds of megabytes.

`tools/learn_expression_prior.py` relearns the expression prior into
`src/expression-prior.cpp`; it needs `tools/requirements.txt` in a virtual
environment and downloads its data on first use. `python tools\generate_icon.py`
regenerates `src\app.ico` (nine sizes), `src\app-icon.icns` (macOS), and
`src\app-icon.bmp`, Linux's 128-pixel window icon; `--check` verifies without
writing, and `--output tmp\icon-128.png --size 128` exports another size. It
needs only Python 3.9+ and the vendored `tools\iconlib.py`.

## Documentation

- [docs/mcp.md](docs/mcp.md) — registering and driving low-ban as an MCP server
- [docs/design.md](docs/design.md) — architecture, algorithms, wire and model
  file formats, measured rates and known limitations
- [AGENTS.md](AGENTS.md) — rules for contributors and coding agents

## Credits

Faces are found by [libmug](https://github.com/ZacWalk/libmug), which runs
[libfacedetection](https://github.com/ShiqiYu/libfacedetection)'s YuNet, by
Shiqi Yu, on its own kernels. The expression prior was learned from [Labeled
Faces in the Wild](https://vis-www.cs.umass.edu/lfw/) with dlib's 68-point
landmark model, an implementation of Kazemi and Sullivan's regression-tree face
alignment, as the teacher.

## License

[MIT](LICENSE). The executable includes
[libdesktop](https://github.com/ZacWalk/libdesktop), which is licensed under the
Mozilla Public License 2.0: anyone distributing the executable must tell its
recipients where to get libdesktop's source code, including any changes made to
it. `tools/iconlib.py` is vendored from libdesktop under the same licence.

The executable also includes libmug (MIT) and, through it, YuNet's weights,
which keep libfacedetection's 3-clause BSD licence: its notice is
[libmug's licences/libfacedetection-BSD-3-Clause.txt](https://github.com/ZacWalk/libmug/blob/main/licences/libfacedetection-BSD-3-Clause.txt).
The expression prior is a statistic of landmarks that dlib's 68-point model
found; that model, which dlib says cannot be used in a commercial product
because the dataset it was trained on excludes commercial use, is used only by
the learning tool and is not part of the repository or the executable.

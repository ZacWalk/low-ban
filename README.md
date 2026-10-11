# low-ban

low-ban is a desktop experiment in keeping facial expressions readable in a
video call with a 20 kbit/s target. It shows the source, the decoded low-ban
picture, and an H.264 baseline side by side, with measured bitrate, picture
quality, and landmark error.

![low-ban's source, low-ban receiver, and H.264 comparison panes](screenshot.png)

## How it works

The C17 app uses [libdesktop](../libdesktop/README.md) for its
window and [libmug](../libmug/README.md) for face detection, not
recognition. After a full startup picture, five landmarks per face let the
receiver move the picture it already holds. An
[expression prior](docs/design.md#the-expression-prior) gives more weight to
changes around the mouth, eyes, and brows that those landmarks don't capture.
Both codecs encode only brightness and decode serialized data in memory.
Nothing is sent over a network.

Windows uses Media Foundation for the camera, H.264 comparison, and MP4
recording and replay. Linux uses V4L2 and macOS uses AVFoundation for camera
capture. The H.264 comparison and MP4 support are Windows-only; stills and
`.y4m` clips can be replayed on all three platforms. See the
[design and limitations](docs/design.md).

## Using the app

The desktop app starts the camera. **Face priority** toggles face detection
and weighting so you can compare the results. **Record clip** saves to
`low-ban` in your Videos folder, on Windows while the camera is running. **Retry camera** appears
after a capture failure. Rendering uses the CPU by default; pass `-gpu` to
the launch command to request hardware rendering.

`low-ban-64 -mcp` starts a hidden session with the camera off. With capture
permission it can start the camera or replay a sample. Stopping the source
clears the panes and metrics. See [MCP setup and commands](docs/mcp.md).

## Building and running

The C build requires compatible C API checkouts of `libdesktop` and `libmug`
beside `low-ban`. The [current dependency pins](cmake/dd-dependencies.json)
don't provide those APIs.
Python 3 is required to prepare the face detector's weights. Use Visual Studio
C/C++ tools on Windows, GCC 13 and
[libdesktop's build dependencies](../libdesktop/README.md#building-and-testing) on Linux,
or Xcode Command Line Tools on macOS. The wrappers use CMake and Ninja.

| Task | Windows | Linux and macOS |
| --- | --- | --- |
| Build Debug and Release | `.\dd.ps1 build` | `./dd build` |
| Launch | `.\dd.ps1 run` | `./dd run` |
| Run headless checks without a camera | `.\dd.ps1 test -L low-ban` | `./dd test -L low-ban` |

On Windows (`.\dd.ps1 evaluate`), Linux and macOS (`./dd evaluate`), evaluate
stills and supported clips offline from `samples/`.

## Credits

libmug runs Shiqi Yu's [YuNet](https://github.com/ShiqiYu/YuNet).
The expression prior is learned offline from
[Labeled Faces in the Wild](https://vis-www.cs.umass.edu/lfw/) using dlib's
68-point landmark model. That model is not included or used at runtime.

## License

[MIT](LICENSE). libdesktop and the vendored `tools/iconlib.py` are MPL 2.0;
binary distributors must tell recipients where to obtain the corresponding
libdesktop source, including changes. libmug is MIT, and YuNet's weights retain
the [libfacedetection BSD 3-Clause notice](../libmug/licences/libfacedetection-BSD-3-Clause.txt).

/* Webcam capture, recording and replay of short clips, and the stills the offline evaluation scores. Windows captures,
   records and replays through Media Foundation (capture_win.c). Linux captures through V4L2 (capture_linux.c) and
   macOS through AVFoundation (capture_macos.m); neither ships an H.264 codec low-ban drives, so they neither record
   clips nor replay MP4. Stills, which libdesktop decodes everywhere, YUV4MPEG2 replay and the conversions every backend
   shares are capture.c's. YUY2 is requested because it is what webcams natively produce. */
#ifndef LB_CAPTURE_H
#define LB_CAPTURE_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

/* Readies the calling thread for media work - on Windows, COM's multithreaded apartment, which Media Foundation's
   synchronous reader and the H.264 baseline's transforms ask of the thread that drives them - and undoes it. Other
   systems have no apartments: entering always succeeds. A thread already in another apartment is used as it is, and
   *entered is false; any other failure answers an error, and the thread must do no media work. Every enter that set
   *entered is paired with one lb_media_thread_leave on the same thread. */
dd_status lb_media_thread_enter(bool* entered, dd_error* error);
void lb_media_thread_leave(void);
bool lb_is_mta_thread(void);

/* Runs fn(ctx) on a fresh thread readied by lb_media_thread_enter, and answers what it returns: the GUI's thread is a
   single-threaded apartment, so console modes do their media work here. 1 when the thread cannot be started or
   readied. */
typedef int (*lb_media_fn)(void* ctx);
int lb_run_on_mta(lb_media_fn fn, void* ctx);

/* The process-wide Media Foundation lifetime: started before any webcam opens, stopped after the last closes. Nothing
   elsewhere. lb_media_stop is a no-op when lb_media_start did not succeed. */
bool lb_media_start(void);
void lb_media_stop(bool started);

/* The first camera: the first to activate on Windows, the first V4L2 capture device on Linux, the default AVFoundation
   device on macOS. */
typedef struct lb_webcam lb_webcam;

/* Fails, with "no camera was found", when there is none. */
dd_status lb_webcam_open(int32_t width, int32_t height, const dd_allocator* alloc, lb_webcam** out, dd_error* error);
void lb_webcam_close(lb_webcam* camera);

/* Waits for the next frame - half a second at most on Linux and macOS. DD_OK with *got false is a dropped or
   malformed sample, or none: the caller simply tries again. A failure is the camera stopped for good - taken by another
   application, unplugged - with the words for why, and every later read would fail the same way. */
dd_status lb_webcam_read(lb_webcam* camera, lb_frame* frame, bool* got, dd_error* error);

/* Records frames to an MP4 file for evaluate to replay. The caller decides which frames to write and they are stamped
   at even intervals, so a clip always plays back at exactly frames_per_second. The H.264 inside is at a rate high
   enough to be a faithful source. A clip that is never closed cannot be played back. */
typedef struct lb_clip_writer lb_clip_writer;

/* Whether this system can record clips at all. Windows can, through Media Foundation's H.264 encoder, though open still
   fails where that encoder is unusable, and with DD_TIMEOUT while lb_h264_check is still finding out. */
bool lb_clip_writer_available(void);
dd_status lb_clip_writer_open(dd_string path, int32_t width, int32_t height, int32_t frames_per_second,
                              const dd_allocator* alloc, lb_clip_writer** out, dd_error* error);
dd_status lb_clip_writer_write(lb_clip_writer* clip, const lb_frame* frame, dd_error* error);
int32_t lb_clip_writer_frames(const lb_clip_writer* clip);
/* Finishes the file and frees the writer, whatever the answer; null is a no-op. */
dd_status lb_clip_writer_close(lb_clip_writer* clip, dd_error* error);

/* Plays a clip back as captured frames, each with its time in seconds: a clip recorded here, or a YUV4MPEG2 (.y4m)
   stream such as the standard video-conferencing test sequences, cropped to the capture's shape about its centre.
   Frames come out at width x height whatever size the clip was recorded at. Linux and macOS open YUV4MPEG2 alone. */
typedef struct lb_clip_reader lb_clip_reader;

/* Whether this system replays a recorded MP4 clip: Windows does, through Media Foundation. Linux and macOS replay
   YUV4MPEG2 streams alone, so an MP4 is refused there before anything is opened. */
bool lb_mp4_replay_available(void);

dd_status lb_clip_reader_open(dd_string path, int32_t width, int32_t height, const dd_allocator* alloc,
                              lb_clip_reader** out, dd_error* error);
/* DD_OK with *ended true at the end of the clip, and DD_MALFORMED, DD_TRUNCATED or DD_IO for a clip that is damaged or
   cannot be read: a damaged clip never looks like one that has ended. */
dd_status lb_clip_reader_read(lb_clip_reader* clip, lb_frame* frame, double* seconds, bool* ended, dd_error* error);
void lb_clip_reader_close(lb_clip_reader* clip);

typedef enum lb_still_result
{
	LB_STILL_LOADED,
	LB_STILL_FAILED,     /* missing, damaged or not a picture */
	LB_STILL_UNSUPPORTED /* this system cannot decode pictures at all */
} lb_still_result;

/* A still picture - a PNG in samples/, or anything else the system can decode - converted to planes as the camera
   delivers them (BT.601 at video range, chroma half width) and then scaled, whole, to width x height by the same path
   every clip and camera frame takes: averaging where it shrinks. libdesktop decodes it, on any thread. A picture of more
   pixels than 8192 x 8192 fails with DD_LIMIT, from its header, before any of it is decoded. error says why a picture
   was not loaded. */
lb_still_result lb_load_still(dd_string path, int32_t width, int32_t height, lb_frame* frame, dd_error* error);

/* How a camera that hands over its own buffers - V4L2, AVFoundation - lays out a frame. */
typedef enum lb_camera_pixels
{
	LB_CAMERA_YUYV, /* packed Y0 Cb Y1 Cr, Windows' YUY2 */
	LB_CAMERA_NV12  /* a luma plane, then Cb Cr interleaved at half size in both directions */
} lb_camera_pixels;

typedef struct lb_camera_layout
{
	lb_camera_pixels pixels;
	int32_t width;
	int32_t height;
	int32_t stride; /* bytes from one row to the next, in both of NV12's planes */
} lb_camera_layout;

/* One camera buffer as the frame capture delivers: width x height, chroma half width. A camera that would not deliver
   that size has the middle of its picture at that shape scaled to it, as a y4m stream is. Windows' webcam and recorded
   MP4 clips come through here too. False when the buffer is too short for its layout, or the frame's allocator refuses. */
bool lb_convert_camera_frame(const lb_camera_layout* layout, dd_view_u8 bytes, int32_t width, int32_t height,
                             lb_frame* frame);

/* Whether a clip is a YUV4MPEG2 stream, or an MP4, by its extension. */
bool lb_is_y4m(dd_string path);
bool lb_is_mp4(dd_string path);

#ifdef __cplusplus
}
#endif

#endif

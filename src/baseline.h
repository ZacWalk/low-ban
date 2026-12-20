/* The H.264 baseline: Windows' own encoder and decoder at the same bitrate as the low-ban wire, fed the same face boxes
   as a region of interest quantiser offset. It is a real serialized wire - the picture shown is what the decoder made
   of the encoder's bytes - so the comparison with low-ban is between what each receiver actually gets. Linux and macOS
   ship no codec low-ban drives, so there the wire never opens (baseline_none.c), as on a Windows machine without the
   encoder. */
#ifndef LB_BASELINE_H
#define LB_BASELINE_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_h264_settings
{
	int32_t width;
	int32_t height;
	int32_t frames_per_second;
	/* Constant bit rate target. Zero codes every frame at quantizer instead, which is how the still-image evaluation
	   searches for the finest picture that fits a byte budget. */
	int32_t kbit_per_second;
	int32_t quantizer;
	/* Quantiser offset inside the union of the face boxes; zero turns region of interest coding off. Negative is
	   finer, and six steps halve the quantiser. */
	int32_t face_offset;
} lb_h264_settings;

/* 15 frames a second, constant quality at quantizer 28, no face offset, and no size. */
lb_h264_settings lb_h264_default_settings(void);

typedef struct lb_h264_wire lb_h264_wire;

/* Media Foundation must be started and COM initialised on the calling thread, which is the only thread that may use the
   wire afterwards. Opening never waits for lb_h264_check: it fails, rather than opening, where that says the encoder
   would crash the process, and with DD_TIMEOUT while it is still finding out. */
dd_status lb_h264_open(const lb_h264_settings* settings, const dd_allocator* alloc, lb_h264_wire** out,
                       dd_error* error);
/* Null is ignored. */
void lb_h264_close(lb_h264_wire* wire);

/* Whether the encoder accepted region of interest offsets. */
bool lb_h264_face_offset_active(const lb_h264_wire* wire);

/* Encodes one luma frame at the next frame time; chroma is sent flat grey, which costs H.264 next to nothing. faces are
   in frame coordinates. bytes, overwritten, is what crosses the wire for this frame: every unit the decoder needs,
   including parameter sets the encoder kept out of band, and no access unit delimiters or SEI messages, which it does
   not. */
dd_status lb_h264_encode(lb_h264_wire* wire, const lb_plane* luma, const lb_rect* faces, int32_t face_count,
                         lb_bytes* bytes, dd_error* error);

/* Decodes the bytes lb_h264_encode produced. picture changes only when the decoder emits one. */
dd_status lb_h264_decode(lb_h264_wire* wire, dd_view_u8 bytes, lb_plane* picture, dd_error* error);

/* Whether Windows' H.264 encoder can be driven in this process without crashing it. GitHub's Windows Server 2025
   runners, for one, register an encoder that is an older build than the rest of their Media Foundation, and it crashes
   on its own worker thread during the first frame, which no error code reports and no handler can recover from. The
   first call therefore starts a short round trip in a child process - this executable with /probe-h264 - and every
   call reuses its answer: DD_OK when the encoder is safe, and DD_UNSUPPORTED when the child crashed or hung, as on
   Linux and macOS, which have no codec to probe. Until then DD_TIMEOUT or, when wait is true, the wait for the answer,
   at most the probe's 30 seconds. Ordinary failures, such as a missing transform, pass here and are reported by the
   call that meets them. reason is written unless the answer is DD_OK. Any thread may ask. */
dd_status lb_h264_check(bool wait, dd_error* reason);

/* The child's side of that probe: one short round trip through both transforms, its memory from alloc. Returns the
   process exit code, zero unless the process is about to die anyway. */
int lb_h264_run_probe(const dd_allocator* alloc);

#ifdef __cplusplus
}
#endif

#endif

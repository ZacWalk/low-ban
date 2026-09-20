/* The low-ban wire and the quality metrics that compare it with the H.264 baseline.

   One packet a tick carries everything the receiver needs. When the faces have moved it carries their new landmarks,
   and with them, when it helps, the warp of the face the receiver holds onto them. Then come the 16x16 macroblocks
   that most need repair: each skipped along the vector its neighbours predict, moved by one quarter-pixel vector or by
   one for each of its 8x8 blocks, or predicted from the picture around it along one of nine directions, and corrected
   by quantised DCT residuals. A loop filter then smooths the block edges the packet touched, at both ends. The face
   importance map steers each macroblock's quantiser and the order macroblocks are served in. Every syntax element is
   range coded (entropy.h) against models both ends adapt identically. */
#ifndef LB_CODEC_H
#define LB_CODEC_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_reconstruction_quality
{
	double rmse;
	double psnr;
	double weighted_rmse;
	double weighted_psnr;
} lb_reconstruction_quality;

/* A PSNR is never above this: identical pictures reach it, and a finite ceiling keeps every mean of PSNRs finite. */
static const double lb_psnr_ceiling_db = 100.0;

/* All zero when the sizes differ or the source is empty. importance weighs the error where it matches the source's
   size, and may be null. */
lb_reconstruction_quality lb_measure_quality(const lb_plane* source, const lb_plane* reconstructed,
                                             const lb_plane* importance);

enum
{
	LB_TRANSFORM_BLOCK = 8,
	/* Quantiser steps: the quantiser doubles every six, from 4 at step 0. A wire is coded at a quality, the step the
	   background gets; face macroblocks are finer by up to nine steps, in proportion to their importance. */
	LB_QUANTIZER_STEPS = 37
};

/* Builds the transform tables and the entropy coder's costs: once, before any thread codes. */
void lb_codec_init(void);

/* A whole picture intra coded exactly as a keyframe at quality codes it, loop filter and all, with no wire involved.
   Scratch comes from reconstructed's allocator; false when it refused. */
bool lb_intra_picture(const lb_plane* source, const lb_plane* importance, int32_t quality, lb_plane* reconstructed);

/* The loop filter over every block edge of a picture coded wholly intra, as a keyframe's decoder runs it; steps holds
   each 8x8 block's quantiser step in raster order, and a picture whose block count differs is left alone. Where the
   step across an edge is larger than the quantiser explains it is the scene's, and stays. */
bool lb_deblock_intra(lb_plane* picture, dd_view_u8 steps);

typedef struct lb_packet
{
	lb_bytes bytes;
	bool keyframe;
	bool geometry;          /* carries new landmarks */
	bool warped;            /* and moves the face the receiver holds onto them */
	bool limited;           /* macroblocks worth sending were left for want of bytes */
	int32_t updated_blocks; /* 8x8 blocks, in the macroblocks it updated */
	size_t geometry_bytes;  /* of bytes, to the nearest byte */
} lb_packet;

void lb_packet_init(lb_packet* p, const dd_allocator* alloc);
/* Empty bytes and every flag clear, the buffer kept. */
void lb_packet_reset(lb_packet* p);
void lb_packet_free(lb_packet* p);

/* Both ends of the low-ban wire, as an in-process encoder and decoder whose state never mixes.

   Landmarks are in coded-picture pixels. Before a block is coded, both ends can warp the face they hold from the
   landmarks it was drawn at onto the new ones, so a face that only moved costs its landmarks; the encoder commits that
   warp only when it brings the picture closer to the source. Macroblocks then compete for the packet's bytes on
   distortion removed per bit, weighted by a bounded face importance and promoted once they have waited too long, so a
   region the face moved off is always repaired eventually.

   Every packet from lb_wire_encode must be handed to lb_wire_decode: the encoder advances its picture, its landmarks
   and its models assuming the packet lands. A packet decode rejects changes nothing. A wire is used by one thread at a
   time. */
typedef struct lb_wire lb_wire;

dd_status lb_wire_create(const dd_allocator* alloc, lb_wire** out, dd_error* err);
void lb_wire_destroy(lb_wire* w);
void lb_wire_reset(lb_wire* w);

/* The first packet, and any whose picture size differs, is a keyframe that codes every macroblock. After that a packet
   carries what is worth its bits within max_packet_bytes, 0 meaning no cap; new landmarks are always sent. Empty bytes
   mean there is nothing worth sending, and then only the macroblocks' ages, which decide when a waiting macroblock is
   served, advance. quality is the background's quantiser step. importance may be null. DD_NO_MEMORY when an allocator
   refused, with error saying what: then nothing is committed, the ages included, and coding the packet again can
   succeed. A warp the packet needs is never dropped silently: its refusal is the error. */
dd_status lb_wire_encode(lb_wire* w, const lb_plane* source, const lb_plane* importance, const lb_geometry* faces,
                         bool force_keyframe, size_t max_packet_bytes, int32_t quality, lb_packet* packet,
                         dd_error* error);

/* Decodes a packet's bytes, and copies the decoded picture into picture when it is not null. False, changing nothing,
   for a packet that is malformed, out of order or truncated, or when an allocator refused. */
bool lb_wire_decode(lb_wire* w, dd_view_u8 packet, lb_plane* picture);

/* What the receiver shows: its decoded picture, which the loop filter has already smoothed; null before the first
   packet lands. Decoder state only. */
const lb_plane* lb_wire_shown(const lb_wire* w);

/* The landmarks each end's picture is drawn at. */
const lb_geometry* lb_wire_transmitted(const lb_wire* w);
const lb_geometry* lb_wire_received(const lb_wire* w);

/* Whether the encoder holds exactly what the decoder holds: the picture, every block's quantiser and the landmarks.
   True after every packet that reached decode. */
bool lb_wire_in_sync(const lb_wire* w);

#ifdef __cplusplus
}
#endif

#endif

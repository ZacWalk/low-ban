/* One simulated call. The sender analyses each captured frame and two independent wires carry it to two receivers:
   low-ban, whose packets carry the faces' landmarks and the picture together, and an H.264 baseline held to the same
   payload rate. Both run on one 15 Hz clock. Everything runs on explicit timestamps, so the live engine and the offline
   evaluation run exactly the same code. */
#ifndef LB_SESSION_H
#define LB_SESSION_H

#include "codec.h"
#include "face.h"
#include "image.h"
#include "landmarks.h"

#ifdef __cplusplus
extern "C"
{
#endif

enum
{
	/* Pictures are coded at this fraction of the capture size and scaled back up for display. Faces are found and
	   mapped at the capture size, from libmug's own reduction of it rather than from the coded picture. */
	LB_CODED_SCALE = 2,
	/* The call's clock: at most one low-ban packet and one H.264 frame each tick. Recorded clips are written at this
	   rate too. */
	LB_PACKET_HZ = 15,
	/* The payload rate both wires are held to: H.264's constant bit rate, and the rate low-ban's packets draw from a
	   token bucket at. */
	LB_CALL_KBIT_PER_SECOND = 20,
	/* No low-ban packet after the startup keyframe is larger than this, which is also as much as its token bucket can
	   save up: one packet that never needs fragmenting. */
	LB_PACKET_CAP_BYTES = 1200,
	/* Low-ban's quality, the background's quantiser step (codec.h): the startup keyframe codes at the first, and after
	   it the session moves it a step a tick between the other two, coarser while macroblocks worth sending go unsent
	   for want of bytes, finer while bytes go unspent. */
	LB_STARTUP_QUALITY = 12,
	LB_FINEST_QUALITY = 9,
	LB_COARSEST_QUALITY = 36,
	/* The quantiser offset H.264 applies inside the face boxes; six steps halve the quantiser. */
	LB_BASELINE_FACE_OFFSET = -6,
	/* IPv4, UDP and RTP headers, on every packet of every stream. */
	LB_PACKET_HEADER_BYTES = 40
};

/* What a real call also carries, for the link estimate: low-rate speech in 60 ms packets. */
static const double lb_speech_kbit_per_second = 6.0;
static const double lb_speech_packet_seconds = 0.06;

/* Faces whose eyes are closer than this are left out of the expression measure: too small to carry an expression at
   the coded size, and the detector finds them only intermittently - a poster on the wall behind a speaker. */
static const double lb_min_scored_eye_spacing = 24.0;

double lb_audio_link_kbit_per_second(void);

/* A box in capture coordinates, at the coded picture's scale. */
lb_rect lb_coded_box(lb_rect box);

/* Landmarks in capture coordinates, rounded to the coded picture's pixels, into coded (overwritten): what low-ban
   sends. */
void lb_coded_geometry(const lb_geometry* faces, lb_geometry* coded);

/* The sender's analysis of a frame: the faces in its luma, left to right, with their landmarks, and the most confident
   face's confidence, 0 to 100. */
typedef struct lb_face_analysis
{
	int32_t count;
	lb_detected_face faces[LB_MAX_DETECTED];
	int32_t confidence;
} lb_face_analysis;

/* Fills out, overwritten, from luma. A detection that fails is its status, and out is then left as it was. */
dd_status lb_analyse_faces(lb_face_detector* detector, const lb_plane* luma, lb_face_analysis* out, dd_error* error);

/* The five landmarks found again in a received picture against the source's, averaged over the faces, into expression.
   A face the detector cannot find where the source has it counts as a whole eye spacing out; faces under
   lb_min_scored_eye_spacing are left out. *measured says whether there was anything to measure: an empty picture or no
   face large enough measures nothing, and DD_OK. A detection that fails is its status, not a measurement. */
dd_status lb_measure_expression(lb_face_detector* detector, const lb_plane* picture, const lb_face_analysis* faces,
                                lb_landmark_error* expression, bool* measured, dd_error* error);

typedef struct lb_receiver_view
{
	lb_plane picture; /* what this receiver shows, at the capture size */
	double payload_kbit_per_second;
	double link_kbit_per_second;
	lb_reconstruction_quality quality;
	lb_landmark_error expression; /* landmarks found in picture against those found in the source */
	bool expression_measured;
} lb_receiver_view;

typedef struct lb_render_state
{
	lb_bytes source_bgra;           /* panel 1, top-down BGRA */
	lb_rect faces[LB_MAX_DETECTED]; /* detected boxes, in frame coordinates */
	int32_t face_count;
	int32_t width;
	int32_t height;
	int32_t confidence;

	lb_receiver_view lowban;
	double lowban_geometry_kbit_per_second; /* the landmarks' share of the payload */
	int32_t lowban_updated_blocks;
	int32_t lowban_quality; /* the background's quantiser step */
	bool lowban_keyframe;
	bool lowban_warped;

	lb_receiver_view baseline;
	bool baseline_face_offset;
	char baseline_status[256]; /* why the baseline is missing, when it is; empty otherwise */
} lb_render_state;

/* Everything zero and empty, its buffers from alloc. */
void lb_render_state_init(lb_render_state* s, const dd_allocator* alloc);

/* The room a copy of a state needs: its source's bytes and each receiver's pixels. */
typedef struct lb_render_room
{
	size_t source_bgra;
	size_t lowban;
	size_t baseline;
} lb_render_room;

lb_render_room lb_render_state_room(const lb_render_state* s);
/* Grows s's buffers to room, keeping what they hold; false when refused, what s holds kept. */
bool lb_render_state_reserve(lb_render_state* s, lb_render_room room);
/* dst takes src's values and copies of its pictures, allocating nothing: false, dst as it was, when dst lacks the room
   lb_render_state_room gives for src. */
bool lb_render_state_copy_reserved(lb_render_state* dst, const lb_render_state* src);
void lb_render_state_free(lb_render_state* s);

typedef struct lb_session_options
{
	bool baseline_face_offset; /* true by default */
} lb_session_options;

/* Totals since the last reset, for the offline evaluation. */
typedef struct lb_session_totals
{
	int64_t lowban_startup_bytes;  /* and any keyframe's that starts the wire over */
	int64_t lowban_bytes;          /* after the startup keyframe, landmarks included */
	int64_t lowban_geometry_bytes; /* the landmarks' share of lowban_bytes */
	size_t lowban_largest_packet;  /* after the startup keyframe */
	int32_t lowban_packets;        /* after the startup keyframe */
	int32_t lowban_warped_packets;
	int32_t ticks;
	int64_t baseline_first_frame_bytes;
	int64_t baseline_bytes; /* after the first frame */
	int32_t baseline_frames;
} lb_session_totals;

typedef struct lb_call_session lb_call_session;

/* A session is used by one thread, on which COM and Media Foundation are started where the baseline is Windows'. */
dd_status lb_call_session_create(const dd_allocator* alloc, lb_call_session** out, dd_error* error);
/* Null is ignored. */
void lb_call_session_destroy(lb_call_session* s);

/* Both wires start over from their startup keyframes. */
void lb_call_session_reset(lb_call_session* s);

/* Runs the clock if it is due at seconds, then fills state with what both receivers show. measure, when it is not
   null, finds the landmarks again in the received pictures. DD_NO_MEMORY when an allocator refused, and a detection that
   fails is its status: error says which, and state is then not what the tick would have shown, so it is not published.
   A packet a receiver could not take starts its wire over from a keyframe on the next tick. state's source_bgra is the
   caller's, and left alone. */
dd_status lb_call_session_process(lb_call_session* s, const lb_frame* frame, double seconds,
                                  const lb_face_analysis* faces, lb_face_detector* measure,
                                  const lb_session_options* options, lb_render_state* state, dd_error* error);

const lb_session_totals* lb_call_session_totals(const lb_call_session* s);

#ifdef __cplusplus
}
#endif

#endif

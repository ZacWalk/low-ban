/* What the two halves of the codec share: codec_blocks.c, the pictures' blocks - transform, prediction, residuals,
   intra macroblocks and the loop filter - and codec_wire.c, the packets made of them. */
#ifndef LB_CODEC_INTERNAL_H
#define LB_CODEC_INTERNAL_H

#include <math.h>

#include "codec.h"
#include "entropy.h"

#ifdef __cplusplus
extern "C"
{
#endif

enum
{
	LB_BLOCK = LB_TRANSFORM_BLOCK,
	LB_BLOCK_AREA = LB_BLOCK * LB_BLOCK,

	/* Quantisers double every six steps from 4 at step 0, as H.264's do. The session picks the background's step to
	   suit the rate, and importance makes a face's macroblocks finer by up to LB_FACE_STEPS: a step a 32nd of the
	   importance map, so the map drifting by a pixel with the face rarely changes a quantiser. */
	LB_LADDER_STEPS = LB_QUANTIZER_STEPS,
	LB_FIRST_STEP = 18, /* what step deltas in a packet start from */
	LB_FACE_STEPS = 9,

	/* Vectors are in quarter pixels, so this is sixteen pixels either way. */
	LB_MAX_MOTION = 64,

	/* H.264's nine directions for an 8x8 intra block, in its numbering. */
	LB_MODE_VERTICAL = 0,
	LB_MODE_HORIZONTAL = 1,
	LB_MODE_DC = 2,
	LB_MODE_DOWN_LEFT = 3,
	LB_MODE_DOWN_RIGHT = 4,
	LB_MODE_VERTICAL_RIGHT = 5,
	LB_MODE_HORIZONTAL_DOWN = 6,
	LB_MODE_VERTICAL_LEFT = 7,
	LB_MODE_HORIZONTAL_UP = 8,
	LB_INTRA_MODES = 9,

	/* What a packet does to a macroblock. */
	LB_MB_UNTOUCHED = 0,
	LB_MB_SKIP = 1,  /* moved along the vector its neighbours predict, and nothing more */
	LB_MB_INTER = 2, /* moved by vectors it sends, with residuals where they pay */
	LB_MB_INTRA = 3  /* predicted from the picture around it */
};

/* Squared pixel error the encoder accepts to save one bit, in units of the macroblock's own quantiser squared: the
   Lagrange multiplier of the usual rate-distortion formulation. The vector search weighs bits against absolute error,
   so its multiplier is the square root. */
static const double lb_rd_lambda = 0.15;

static inline float lb_quantizer(int32_t step)
{
	return 4.0f * exp2f((float)step / 6.0f);
}

/* Every model the wire adapts. Both ends start from these defaults at a keyframe and make the same decisions against
   them in the same order, so their copies never differ. */
typedef struct lb_wire_models
{
	/* Residual coefficients, by set - 0 intra, 1 inter - and scan position. */
	lb_bit_model significant[2][64];
	lb_bit_model last[2][64];
	/* Levels, by class - the set, twice, for the DC position and the rest - and context. */
	lb_bit_model greater_one[4][5];
	lb_bit_model remainder[4][8];

	/* Macroblock records. */
	lb_bit_model records;    /* whether a delta packet updates any macroblock at all */
	lb_bit_model updated[6]; /* each macroblock in raster order, by its updated neighbours and last packet */
	lb_bit_model skip[3];    /* by how many of its left and upper neighbours were skipped */
	lb_bit_model intra[3];   /* by how many of them are intra */
	lb_bit_model split;      /* a vector for each block rather than one for the macroblock */
	lb_signed_models vector[2];
	lb_bit_model coded[2][3]; /* a block's residual, by set and how many of its left and upper neighbours have one */
	lb_signed_models step;
	lb_bit_model probable_mode; /* an intra block takes the direction its neighbours suggest */
	lb_bit_model mode[7];       /* or names one of the other eight, as a three-level tree */

	/* Landmarks. */
	lb_bit_model layout;
	lb_bit_model faces[6];
	lb_bit_model points[6];
	lb_signed_models first[2];
	lb_signed_models along[2];
	lb_bit_model face_moved;
	lb_signed_models shift[2];
	lb_signed_models residual[5][2];
} lb_wire_models;

void lb_wire_models_init(lb_wire_models* m);

/* The picture as the wire divides it: 8x8 blocks, which carry residuals, quantiser steps and vectors, four to a 16x16
   macroblock in Z order, which carries how they are predicted. A picture that is not a whole number of macroblocks
   ends in partial ones, holding only the blocks it reaches. */
typedef struct lb_block_grid
{
	int32_t width;
	int32_t height;
	int32_t cols; /* in blocks */
	int32_t rows;
	int32_t mb_cols;
	int32_t mb_rows;
} lb_block_grid;

static inline lb_block_grid lb_grid_make(int32_t width, int32_t height)
{
	lb_block_grid g;
	g.width = width;
	g.height = height;
	g.cols = (width + LB_BLOCK - 1) / LB_BLOCK;
	g.rows = (height + LB_BLOCK - 1) / LB_BLOCK;
	g.mb_cols = (g.cols + 1) / 2;
	g.mb_rows = (g.rows + 1) / 2;
	return g;
}

static inline int32_t lb_grid_blocks(const lb_block_grid* g)
{
	return g->cols * g->rows;
}

static inline int32_t lb_grid_macroblocks(const lb_block_grid* g)
{
	return g->mb_cols * g->mb_rows;
}

static inline int32_t lb_grid_mb(const lb_block_grid* g, int32_t mx, int32_t my)
{
	return my * g->mb_cols + mx;
}

/* The block at (bx, by), or -1 off the picture. */
static inline int32_t lb_grid_at(const lb_block_grid* g, int32_t bx, int32_t by)
{
	return bx >= 0 && by >= 0 && bx < g->cols && by < g->rows ? by * g->cols + bx : -1;
}

/* Block which, in Z order, of macroblock (mx, my), or -1 where the picture ends first. */
static inline int32_t lb_grid_part(const lb_block_grid* g, int32_t mx, int32_t my, int32_t which)
{
	return lb_grid_at(g, 2 * mx + (which & 1), 2 * my + (which >> 1));
}

/* What a packet has done so far, in the order it is decoded: what vectors are predicted from, what contexts read and,
   once the packet's records are all in, what the loop filter reads. Both ends fill it identically. */
typedef struct lb_packet_state
{
	uint8_t* macroblocks; /* each macroblock: untouched, skip, inter or intra */
	uint8_t* moving;      /* each block: carries a vector, which may be zero */
	lb_point* vectors;
	uint8_t* modes; /* each block's intra direction, DC for a block without one */
	uint8_t* coded; /* each block: carries a residual */
	lb_point last_vector;
	int32_t macroblock_count;
	int32_t block_count;
} lb_packet_state;

/* Arrays for the grid from the arena, reset; false when it refused. */
bool lb_state_alloc(lb_packet_state* s, const lb_block_grid* g, dd_arena* arena);
void lb_state_reset(lb_packet_state* s);
/* Forgets what was tried on one macroblock. */
void lb_state_clear(lb_packet_state* s, const lb_block_grid* g, int32_t mx, int32_t my);

/* A plane over arena memory, never resized or freed alone; false when the arena refused. */
bool lb_arena_plane(lb_plane* out, int32_t width, int32_t height, dd_arena* arena);

/* The reference sampled at every half-pixel position by H.264's six-tap filter, (1, -5, 20, 20, -5, 1) / 32, which
   keeps detail a two-tap average would smear: a block that follows a head for many packets is resampled each time, and
   an average blurs a little more every time. Plane hy * 2 + hx holds the samples half a pixel right of and below each
   pixel by those flags; plane 0 is the reference itself. Built once per packet over the picture both ends hold, edges
   repeated. */
typedef struct lb_half_pel
{
	const lb_plane* planes[4];
	lb_plane filtered[3];
} lb_half_pel;

bool lb_half_pel_build(lb_half_pel* h, const lb_plane* reference, dd_arena* arena);

/* A block of an image, the edge repeated where the block overhangs it; and its inverse, clipped. */
void lb_read_block(const lb_plane* image, int32_t block_x, int32_t block_y, uint8_t* out);
void lb_write_block(lb_plane* image, int32_t block_x, int32_t block_y, const uint8_t* in);
double lb_squared_error(const uint8_t* a, const uint8_t* b);

/* A block of the reference displaced by a vector in quarter pixels, the edge repeated beyond it; and the sum of
   absolute differences between a block of the source and that prediction. */
void lb_predict_motion(const lb_half_pel* reference, int32_t block_x, int32_t block_y, lb_point vector, uint8_t* out);
int32_t lb_motion_error(const lb_half_pel* reference, int32_t block_x, int32_t block_y, lb_point vector,
                        const uint8_t* source);

/* The one reconstruction both ends run: the predictor plus the dequantised residual, rounded and clamped. */
void lb_reconstruct_block(const uint8_t* predictor, const int16_t* levels, int32_t step, uint8_t* out);

typedef struct lb_residual
{
	int16_t levels[LB_BLOCK_AREA]; /* natural order */
	bool coded;
	double distortion; /* squared error left, which the orthonormal DCT makes the pixels' */
	double bits;
} lb_residual;

void lb_transform_residual(const uint8_t* source, const uint8_t* predictor, float* coefficients);

/* Dead-zone quantisation, then, when lambda is not zero, every level of one or two from the highest frequency down is
   lowered by one if the bits that saves are worth more than the error it adds. bits is what the levels left cost. */
void lb_quantise(const float* coefficients, int32_t step, float rounding, double lambda, const lb_wire_models* models,
                 int32_t set, lb_residual* out);
void lb_encode_residual(lb_range_encoder* out, lb_wire_models* models, int32_t set, const int16_t* levels);
bool lb_decode_residual(lb_range_decoder* in, lb_wire_models* models, int32_t set, int16_t* levels);

/* A block's residual flag is coded against how many of its left and upper neighbours carry one this packet. */
int32_t lb_coded_context(const lb_block_grid* g, const lb_packet_state* s, int32_t bx, int32_t by);
/* How many of a macroblock's left and upper neighbours this packet coded as mode. */
int32_t lb_neighbour_count(const lb_block_grid* g, const lb_packet_state* s, int32_t mx, int32_t my, uint8_t mode);

typedef struct lb_intra_macroblock
{
	uint8_t modes[4];
	bool coded[4];
	int16_t levels[4][LB_BLOCK_AREA];
	uint8_t pictures[4][LB_BLOCK_AREA]; /* each block as reconstructed */
	double distortion;
	double bits; /* directions, flags and residuals, not the step */
} lb_intra_macroblock;

/* Chooses an intra macroblock block by block in Z order: each block's direction by distortion plus lambda times bits,
   predicted from the picture as the blocks before it left it. Writes each block into picture and state as it goes.
   trim lets the quantiser trade small levels for bits; a keyframe keeps every level. out is overwritten whole. */
void lb_choose_intra(const lb_plane* source, lb_plane* picture, const lb_block_grid* g, lb_packet_state* state,
                     int32_t mx, int32_t my, int32_t step, double lambda, bool trim, const lb_wire_models* models,
                     lb_intra_macroblock* out);
void lb_encode_intra(lb_range_encoder* out, lb_wire_models* models, const lb_block_grid* g,
                     const lb_packet_state* state, int32_t mx, int32_t my, const lb_intra_macroblock* choice,
                     int32_t step, bool keyframe, int32_t* previous_step, uint8_t* steps);
bool lb_decode_intra(lb_range_decoder* in, lb_wire_models* models, const lb_block_grid* g, lb_packet_state* state,
                     lb_plane* picture, int32_t mx, int32_t my, bool keyframe, int32_t* previous_step, uint8_t* steps);

/* A macroblock's importance and the quantiser step it selects. */
typedef struct lb_block_weight
{
	int32_t step;
	double importance;
} lb_block_weight;

/* One weight a macroblock, from the arena; null when it refused. */
lb_block_weight* lb_weigh_macroblocks(const lb_plane* importance, const lb_block_grid* g, int32_t quality,
                                      dd_arena* arena);

/* A keyframe's picture: every macroblock intra at its own step, then the loop filter over every edge. picture and
   steps (one per block) are sized and filled here. */
bool lb_encode_keyframe(lb_range_encoder* out, lb_wire_models* models, const lb_plane* source, const lb_block_grid* g,
                        const lb_block_weight* weights, lb_plane* picture, lb_bytes* steps, dd_arena* arena);
bool lb_decode_keyframe(lb_range_decoder* in, lb_wire_models* models, const lb_block_grid* g, lb_plane* picture,
                        lb_bytes* steps, dd_arena* arena);

/* The loop filter, which both ends run once a packet's records are in. */
void lb_loop_filter(lb_plane* picture, const lb_block_grid* g, const lb_packet_state* state, const uint8_t* steps);

#ifdef __cplusplus
}
#endif

#endif

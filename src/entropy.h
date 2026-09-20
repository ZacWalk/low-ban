/* The low-ban entropy coder: an adaptive binary range coder in the style of LZMA's, with Exp-Golomb binarisation for
   integers. Every syntax element of a packet is coded as binary decisions, each against a model of how often that
   decision has gone which way so far, so a decision that almost always goes one way costs a small fraction of a bit.

   Models live with the stream that owns them and adapt across packets; both ends make every decision against the same
   model in the same order, so they stay identical. The coder finishes with four bytes and the decoder has to consume
   exactly what was written, so a truncated or padded packet is detected. */
#ifndef LB_ENTROPY_H
#define LB_ENTROPY_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

/* The probability that the next decision is 0. Two estimates adapt at different speeds and the coder uses their mean:
   the fast one follows a change within a few decisions, the slow one settles on a precise figure for a decision whose
   statistics hold still. lb_bit_model_init sets both to even odds; a zeroed model is not one. */
typedef struct lb_bit_model
{
	uint16_t fast;
	uint16_t slow;
} lb_bit_model;

static inline void lb_bit_model_init(lb_bit_model* m)
{
	m->fast = 32768;
	m->slow = 32768;
}

void lb_bit_models_init(lb_bit_model* m, size_t count);

/* In 1/4096ths, never 0 or 4096. */
static inline uint32_t lb_bit_zero(const lb_bit_model* m)
{
	uint32_t p = ((uint32_t)m->fast + m->slow) >> 5;
	return p < 1 ? 1 : (p > 4095 ? 4095 : p);
}

static inline void lb_bit_update(lb_bit_model* m, int32_t bit)
{
	if (bit == 0)
	{
		m->fast = (uint16_t)(m->fast + ((65536u - m->fast) >> 4));
		m->slow = (uint16_t)(m->slow + ((65536u - m->slow) >> 7));
	}
	else
	{
		m->fast = (uint16_t)(m->fast - (m->fast >> 4));
		m->slow = (uint16_t)(m->slow - (m->slow >> 7));
	}
}

/* The cost in bits of a decision whose probability is p/4096, for every p a model produces. lb_entropy_init fills it
   once, before any thread codes. */
extern float lb_decision_costs[4097];
void lb_entropy_init(void);

/* What coding bit against model would cost, in bits, without coding it. */
static inline double lb_bit_cost(const lb_bit_model* m, int32_t bit)
{
	uint32_t zero = lb_bit_zero(m);
	return (double)lb_decision_costs[bit == 0 ? zero : 4096 - zero];
}

typedef struct lb_range_encoder
{
	uint64_t low;
	uint32_t range;
	uint8_t cache;
	size_t pending;
	size_t shifts;
	bool leading; /* LZMA's first byte is always zero, so it is never written */
	lb_bytes out;
} lb_range_encoder;

void lb_range_encoder_init(lb_range_encoder* e, const dd_allocator* alloc);
void lb_range_encoder_free(lb_range_encoder* e);
void lb_encode_bit(lb_range_encoder* e, lb_bit_model* m, int32_t bit);
/* The low bits bits of value, most significant first, each at even odds. */
void lb_encode_bypass(lb_range_encoder* e, uint32_t value, int32_t bits);
/* The packet's length if it were finished now; exact, not an estimate. */
static inline size_t lb_encoder_size_if_finished(const lb_range_encoder* e)
{
	return e->shifts + 4;
}
/* Flushes; out then holds everything written, and the encoder is spent. False when out's allocator refused. */
bool lb_encoder_finish(lb_range_encoder* e);

typedef struct lb_range_decoder
{
	dd_view_u8 data;
	size_t offset;
	uint32_t range;
	uint32_t code;
	bool overrun;
	bool failed;
} lb_range_decoder;

void lb_range_decoder_init(lb_range_decoder* d, dd_view_u8 data);
int32_t lb_decode_bit(lb_range_decoder* d, lb_bit_model* m);
uint32_t lb_decode_bypass(lb_range_decoder* d, int32_t bits);

/* Marks the input as malformed: a value out of range, a count that cannot be right. */
static inline void lb_decoder_fail(lb_range_decoder* d)
{
	d->failed = true;
}

/* Nothing read past the end and nothing marked malformed so far. */
static inline bool lb_decoder_ok(const lb_range_decoder* d)
{
	return !d->failed && !d->overrun;
}

/* ok, and every byte consumed: what a whole, well formed packet leaves behind. */
static inline bool lb_decoder_finished(const lb_range_decoder* d)
{
	return lb_decoder_ok(d) && d->offset == d->data.len;
}

/* Exp-Golomb: the bit length of value + 1 in unary, each unary decision against its own model (the last one shared by
   every longer length), then the bits below the leading one at even odds. Small values cost a decision or two; any
   24-bit value still fits. */
enum
{
	LB_GOLOMB_MAX_BITS = 24
};

void lb_encode_golomb(lb_range_encoder* out, lb_bit_model* prefix, int32_t prefix_models, uint32_t value);
uint32_t lb_decode_golomb(lb_range_decoder* in, lb_bit_model* prefix, int32_t prefix_models);
double lb_golomb_cost(const lb_bit_model* prefix, int32_t prefix_models, uint32_t value);

/* A signed value: whether it is zero, then its sign at even odds and its magnitude less one. */
typedef struct lb_signed_models
{
	lb_bit_model zero;
	lb_bit_model magnitude[6];
} lb_signed_models;

void lb_signed_models_init(lb_signed_models* m);
void lb_encode_signed(lb_range_encoder* out, lb_signed_models* m, int32_t value);
int32_t lb_decode_signed(lb_range_decoder* in, lb_signed_models* m);
double lb_signed_cost(const lb_signed_models* m, int32_t value);

#ifdef __cplusplus
}
#endif

#endif

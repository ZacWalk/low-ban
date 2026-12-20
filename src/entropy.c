#include "entropy.h"

#include <math.h>

enum
{
	range_top = 1 << 24
};

float lb_decision_costs[4097];

void lb_entropy_init(void)
{
	lb_decision_costs[0] = 24.0f;
	for (int32_t p = 1; p <= 4096; ++p)
	{
		lb_decision_costs[p] = (float)-log2(p / 4096.0);
	}
}

void lb_bit_models_init(lb_bit_model* m, size_t count)
{
	for (size_t i = 0; i < count; ++i)
	{
		lb_bit_model_init(&m[i]);
	}
}

static int32_t floor_log2(uint32_t value)
{
	int32_t bits = 0;
	while (value > 1)
	{
		value >>= 1;
		++bits;
	}
	return bits;
}

void lb_range_encoder_init(lb_range_encoder* e, const dd_allocator* alloc)
{
	e->low = 0;
	e->range = 0xffffffffu;
	e->cache = 0;
	e->pending = 1;
	e->shifts = 0;
	e->leading = true;
	lb_bytes_init(&e->out, alloc);
}

void lb_range_encoder_free(lb_range_encoder* e)
{
	lb_bytes_free(&e->out);
}

static void shift_low(lb_range_encoder* e)
{
	++e->shifts;
	if ((uint32_t)e->low < 0xff000000u || (e->low >> 32) != 0)
	{
		uint8_t carry = (uint8_t)(e->low >> 32);
		uint8_t held = e->cache;
		do
		{
			if (e->leading)
			{
				e->leading = false;
			}
			else
			{
				(void)lb_bytes_push(&e->out, (uint8_t)(held + carry));
			}
			held = 0xff;
		} while (--e->pending != 0);
		e->cache = (uint8_t)(e->low >> 24);
	}
	++e->pending;
	e->low = (e->low & 0x00ffffffu) << 8;
}

void lb_encode_bit(lb_range_encoder* e, lb_bit_model* m, int32_t bit)
{
	uint32_t bound = (e->range >> 12) * lb_bit_zero(m);
	if (bit == 0)
	{
		e->range = bound;
	}
	else
	{
		e->low += bound;
		e->range -= bound;
	}
	lb_bit_update(m, bit);
	while (e->range < (uint32_t)range_top)
	{
		e->range <<= 8;
		shift_low(e);
	}
}

void lb_encode_bypass(lb_range_encoder* e, uint32_t value, int32_t bits)
{
	for (int32_t i = bits - 1; i >= 0; --i)
	{
		e->range >>= 1;
		if (((value >> i) & 1u) != 0)
		{
			e->low += e->range;
		}
		while (e->range < (uint32_t)range_top)
		{
			e->range <<= 8;
			shift_low(e);
		}
	}
}

bool lb_encoder_finish(lb_range_encoder* e)
{
	for (int32_t i = 0; i < 5; ++i)
	{
		shift_low(e);
	}
	return !e->out.failed;
}

static uint8_t next_byte(lb_range_decoder* d)
{
	if (d->offset >= d->data.len)
	{
		d->overrun = true;
		return 0;
	}
	return d->data.p[d->offset++];
}

void lb_range_decoder_init(lb_range_decoder* d, dd_view_u8 data)
{
	d->data = data;
	d->offset = 0;
	d->range = 0xffffffffu;
	d->code = 0;
	d->overrun = false;
	d->failed = false;
	for (int32_t i = 0; i < 4; ++i)
	{
		d->code = d->code << 8 | next_byte(d);
	}
}

int32_t lb_decode_bit(lb_range_decoder* d, lb_bit_model* m)
{
	uint32_t bound = (d->range >> 12) * lb_bit_zero(m);
	int32_t bit = 0;
	if (d->code < bound)
	{
		d->range = bound;
	}
	else
	{
		d->code -= bound;
		d->range -= bound;
		bit = 1;
	}
	lb_bit_update(m, bit);
	while (d->range < (uint32_t)range_top)
	{
		d->range <<= 8;
		d->code = d->code << 8 | next_byte(d);
	}
	return bit;
}

uint32_t lb_decode_bypass(lb_range_decoder* d, int32_t bits)
{
	uint32_t value = 0;
	for (int32_t i = 0; i < bits; ++i)
	{
		d->range >>= 1;
		uint32_t bit = 0;
		if (d->code >= d->range)
		{
			d->code -= d->range;
			bit = 1;
		}
		value = value << 1 | bit;
		while (d->range < (uint32_t)range_top)
		{
			d->range <<= 8;
			d->code = d->code << 8 | next_byte(d);
		}
	}
	return value;
}

void lb_encode_golomb(lb_range_encoder* out, lb_bit_model* prefix, int32_t prefix_models, uint32_t value)
{
	uint32_t shifted = value + 1;
	int32_t length = floor_log2(shifted);
	for (int32_t i = 0; i < length; ++i)
	{
		lb_encode_bit(out, &prefix[lb_min(i, prefix_models - 1)], 1);
	}
	lb_encode_bit(out, &prefix[lb_min(length, prefix_models - 1)], 0);
	if (length > 0)
	{
		lb_encode_bypass(out, shifted, length);
	}
}

uint32_t lb_decode_golomb(lb_range_decoder* in, lb_bit_model* prefix, int32_t prefix_models)
{
	int32_t length = 0;
	while (lb_decode_bit(in, &prefix[lb_min(length, prefix_models - 1)]) == 1)
	{
		if (++length >= LB_GOLOMB_MAX_BITS || !lb_decoder_ok(in))
		{
			lb_decoder_fail(in);
			return 0;
		}
	}
	uint32_t below = length > 0 ? lb_decode_bypass(in, length) : 0;
	return ((UINT32_C(1) << length) | below) - 1;
}

double lb_golomb_cost(const lb_bit_model* prefix, int32_t prefix_models, uint32_t value)
{
	int32_t length = floor_log2(value + 1);
	double bits = length;
	for (int32_t i = 0; i < length; ++i)
	{
		bits += lb_bit_cost(&prefix[lb_min(i, prefix_models - 1)], 1);
	}
	return bits + lb_bit_cost(&prefix[lb_min(length, prefix_models - 1)], 0);
}

void lb_signed_models_init(lb_signed_models* m)
{
	lb_bit_model_init(&m->zero);
	lb_bit_models_init(m->magnitude, 6);
}

void lb_encode_signed(lb_range_encoder* out, lb_signed_models* m, int32_t value)
{
	lb_encode_bit(out, &m->zero, value != 0 ? 1 : 0);
	if (value == 0)
	{
		return;
	}
	lb_encode_bypass(out, value < 0 ? 1u : 0u, 1);
	lb_encode_golomb(out, m->magnitude, 6, (uint32_t)(lb_abs(value) - 1));
}

int32_t lb_decode_signed(lb_range_decoder* in, lb_signed_models* m)
{
	if (lb_decode_bit(in, &m->zero) == 0)
	{
		return 0;
	}
	bool negative = lb_decode_bypass(in, 1) != 0;
	int32_t magnitude = (int32_t)lb_decode_golomb(in, m->magnitude, 6) + 1;
	return negative ? -magnitude : magnitude;
}

double lb_signed_cost(const lb_signed_models* m, int32_t value)
{
	if (value == 0)
	{
		return lb_bit_cost(&m->zero, 0);
	}
	return lb_bit_cost(&m->zero, 1) + 1.0 + lb_golomb_cost(m->magnitude, 6, (uint32_t)(lb_abs(value) - 1));
}

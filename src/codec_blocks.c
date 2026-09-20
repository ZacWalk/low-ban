/* The pictures' blocks: the transform and its tables, motion and intra prediction, residual coding, intra macroblocks,
   keyframes and the loop filter, and the quality metrics. */
#include "codec_internal.h"

#include <string.h>

/* The orthonormal 8x8 DCT basis, and every quantiser's step for every coefficient: coarser for higher spatial
   frequencies, identically at both ends. */
static struct
{
	float basis[LB_BLOCK][LB_BLOCK];      /* by frequency, then position */
	float transposed[LB_BLOCK][LB_BLOCK]; /* by position, then frequency */
	float step[LB_LADDER_STEPS][LB_BLOCK_AREA];
} transform;

/* Low frequencies first, so the coefficients that survive quantisation come early. */
/* clang-format off */
static const uint8_t scan_order[LB_BLOCK_AREA] = {
	 0,  1,  8, 16,  9,  2,  3, 10,
	17, 24, 32, 25, 18, 11,  4,  5,
	12, 19, 26, 33, 40, 48, 41, 34,
	27, 20, 13,  6,  7, 14, 21, 28,
	35, 42, 49, 56, 57, 50, 43, 36,
	29, 22, 15, 23, 30, 37, 44, 51,
	58, 59, 52, 45, 38, 31, 39, 46,
	53, 60, 61, 54, 47, 55, 62, 63};
/* clang-format on */

enum
{
	/* Of an intra block's nine directions, how many the Hadamard ranking passes on to be quantised and costed in
	   full, besides the probable one. More measured no better. */
	intra_candidates = 3
};

/* Dead-zone rounding: a coefficient rounds up only past this fraction of a step, which spends fewer bits on levels
   that barely exceed a boundary. */
static const float intra_rounding = 1.0f / 3.0f;

void lb_codec_init(void)
{
	const double pi = 3.14159265358979323846;
	lb_entropy_init();
	for (int32_t frequency = 0; frequency < LB_BLOCK; ++frequency)
	{
		double scale = sqrt((frequency == 0 ? 1.0 : 2.0) / (double)LB_BLOCK);
		for (int32_t position = 0; position < LB_BLOCK; ++position)
		{
			transform.basis[frequency][position] = (float)(scale * cos(pi * (double)(2 * position + 1) *
			                                                           (double)frequency / (double)(2 * LB_BLOCK)));
			transform.transposed[position][frequency] = transform.basis[frequency][position];
		}
	}
	for (int32_t s = 0; s < LB_LADDER_STEPS; ++s)
	{
		for (int32_t v = 0; v < LB_BLOCK; ++v)
		{
			for (int32_t u = 0; u < LB_BLOCK; ++u)
			{
				transform.step[s][v * LB_BLOCK + u] = lb_quantizer(s) * (1.0f + 0.12f * (float)(u + v));
			}
		}
	}
}

void lb_wire_models_init(lb_wire_models* m)
{
	lb_bit_models_init(&m->significant[0][0], 2 * 64);
	lb_bit_models_init(&m->last[0][0], 2 * 64);
	lb_bit_models_init(&m->greater_one[0][0], 4 * 5);
	lb_bit_models_init(&m->remainder[0][0], 4 * 8);
	lb_bit_model_init(&m->records);
	lb_bit_models_init(m->updated, 6);
	lb_bit_models_init(m->skip, 3);
	lb_bit_models_init(m->intra, 3);
	lb_bit_model_init(&m->split);
	lb_signed_models_init(&m->vector[0]);
	lb_signed_models_init(&m->vector[1]);
	lb_bit_models_init(&m->coded[0][0], 2 * 3);
	lb_signed_models_init(&m->step);
	lb_bit_model_init(&m->probable_mode);
	lb_bit_models_init(m->mode, 7);
	lb_bit_model_init(&m->layout);
	lb_bit_models_init(m->faces, 6);
	lb_bit_models_init(m->points, 6);
	for (int32_t axis = 0; axis < 2; ++axis)
	{
		lb_signed_models_init(&m->first[axis]);
		lb_signed_models_init(&m->along[axis]);
		lb_signed_models_init(&m->shift[axis]);
		for (int32_t i = 0; i < 5; ++i)
		{
			lb_signed_models_init(&m->residual[i][axis]);
		}
	}
	lb_bit_model_init(&m->face_moved);
}

/* out[i] = the sum over k of weights[k] * rows[k][i], for a row of eight, accumulated in k order. Every pass of both
   transforms is eight of these; the decoder runs the same inverse, so the two ends round identically. */
static void combine_rows(const float* weights, const float* rows, float* out)
{
	for (int32_t i = 0; i < LB_BLOCK; ++i)
	{
		out[i] = 0.0f;
	}
	for (int32_t k = 0; k < LB_BLOCK; ++k)
	{
		float weight = weights[k];
		for (int32_t i = 0; i < LB_BLOCK; ++i)
		{
			out[i] = out[i] + weight * rows[k * LB_BLOCK + i];
		}
	}
}

static void forward_dct(const float* samples, float* coefficients)
{
	float horizontal[LB_BLOCK_AREA];
	for (int32_t y = 0; y < LB_BLOCK; ++y)
	{
		combine_rows(samples + y * LB_BLOCK, &transform.transposed[0][0], horizontal + y * LB_BLOCK);
	}
	for (int32_t v = 0; v < LB_BLOCK; ++v)
	{
		combine_rows(transform.basis[v], horizontal, coefficients + v * LB_BLOCK);
	}
}

static void inverse_dct(const float* coefficients, float* samples)
{
	float vertical[LB_BLOCK_AREA];
	for (int32_t y = 0; y < LB_BLOCK; ++y)
	{
		combine_rows(transform.transposed[y], coefficients, vertical + y * LB_BLOCK);
	}
	for (int32_t y = 0; y < LB_BLOCK; ++y)
	{
		combine_rows(vertical + y * LB_BLOCK, &transform.basis[0][0], samples + y * LB_BLOCK);
	}
}

void lb_read_block(const lb_plane* image, int32_t block_x, int32_t block_y, uint8_t* out)
{
	for (int32_t y = 0; y < LB_BLOCK; ++y)
	{
		const uint8_t* row = lb_plane_row(image, lb_min(block_y + y, image->height - 1));
		for (int32_t x = 0; x < LB_BLOCK; ++x)
		{
			out[y * LB_BLOCK + x] = row[lb_min(block_x + x, image->width - 1)];
		}
	}
}

void lb_write_block(lb_plane* image, int32_t block_x, int32_t block_y, const uint8_t* in)
{
	for (int32_t y = 0; y < LB_BLOCK && block_y + y < image->height; ++y)
	{
		uint8_t* row = lb_plane_row(image, block_y + y);
		for (int32_t x = 0; x < LB_BLOCK && block_x + x < image->width; ++x)
		{
			row[block_x + x] = in[y * LB_BLOCK + x];
		}
	}
}

double lb_squared_error(const uint8_t* a, const uint8_t* b)
{
	int32_t total = 0;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		int32_t d = a[i] - b[i];
		total += d * d;
	}
	return (double)total;
}

static int32_t absolute_error(const uint8_t* a, const uint8_t* b)
{
	int32_t total = 0;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		total += lb_abs(a[i] - b[i]);
	}
	return total;
}

bool lb_arena_plane(lb_plane* out, int32_t width, int32_t height, dd_arena* arena)
{
	size_t size = (size_t)width * (size_t)height;
	out->pixels = (uint8_t*)dd_arena_alloc_uninit(arena, size, 8);
	out->width = width;
	out->height = height;
	out->cap = size;
	out->alloc = NULL;
	return out->pixels != NULL;
}

static int32_t six_tap(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e, int32_t f)
{
	return a - 5 * b + 20 * c + 20 * d - 5 * e + f;
}

bool lb_half_pel_build(lb_half_pel* h, const lb_plane* reference, dd_arena* arena)
{
	int32_t width = reference->width;
	int32_t height = reference->height;
	h->planes[0] = reference;
	for (int32_t p = 0; p < 3; ++p)
	{
		if (!lb_arena_plane(&h->filtered[p], width, height, arena))
		{
			return false;
		}
		h->planes[p + 1] = &h->filtered[p];
	}

	/* Unrounded horizontal sums, which the diagonal plane filters again vertically. */
	int32_t* across = (int32_t*)dd_arena_array(arena, (size_t)width * (size_t)height, sizeof(int32_t),
	                                           _Alignof(int32_t));
	if (across == NULL)
	{
		return false;
	}
	for (int32_t y = 0; y < height; ++y)
	{
		const uint8_t* row = lb_plane_row(reference, y);
		uint8_t* half = lb_plane_row(&h->filtered[0], y);
		for (int32_t x = 0; x < width; ++x)
		{
			int32_t last = width - 1;
			int32_t sum = six_tap(row[lb_clamp(x - 2, 0, last)], row[lb_clamp(x - 1, 0, last)], row[lb_min(x, last)],
			                      row[lb_clamp(x + 1, 0, last)], row[lb_clamp(x + 2, 0, last)],
			                      row[lb_clamp(x + 3, 0, last)]);
			across[(size_t)y * (size_t)width + (size_t)x] = sum;
			half[x] = lb_clamp_u8((sum + 16) >> 5);
		}
	}
	for (int32_t y = 0; y < height; ++y)
	{
		int32_t r[6];
		for (int32_t k = 0; k < 6; ++k)
		{
			r[k] = lb_clamp(y + k - 2, 0, height - 1);
		}
		uint8_t* vertical = lb_plane_row(&h->filtered[1], y);
		uint8_t* diagonal = lb_plane_row(&h->filtered[2], y);
		for (int32_t x = 0; x < width; ++x)
		{
			vertical[x] = lb_clamp_u8((six_tap(lb_plane_at(reference, x, r[0]), lb_plane_at(reference, x, r[1]),
			                                   lb_plane_at(reference, x, r[2]), lb_plane_at(reference, x, r[3]),
			                                   lb_plane_at(reference, x, r[4]), lb_plane_at(reference, x, r[5])) +
			                           16) >>
			                          5);
			int32_t s[6];
			for (int32_t k = 0; k < 6; ++k)
			{
				s[k] = across[(size_t)r[k] * (size_t)width + (size_t)x];
			}
			diagonal[x] = lb_clamp_u8((six_tap(s[0], s[1], s[2], s[3], s[4], s[5]) + 512) >> 10);
		}
	}
	return true;
}

/* A quarter-pixel sample is the rounded mean of two samples of the half-pixel planes, the second a pixel to the right
   or below where that one is nearer: H.264's luma interpolation. A position on the half-pixel lattice names its one
   sample twice. */
typedef struct quarter_tap
{
	int32_t plane;
	int32_t dx;
	int32_t dy;
} quarter_tap;

/* By the vector's quarter-pixel fraction, vertical then horizontal. */
/* clang-format off */
static const quarter_tap quarter_samples[4][4][2] = {
	{{{0, 0, 0}, {0, 0, 0}}, {{0, 0, 0}, {1, 0, 0}}, {{1, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {1, 0, 0}}},
	{{{0, 0, 0}, {2, 0, 0}}, {{1, 0, 0}, {2, 0, 0}}, {{1, 0, 0}, {3, 0, 0}}, {{1, 0, 0}, {2, 1, 0}}},
	{{{2, 0, 0}, {2, 0, 0}}, {{2, 0, 0}, {3, 0, 0}}, {{3, 0, 0}, {3, 0, 0}}, {{3, 0, 0}, {2, 1, 0}}},
	{{{0, 0, 1}, {2, 0, 0}}, {{2, 0, 0}, {1, 0, 1}}, {{3, 0, 0}, {1, 0, 1}}, {{2, 1, 0}, {1, 0, 1}}}};
/* clang-format on */

void lb_predict_motion(const lb_half_pel* reference, int32_t block_x, int32_t block_y, lb_point vector, uint8_t* out)
{
	int32_t fraction_x = vector.x & 3;
	int32_t fraction_y = vector.y & 3;
	const quarter_tap* taps = quarter_samples[fraction_y][fraction_x];
	const lb_plane* first = reference->planes[taps[0].plane];
	const lb_plane* second = reference->planes[taps[1].plane];
	int32_t left = block_x + (vector.x - fraction_x) / 4;
	int32_t top = block_y + (vector.y - fraction_y) / 4;

	/* Every sample inside the picture: no edge to repeat. */
	if (left >= 0 && top >= 0 && left + LB_BLOCK < first->width && top + LB_BLOCK < first->height)
	{
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			const uint8_t* a = lb_plane_row(first, top + y + taps[0].dy) + left + taps[0].dx;
			const uint8_t* b = lb_plane_row(second, top + y + taps[1].dy) + left + taps[1].dx;
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				out[y * LB_BLOCK + x] = (uint8_t)((a[x] + b[x] + 1) >> 1);
			}
		}
		return;
	}

	int32_t last_x = first->width - 1;
	int32_t last_y = first->height - 1;
	for (int32_t y = 0; y < LB_BLOCK; ++y)
	{
		const uint8_t* a = lb_plane_row(first, lb_clamp(top + y + taps[0].dy, 0, last_y));
		const uint8_t* b = lb_plane_row(second, lb_clamp(top + y + taps[1].dy, 0, last_y));
		for (int32_t x = 0; x < LB_BLOCK; ++x)
		{
			out[y * LB_BLOCK + x] = (uint8_t)((a[lb_clamp(left + x + taps[0].dx, 0, last_x)] +
			                                   b[lb_clamp(left + x + taps[1].dx, 0, last_x)] + 1) >>
			                                  1);
		}
	}
}

int32_t lb_motion_error(const lb_half_pel* reference, int32_t block_x, int32_t block_y, lb_point vector,
                        const uint8_t* source)
{
	uint8_t window[LB_BLOCK_AREA];
	lb_predict_motion(reference, block_x, block_y, vector, window);
	return absolute_error(source, window);
}

bool lb_state_alloc(lb_packet_state* s, const lb_block_grid* g, dd_arena* arena)
{
	size_t macroblocks = (size_t)lb_grid_macroblocks(g);
	size_t blocks = (size_t)lb_grid_blocks(g);
	s->macroblock_count = lb_grid_macroblocks(g);
	s->block_count = lb_grid_blocks(g);
	s->macroblocks = (uint8_t*)dd_arena_alloc(arena, macroblocks, 1);
	s->moving = (uint8_t*)dd_arena_alloc(arena, blocks, 1);
	s->vectors = (lb_point*)dd_arena_array(arena, blocks, sizeof(lb_point), _Alignof(lb_point));
	s->modes = (uint8_t*)dd_arena_alloc(arena, blocks, 1);
	s->coded = (uint8_t*)dd_arena_alloc(arena, blocks, 1);
	if (s->macroblocks == NULL || s->moving == NULL || s->vectors == NULL || s->modes == NULL || s->coded == NULL)
	{
		return false;
	}
	lb_state_reset(s);
	return true;
}

void lb_state_reset(lb_packet_state* s)
{
	size_t blocks = (size_t)s->block_count;
	memset(s->macroblocks, LB_MB_UNTOUCHED, (size_t)s->macroblock_count);
	memset(s->moving, 0, blocks);
	memset(s->vectors, 0, blocks * sizeof(lb_point));
	memset(s->modes, LB_MODE_DC, blocks);
	memset(s->coded, 0, blocks);
	s->last_vector.x = 0;
	s->last_vector.y = 0;
}

void lb_state_clear(lb_packet_state* s, const lb_block_grid* g, int32_t mx, int32_t my)
{
	s->macroblocks[lb_grid_mb(g, mx, my)] = LB_MB_UNTOUCHED;
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(g, mx, my, which);
		if (index < 0)
		{
			continue;
		}
		s->moving[index] = 0;
		s->vectors[index].x = 0;
		s->vectors[index].y = 0;
		s->modes[index] = LB_MODE_DC;
		s->coded[index] = 0;
	}
}

void lb_reconstruct_block(const uint8_t* predictor, const int16_t* levels, int32_t step, uint8_t* out)
{
	const float* steps = transform.step[step];
	float coefficients[LB_BLOCK_AREA];
	bool any = false;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		coefficients[i] = (float)levels[i] * steps[i];
		any = any || levels[i] != 0;
	}
	if (!any)
	{
		memcpy(out, predictor, LB_BLOCK_AREA);
		return;
	}
	float samples[LB_BLOCK_AREA];
	inverse_dct(coefficients, samples);
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		out[i] = lb_clamp_u8(predictor[i] + (int32_t)roundf(samples[i]));
	}
}

void lb_transform_residual(const uint8_t* source, const uint8_t* predictor, float* coefficients)
{
	float samples[LB_BLOCK_AREA];
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		samples[i] = (float)source[i] - (float)predictor[i];
	}
	forward_dct(samples, coefficients);
}

/* What coding these levels costs against the models as they stand. */
static double residual_bits(const lb_wire_models* models, int32_t set, const int16_t* levels)
{
	int32_t last = -1;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		if (levels[scan_order[i]] != 0)
		{
			last = i;
		}
	}
	if (last < 0)
	{
		return 0.0;
	}

	double bits = 0.0;
	for (int32_t i = 0; i <= last && i < LB_BLOCK_AREA - 1; ++i)
	{
		int32_t nonzero = levels[scan_order[i]] != 0 ? 1 : 0;
		bits += lb_bit_cost(&models->significant[set][i], nonzero);
		if (nonzero != 0)
		{
			bits += lb_bit_cost(&models->last[set][i], i == last ? 1 : 0);
		}
	}
	int32_t ones = 0;
	int32_t greater = 0;
	for (int32_t i = last; i >= 0; --i)
	{
		int32_t magnitude = lb_abs(levels[scan_order[i]]);
		if (magnitude == 0)
		{
			continue;
		}
		int32_t level_class = set * 2 + (i == 0 ? 1 : 0);
		int32_t context = greater != 0 ? 0 : lb_min(4, 1 + ones);
		bits += 1.0 + lb_bit_cost(&models->greater_one[level_class][context], magnitude > 1 ? 1 : 0);
		if (magnitude > 1)
		{
			bits += lb_golomb_cost(models->remainder[level_class], 8, (uint32_t)(magnitude - 2));
			++greater;
		}
		else
		{
			++ones;
		}
	}
	return bits;
}

void lb_encode_residual(lb_range_encoder* out, lb_wire_models* models, int32_t set, const int16_t* levels)
{
	int32_t last = -1;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		if (levels[scan_order[i]] != 0)
		{
			last = i;
		}
	}
	for (int32_t i = 0; i <= last && i < LB_BLOCK_AREA - 1; ++i)
	{
		int32_t nonzero = levels[scan_order[i]] != 0 ? 1 : 0;
		lb_encode_bit(out, &models->significant[set][i], nonzero);
		if (nonzero != 0)
		{
			lb_encode_bit(out, &models->last[set][i], i == last ? 1 : 0);
		}
	}
	int32_t ones = 0;
	int32_t greater = 0;
	for (int32_t i = last; i >= 0; --i)
	{
		int32_t level = levels[scan_order[i]];
		if (level == 0)
		{
			continue;
		}
		int32_t magnitude = lb_abs(level);
		int32_t level_class = set * 2 + (i == 0 ? 1 : 0);
		int32_t context = greater != 0 ? 0 : lb_min(4, 1 + ones);
		lb_encode_bit(out, &models->greater_one[level_class][context], magnitude > 1 ? 1 : 0);
		if (magnitude > 1)
		{
			lb_encode_golomb(out, models->remainder[level_class], 8, (uint32_t)(magnitude - 2));
			++greater;
		}
		else
		{
			++ones;
		}
		lb_encode_bypass(out, level < 0 ? 1u : 0u, 1);
	}
}

/* The significance map ends at the last coefficient that is not zero, so a block with a residual always has one; the
   final scan position is significant by implication. */
bool lb_decode_residual(lb_range_decoder* in, lb_wire_models* models, int32_t set, int16_t* levels)
{
	bool significant[LB_BLOCK_AREA] = {false};
	int32_t last = LB_BLOCK_AREA - 1;
	for (int32_t i = 0; i < LB_BLOCK_AREA - 1; ++i)
	{
		if (lb_decode_bit(in, &models->significant[set][i]) != 0)
		{
			significant[i] = true;
			if (lb_decode_bit(in, &models->last[set][i]) != 0)
			{
				last = i;
				break;
			}
		}
		if (!lb_decoder_ok(in))
		{
			return false;
		}
	}
	if (last == LB_BLOCK_AREA - 1)
	{
		significant[last] = true;
	}

	int32_t ones = 0;
	int32_t greater = 0;
	for (int32_t i = last; i >= 0 && lb_decoder_ok(in); --i)
	{
		if (!significant[i])
		{
			continue;
		}
		int32_t level_class = set * 2 + (i == 0 ? 1 : 0);
		int32_t context = greater != 0 ? 0 : lb_min(4, 1 + ones);
		uint32_t magnitude = 1;
		if (lb_decode_bit(in, &models->greater_one[level_class][context]) != 0)
		{
			magnitude = 2 + lb_decode_golomb(in, models->remainder[level_class], 8);
			++greater;
		}
		else
		{
			++ones;
		}
		if (magnitude > 32767)
		{
			lb_decoder_fail(in);
			return false;
		}
		bool negative = lb_decode_bypass(in, 1) != 0;
		levels[scan_order[i]] = (int16_t)(negative ? -(int32_t)magnitude : (int32_t)magnitude);
	}
	return lb_decoder_ok(in);
}

void lb_quantise(const float* coefficients, int32_t step, float rounding, double lambda, const lb_wire_models* models,
                 int32_t set, lb_residual* out)
{
	const float* steps = transform.step[step];
	out->distortion = 0.0;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		/* Truncation is the floor of a value that is never negative, without a library call. */
		int32_t magnitude = (int32_t)(fabsf(coefficients[i]) / steps[i] + rounding);
		int32_t level = lb_min(magnitude, 32767);
		out->levels[i] = (int16_t)(coefficients[i] < 0.0f ? -level : level);
		double error = (double)coefficients[i] - (double)out->levels[i] * (double)steps[i];
		out->distortion += error * error;
	}

	double bits = residual_bits(models, set, out->levels);
	if (lambda > 0.0)
	{
		for (int32_t i = LB_BLOCK_AREA - 1; i >= 0; --i)
		{
			int32_t position = scan_order[i];
			int32_t level = out->levels[position];
			if (level == 0 || lb_abs(level) > 2)
			{
				continue;
			}
			int32_t lowered = level > 0 ? level - 1 : level + 1;
			double before = (double)coefficients[position] - (double)level * (double)steps[position];
			double after = (double)coefficients[position] - (double)lowered * (double)steps[position];
			out->levels[position] = (int16_t)lowered;
			double trial = residual_bits(models, set, out->levels);
			if (after * after - before * before < lambda * (bits - trial))
			{
				out->distortion += after * after - before * before;
				bits = trial;
			}
			else
			{
				out->levels[position] = (int16_t)level;
			}
		}
	}

	out->coded = false;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		if (out->levels[i] != 0)
		{
			out->coded = true;
			break;
		}
	}
	out->bits = out->coded ? bits : 0.0;
}

/* The samples an intra block is predicted from, smoothed by [1, 2, 1] as H.264's 8x8 intra prediction smooths them:
   sixteen above - the eight past the block's right edge repeating the eighth where the block above right is not
   decoded yet - eight to the left, and the corner, which both arrays hold at index 0. */
typedef struct intra_references
{
	bool top;
	bool left;
	int32_t above[17];
	int32_t beside[9];
} intra_references;

/* A block's neighbours are decoded before it unless they lie to the right of it in its own macroblock row: the block
   above right of a macroblock's fourth block is the next macroblock's first. */
static void gather_references(const lb_plane* picture, const lb_block_grid* g, int32_t bx, int32_t by,
                              intra_references* r)
{
	memset(r, 0, sizeof(*r));
	r->top = by > 0;
	r->left = bx > 0;
	bool corner = r->top && r->left;
	bool top_right = r->top && bx + 1 < g->cols && !((bx & 1) != 0 && (by & 1) != 0);
	int32_t x0 = bx * LB_BLOCK;
	int32_t y0 = by * LB_BLOCK;
	int32_t last_x = picture->width - 1;
	int32_t last_y = picture->height - 1;
	int32_t top[16] = {0};
	int32_t left[8] = {0};
	int32_t top_left = 0;
	if (r->top)
	{
		const uint8_t* row = lb_plane_row(picture, y0 - 1);
		for (int32_t x = 0; x < 16; ++x)
		{
			top[x] = x < LB_BLOCK || top_right ? row[lb_min(x0 + x, last_x)] : top[LB_BLOCK - 1];
		}
	}
	if (r->left)
	{
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			left[y] = lb_plane_at(picture, x0 - 1, lb_min(y0 + y, last_y));
		}
	}
	if (corner)
	{
		top_left = lb_plane_at(picture, x0 - 1, y0 - 1);
	}

	if (r->top)
	{
		r->above[1] = corner ? (top_left + 2 * top[0] + top[1] + 2) >> 2 : (3 * top[0] + top[1] + 2) >> 2;
		for (int32_t x = 1; x < 15; ++x)
		{
			r->above[1 + x] = (top[x - 1] + 2 * top[x] + top[x + 1] + 2) >> 2;
		}
		r->above[16] = (top[14] + 3 * top[15] + 2) >> 2;
	}
	if (r->left)
	{
		r->beside[1] = corner ? (top_left + 2 * left[0] + left[1] + 2) >> 2 : (3 * left[0] + left[1] + 2) >> 2;
		for (int32_t y = 1; y < 7; ++y)
		{
			r->beside[1 + y] = (left[y - 1] + 2 * left[y] + left[y + 1] + 2) >> 2;
		}
		r->beside[8] = (left[6] + 3 * left[7] + 2) >> 2;
	}
	if (corner)
	{
		r->above[0] = (top[0] + 2 * top_left + left[0] + 2) >> 2;
		r->beside[0] = r->above[0];
	}
}

/* Which directions a block can take: those whose samples exist. */
static bool mode_allowed(bool top, bool left, int32_t mode)
{
	switch (mode)
	{
	case LB_MODE_DC: return true;
	case LB_MODE_VERTICAL:
	case LB_MODE_DOWN_LEFT:
	case LB_MODE_VERTICAL_LEFT: return top;
	case LB_MODE_HORIZONTAL:
	case LB_MODE_HORIZONTAL_UP: return left;
	default: return top && left;
	}
}

/* The smoothed sample i along the top, -1 the corner; and j down the left. */
static int32_t ta(const intra_references* r, int32_t i)
{
	return r->above[i + 1];
}

static int32_t la(const intra_references* r, int32_t j)
{
	return r->beside[j + 1];
}

/* H.264's 8x8 intra prediction along one of its nine directions, each direction its own loop. */
static void predict_intra(const intra_references* r, int32_t mode, uint8_t* out)
{
	switch (mode)
	{
	case LB_MODE_VERTICAL:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				out[y * LB_BLOCK + x] = (uint8_t)ta(r, x);
			}
		}
		return;
	case LB_MODE_HORIZONTAL:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				out[y * LB_BLOCK + x] = (uint8_t)la(r, y);
			}
		}
		return;
	case LB_MODE_DOWN_LEFT:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t v = x == 7 && y == 7 ? (ta(r, 14) + 3 * ta(r, 15) + 2) >> 2
				                             : (ta(r, x + y) + 2 * ta(r, x + y + 1) + ta(r, x + y + 2) + 2) >> 2;
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	case LB_MODE_DOWN_RIGHT:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t v;
				if (x > y)
				{
					v = (ta(r, x - y - 2) + 2 * ta(r, x - y - 1) + ta(r, x - y) + 2) >> 2;
				}
				else if (x < y)
				{
					v = (la(r, y - x - 2) + 2 * la(r, y - x - 1) + la(r, y - x) + 2) >> 2;
				}
				else
				{
					v = (ta(r, 0) + 2 * ta(r, -1) + la(r, 0) + 2) >> 2;
				}
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	case LB_MODE_VERTICAL_RIGHT:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t z = 2 * x - y;
				int32_t i = x - (y >> 1);
				int32_t v;
				if (z >= 0 && (z & 1) == 0)
				{
					v = (ta(r, i - 1) + ta(r, i) + 1) >> 1;
				}
				else if (z >= 0)
				{
					v = (ta(r, i - 2) + 2 * ta(r, i - 1) + ta(r, i) + 2) >> 2;
				}
				else if (z == -1)
				{
					v = (la(r, 0) + 2 * la(r, -1) + ta(r, 0) + 2) >> 2;
				}
				else
				{
					v = (la(r, y - 2 * x - 1) + 2 * la(r, y - 2 * x - 2) + la(r, y - 2 * x - 3) + 2) >> 2;
				}
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	case LB_MODE_HORIZONTAL_DOWN:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t z = 2 * y - x;
				int32_t j = y - (x >> 1);
				int32_t v;
				if (z >= 0 && (z & 1) == 0)
				{
					v = (la(r, j - 1) + la(r, j) + 1) >> 1;
				}
				else if (z >= 0)
				{
					v = (la(r, j - 2) + 2 * la(r, j - 1) + la(r, j) + 2) >> 2;
				}
				else if (z == -1)
				{
					v = (la(r, 0) + 2 * la(r, -1) + ta(r, 0) + 2) >> 2;
				}
				else
				{
					v = (ta(r, x - 2 * y - 1) + 2 * ta(r, x - 2 * y - 2) + ta(r, x - 2 * y - 3) + 2) >> 2;
				}
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	case LB_MODE_VERTICAL_LEFT:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t i = x + (y >> 1);
				int32_t v = (y & 1) == 0 ? (ta(r, i) + ta(r, i + 1) + 1) >> 1
				                         : (ta(r, i) + 2 * ta(r, i + 1) + ta(r, i + 2) + 2) >> 2;
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	case LB_MODE_HORIZONTAL_UP:
		for (int32_t y = 0; y < LB_BLOCK; ++y)
		{
			for (int32_t x = 0; x < LB_BLOCK; ++x)
			{
				int32_t z = x + 2 * y;
				int32_t j = y + (x >> 1);
				int32_t v;
				if (z > 13)
				{
					v = la(r, 7);
				}
				else if (z == 13)
				{
					v = (la(r, 6) + 3 * la(r, 7) + 2) >> 2;
				}
				else if ((z & 1) == 0)
				{
					v = (la(r, j) + la(r, j + 1) + 1) >> 1;
				}
				else
				{
					v = (la(r, j) + 2 * la(r, j + 1) + la(r, j + 2) + 2) >> 2;
				}
				out[y * LB_BLOCK + x] = (uint8_t)v;
			}
		}
		return;
	default:
	{
		int32_t sum = 0;
		for (int32_t i = 0; i < LB_BLOCK; ++i)
		{
			sum += (r->top ? ta(r, i) : 0) + (r->left ? la(r, i) : 0);
		}
		int32_t dc = 128;
		if (r->top && r->left)
		{
			dc = (sum + 8) >> 4;
		}
		else if (r->top || r->left)
		{
			dc = (sum + 4) >> 3;
		}
		memset(out, dc, LB_BLOCK_AREA);
		return;
	}
	}
}

/* The direction an intra block most probably takes: the lesser of its left and upper neighbours', counting DC for a
   neighbour that is not intra, and DC outright at the picture's edge. */
static int32_t probable_mode(const lb_block_grid* g, const lb_packet_state* s, int32_t bx, int32_t by)
{
	if (bx == 0 || by == 0)
	{
		return LB_MODE_DC;
	}
	return lb_min(s->modes[lb_grid_at(g, bx - 1, by)], s->modes[lb_grid_at(g, bx, by - 1)]);
}

/* A direction is the probable one, or names one of the eight others in three decisions. */
static void encode_mode(lb_range_encoder* out, lb_wire_models* models, int32_t mode, int32_t probable)
{
	lb_encode_bit(out, &models->probable_mode, mode == probable ? 1 : 0);
	if (mode == probable)
	{
		return;
	}
	int32_t rest = mode < probable ? mode : mode - 1;
	int32_t high = rest >> 2;
	int32_t middle = (rest >> 1) & 1;
	lb_encode_bit(out, &models->mode[0], high);
	lb_encode_bit(out, &models->mode[1 + high], middle);
	lb_encode_bit(out, &models->mode[3 + high * 2 + middle], rest & 1);
}

static double mode_bits(const lb_wire_models* models, int32_t mode, int32_t probable)
{
	if (mode == probable)
	{
		return lb_bit_cost(&models->probable_mode, 1);
	}
	int32_t rest = mode < probable ? mode : mode - 1;
	int32_t high = rest >> 2;
	int32_t middle = (rest >> 1) & 1;
	return lb_bit_cost(&models->probable_mode, 0) + lb_bit_cost(&models->mode[0], high) +
	       lb_bit_cost(&models->mode[1 + high], middle) + lb_bit_cost(&models->mode[3 + high * 2 + middle], rest & 1);
}

static int32_t decode_mode(lb_range_decoder* in, lb_wire_models* models, int32_t probable)
{
	if (lb_decode_bit(in, &models->probable_mode) != 0)
	{
		return probable;
	}
	int32_t high = lb_decode_bit(in, &models->mode[0]);
	int32_t middle = lb_decode_bit(in, &models->mode[1 + high]);
	int32_t rest = high * 4 + middle * 2 + lb_decode_bit(in, &models->mode[3 + high * 2 + middle]);
	return rest < probable ? rest : rest + 1;
}

int32_t lb_coded_context(const lb_block_grid* g, const lb_packet_state* s, int32_t bx, int32_t by)
{
	int32_t left = bx > 0 ? s->coded[lb_grid_at(g, bx - 1, by)] : 0;
	int32_t above = by > 0 ? s->coded[lb_grid_at(g, bx, by - 1)] : 0;
	return left + above;
}

int32_t lb_neighbour_count(const lb_block_grid* g, const lb_packet_state* s, int32_t mx, int32_t my, uint8_t mode)
{
	int32_t left = mx > 0 && s->macroblocks[lb_grid_mb(g, mx - 1, my)] == mode ? 1 : 0;
	int32_t above = my > 0 && s->macroblocks[lb_grid_mb(g, mx, my - 1)] == mode ? 1 : 0;
	return left + above;
}

/* The prediction error's 8x8 Walsh-Hadamard transform summed in magnitude, scaled as if the transform were
   orthonormal: a cheap stand-in for what the error would cost to code. */
static double hadamard_error(const uint8_t* source, const uint8_t* predicted)
{
	int32_t d[LB_BLOCK_AREA];
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		d[i] = source[i] - predicted[i];
	}
	/* Three butterfly stages down every column, then along every row. */
	for (int32_t pass = 0; pass < 2; ++pass)
	{
		int32_t apart = pass == 0 ? LB_BLOCK : 1;
		int32_t lane = pass == 0 ? 1 : LB_BLOCK;
		for (int32_t l = 0; l < LB_BLOCK; ++l)
		{
			int32_t* v = d + l * lane;
			for (int32_t span = LB_BLOCK / 2; span >= 1; span /= 2)
			{
				for (int32_t i = 0; i < LB_BLOCK; i += 2 * span)
				{
					for (int32_t j = i; j < i + span; ++j)
					{
						int32_t a = v[j * apart];
						int32_t b = v[(j + span) * apart];
						v[j * apart] = a + b;
						v[(j + span) * apart] = a - b;
					}
				}
			}
		}
	}
	int32_t total = 0;
	for (int32_t i = 0; i < LB_BLOCK_AREA; ++i)
	{
		total += lb_abs(d[i]);
	}
	return (double)total / 8.0;
}

typedef struct ranked
{
	double cost;
	int32_t mode;
} ranked;

static bool ranked_before(const ranked* a, const ranked* b)
{
	return a->cost != b->cost ? a->cost < b->cost : a->mode < b->mode;
}

void lb_choose_intra(const lb_plane* source, lb_plane* picture, const lb_block_grid* g, lb_packet_state* state,
                     int32_t mx, int32_t my, int32_t step, double lambda, bool trim, const lb_wire_models* models,
                     lb_intra_macroblock* out)
{
	double rank_lambda = sqrt(lambda);
	uint8_t samples[LB_BLOCK_AREA];
	float coefficients[LB_BLOCK_AREA];
	memset(out, 0, sizeof(*out));
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(g, mx, my, which);
		if (index < 0)
		{
			continue;
		}
		int32_t bx = 2 * mx + (which & 1);
		int32_t by = 2 * my + (which >> 1);
		lb_read_block(source, bx * LB_BLOCK, by * LB_BLOCK, samples);
		intra_references references;
		gather_references(picture, g, bx, by, &references);
		int32_t probable = probable_mode(g, state, bx, by);
		const lb_bit_model* flag = &models->coded[0][lb_coded_context(g, state, bx, by)];

		/* Every direction is ranked by the Hadamard transform of its prediction error plus what naming it costs. Only
		   the most promising few, and the probable direction, the cheapest to name, are quantised and costed in
		   full. */
		ranked ranking[LB_INTRA_MODES];
		int32_t ranked_count = 0;
		uint8_t predictions[LB_INTRA_MODES][LB_BLOCK_AREA];
		for (int32_t mode = 0; mode < LB_INTRA_MODES; ++mode)
		{
			if (!mode_allowed(references.top, references.left, mode))
			{
				continue;
			}
			predict_intra(&references, mode, predictions[mode]);
			ranked entry;
			entry.cost = hadamard_error(samples, predictions[mode]) + rank_lambda * mode_bits(models, mode, probable);
			entry.mode = mode;
			int32_t at = ranked_count++;
			while (at > 0 && ranked_before(&entry, &ranking[at - 1]))
			{
				ranking[at] = ranking[at - 1];
				--at;
			}
			ranking[at] = entry;
		}
		int32_t kept = lb_min(ranked_count, intra_candidates);
		bool considered[LB_INTRA_MODES] = {false};
		considered[probable] = true;
		for (int32_t i = 0; i < kept; ++i)
		{
			considered[ranking[i].mode] = true;
		}

		double best_cost = HUGE_VAL;
		double best_bits = 0.0;
		int32_t best_mode = LB_MODE_DC;
		lb_residual best;
		memset(&best, 0, sizeof(best));
		for (int32_t mode = 0; mode < LB_INTRA_MODES; ++mode)
		{
			if (!considered[mode])
			{
				continue;
			}
			lb_transform_residual(samples, predictions[mode], coefficients);
			lb_residual trial;
			lb_quantise(coefficients, step, intra_rounding, trim ? lambda : 0.0, models, 0, &trial);
			double bits = mode_bits(models, mode, probable) + lb_bit_cost(flag, trial.coded ? 1 : 0) + trial.bits;
			double cost = trial.distortion + lambda * bits;
			if (cost < best_cost)
			{
				best_cost = cost;
				best_bits = bits;
				best_mode = mode;
				best = trial;
			}
		}
		lb_reconstruct_block(predictions[best_mode], best.levels, step, out->pictures[which]);
		lb_write_block(picture, bx * LB_BLOCK, by * LB_BLOCK, out->pictures[which]);
		out->modes[which] = (uint8_t)best_mode;
		out->coded[which] = best.coded;
		memcpy(out->levels[which], best.levels, sizeof(best.levels));
		out->distortion += lb_squared_error(samples, out->pictures[which]);
		out->bits += best_bits;
		state->modes[index] = (uint8_t)best_mode;
		state->coded[index] = best.coded ? 1 : 0;
	}
}

/* An intra macroblock on the wire: each block's direction, then which blocks carry a residual, then the step - always
   in a keyframe, else only when a residual needs one - then the residuals. */
void lb_encode_intra(lb_range_encoder* out, lb_wire_models* models, const lb_block_grid* g,
                     const lb_packet_state* state, int32_t mx, int32_t my, const lb_intra_macroblock* choice,
                     int32_t step, bool keyframe, int32_t* previous_step, uint8_t* steps)
{
	bool any = false;
	for (int32_t which = 0; which < 4; ++which)
	{
		if (lb_grid_part(g, mx, my, which) >= 0)
		{
			encode_mode(out, models, choice->modes[which],
			            probable_mode(g, state, 2 * mx + (which & 1), 2 * my + (which >> 1)));
		}
	}
	for (int32_t which = 0; which < 4; ++which)
	{
		if (lb_grid_part(g, mx, my, which) < 0)
		{
			continue;
		}
		lb_encode_bit(out, &models->coded[0][lb_coded_context(g, state, 2 * mx + (which & 1), 2 * my + (which >> 1))],
		              choice->coded[which] ? 1 : 0);
		any = any || choice->coded[which];
	}
	if (keyframe || any)
	{
		lb_encode_signed(out, &models->step, step - *previous_step);
		*previous_step = step;
		for (int32_t which = 0; which < 4; ++which)
		{
			int32_t index = lb_grid_part(g, mx, my, which);
			if (index >= 0)
			{
				steps[index] = (uint8_t)step;
			}
		}
	}
	for (int32_t which = 0; which < 4; ++which)
	{
		if (lb_grid_part(g, mx, my, which) >= 0 && choice->coded[which])
		{
			lb_encode_residual(out, models, 0, choice->levels[which]);
		}
	}
}

bool lb_decode_intra(lb_range_decoder* in, lb_wire_models* models, const lb_block_grid* g, lb_packet_state* state,
                     lb_plane* picture, int32_t mx, int32_t my, bool keyframe, int32_t* previous_step, uint8_t* steps)
{
	int32_t modes[4] = {LB_MODE_DC, LB_MODE_DC, LB_MODE_DC, LB_MODE_DC};
	bool coded[4] = {false};
	bool any = false;
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(g, mx, my, which);
		if (index < 0)
		{
			continue;
		}
		int32_t bx = 2 * mx + (which & 1);
		int32_t by = 2 * my + (which >> 1);
		modes[which] = decode_mode(in, models, probable_mode(g, state, bx, by));
		if (!lb_decoder_ok(in) || !mode_allowed(by > 0, bx > 0, modes[which]))
		{
			return false;
		}
		state->modes[index] = (uint8_t)modes[which];
	}
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(g, mx, my, which);
		if (index < 0)
		{
			continue;
		}
		coded[which] = lb_decode_bit(in, &models->coded[0][lb_coded_context(g, state, 2 * mx + (which & 1),
		                                                                    2 * my + (which >> 1))]) != 0;
		state->coded[index] = coded[which] ? 1 : 0;
		any = any || coded[which];
	}
	int32_t step = *previous_step;
	if (keyframe || any)
	{
		step = *previous_step + lb_decode_signed(in, &models->step);
		if (!lb_decoder_ok(in) || step < 0 || step >= LB_LADDER_STEPS)
		{
			return false;
		}
		*previous_step = step;
	}
	int16_t levels[4][LB_BLOCK_AREA];
	memset(levels, 0, sizeof(levels));
	for (int32_t which = 0; which < 4; ++which)
	{
		if (coded[which] && !lb_decode_residual(in, models, 0, levels[which]))
		{
			return false;
		}
	}

	uint8_t predicted[LB_BLOCK_AREA];
	uint8_t reconstructed[LB_BLOCK_AREA];
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(g, mx, my, which);
		if (index < 0)
		{
			continue;
		}
		int32_t bx = 2 * mx + (which & 1);
		int32_t by = 2 * my + (which >> 1);
		intra_references references;
		gather_references(picture, g, bx, by, &references);
		predict_intra(&references, modes[which], predicted);
		lb_reconstruct_block(predicted, levels[which], step, reconstructed);
		lb_write_block(picture, bx * LB_BLOCK, by * LB_BLOCK, reconstructed);
		if (keyframe || any)
		{
			steps[index] = (uint8_t)step;
		}
	}
	return lb_decoder_ok(in);
}

static double clamp_unit(double v)
{
	return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);
}

/* A macroblock's importance and the quantiser step it selects: quality for the background's 32, finer in whole steps
   towards the expression prior's 255. The importance is its most important block's mean, so a face that only clips a
   macroblock still gets the face's quantiser there. */
static lb_block_weight weigh_macroblock(const lb_plane* importance, const lb_block_grid* g, int32_t mx, int32_t my,
                                        int32_t quality)
{
	double strongest = 0.0;
	for (int32_t which = 0; which < 4; ++which)
	{
		if (lb_grid_part(g, mx, my, which) < 0)
		{
			continue;
		}
		int32_t left = (2 * mx + (which & 1)) * LB_BLOCK;
		int32_t top = (2 * my + (which >> 1)) * LB_BLOCK;
		int32_t block_sum = 0;
		int32_t block_count = 0;
		for (int32_t y = top; y < lb_min(top + LB_BLOCK, g->height); ++y)
		{
			for (int32_t x = left; x < lb_min(left + LB_BLOCK, g->width); ++x, ++block_count)
			{
				block_sum += importance != NULL && lb_plane_contains(importance, x, y) ? lb_plane_at(importance, x, y)
				                                                                       : 32;
			}
		}
		double mean = block_count > 0 ? (double)block_sum / (double)block_count : 32.0;
		strongest = strongest > mean ? strongest : mean;
	}
	lb_block_weight weight;
	weight.importance = strongest;
	int32_t finer = (int32_t)round((double)LB_FACE_STEPS * clamp_unit((weight.importance - 32.0) / 223.0));
	weight.step = lb_clamp(quality - finer, 0, LB_LADDER_STEPS - 1);
	return weight;
}

lb_block_weight* lb_weigh_macroblocks(const lb_plane* importance, const lb_block_grid* g, int32_t quality,
                                      dd_arena* arena)
{
	lb_block_weight* weights = (lb_block_weight*)dd_arena_array(arena, (size_t)lb_grid_macroblocks(g),
	                                                            sizeof(lb_block_weight), _Alignof(lb_block_weight));
	if (weights == NULL)
	{
		return NULL;
	}
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			weights[lb_grid_mb(g, mx, my)] = weigh_macroblock(importance, g, mx, my, quality);
		}
	}
	return weights;
}

static bool start_intra_picture(const lb_block_grid* g, lb_plane* picture, lb_bytes* steps)
{
	if (!lb_plane_resize(picture, g->width, g->height))
	{
		return false;
	}
	lb_plane_fill(picture, 0);
	lb_bytes_clear(steps);
	return lb_bytes_resize(steps, (size_t)lb_grid_blocks(g));
}

bool lb_encode_keyframe(lb_range_encoder* out, lb_wire_models* models, const lb_plane* source, const lb_block_grid* g,
                        const lb_block_weight* weights, lb_plane* picture, lb_bytes* steps, dd_arena* arena)
{
	lb_packet_state state;
	if (!start_intra_picture(g, picture, steps) || !lb_state_alloc(&state, g, arena))
	{
		return false;
	}
	int32_t previous_step = LB_FIRST_STEP;
	lb_intra_macroblock choice;
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			int32_t step = weights[lb_grid_mb(g, mx, my)].step;
			double quantizer_value = (double)lb_quantizer(step);
			lb_choose_intra(source, picture, g, &state, mx, my, step, lb_rd_lambda * quantizer_value * quantizer_value,
			                false, models, &choice);
			state.macroblocks[lb_grid_mb(g, mx, my)] = LB_MB_INTRA;
			lb_encode_intra(out, models, g, &state, mx, my, &choice, step, true, &previous_step, steps->p);
		}
	}
	lb_loop_filter(picture, g, &state, steps->p);
	return true;
}

bool lb_decode_keyframe(lb_range_decoder* in, lb_wire_models* models, const lb_block_grid* g, lb_plane* picture,
                        lb_bytes* steps, dd_arena* arena)
{
	lb_packet_state state;
	if (!start_intra_picture(g, picture, steps) || !lb_state_alloc(&state, g, arena))
	{
		return false;
	}
	int32_t previous_step = LB_FIRST_STEP;
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			state.macroblocks[lb_grid_mb(g, mx, my)] = LB_MB_INTRA;
			if (!lb_decode_intra(in, models, g, &state, picture, mx, my, true, &previous_step, steps->p))
			{
				return false;
			}
		}
	}
	lb_loop_filter(picture, g, &state, steps->p);
	return true;
}

/* H.264's loop filter thresholds and limits, by an index that is a quantiser step plus 16: where the two ladders meet,
   H.264's quantiser parameter 16 being a step of 4. */
/* clang-format off */
static const uint8_t filter_alpha[52] = {
	0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28, 32, 36, 40, 45,
	50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255};
static const uint8_t filter_beta[52] = {
	0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10,
	11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18};
static const uint8_t filter_clip[52][3] = {
	{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
	{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
	{0, 0, 0}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 1, 1}, {0, 1, 1}, {1, 1, 1},
	{1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 2}, {1, 1, 2}, {1, 1, 2}, {1, 1, 2}, {1, 2, 3},
	{1, 2, 3}, {2, 2, 3}, {2, 2, 4}, {2, 3, 4}, {2, 3, 4}, {3, 3, 5}, {3, 4, 6}, {3, 4, 6},
	{4, 5, 7}, {4, 5, 8}, {4, 6, 9}, {5, 7, 10}, {6, 8, 11}, {6, 8, 13}, {7, 10, 14}, {8, 11, 16},
	{9, 12, 18}, {10, 13, 20}, {11, 15, 23}, {13, 17, 25}};
/* clang-format on */

/* One edge position: p3..p0 before it and q0..q3 after, stride apart. A step across the edge smaller than the
   quantiser explains, between two sides that are each nearly flat, is the quantiser's doing. Strength 4, an intra
   macroblock's edge, blends flat sides across three pixels each way; weaker edges move the two pixels nearest by a
   clipped amount. */
static void filter_samples(uint8_t* q0_at, ptrdiff_t stride, int32_t strength, int32_t index)
{
	int32_t alpha = filter_alpha[index];
	int32_t beta = filter_beta[index];
	int32_t p0 = q0_at[-stride];
	int32_t q0 = q0_at[0];
	int32_t p1 = q0_at[-2 * stride];
	int32_t q1 = q0_at[stride];
	if (lb_abs(p0 - q0) >= alpha || lb_abs(p1 - p0) >= beta || lb_abs(q1 - q0) >= beta)
	{
		return;
	}
	int32_t p2 = q0_at[-3 * stride];
	int32_t q2 = q0_at[2 * stride];
	bool flat_p = lb_abs(p2 - p0) < beta;
	bool flat_q = lb_abs(q2 - q0) < beta;

	if (strength < 4)
	{
		int32_t limit = filter_clip[index][strength - 1];
		int32_t clip = limit + (flat_p ? 1 : 0) + (flat_q ? 1 : 0);
		int32_t delta = lb_clamp(((q0 - p0) * 4 + (p1 - q1) + 4) >> 3, -clip, clip);
		q0_at[-stride] = lb_clamp_u8(p0 + delta);
		q0_at[0] = lb_clamp_u8(q0 - delta);
		if (flat_p)
		{
			q0_at[-2 * stride] = lb_clamp_u8(p1 + lb_clamp((p2 + ((p0 + q0 + 1) >> 1) - p1 * 2) >> 1, -limit, limit));
		}
		if (flat_q)
		{
			q0_at[stride] = lb_clamp_u8(q1 + lb_clamp((q2 + ((p0 + q0 + 1) >> 1) - q1 * 2) >> 1, -limit, limit));
		}
		return;
	}

	int32_t p3 = q0_at[-4 * stride];
	int32_t q3 = q0_at[3 * stride];
	bool gentle = lb_abs(p0 - q0) < (alpha >> 2) + 2;
	if (flat_p && gentle)
	{
		q0_at[-stride] = lb_clamp_u8((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
		q0_at[-2 * stride] = lb_clamp_u8((p2 + p1 + p0 + q0 + 2) >> 2);
		q0_at[-3 * stride] = lb_clamp_u8((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
	}
	else
	{
		q0_at[-stride] = lb_clamp_u8((2 * p1 + p0 + q1 + 2) >> 2);
	}
	if (flat_q && gentle)
	{
		q0_at[0] = lb_clamp_u8((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
		q0_at[stride] = lb_clamp_u8((p0 + q0 + q1 + q2 + 2) >> 2);
		q0_at[2 * stride] = lb_clamp_u8((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
	}
	else
	{
		q0_at[0] = lb_clamp_u8((2 * q1 + q0 + p1 + 2) >> 2);
	}
}

static bool block_intra(const lb_block_grid* g, const lb_packet_state* s, int32_t bx, int32_t by)
{
	return s->macroblocks[lb_grid_mb(g, bx / 2, by / 2)] == LB_MB_INTRA;
}

static lb_point block_motion(const lb_packet_state* s, int32_t index)
{
	lb_point none = {0, 0};
	return s->moving[index] != 0 ? s->vectors[index] : none;
}

static void filter_edge(const lb_block_grid* g, const lb_packet_state* s, const uint8_t* steps, int32_t pbx,
                        int32_t pby, int32_t qbx, int32_t qby, bool outer, uint8_t* q0_at, ptrdiff_t across,
                        ptrdiff_t along, int32_t length)
{
	int32_t p = lb_grid_at(g, pbx, pby);
	int32_t q = lb_grid_at(g, qbx, qby);
	int32_t strength = 0;
	if (block_intra(g, s, pbx, pby) || block_intra(g, s, qbx, qby))
	{
		strength = outer ? 4 : 3;
	}
	else if (s->coded[p] != 0 || s->coded[q] != 0)
	{
		strength = 2;
	}
	else
	{
		lb_point a = block_motion(s, p);
		lb_point b = block_motion(s, q);
		strength = lb_abs(a.x - b.x) >= 4 || lb_abs(a.y - b.y) >= 4 ? 1 : 0;
	}
	if (strength == 0)
	{
		return;
	}
	int32_t index = lb_clamp((steps[p] + steps[q] + 1) / 2 + 16, 0, 51);
	for (int32_t i = 0; i < length; ++i)
	{
		filter_samples(q0_at + i * along, across, strength, index);
	}
}

static bool mb_touched(const lb_block_grid* g, const lb_packet_state* s, int32_t mx, int32_t my)
{
	return s->macroblocks[lb_grid_mb(g, mx, my)] != LB_MB_UNTOUCHED;
}

/* The loop filter, which both ends run once a packet's records are in, so what it leaves is what the next packet
   predicts from. It visits every edge touching a macroblock the packet updated, macroblock by macroblock in raster
   order, the vertical edges of each before its horizontal ones, as H.264 does. An edge's strength is 4 where an intra
   macroblock meets another and 3 inside one, 2 where either side carries a residual, 1 where the two sides moved a
   pixel or more apart, an untouched block holding still, and otherwise 0: nothing there is the codec's doing. */
void lb_loop_filter(lb_plane* picture, const lb_block_grid* g, const lb_packet_state* state, const uint8_t* steps)
{
	int32_t width = picture->width;
	int32_t height = picture->height;
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			bool here = mb_touched(g, state, mx, my);
			for (int32_t column = 0; column < 2; ++column)
			{
				int32_t bx = 2 * mx + column;
				bool outer = column == 0;
				if (bx == 0 || bx >= g->cols || bx * LB_BLOCK + 4 > width)
				{
					continue;
				}
				if (!here && !(outer && mb_touched(g, state, mx - 1, my)))
				{
					continue;
				}
				for (int32_t row = 0; row < 2; ++row)
				{
					int32_t by = 2 * my + row;
					if (by >= g->rows)
					{
						continue;
					}
					int32_t y = by * LB_BLOCK;
					filter_edge(g, state, steps, bx - 1, by, bx, by, outer, lb_plane_row(picture, y) + bx * LB_BLOCK, 1,
					            width, lb_min(LB_BLOCK, height - y));
				}
			}
			for (int32_t row = 0; row < 2; ++row)
			{
				int32_t by = 2 * my + row;
				bool outer = row == 0;
				if (by == 0 || by >= g->rows || by * LB_BLOCK + 4 > height)
				{
					continue;
				}
				if (!here && !(outer && mb_touched(g, state, mx, my - 1)))
				{
					continue;
				}
				for (int32_t column = 0; column < 2; ++column)
				{
					int32_t bx = 2 * mx + column;
					if (bx >= g->cols)
					{
						continue;
					}
					int32_t x = bx * LB_BLOCK;
					filter_edge(g, state, steps, bx, by - 1, bx, by, outer, lb_plane_row(picture, by * LB_BLOCK) + x,
					            width, 1, lb_min(LB_BLOCK, width - x));
				}
			}
		}
	}
}

/* Identical pictures have no finite PSNR of their own, so every PSNR is held to lb_psnr_ceiling_db. */
static double psnr_from_rmse(double rmse)
{
	const double psnr = rmse > 0.0 ? 20.0 * log10(255.0 / rmse) : lb_psnr_ceiling_db;
	return psnr < lb_psnr_ceiling_db ? psnr : lb_psnr_ceiling_db;
}

lb_reconstruction_quality lb_measure_quality(const lb_plane* source, const lb_plane* reconstructed,
                                             const lb_plane* importance)
{
	lb_reconstruction_quality quality = {0.0, 0.0, 0.0, 0.0};
	if (source->width != reconstructed->width || source->height != reconstructed->height || lb_plane_empty(source))
	{
		return quality;
	}

	double squared_error = 0.0;
	double weighted_error = 0.0;
	double total_weight = 0.0;
	bool weighted = importance != NULL && importance->width == source->width && importance->height == source->height &&
	                !lb_plane_empty(importance);
	size_t size = lb_plane_size(source);
	for (size_t i = 0; i < size; ++i)
	{
		double error = (double)source->pixels[i] - (double)reconstructed->pixels[i];
		double weight = 1.0;
		if (weighted && importance->pixels[i] > 1)
		{
			weight = (double)importance->pixels[i];
		}
		squared_error += error * error;
		weighted_error += weight * error * error;
		total_weight += weight;
	}

	quality.rmse = sqrt(squared_error / (double)size);
	quality.psnr = psnr_from_rmse(quality.rmse);
	quality.weighted_rmse = sqrt(weighted_error / total_weight);
	quality.weighted_psnr = psnr_from_rmse(quality.weighted_rmse);
	return quality;
}

bool lb_intra_picture(const lb_plane* source, const lb_plane* importance, int32_t quality, lb_plane* reconstructed)
{
	if (lb_plane_empty(source))
	{
		return lb_plane_resize(reconstructed, 0, 0);
	}
	lb_block_grid g = lb_grid_make(source->width, source->height);
	const dd_allocator* alloc = reconstructed->alloc;
	dd_arena arena;
	dd_arena_init_growable(&arena, alloc, 0);
	lb_range_encoder unused;
	lb_range_encoder_init(&unused, alloc);
	lb_wire_models models;
	lb_wire_models_init(&models);
	lb_bytes steps;
	lb_bytes_init(&steps, alloc);
	lb_block_weight* weights = lb_weigh_macroblocks(importance, &g, lb_clamp(quality, 0, LB_LADDER_STEPS - 1), &arena);
	bool ok = weights != NULL &&
	          lb_encode_keyframe(&unused, &models, source, &g, weights, reconstructed, &steps, &arena);
	lb_bytes_free(&steps);
	lb_range_encoder_free(&unused);
	dd_arena_free(&arena);
	return ok;
}

bool lb_deblock_intra(lb_plane* picture, dd_view_u8 steps)
{
	lb_block_grid g = lb_grid_make(picture->width, picture->height);
	if (lb_plane_empty(picture) || steps.len != (size_t)lb_grid_blocks(&g))
	{
		return true;
	}
	dd_arena arena;
	dd_arena_init_growable(&arena, picture->alloc, 0);
	lb_packet_state state;
	bool ok = lb_state_alloc(&state, &g, &arena);
	if (ok)
	{
		memset(state.macroblocks, LB_MB_INTRA, (size_t)state.macroblock_count);
		lb_loop_filter(picture, &g, &state, steps.p);
	}
	dd_arena_free(&arena);
	return ok;
}

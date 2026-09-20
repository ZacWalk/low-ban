/* The wire's packets: landmarks, the macroblock records that compete for a delta packet's bytes, and the state each
   end keeps between packets. The blocks they are made of are codec_blocks.c's. */
#include "codec.h"

#include <string.h>

#include "codec_internal.h"
#include "warp.h"

enum wire_constants
{
	wire_version = 5,
	flag_keyframe = 1,
	flag_geometry = 2,
	flag_warp = 4,
	max_dimension = 4096,
	coordinate_bound = 1 << 16,

	/* Packets a macroblock with work to do may be passed over before it is promoted ahead of every macroblock still
	   inside its deadline: about a second at 15 Hz. Importance decides the order macroblocks are served in, never
	   whether one is served at all, which is what stops a moving face leaving copies of itself behind. */
	starvation_deadline = 16,

	/* How far, in quarter pixels, the first step of the search for a block's own vector reaches from the best of its
	   seeds, the macroblock's vector among them: the search refines, it does not start again. */
	split_reach = 8,

	vector_span = 2 * LB_MAX_MOTION,

	/* The scratch arena's least chunk. */
	scratch_chunk = 1 << 20
};

/* Dead-zone rounding for inter residuals: a coefficient rounds up only past this fraction of a step. */
static const float inter_rounding = 0.3f;

/* What marking a macroblock as updated costs, before the packet's other updates are known. */
static const double address_bits = 2.0;

/* ---- Each end's state ---------------------------------------------------------------------------------------- */

/* What one end holds between packets: the picture, each block's quantiser step, which macroblocks the last packet
   touched, the landmarks the picture is drawn at and the models. */
typedef struct wire_side
{
	lb_plane picture;
	lb_bytes steps;
	lb_bytes recent;
	lb_geometry geometry;
	lb_wire_models models;
	bool has_models;
} wire_side;

struct lb_wire
{
	const dd_allocator* alloc;
	wire_side sides[4];
	wire_side* encoder;
	wire_side* decoder;
	wire_side* encoder_next; /* built by a packet, and swapped in when it commits */
	wire_side* decoder_next;
	uint16_t* ages; /* packets each macroblock has waited */
	size_t age_count;
	lb_plane warped;
	lb_wire_models models_after_geometry;
	lb_range_encoder out;
	lb_range_encoder after_geometry;
	dd_arena scratch;
};

static void side_init(wire_side* s, const dd_allocator* alloc)
{
	lb_plane_init(&s->picture, alloc);
	lb_bytes_init(&s->steps, alloc);
	lb_bytes_init(&s->recent, alloc);
	s->geometry.count = 0;
	lb_wire_models_init(&s->models);
	s->has_models = false;
}

static void side_free(wire_side* s)
{
	lb_plane_free(&s->picture);
	lb_bytes_free(&s->steps);
	lb_bytes_free(&s->recent);
	s->geometry.count = 0;
	s->has_models = false;
}

static void swap_sides(wire_side** a, wire_side** b)
{
	wire_side* t = *a;
	*a = *b;
	*b = t;
}

/* recent sized for the grid, every macroblock untouched. */
static bool clear_recent(lb_bytes* recent, size_t macroblocks)
{
	if (!lb_bytes_resize(recent, macroblocks))
	{
		return false;
	}
	if (macroblocks != 0)
	{
		memset(recent->p, 0, macroblocks);
	}
	return true;
}

/* An encoder at its start, its buffer kept. */
static void encoder_restart(lb_range_encoder* e)
{
	e->low = 0;
	e->range = 0xffffffffu;
	e->cache = 0;
	e->pending = 1;
	e->shifts = 0;
	e->leading = true;
	lb_bytes_clear(&e->out);
}

static bool encoder_copy(lb_range_encoder* dst, const lb_range_encoder* src)
{
	dst->low = src->low;
	dst->range = src->range;
	dst->cache = src->cache;
	dst->pending = src->pending;
	dst->shifts = src->shifts;
	dst->leading = src->leading;
	dst->out.failed = false;
	return lb_bytes_assign(&dst->out, lb_bytes_view(&src->out)) && !src->out.failed;
}

/* What one packet's scratch takes at most, so the arena takes it once and keeps it across packets. */
static size_t scratch_estimate(const lb_block_grid* g)
{
	size_t pixels = (size_t)g->width * (size_t)g->height;
	size_t blocks = (size_t)lb_grid_blocks(g);
	size_t macroblocks = (size_t)lb_grid_macroblocks(g);
	return 8 * pixels + 2 * 16 * blocks + macroblocks * (sizeof(lb_block_weight) + 1024) + 65536;
}

/* The scratch arena ready for a packet of the grid, and the mark that gives the packet's scratch back. */
static bool scratch_begin(lb_wire* w, const lb_block_grid* g, dd_arena_mark* mark)
{
	size_t estimate = scratch_estimate(g);
	if (w->scratch.cap - w->scratch.used < estimate)
	{
		dd_arena_free(&w->scratch);
	}
	if (!dd_arena_reserve(&w->scratch, estimate))
	{
		dd_arena_free(&w->scratch);
		return false;
	}
	*mark = dd_arena_save(&w->scratch);
	return true;
}

/* ---- Packets --------------------------------------------------------------------------------------------------- */

void lb_packet_init(lb_packet* p, const dd_allocator* alloc)
{
	memset(p, 0, sizeof *p);
	lb_bytes_init(&p->bytes, alloc);
}

void lb_packet_reset(lb_packet* p)
{
	lb_bytes_clear(&p->bytes);
	p->keyframe = false;
	p->geometry = false;
	p->warped = false;
	p->limited = false;
	p->updated_blocks = 0;
	p->geometry_bytes = 0;
}

void lb_packet_free(lb_packet* p)
{
	lb_bytes_free(&p->bytes);
	lb_packet_reset(p);
}

/* ---- Motion ---------------------------------------------------------------------------------------------------- */

static lb_point make_point(int32_t x, int32_t y)
{
	lb_point p;
	p.x = x;
	p.y = y;
	return p;
}

static lb_point difference(lb_point a, lb_point b)
{
	return make_point(a.x - b.x, a.y - b.y);
}

/* What sending a vector difference costs, component by component, against the models as the packet starts. */
typedef struct vector_costs
{
	double bits[2][2 * vector_span + 1];
	double cheapest; /* the least any vector difference costs */
} vector_costs;

static void vector_costs_init(vector_costs* c, const lb_wire_models* models)
{
	c->cheapest = 0.0;
	for (int32_t axis = 0; axis < 2; ++axis)
	{
		double least = HUGE_VAL;
		for (int32_t d = -vector_span; d <= vector_span; ++d)
		{
			double bits = lb_signed_cost(&models->vector[axis], d);
			c->bits[axis][d + vector_span] = bits;
			least = bits < least ? bits : least;
		}
		c->cheapest += least;
	}
}

static double vector_cost(const vector_costs* c, lb_point d)
{
	return c->bits[0][lb_clamp(d.x, -vector_span, vector_span) + vector_span] +
	       c->bits[1][lb_clamp(d.y, -vector_span, vector_span) + vector_span];
}

/* The blocks one vector moves: a whole macroblock's, or one block. */
typedef struct partition
{
	int32_t count;
	lb_point origin[4];        /* each block's top-left pixel */
	const uint8_t* samples[4]; /* each block of the source */
} partition;

static int32_t partition_error(const lb_half_pel* reference, const partition* blocks, lb_point vector)
{
	int32_t total = 0;
	for (int32_t i = 0; i < blocks->count; ++i)
	{
		total += lb_motion_error(reference, blocks->origin[i].x, blocks->origin[i].y, vector, blocks->samples[i]);
	}
	return total;
}

static bool vector_inside(lb_point v)
{
	return lb_abs(v.x) <= LB_MAX_MOTION && lb_abs(v.y) <= LB_MAX_MOTION;
}

static double search_cost(const lb_half_pel* reference, const partition* blocks, lb_point vector, lb_point predictor,
                          double lambda, const vector_costs* costs)
{
	return (double)partition_error(reference, blocks, vector) +
	       lambda * vector_cost(costs, difference(vector, predictor));
}

/* The vector that minimises a partition's sum of absolute differences plus lambda times what the vector costs to send
   against its predictor: seeded with the predictor and the vectors around it, then a square pattern from widest
   quarter pixels down to one. */
static lb_point search_motion(const lb_half_pel* reference, const partition* blocks, lb_point predictor,
                              const lb_point* seeds, int32_t seed_count, int32_t widest, double lambda,
                              const vector_costs* costs)
{
	lb_point best = vector_inside(predictor) ? predictor : make_point(0, 0);
	double best_cost = search_cost(reference, blocks, best, predictor, lambda, costs);
	for (int32_t i = 0; i < seed_count; ++i)
	{
		if (lb_point_eq(seeds[i], best) || !vector_inside(seeds[i]))
		{
			continue;
		}
		double trial = search_cost(reference, blocks, seeds[i], predictor, lambda, costs);
		if (trial < best_cost)
		{
			best_cost = trial;
			best = seeds[i];
		}
	}
	for (int32_t step = widest; step >= 1; step /= 2)
	{
		lb_point centre = best;
		for (int32_t dy = -1; dy <= 1; ++dy)
		{
			for (int32_t dx = -1; dx <= 1; ++dx)
			{
				lb_point trial = make_point(centre.x + dx * step, centre.y + dy * step);
				if ((dx == 0 && dy == 0) || !vector_inside(trial))
				{
					continue;
				}
				double trial_cost = search_cost(reference, blocks, trial, predictor, lambda, costs);
				if (trial_cost < best_cost)
				{
					best_cost = trial_cost;
					best = trial;
				}
			}
		}
	}
	return best;
}

static int32_t median3(int32_t a, int32_t b, int32_t c)
{
	return lb_max(lb_min(a, b), lb_min(lb_max(a, b), c));
}

/* What a vector is predicted from, at both ends: the median of the vectors on the left, above and above right - above
   left where above right is not decoded yet - when this packet moved all three, else the first of them it moved, else
   the last vector it sent. One moving head moves its blocks alike. (x, y) is the partition's top-left block and span
   its width in blocks. */
typedef struct vector_neighbours
{
	lb_point found[3];
	int32_t count;
} vector_neighbours;

static bool take_neighbour(vector_neighbours* n, const lb_block_grid* g, const lb_packet_state* state, int32_t bx,
                           int32_t by)
{
	int32_t index = lb_grid_at(g, bx, by);
	if (index < 0 || state->moving[index] == 0 || n->count == 3)
	{
		return false;
	}
	n->found[n->count++] = state->vectors[index];
	return true;
}

static lb_point predict_vector(const lb_block_grid* g, const lb_packet_state* state, int32_t x, int32_t y, int32_t span)
{
	vector_neighbours n;
	n.count = 0;
	(void)take_neighbour(&n, g, state, x - 1, y);
	(void)take_neighbour(&n, g, state, x, y - 1);
	if (!take_neighbour(&n, g, state, x + span, y - 1))
	{
		(void)take_neighbour(&n, g, state, x - 1, y - 1);
	}
	if (n.count == 0)
	{
		return state->last_vector;
	}
	if (n.count < 3)
	{
		return n.found[0];
	}
	return make_point(median3(n.found[0].x, n.found[1].x, n.found[2].x),
	                  median3(n.found[0].y, n.found[1].y, n.found[2].y));
}

/* Whether a macroblock is updated is coded in raster order against whether its left and upper neighbours were, and
   whether it was in the previous packet: updates cluster where the face is, in space and in time. */
static int32_t updated_context(const lb_block_grid* g, const lb_packet_state* state, const uint8_t* recent, int32_t mx,
                               int32_t my)
{
	int32_t left = mx > 0 && state->macroblocks[lb_grid_mb(g, mx - 1, my)] != LB_MB_UNTOUCHED ? 1 : 0;
	int32_t above = my > 0 && state->macroblocks[lb_grid_mb(g, mx, my - 1)] != LB_MB_UNTOUCHED ? 1 : 0;
	return left + above + (recent[lb_grid_mb(g, mx, my)] != 0 ? 3 : 0);
}

/* Importance in [32,255] mapped onto a bounded gain. Bounded matters: an unbounded preference for face macroblocks
   starves every other macroblock that needs repair. */
static double importance_gain(double average_importance)
{
	double t = (average_importance - 32.0) / 223.0;
	t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
	return 1.0 + 7.0 * t;
}

/* ---- Landmarks ------------------------------------------------------------------------------------------------- */

static bool same_layout(const lb_geometry* a, const lb_geometry* b)
{
	if (a->count != b->count)
	{
		return false;
	}
	for (int32_t i = 0; i < a->count; ++i)
	{
		if (a->faces[i].count != b->faces[i].count)
		{
			return false;
		}
	}
	return true;
}

/* The middle of count values, as sorting them would place it; 0 for none. */
static int32_t median(const int32_t* values, int32_t count)
{
	if (count <= 0)
	{
		return 0;
	}
	int32_t sorted[LB_MAX_FACE_POINTS];
	for (int32_t i = 0; i < count; ++i)
	{
		int32_t v = values[i];
		int32_t j = i;
		while (j > 0 && sorted[j - 1] > v)
		{
			sorted[j] = sorted[j - 1];
			--j;
		}
		sorted[j] = v;
	}
	return sorted[count / 2];
}

/* Landmarks travel as an absolute layout when the faces' number or shape changes, and otherwise as each face's rigid
   shift - the median of its points' motion, what the head did - plus each point's residual from it, what the
   expression did. previous is not read when absolute. */
static void encode_geometry(lb_range_encoder* out, lb_wire_models* models, const lb_geometry* previous,
                            const lb_geometry* next, bool absolute)
{
	bool layout = absolute || !same_layout(previous, next);
	if (!absolute)
	{
		lb_encode_bit(out, &models->layout, layout ? 1 : 0);
	}
	if (layout)
	{
		lb_encode_golomb(out, models->faces, 6, (uint32_t)next->count);
		for (int32_t f = 0; f < next->count; ++f)
		{
			const lb_face_points* face = &next->faces[f];
			lb_encode_golomb(out, models->points, 6, (uint32_t)face->count);
			lb_point at = make_point(0, 0);
			for (int32_t i = 0; i < face->count; ++i)
			{
				lb_signed_models* axes = i == 0 ? models->first : models->along;
				lb_encode_signed(out, &axes[0], face->p[i].x - at.x);
				lb_encode_signed(out, &axes[1], face->p[i].y - at.y);
				at = face->p[i];
			}
		}
		return;
	}

	for (int32_t f = 0; f < next->count; ++f)
	{
		const lb_face_points* before = &previous->faces[f];
		const lb_face_points* after = &next->faces[f];
		const int32_t count = after->count;
		int32_t moved_x[LB_MAX_FACE_POINTS];
		int32_t moved_y[LB_MAX_FACE_POINTS];
		bool moved = false;
		for (int32_t i = 0; i < count; ++i)
		{
			moved_x[i] = after->p[i].x - before->p[i].x;
			moved_y[i] = after->p[i].y - before->p[i].y;
			moved = moved || moved_x[i] != 0 || moved_y[i] != 0;
		}
		lb_encode_bit(out, &models->face_moved, moved ? 1 : 0);
		if (!moved)
		{
			continue;
		}
		int32_t shift_x = median(moved_x, count);
		int32_t shift_y = median(moved_y, count);
		lb_encode_signed(out, &models->shift[0], shift_x);
		lb_encode_signed(out, &models->shift[1], shift_y);
		for (int32_t i = 0; i < count; ++i)
		{
			lb_signed_models* point_models = models->residual[lb_min(i, 4)];
			lb_encode_signed(out, &point_models[0], moved_x[i] - shift_x);
			lb_encode_signed(out, &point_models[1], moved_y[i] - shift_y);
		}
	}
}

static bool coordinate_in_bounds(int64_t value)
{
	return value >= -coordinate_bound && value <= coordinate_bound;
}

/* next holds the previous landmarks on entry, unless absolute, and the packet's on return. */
static bool decode_geometry(lb_range_decoder* in, lb_wire_models* models, bool absolute, lb_geometry* next)
{
	bool layout = absolute || lb_decode_bit(in, &models->layout) != 0;
	if (layout)
	{
		uint32_t face_count = lb_decode_golomb(in, models->faces, 6);
		if (!lb_decoder_ok(in) || face_count > LB_MAX_FACES)
		{
			return false;
		}
		next->count = (int32_t)face_count;
		for (int32_t f = 0; f < next->count; ++f)
		{
			lb_face_points* face = &next->faces[f];
			uint32_t point_count = lb_decode_golomb(in, models->points, 6);
			if (!lb_decoder_ok(in) || point_count > LB_MAX_FACE_POINTS)
			{
				return false;
			}
			face->count = (int32_t)point_count;
			lb_point at = make_point(0, 0);
			for (int32_t i = 0; i < face->count; ++i)
			{
				lb_signed_models* axes = i == 0 ? models->first : models->along;
				int64_t x = (int64_t)at.x + lb_decode_signed(in, &axes[0]);
				int64_t y = (int64_t)at.y + lb_decode_signed(in, &axes[1]);
				if (!lb_decoder_ok(in) || !coordinate_in_bounds(x) || !coordinate_in_bounds(y))
				{
					return false;
				}
				face->p[i] = make_point((int32_t)x, (int32_t)y);
				at = face->p[i];
			}
		}
		return lb_decoder_ok(in);
	}

	for (int32_t f = 0; f < next->count; ++f)
	{
		lb_face_points* face = &next->faces[f];
		if (lb_decode_bit(in, &models->face_moved) == 0)
		{
			continue;
		}
		int32_t shift_x = lb_decode_signed(in, &models->shift[0]);
		int32_t shift_y = lb_decode_signed(in, &models->shift[1]);
		for (int32_t i = 0; i < face->count; ++i)
		{
			lb_signed_models* point_models = models->residual[lb_min(i, 4)];
			int64_t x = (int64_t)face->p[i].x + shift_x + lb_decode_signed(in, &point_models[0]);
			int64_t y = (int64_t)face->p[i].y + shift_y + lb_decode_signed(in, &point_models[1]);
			if (!lb_decoder_ok(in) || !coordinate_in_bounds(x) || !coordinate_in_bounds(y))
			{
				return false;
			}
			face->p[i] = make_point((int32_t)x, (int32_t)y);
		}
	}
	return lb_decoder_ok(in);
}

/* faces with every coordinate inside the wire's bound. A geometry already holds no more faces or points than the
   wire carries. */
static void bound_faces(const lb_geometry* faces, lb_geometry* out)
{
	out->count = faces->count;
	for (int32_t f = 0; f < faces->count; ++f)
	{
		const lb_face_points* from = &faces->faces[f];
		lb_face_points* to = &out->faces[f];
		to->count = from->count;
		for (int32_t i = 0; i < from->count; ++i)
		{
			to->p[i] = make_point(lb_clamp(from->p[i].x, -coordinate_bound, coordinate_bound),
			                      lb_clamp(from->p[i].y, -coordinate_bound, coordinate_bound));
		}
	}
}

/* ---- Delta packets --------------------------------------------------------------------------------------------- */

/* One macroblock record of a delta packet, as the encoder means to send it. */
typedef struct mb_record
{
	int32_t index; /* the macroblock, raster order */
	uint8_t kind;
	bool split; /* a vector for each block */
	int32_t step;
	lb_point vectors[4];
	uint8_t modes[4];
	bool coded[4];
	int16_t levels[4][LB_BLOCK_AREA];
	double bits; /* estimated, for the ranking and the budget */
	double priority;
	bool urgent;
} mb_record;

/* Everything the candidate pass judges a macroblock against, and the best record it has found for it so far. */
typedef struct candidate_search
{
	const lb_plane* source;
	const lb_half_pel* planes;
	const lb_block_grid* g;
	const lb_wire_models* models;
	vector_costs costs;
	lb_packet_state estimate;
	lb_plane work; /* what the receiver holds if every candidate so far is sent */

	/* The macroblock being judged. */
	int32_t mx;
	int32_t my;
	int32_t step;
	double lambda;
	double step_bits;
	double best_cost;
	double best_distortion;
	bool found;
	mb_record trial;
	mb_record best;
	uint8_t samples[4][LB_BLOCK_AREA];
	uint8_t held[4][LB_BLOCK_AREA];
	uint8_t trial_pictures[4][LB_BLOCK_AREA];
	uint8_t best_pictures[4][LB_BLOCK_AREA];
} candidate_search;

static void search_start(candidate_search* s, uint8_t kind, bool split)
{
	lb_state_clear(&s->estimate, s->g, s->mx, s->my);
	memset(&s->trial, 0, sizeof s->trial);
	s->trial.index = lb_grid_mb(s->g, s->mx, s->my);
	s->trial.step = s->step;
	s->trial.kind = kind;
	s->trial.split = split;
}

static void search_offer(candidate_search* s, double distortion, double bits)
{
	double cost = distortion + s->lambda * bits;
	if (cost >= s->best_cost)
	{
		return;
	}
	s->best_cost = cost;
	s->best_distortion = distortion;
	s->trial.bits = bits;
	s->best = s->trial;
	memcpy(s->best_pictures, s->trial_pictures, sizeof s->best_pictures);
	s->found = true;
}

/* Moved along vectors, each block's residual sent only where it is worth its bits. Returns the bits beyond the
   vectors. */
static double search_code_inter(candidate_search* s, const lb_point* vectors, double* distortion)
{
	uint8_t predicted[LB_BLOCK_AREA];
	float coefficients[LB_BLOCK_AREA];
	lb_residual corrected;
	double bits = 0.0;
	bool any = false;
	*distortion = 0.0;
	for (int32_t which = 0; which < 4; ++which)
	{
		int32_t index = lb_grid_part(s->g, s->mx, s->my, which);
		if (index < 0)
		{
			continue;
		}
		int32_t bx = 2 * s->mx + (which & 1);
		int32_t by = 2 * s->my + (which >> 1);
		lb_predict_motion(s->planes, bx * LB_BLOCK, by * LB_BLOCK, vectors[which], predicted);
		double plain = lb_squared_error(s->samples[which], predicted);
		lb_transform_residual(s->samples[which], predicted, coefficients);
		lb_quantise(coefficients, s->step, inter_rounding, s->lambda, s->models, 1, &corrected);
		const lb_bit_model* flag = &s->models->coded[1][lb_coded_context(s->g, &s->estimate, bx, by)];
		bool send = corrected.coded && corrected.distortion + s->lambda * (lb_bit_cost(flag, 1) + corrected.bits) <
		                                   plain + s->lambda * lb_bit_cost(flag, 0);
		s->trial.vectors[which] = vectors[which];
		s->trial.coded[which] = send;
		s->estimate.coded[index] = send ? 1 : 0;
		if (send)
		{
			memcpy(s->trial.levels[which], corrected.levels, sizeof corrected.levels);
			lb_reconstruct_block(predicted, corrected.levels, s->step, s->trial_pictures[which]);
			*distortion += corrected.distortion;
			bits += lb_bit_cost(flag, 1) + corrected.bits;
			any = true;
		}
		else
		{
			memcpy(s->trial_pictures[which], predicted, sizeof predicted);
			*distortion += plain;
			bits += lb_bit_cost(flag, 0);
		}
	}
	return any ? bits + s->step_bits : bits;
}

static double least_flag_cost(const lb_bit_model* flags, int32_t count)
{
	double cheapest = HUGE_VAL;
	for (int32_t i = 0; i < count; ++i)
	{
		double zero = lb_bit_cost(&flags[i], 0);
		double one = lb_bit_cost(&flags[i], 1);
		cheapest = zero < cheapest ? zero : cheapest;
		cheapest = one < cheapest ? one : cheapest;
	}
	return cheapest;
}

/* Every macroblock worth its bits as a candidate record: the best of skipping it along the vector its neighbours
   predict, moving it by one vector or one for each block with residuals where they pay, or coding it intra -
   whichever minimises distortion plus lambda times bits - and what it is worth per bit. Each macroblock is judged as
   if every candidate before it is sent, which is what most are. Writes up to one record a macroblock to candidates and
   returns how many, or -1 when the arena refused. */
static int32_t find_candidates(const lb_plane* source, const lb_half_pel* planes, const lb_block_grid* g,
                               const lb_block_weight* weights, const lb_wire_models* models, uint16_t* ages,
                               dd_arena* arena, mb_record* candidates)
{
	candidate_search* s = (candidate_search*)dd_arena_alloc(arena, sizeof(candidate_search),
	                                                        _Alignof(candidate_search));
	if (s == NULL || !lb_state_alloc(&s->estimate, g, arena) || !lb_arena_plane(&s->work, g->width, g->height, arena))
	{
		return -1;
	}
	const lb_plane* base = planes->planes[0];
	memcpy(s->work.pixels, base->pixels, lb_plane_size(base));
	s->source = source;
	s->planes = planes;
	s->g = g;
	s->models = models;
	vector_costs_init(&s->costs, models);
	s->step_bits = lb_signed_cost(&models->step, 0);
	double least_inter_flag = least_flag_cost(models->coded[1], 3);
	double least_intra_block = least_flag_cost(models->coded[0], 3) + least_flag_cost(&models->probable_mode, 1);
	double motion_lambda_scale = sqrt(lb_rd_lambda);
	int32_t count = 0;
	lb_intra_macroblock choice;

	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			int32_t macroblock = lb_grid_mb(g, mx, my);
			s->mx = mx;
			s->my = my;
			s->step = weights[macroblock].step;
			double quantizer_value = (double)lb_quantizer(s->step);
			s->lambda = lb_rd_lambda * quantizer_value * quantizer_value;
			double motion_lambda = motion_lambda_scale * quantizer_value;

			partition whole;
			memset(&whole, 0, sizeof whole);
			double held_error = 0.0;
			for (int32_t which = 0; which < 4; ++which)
			{
				if (lb_grid_part(g, mx, my, which) < 0)
				{
					continue;
				}
				lb_point origin = make_point((2 * mx + (which & 1)) * LB_BLOCK, (2 * my + (which >> 1)) * LB_BLOCK);
				lb_read_block(source, origin.x, origin.y, s->samples[which]);
				lb_read_block(base, origin.x, origin.y, s->held[which]);
				held_error += lb_squared_error(s->samples[which], s->held[which]);
				whole.origin[whole.count] = origin;
				whole.samples[whole.count] = s->samples[which];
				++whole.count;
			}
			if (held_error <= s->lambda * address_bits)
			{
				ages[macroblock] = 0;
				continue;
			}

			int32_t skip_context = lb_neighbour_count(g, &s->estimate, mx, my, LB_MB_SKIP);
			int32_t intra_context = lb_neighbour_count(g, &s->estimate, mx, my, LB_MB_INTRA);
			double unskipped_bits = address_bits + lb_bit_cost(&models->skip[skip_context], 0);
			double inter_bits = unskipped_bits + lb_bit_cost(&models->intra[intra_context], 0);
			lb_point predicted_whole = predict_vector(g, &s->estimate, 2 * mx, 2 * my, 2);

			s->best_cost = held_error;
			s->best_distortion = held_error;
			s->found = false;

			/* Skipped: moved along the predicted vector, and nothing more. */
			{
				search_start(s, LB_MB_SKIP, false);
				double distortion = 0.0;
				for (int32_t which = 0; which < 4; ++which)
				{
					if (lb_grid_part(g, mx, my, which) < 0)
					{
						continue;
					}
					lb_predict_motion(planes, (2 * mx + (which & 1)) * LB_BLOCK, (2 * my + (which >> 1)) * LB_BLOCK,
					                  predicted_whole, s->trial_pictures[which]);
					distortion += lb_squared_error(s->samples[which], s->trial_pictures[which]);
					s->trial.vectors[which] = predicted_whole;
				}
				search_offer(s, distortion, address_bits + lb_bit_cost(&models->skip[skip_context], 1));
			}

			/* One vector: the search's, the predicted one, and none. The search's first step is half the vector
			   range, so its steps together reach all of it. */
			int32_t above = lb_grid_at(g, 2 * mx, 2 * my - 1);
			lb_point seeds[3];
			seeds[0] = make_point(0, 0);
			seeds[1] = s->estimate.last_vector;
			seeds[2] = above >= 0 && s->estimate.moving[above] != 0 ? s->estimate.vectors[above] : make_point(0, 0);
			lb_point searched = search_motion(planes, &whole, predicted_whole, seeds, 3, LB_MAX_MOTION / 2,
			                                  motion_lambda, &s->costs);
			lb_point options[3];
			options[0] = searched;
			options[1] = predicted_whole;
			options[2] = make_point(0, 0);
			for (int32_t option = 0; option < 3; ++option)
			{
				lb_point vector = options[option];
				if ((option > 0 && lb_point_eq(vector, options[0])) || (option > 1 && lb_point_eq(vector, options[1])))
				{
					continue;
				}
				search_start(s, LB_MB_INTER, false);
				lb_point vectors[4] = {vector, vector, vector, vector};
				double distortion = 0.0;
				double bits = search_code_inter(s, vectors, &distortion);
				search_offer(s, distortion,
				             inter_bits + lb_bit_cost(&models->split, 0) +
				                 vector_cost(&s->costs, difference(vector, predicted_whole)) + bits);
			}

			/* A vector for each block, each searched near the macroblock's against what the blocks before it
			   predict. Not tried where even its cheapest conceivable signalling, at no distortion at all, loses to
			   what is already found. */
			double split_floor = s->lambda * (inter_bits + lb_bit_cost(&models->split, 1) +
			                                  (double)whole.count * (s->costs.cheapest + least_inter_flag));
			if (whole.count > 1 && split_floor < s->best_cost)
			{
				search_start(s, LB_MB_INTER, true);
				lb_point last_vector = s->estimate.last_vector;
				lb_point vectors[4];
				memset(vectors, 0, sizeof vectors);
				double vector_bits = 0.0;
				for (int32_t which = 0; which < 4; ++which)
				{
					int32_t index = lb_grid_part(g, mx, my, which);
					if (index < 0)
					{
						continue;
					}
					int32_t bx = 2 * mx + (which & 1);
					int32_t by = 2 * my + (which >> 1);
					lb_point predictor = predict_vector(g, &s->estimate, bx, by, 1);
					partition single;
					memset(&single, 0, sizeof single);
					single.count = 1;
					single.origin[0] = make_point(bx * LB_BLOCK, by * LB_BLOCK);
					single.samples[0] = s->samples[which];
					lb_point part_seeds[3];
					part_seeds[0] = searched;
					part_seeds[1] = predicted_whole;
					part_seeds[2] = make_point(0, 0);
					vectors[which] = search_motion(planes, &single, predictor, part_seeds, 3, split_reach,
					                               motion_lambda, &s->costs);
					vector_bits += vector_cost(&s->costs, difference(vectors[which], predictor));
					s->estimate.moving[index] = 1;
					s->estimate.vectors[index] = vectors[which];
					s->estimate.last_vector = vectors[which];
				}
				s->estimate.last_vector = last_vector;
				double distortion = 0.0;
				double bits = search_code_inter(s, vectors, &distortion);
				search_offer(s, distortion, inter_bits + lb_bit_cost(&models->split, 1) + vector_bits + bits);
			}

			/* Intra, predicted from the picture as the candidates before it leave it, and likewise not tried where
			   its cheapest signalling already loses. */
			double intra_floor = s->lambda * (unskipped_bits + lb_bit_cost(&models->intra[intra_context], 1) +
			                                  (double)whole.count * least_intra_block);
			if (intra_floor < s->best_cost)
			{
				search_start(s, LB_MB_INTRA, false);
				lb_choose_intra(source, &s->work, g, &s->estimate, mx, my, s->step, s->lambda, true, models, &choice);
				bool any = false;
				for (int32_t which = 0; which < 4; ++which)
				{
					s->trial.modes[which] = choice.modes[which];
					s->trial.coded[which] = choice.coded[which];
					any = any || choice.coded[which];
				}
				memcpy(s->trial_pictures, choice.pictures, sizeof s->trial_pictures);
				search_offer(s, choice.distortion,
				             unskipped_bits + lb_bit_cost(&models->intra[intra_context], 1) + choice.bits +
				                 (any ? s->step_bits : 0.0));
			}

			lb_state_clear(&s->estimate, g, mx, my);
			for (int32_t which = 0; which < 4; ++which)
			{
				if (lb_grid_part(g, mx, my, which) >= 0)
				{
					lb_write_block(&s->work, (2 * mx + (which & 1)) * LB_BLOCK, (2 * my + (which >> 1)) * LB_BLOCK,
					               s->found ? s->best_pictures[which] : s->held[which]);
				}
			}
			if (!s->found)
			{
				ages[macroblock] = 0;
				continue;
			}
			mb_record* best = &s->best;
			s->estimate.macroblocks[macroblock] = best->kind;
			for (int32_t which = 0; which < 4; ++which)
			{
				int32_t index = lb_grid_part(g, mx, my, which);
				if (index < 0)
				{
					continue;
				}
				s->estimate.coded[index] = best->coded[which] ? 1 : 0;
				if (best->kind == LB_MB_INTRA)
				{
					s->estimate.modes[index] = best->modes[which];
				}
				else
				{
					s->estimate.moving[index] = 1;
					s->estimate.vectors[index] = best->vectors[which];
					s->estimate.last_vector = best->vectors[which];
				}
			}

			/* Distortion actually removed per bit, tilted towards faces. A macroblock the face has moved off carries
			   a large error at a low importance, so only a bounded gain - and the deadline - ever let it outbid the
			   face itself. */
			best->urgent = ages[macroblock] >= starvation_deadline;
			best->priority = importance_gain(weights[macroblock].importance) * (held_error - s->best_distortion) /
			                 best->bits;
			candidates[count++] = *best;
		}
	}
	return count;
}

/* Urgent records first, then by priority, highest first, then in macroblock order: a total order, so the ranking is
   the same whatever sorts it. */
static bool record_before(const mb_record* x, const mb_record* y)
{
	if (x->urgent != y->urgent)
	{
		return x->urgent;
	}
	if (x->priority != y->priority)
	{
		return x->priority > y->priority;
	}
	return x->index < y->index;
}

/* The records in ranking order, into sorted: pointers are ranked by insertion, a few hundred macroblocks at most, and
   the records copied once. False when the arena refused. */
static bool rank_records(const mb_record* records, size_t count, mb_record* sorted, dd_arena* arena)
{
	const size_t slots = count != 0 ? count : 1;
	const mb_record** order = (const mb_record**)dd_arena_array(arena, slots, sizeof(const mb_record*),
	                                                            _Alignof(const mb_record*));
	if (order == NULL)
	{
		return false;
	}
	for (size_t i = 0; i < count; ++i)
	{
		size_t j = i;
		while (j > 0 && record_before(&records[i], order[j - 1]))
		{
			order[j] = order[j - 1];
			--j;
		}
		order[j] = &records[i];
	}
	for (size_t i = 0; i < count; ++i)
	{
		sorted[i] = *order[i];
	}
	return true;
}

/* Codes a delta packet's records into out and picture, which holds the base on entry, filling state and steps as the
   decoder will. chosen holds a record or null for each macroblock. Inter records are sent as the candidate pass chose
   them, as a skip wherever the vector turns out to be the predicted one; an intra record is chosen afresh from the
   picture as this pass has reconstructed it, which is what its receiver predicts it from. Returns whether any record
   was sent. */
static bool encode_records(lb_range_encoder* out, lb_wire_models* models, const lb_block_grid* g,
                           const lb_half_pel* planes, const lb_plane* source, const mb_record* const* chosen,
                           const uint8_t* recent, lb_plane* picture, uint8_t* steps, lb_packet_state* state)
{
	lb_state_reset(state);
	int32_t macroblocks = lb_grid_macroblocks(g);
	bool any_record = false;
	for (int32_t i = 0; i < macroblocks && !any_record; ++i)
	{
		any_record = chosen[i] != NULL;
	}
	lb_encode_bit(out, &models->records, any_record ? 1 : 0);
	if (!any_record)
	{
		return false;
	}

	int32_t previous_step = LB_FIRST_STEP;
	uint8_t predicted[LB_BLOCK_AREA];
	uint8_t reconstructed[LB_BLOCK_AREA];
	lb_intra_macroblock choice;
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			int32_t macroblock = lb_grid_mb(g, mx, my);
			const mb_record* entry = chosen[macroblock];
			lb_encode_bit(out, &models->updated[updated_context(g, state, recent, mx, my)], entry != NULL ? 1 : 0);
			if (entry == NULL)
			{
				continue;
			}
			int32_t skip_context = lb_neighbour_count(g, state, mx, my, LB_MB_SKIP);
			int32_t intra_context = lb_neighbour_count(g, state, mx, my, LB_MB_INTRA);

			if (entry->kind == LB_MB_INTRA)
			{
				lb_encode_bit(out, &models->skip[skip_context], 0);
				lb_encode_bit(out, &models->intra[intra_context], 1);
				state->macroblocks[macroblock] = LB_MB_INTRA;
				double quantizer_value = (double)lb_quantizer(entry->step);
				lb_choose_intra(source, picture, g, state, mx, my, entry->step,
				                lb_rd_lambda * quantizer_value * quantizer_value, true, models, &choice);
				lb_encode_intra(out, models, g, state, mx, my, &choice, entry->step, false, &previous_step, steps);
				continue;
			}

			bool any = false;
			bool split = false;
			for (int32_t which = 0; which < 4; ++which)
			{
				if (lb_grid_part(g, mx, my, which) < 0)
				{
					continue;
				}
				any = any || entry->coded[which];
				split = split || (entry->split && !lb_point_eq(entry->vectors[which], entry->vectors[0]));
			}
			lb_point predicted_whole = predict_vector(g, state, 2 * mx, 2 * my, 2);
			bool skip = !split && !any && lb_point_eq(entry->vectors[0], predicted_whole);
			lb_encode_bit(out, &models->skip[skip_context], skip ? 1 : 0);
			if (!skip)
			{
				lb_encode_bit(out, &models->intra[intra_context], 0);
				lb_encode_bit(out, &models->split, split ? 1 : 0);
			}
			state->macroblocks[macroblock] = skip ? LB_MB_SKIP : LB_MB_INTER;
			for (int32_t which = 0; which < 4; ++which)
			{
				int32_t index = lb_grid_part(g, mx, my, which);
				if (index < 0)
				{
					continue;
				}
				if (!skip && (split || which == 0))
				{
					lb_point predictor = split
					                         ? predict_vector(g, state, 2 * mx + (which & 1), 2 * my + (which >> 1), 1)
					                         : predicted_whole;
					lb_encode_signed(out, &models->vector[0], entry->vectors[which].x - predictor.x);
					lb_encode_signed(out, &models->vector[1], entry->vectors[which].y - predictor.y);
				}
				state->moving[index] = 1;
				state->vectors[index] = entry->vectors[which];
				state->last_vector = entry->vectors[which];
			}
			if (!skip)
			{
				for (int32_t which = 0; which < 4; ++which)
				{
					int32_t index = lb_grid_part(g, mx, my, which);
					if (index < 0)
					{
						continue;
					}
					lb_encode_bit(
						out, &models->coded[1][lb_coded_context(g, state, 2 * mx + (which & 1), 2 * my + (which >> 1))],
						entry->coded[which] ? 1 : 0);
					state->coded[index] = entry->coded[which] ? 1 : 0;
				}
				if (any)
				{
					lb_encode_signed(out, &models->step, entry->step - previous_step);
					previous_step = entry->step;
				}
				for (int32_t which = 0; which < 4; ++which)
				{
					if (lb_grid_part(g, mx, my, which) >= 0 && entry->coded[which])
					{
						lb_encode_residual(out, models, 1, entry->levels[which]);
					}
				}
			}
			for (int32_t which = 0; which < 4; ++which)
			{
				int32_t index = lb_grid_part(g, mx, my, which);
				if (index < 0)
				{
					continue;
				}
				int32_t x = (2 * mx + (which & 1)) * LB_BLOCK;
				int32_t y = (2 * my + (which >> 1)) * LB_BLOCK;
				lb_predict_motion(planes, x, y, entry->vectors[which], predicted);
				lb_reconstruct_block(predicted, entry->levels[which], entry->step, reconstructed);
				lb_write_block(picture, x, y, reconstructed);
				if (any)
				{
					steps[index] = (uint8_t)entry->step;
				}
			}
		}
	}
	return true;
}

/* The records of a delta packet that says it has some, into picture, which holds the base on entry. updated marks the
   macroblocks they touch. */
static bool decode_records(lb_range_decoder* in, lb_wire_models* models, const lb_block_grid* g, const lb_plane* base,
                           const uint8_t* recent, lb_plane* picture, uint8_t* steps, uint8_t* updated, dd_arena* arena)
{
	lb_half_pel planes;
	lb_packet_state state;
	if (!lb_half_pel_build(&planes, base, arena) || !lb_state_alloc(&state, g, arena))
	{
		return false;
	}
	int32_t previous_step = LB_FIRST_STEP;
	bool any_record = false;
	uint8_t predicted[LB_BLOCK_AREA];
	uint8_t reconstructed[LB_BLOCK_AREA];
	int16_t levels[4][LB_BLOCK_AREA];
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			int32_t macroblock = lb_grid_mb(g, mx, my);
			if (lb_decode_bit(in, &models->updated[updated_context(g, &state, recent, mx, my)]) == 0)
			{
				if (!lb_decoder_ok(in))
				{
					return false;
				}
				continue;
			}
			any_record = true;
			updated[macroblock] = 1;
			int32_t skip_context = lb_neighbour_count(g, &state, mx, my, LB_MB_SKIP);
			int32_t intra_context = lb_neighbour_count(g, &state, mx, my, LB_MB_INTRA);
			bool skip = lb_decode_bit(in, &models->skip[skip_context]) != 0;
			if (!skip && lb_decode_bit(in, &models->intra[intra_context]) != 0)
			{
				state.macroblocks[macroblock] = LB_MB_INTRA;
				if (!lb_decode_intra(in, models, g, &state, picture, mx, my, false, &previous_step, steps))
				{
					return false;
				}
				continue;
			}
			bool split = !skip && lb_decode_bit(in, &models->split) != 0;
			state.macroblocks[macroblock] = skip ? LB_MB_SKIP : LB_MB_INTER;

			lb_point predicted_whole = predict_vector(g, &state, 2 * mx, 2 * my, 2);
			lb_point vectors[4];
			memset(vectors, 0, sizeof vectors);
			for (int32_t which = 0; which < 4; ++which)
			{
				int32_t index = lb_grid_part(g, mx, my, which);
				if (index < 0)
				{
					continue;
				}
				vectors[which] = which == 0 || split ? predicted_whole : vectors[0];
				if (!skip && (split || which == 0))
				{
					lb_point predictor = split
					                         ? predict_vector(g, &state, 2 * mx + (which & 1), 2 * my + (which >> 1), 1)
					                         : predicted_whole;
					int32_t dx = lb_decode_signed(in, &models->vector[0]);
					int32_t dy = lb_decode_signed(in, &models->vector[1]);
					vectors[which] = make_point(predictor.x + dx, predictor.y + dy);
					if (!lb_decoder_ok(in) || !vector_inside(vectors[which]))
					{
						return false;
					}
				}
				state.moving[index] = 1;
				state.vectors[index] = vectors[which];
				state.last_vector = vectors[which];
			}

			bool coded[4] = {false, false, false, false};
			bool any = false;
			if (!skip)
			{
				for (int32_t which = 0; which < 4; ++which)
				{
					int32_t index = lb_grid_part(g, mx, my, which);
					if (index < 0)
					{
						continue;
					}
					coded[which] = lb_decode_bit(in, &models->coded[1][lb_coded_context(g, &state, 2 * mx + (which & 1),
					                                                                    2 * my + (which >> 1))]) != 0;
					state.coded[index] = coded[which] ? 1 : 0;
					any = any || coded[which];
				}
			}
			int32_t step = previous_step;
			if (any)
			{
				step = previous_step + lb_decode_signed(in, &models->step);
				if (!lb_decoder_ok(in) || step < 0 || step >= LB_LADDER_STEPS)
				{
					return false;
				}
				previous_step = step;
			}
			memset(levels, 0, sizeof levels);
			for (int32_t which = 0; which < 4; ++which)
			{
				if (coded[which] && !lb_decode_residual(in, models, 1, levels[which]))
				{
					return false;
				}
			}
			for (int32_t which = 0; which < 4; ++which)
			{
				int32_t index = lb_grid_part(g, mx, my, which);
				if (index < 0)
				{
					continue;
				}
				int32_t x = (2 * mx + (which & 1)) * LB_BLOCK;
				int32_t y = (2 * my + (which >> 1)) * LB_BLOCK;
				lb_predict_motion(&planes, x, y, vectors[which], predicted);
				lb_reconstruct_block(predicted, levels[which], step, reconstructed);
				lb_write_block(picture, x, y, reconstructed);
				if (any)
				{
					steps[index] = (uint8_t)step;
				}
			}
			if (!lb_decoder_ok(in))
			{
				return false;
			}
		}
	}
	/* A packet that says it has records has at least one. */
	if (!any_record)
	{
		return false;
	}
	lb_loop_filter(picture, g, &state, steps);
	return true;
}

/* Whether the warp brings the blocks it moves closer to the source than leaving them alone would: a hand over the
   face or a lost track moves the mesh without moving the face. */
static bool warp_improves_prediction(const lb_plane* source, const lb_plane* previous, const lb_plane* warped,
                                     const lb_block_grid* g)
{
	double still_error = 0.0;
	double warped_error = 0.0;
	uint8_t samples[LB_BLOCK_AREA];
	uint8_t held[LB_BLOCK_AREA];
	uint8_t moved[LB_BLOCK_AREA];
	for (int32_t index = 0; index < lb_grid_blocks(g); ++index)
	{
		int32_t block_x = index % g->cols * LB_BLOCK;
		int32_t block_y = index / g->cols * LB_BLOCK;
		lb_read_block(previous, block_x, block_y, held);
		lb_read_block(warped, block_x, block_y, moved);
		if (memcmp(held, moved, sizeof held) == 0)
		{
			continue;
		}
		lb_read_block(source, block_x, block_y, samples);
		still_error += lb_squared_error(samples, held);
		warped_error += lb_squared_error(samples, moved);
	}
	return warped_error < still_error;
}

/* ---- The wire -------------------------------------------------------------------------------------------------- */

dd_status lb_wire_create(const dd_allocator* alloc, lb_wire** out, dd_error* err)
{
	*out = NULL;
	lb_wire* w = (lb_wire*)dd_alloc(alloc, sizeof(lb_wire));
	if (w == NULL)
	{
		return dd_fail(err, DD_NO_MEMORY, dd_string_cstr("no memory for the wire"));
	}
	memset(w, 0, sizeof *w);
	w->alloc = alloc;
	for (int32_t i = 0; i < 4; ++i)
	{
		side_init(&w->sides[i], alloc);
	}
	w->encoder = &w->sides[0];
	w->decoder = &w->sides[1];
	w->encoder_next = &w->sides[2];
	w->decoder_next = &w->sides[3];
	lb_plane_init(&w->warped, alloc);
	lb_wire_models_init(&w->models_after_geometry);
	lb_range_encoder_init(&w->out, alloc);
	lb_range_encoder_init(&w->after_geometry, alloc);
	dd_arena_init_growable(&w->scratch, alloc, scratch_chunk);
	*out = w;
	return DD_OK;
}

void lb_wire_reset(lb_wire* w)
{
	for (int32_t i = 0; i < 4; ++i)
	{
		side_free(&w->sides[i]);
	}
	dd_free(w->alloc, w->ages, w->age_count * sizeof(uint16_t));
	w->ages = NULL;
	w->age_count = 0;
	lb_plane_free(&w->warped);
	lb_range_encoder_free(&w->out);
	lb_range_encoder_free(&w->after_geometry);
	dd_arena_free(&w->scratch);
}

void lb_wire_destroy(lb_wire* w)
{
	if (w == NULL)
	{
		return;
	}
	lb_wire_reset(w);
	dd_free(w->alloc, w, sizeof(lb_wire));
}

/* The macroblocks' ages as the packet starts, a copy in the arena: zero for a keyframe or a new size. */
static uint16_t* starting_ages(const lb_wire* w, size_t macroblocks, bool keyframe, dd_arena* arena)
{
	uint16_t* ages = (uint16_t*)dd_arena_array(arena, macroblocks, sizeof(uint16_t), _Alignof(uint16_t));
	if (ages != NULL && !keyframe && w->age_count == macroblocks && macroblocks != 0)
	{
		memcpy(ages, w->ages, macroblocks * sizeof(uint16_t));
	}
	return ages;
}

/* The ages a packet leaves, kept for the next; false when the allocator refused, the old ones kept. */
static bool commit_ages(lb_wire* w, const uint16_t* ages, size_t macroblocks)
{
	if (w->age_count != macroblocks)
	{
		uint16_t* fresh = NULL;
		if (macroblocks != 0)
		{
			fresh = (uint16_t*)dd_alloc(w->alloc, macroblocks * sizeof(uint16_t));
			if (fresh == NULL)
			{
				return false;
			}
		}
		dd_free(w->alloc, w->ages, w->age_count * sizeof(uint16_t));
		w->ages = fresh;
		w->age_count = macroblocks;
	}
	if (macroblocks != 0)
	{
		memcpy(w->ages, ages, macroblocks * sizeof(uint16_t));
	}
	return true;
}

static void write_u16(uint8_t* out, int32_t value)
{
	out[0] = (uint8_t)(value & 0xff);
	out[1] = (uint8_t)((value >> 8) & 0xff);
}

/* A delta packet's records chosen and coded into w->out within max_packet_bytes, next's picture, steps and recent
   filled. Only records are budgeted: the landmarks already in w->out are never dropped, so a packet can exceed the
   budget by its landmarks alone. Returns false when the arena refused; sets *any_record and the packet's limited and
   updated_blocks. */
static bool encode_delta_records(lb_wire* w, const lb_plane* source, const lb_half_pel* planes, const lb_block_grid* g,
                                 const lb_block_weight* weights, uint16_t* ages, size_t header_bytes,
                                 size_t max_packet_bytes, wire_side* next, lb_packet* packet, bool* any_record,
                                 dd_arena* arena)
{
	size_t macroblocks = (size_t)lb_grid_macroblocks(g);
	mb_record* found_records = (mb_record*)dd_arena_array(arena, macroblocks, sizeof(mb_record), _Alignof(mb_record));
	mb_record* candidates = (mb_record*)dd_arena_array(arena, macroblocks, sizeof(mb_record), _Alignof(mb_record));
	const mb_record** chosen = (const mb_record**)dd_arena_array(arena, macroblocks, sizeof(const mb_record*),
	                                                             _Alignof(const mb_record*));
	bool* selected = (bool*)dd_arena_array(arena, macroblocks, sizeof(bool), _Alignof(bool));
	lb_packet_state state;
	if (found_records == NULL || candidates == NULL || chosen == NULL || selected == NULL ||
	    !lb_state_alloc(&state, g, arena))
	{
		return false;
	}
	int32_t found = find_candidates(source, planes, g, weights, &next->models, ages, arena, found_records);
	if (found < 0)
	{
		return false;
	}
	size_t count = (size_t)found;
	if (!rank_records(found_records, count, candidates, arena))
	{
		return false;
	}

	/* Choose on estimated bits, then code in macroblock order and, while the real packet is over its cap, drop the
	   least deserving records and code again. The range coder knows its exact length at every point, so the records
	   fit the cap whenever any remain; the landmarks in w->out are not dropped, and when they alone exceed the cap the
	   loop ends with no records and the packet is sent over it. */
	size_t fixed_bytes = header_bytes + lb_encoder_size_if_finished(&w->out);
	double available_bits = max_packet_bytes == 0            ? HUGE_VAL
	                        : max_packet_bytes > fixed_bytes ? (double)(max_packet_bytes - fixed_bytes) * 8.0 - 8.0
	                                                         : 0.0;
	double used_bits = 0.0;
	for (size_t i = 0; i < count; ++i)
	{
		selected[i] = false;
		if (used_bits + candidates[i].bits > available_bits)
		{
			continue;
		}
		used_bits += candidates[i].bits;
		selected[i] = true;
	}

	if (!encoder_copy(&w->after_geometry, &w->out))
	{
		return false;
	}
	w->models_after_geometry = next->models;
	for (;;)
	{
		memset(chosen, 0, macroblocks * sizeof(const mb_record*));
		for (size_t i = 0; i < count; ++i)
		{
			if (selected[i])
			{
				chosen[candidates[i].index] = &candidates[i];
			}
		}
		if (!encoder_copy(&w->out, &w->after_geometry) || !lb_plane_copy(&next->picture, planes->planes[0]) ||
		    !lb_bytes_assign(&next->steps, lb_bytes_view(&w->encoder->steps)))
		{
			return false;
		}
		next->models = w->models_after_geometry;
		*any_record = encode_records(&w->out, &next->models, g, planes, source, chosen, w->encoder->recent.p,
		                             &next->picture, next->steps.p, &state);
		size_t size = header_bytes + lb_encoder_size_if_finished(&w->out);
		if (max_packet_bytes == 0 || size <= max_packet_bytes || !*any_record)
		{
			break;
		}
		double overflow_bits = (double)(size - max_packet_bytes) * 8.0;
		for (size_t i = count; i-- > 0 && overflow_bits > 0.0;)
		{
			if (!selected[i])
			{
				continue;
			}
			selected[i] = false;
			overflow_bits -= candidates[i].bits;
		}
	}
	for (size_t i = 0; i < count; ++i)
	{
		uint16_t* age = &ages[candidates[i].index];
		if (selected[i])
		{
			*age = 0;
		}
		else if (*age < 0xffff)
		{
			++*age;
		}
		packet->limited = packet->limited || !selected[i];
	}

	if (!clear_recent(&next->recent, macroblocks))
	{
		return false;
	}
	for (int32_t my = 0; my < g->mb_rows; ++my)
	{
		for (int32_t mx = 0; mx < g->mb_cols; ++mx)
		{
			int32_t macroblock = lb_grid_mb(g, mx, my);
			if (state.macroblocks[macroblock] == LB_MB_UNTOUCHED)
			{
				continue;
			}
			next->recent.p[macroblock] = 1;
			for (int32_t which = 0; which < 4; ++which)
			{
				if (lb_grid_part(g, mx, my, which) >= 0)
				{
					++packet->updated_blocks;
				}
			}
		}
	}
	if (*any_record)
	{
		lb_loop_filter(&next->picture, g, &state, next->steps.p);
	}
	return true;
}

/* The warp a packet asks for, computed the same way at both ends: the face a side holds, moved from the landmarks it was
   drawn at onto the packet's new ones, into warped. *moved says whether any face moved, which is the only case a packet
   warps. A refused allocation is an error that says the warp was refused, never a silent skip. */
static dd_status packet_warp(const wire_side* held, const lb_geometry* next, lb_plane* warped, bool* moved,
                             dd_error* error)
{
	*moved = false;
	if (!same_layout(&held->geometry, next))
	{
		return DD_OK;
	}
	if (lb_warp_faces(&held->picture, &held->geometry, next, warped, moved) != DD_OK)
	{
		return dd_fail(error, DD_NO_MEMORY,
		               dd_string_cstr("out of memory: the warp onto the new landmarks was refused"));
	}
	return DD_OK;
}

/* The packet into w->out and w->encoder_next, and the ages it leaves into *ages_left, in arena. Commits nothing.
   Returns DD_NO_MEMORY, with error saying what was refused, when an allocator refused; *send is false when there is
   nothing worth sending. */
static dd_status encode_packet(lb_wire* w, const lb_plane* source, const lb_plane* importance, const lb_geometry* faces,
                               bool force_keyframe, size_t max_packet_bytes, int32_t quality, uint8_t* header,
                               size_t* header_bytes, lb_packet* packet, bool* send, uint16_t** ages_left,
                               dd_arena* arena, dd_error* error)
{
	int32_t width = source->width;
	int32_t height = source->height;
	lb_block_grid g = lb_grid_make(width, height);
	size_t macroblocks = (size_t)lb_grid_macroblocks(&g);
	wire_side* encoder = w->encoder;
	wire_side* next = w->encoder_next;
	bool keyframe = force_keyframe || !encoder->has_models || encoder->picture.width != width ||
	                encoder->picture.height != height;
	bound_faces(faces, &next->geometry);
	lb_block_weight* weights = lb_weigh_macroblocks(importance, &g, lb_clamp(quality, 0, LB_LADDER_STEPS - 1), arena);
	uint16_t* ages = starting_ages(w, macroblocks, keyframe, arena);
	if (weights == NULL || ages == NULL)
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the packet's macroblock plan was refused"));
	}
	*ages_left = ages;

	/* Nothing below touches the encoder's own state until the packet is known to be sent. */
	if (keyframe)
	{
		lb_wire_models_init(&next->models);
	}
	else
	{
		next->models = encoder->models;
	}
	next->has_models = true;
	encoder_restart(&w->out);
	*send = true;

	if (keyframe)
	{
		header[0] = (uint8_t)((wire_version << 4) | flag_keyframe);
		write_u16(header + 1, width);
		write_u16(header + 3, height);
		*header_bytes = 5;
		encode_geometry(&w->out, &next->models, &next->geometry, &next->geometry, true);
		packet->geometry_bytes = lb_encoder_size_if_finished(&w->out) - 4;
		if (!lb_encode_keyframe(&w->out, &next->models, source, &g, weights, &next->picture, &next->steps, arena) ||
		    !clear_recent(&next->recent, macroblocks))
		{
			return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the keyframe could not be coded"));
		}
		packet->keyframe = true;
		packet->geometry = true;
		packet->updated_blocks = lb_grid_blocks(&g);
		return DD_OK;
	}

	/* New landmarks are always sent. The warp onto them is committed only when it brings the picture closer to the
	   source. */
	bool geometry = !lb_geometry_eq(&next->geometry, &encoder->geometry);
	bool warp = false;
	if (geometry)
	{
		bool moved = false;
		const dd_status status = packet_warp(encoder, &next->geometry, &w->warped, &moved, error);
		if (status != DD_OK)
		{
			return status;
		}
		warp = moved && warp_improves_prediction(source, &encoder->picture, &w->warped, &g);
	}
	const lb_plane* base = warp ? &w->warped : &encoder->picture;
	lb_half_pel planes;
	if (!lb_half_pel_build(&planes, base, arena))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the reference picture could not be built"));
	}

	header[0] = (uint8_t)((wire_version << 4) | (geometry ? flag_geometry : 0) | (warp ? flag_warp : 0));
	*header_bytes = 1;
	if (geometry)
	{
		encode_geometry(&w->out, &next->models, &encoder->geometry, &next->geometry, false);
		packet->geometry_bytes = lb_encoder_size_if_finished(&w->out) - 4;
	}

	bool any_record = false;
	if (!encode_delta_records(w, source, &planes, &g, weights, ages, *header_bytes, max_packet_bytes, next, packet,
	                          &any_record, arena))
	{
		return dd_fail(error, DD_NO_MEMORY,
		               dd_string_cstr("out of memory: the packet's macroblocks could not be coded"));
	}
	/* A packet with neither landmarks nor records is never sent, and leaves nothing but the ages. */
	if (!geometry && !any_record)
	{
		*send = false;
		packet->updated_blocks = 0;
		return DD_OK;
	}
	packet->geometry = geometry;
	packet->warped = warp;
	return DD_OK;
}

dd_status lb_wire_encode(lb_wire* w, const lb_plane* source, const lb_plane* importance, const lb_geometry* faces,
                         bool force_keyframe, size_t max_packet_bytes, int32_t quality, lb_packet* packet,
                         dd_error* error)
{
	lb_packet_reset(packet);
	int32_t width = source->width;
	int32_t height = source->height;
	if (lb_plane_empty(source) || width <= 0 || height <= 0 || width > max_dimension || height > max_dimension)
	{
		return DD_OK;
	}
	lb_block_grid g = lb_grid_make(width, height);
	dd_arena_mark mark;
	if (!scratch_begin(w, &g, &mark))
	{
		return dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the packet's scratch was refused"));
	}
	uint8_t header[5];
	size_t header_bytes = 0;
	bool send = false;
	uint16_t* ages = NULL;
	dd_status status = encode_packet(w, source, importance, faces, force_keyframe, max_packet_bytes, quality, header,
	                                 &header_bytes, packet, &send, &ages, &w->scratch, error);
	if (status == DD_OK && send)
	{
		const bool whole = lb_encoder_finish(&w->out) &&
		                   lb_bytes_assign(&packet->bytes, dd_view_u8_make(header, header_bytes)) &&
		                   lb_bytes_append(&packet->bytes, lb_bytes_view(&w->out.out));
		if (!whole)
		{
			status = dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the packet's bytes were refused"));
		}
	}
	/* Only once the packet is whole, or known not to be sent, does anything commit: the ages, then the encoder's side.
	   The ages are in the scratch arena, so they commit before it is restored. */
	if (status == DD_OK && !commit_ages(w, ages, (size_t)lb_grid_macroblocks(&g)))
	{
		status = dd_fail(error, DD_NO_MEMORY, dd_string_cstr("out of memory: the macroblock ages were refused"));
	}
	if (status == DD_OK && send)
	{
		swap_sides(&w->encoder, &w->encoder_next);
	}
	dd_arena_restore(&w->scratch, mark);
	if (status != DD_OK || !send)
	{
		bool limited = packet->limited;
		lb_packet_reset(packet);
		packet->limited = status == DD_OK && limited;
	}
	return status;
}

/* The packet into w->decoder_next; false for a packet that is malformed, out of order or truncated, or when an
   allocator refused. */
static bool decode_packet(lb_wire* w, dd_view_u8 bytes, dd_arena* arena)
{
	wire_side* decoder = w->decoder;
	wire_side* next = w->decoder_next;
	int32_t flags = bytes.p[0] & 0x0f;
	bool keyframe = (flags & flag_keyframe) != 0;
	bool geometry = (flags & flag_geometry) != 0;
	bool warp = (flags & flag_warp) != 0;
	if ((flags & ~(flag_keyframe | flag_geometry | flag_warp)) != 0 || (keyframe && (geometry || warp)) ||
	    (warp && !geometry))
	{
		return false;
	}

	size_t offset = 1;
	int32_t width = decoder->picture.width;
	int32_t height = decoder->picture.height;
	if (keyframe)
	{
		if (bytes.len < 5)
		{
			return false;
		}
		width = (int32_t)bytes.p[1] | ((int32_t)bytes.p[2] << 8);
		height = (int32_t)bytes.p[3] | ((int32_t)bytes.p[4] << 8);
		if (width <= 0 || height <= 0 || width > max_dimension || height > max_dimension)
		{
			return false;
		}
		offset = 5;
	}
	else if (!decoder->has_models || lb_plane_empty(&decoder->picture))
	{
		return false;
	}
	lb_block_grid g = lb_grid_make(width, height);
	size_t macroblocks = (size_t)lb_grid_macroblocks(&g);

	if (keyframe)
	{
		lb_wire_models_init(&next->models);
	}
	else
	{
		next->models = decoder->models;
	}
	next->has_models = true;
	lb_range_decoder in;
	lb_range_decoder_init(&in, dd_view_u8_make(bytes.p + offset, bytes.len - offset));
	if (keyframe)
	{
		next->geometry.count = 0;
	}
	else
	{
		next->geometry = decoder->geometry;
	}
	if ((keyframe || geometry) && !decode_geometry(&in, &next->models, keyframe, &next->geometry))
	{
		return false;
	}

	if (!clear_recent(&next->recent, macroblocks))
	{
		return false;
	}
	if (keyframe)
	{
		if (!lb_decode_keyframe(&in, &next->models, &g, &next->picture, &next->steps, arena))
		{
			return false;
		}
	}
	else
	{
		if (warp)
		{
			/* A packet that asks for a warp must move a face the receiver holds, as the sender's did. */
			bool moved = false;
			if (packet_warp(decoder, &next->geometry, &w->warped, &moved, NULL) != DD_OK || !moved)
			{
				return false;
			}
		}
		const lb_plane* base = warp ? &w->warped : &decoder->picture;
		if (!lb_plane_copy(&next->picture, base) || !lb_bytes_assign(&next->steps, lb_bytes_view(&decoder->steps)))
		{
			return false;
		}
		if (lb_decode_bit(&in, &next->models.records) != 0 &&
		    !decode_records(&in, &next->models, &g, base, decoder->recent.p, &next->picture, next->steps.p,
		                    next->recent.p, arena))
		{
			return false;
		}
	}
	return lb_decoder_finished(&in);
}

bool lb_wire_decode(lb_wire* w, dd_view_u8 packet, lb_plane* picture)
{
	if (packet.len == 0 || packet.p[0] >> 4 != wire_version)
	{
		return false;
	}
	int32_t width = w->decoder->picture.width;
	int32_t height = w->decoder->picture.height;
	if ((packet.p[0] & flag_keyframe) != 0 && packet.len >= 5)
	{
		width = (int32_t)packet.p[1] | ((int32_t)packet.p[2] << 8);
		height = (int32_t)packet.p[3] | ((int32_t)packet.p[4] << 8);
	}
	lb_block_grid g = lb_grid_make(lb_clamp(width, 0, max_dimension), lb_clamp(height, 0, max_dimension));
	dd_arena_mark mark;
	if (!scratch_begin(w, &g, &mark))
	{
		return false;
	}
	bool ok = decode_packet(w, packet, &w->scratch);
	dd_arena_restore(&w->scratch, mark);
	if (!ok)
	{
		return false;
	}
	if (picture != NULL && !lb_plane_copy(picture, &w->decoder_next->picture))
	{
		return false;
	}
	swap_sides(&w->decoder, &w->decoder_next);
	return true;
}

const lb_plane* lb_wire_shown(const lb_wire* w)
{
	return lb_plane_empty(&w->decoder->picture) ? NULL : &w->decoder->picture;
}

const lb_geometry* lb_wire_transmitted(const lb_wire* w)
{
	return &w->encoder->geometry;
}

const lb_geometry* lb_wire_received(const lb_wire* w)
{
	return &w->decoder->geometry;
}

static bool bytes_eq(const lb_bytes* a, const lb_bytes* b)
{
	return a->len == b->len && (a->len == 0 || memcmp(a->p, b->p, a->len) == 0);
}

bool lb_wire_in_sync(const lb_wire* w)
{
	return lb_plane_eq(&w->encoder->picture, &w->decoder->picture) &&
	       bytes_eq(&w->encoder->steps, &w->decoder->steps) && bytes_eq(&w->encoder->recent, &w->decoder->recent) &&
	       lb_geometry_eq(&w->encoder->geometry, &w->decoder->geometry);
}

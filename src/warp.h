/* Piecewise-affine warping of a decoded picture onto newer face geometry.

   Both ends of the low-ban wire hold the same reference picture and the same transmitted landmarks, so both can move
   the face they already have to where the newest geometry puts it without spending a byte. That is what lets geometry
   run faster than pictures: the receiver animates the face between picture packets, and the next packet only has to
   correct what the warp got wrong. Everything here is integer arithmetic, so the two ends agree exactly whatever
   compiler or optimisation settings built them. */
#ifndef LB_WARP_H
#define LB_WARP_H

#include "image.h"

#ifdef __cplusplus
extern "C"
{
#endif

typedef struct lb_mesh_triangle
{
	int32_t a;
	int32_t b;
	int32_t c;
} lb_mesh_triangle;

enum
{
	LB_OUTLINE_POINTS = 12,
	/* The most points a mesh holds, and the most a triangulation reads: a face's own, then its outline ring. */
	LB_MESH_MAX_POINTS = LB_MAX_FACE_POINTS + LB_OUTLINE_POINTS,
	/* The most triangles a triangulation of LB_MESH_MAX_POINTS points returns. */
	LB_MESH_MAX_TRIANGLES = 2 * LB_MESH_MAX_POINTS + 8
};

/* The five landmarks plus a ring of twelve around them - forehead, temples, cheeks, jaw and chin - placed from the
   eyes and mouth alone, so the whole face moves with its landmarks. Writes up to LB_MESH_MAX_POINTS points to mesh
   and returns how many: the landmarks clamped, and the ring only when there are exactly five. */
int32_t lb_face_mesh_points(const lb_point* landmarks, int32_t count, lb_point* mesh);

/* Delaunay triangulation by Bowyer-Watson with exact integer predicates. Repeated points are left out, so coincident
   landmarks do not produce zero-area triangles, and every triangle is returned with a positive signed area.
   Coordinates are clamped to +/-2048. Reads at most LB_MESH_MAX_POINTS points; writes at most LB_MESH_MAX_TRIANGLES
   triangles to out and returns how many. */
int32_t lb_delaunay_triangles(const lb_point* points, int32_t count, lb_mesh_triangle* out);

/* Moves the faces in reference, drawn at from, to to. Each face is triangulated at its new position and every pixel
   inside the mesh is sampled from the matching triangle at the old position; everything outside every mesh is copied.
   Faces are paired by index and left alone unless both sides have all five landmarks. *moved says whether any face
   moved: when none did, out is an exact copy of reference. DD_NO_MEMORY when a scratch plane is refused, with out and
   *moved as they were. */
dd_status lb_warp_faces(const lb_plane* reference, const lb_geometry* from, const lb_geometry* to, lb_plane* out,
                        bool* moved);

/* Integer division of every coordinate, rounding towards negative infinity. Transmitted geometry is on a two pixel
   grid, so halving it for the coded picture is exact. out may be geometry. */
void lb_scale_geometry(const lb_geometry* geometry, int32_t divisor, lb_geometry* out);

#ifdef __cplusplus
}
#endif

#endif

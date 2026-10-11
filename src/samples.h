/* The files in samples/: the stills and clips that replay_start shows and the evaluation scores. */
#ifndef LB_SAMPLES_H
#define LB_SAMPLES_H

#include "dd.h"

enum
{
	LB_SAMPLE_NAME_CAP = 256
};

typedef struct lb_sample
{
	char name[LB_SAMPLE_NAME_CAP];
	uint64_t bytes;
} lb_sample;

/* One array from the allocator, sorted by name. */
typedef struct lb_samples
{
	char folder[1024];
	size_t folder_len;
	lb_sample* items;
	size_t count;
	size_t cap;
	const dd_allocator* alloc;
} lb_samples;

/* The regular files in folder whose extension is one of extensions, ignoring case as Windows' file system does, sorted
   by name. A folder that cannot be listed, or whose path is too long to keep, gives none. DD_NO_MEMORY when the
   allocator refuses. */
dd_status lb_samples_find(const dd_allocator* alloc, dd_string folder, dd_view_string extensions, lb_samples* out);
/* The same in low-ban's own samples folder. */
dd_status lb_samples_find_own(const dd_allocator* alloc, dd_view_string extensions, lb_samples* out);
void lb_samples_free(lb_samples* s);

/* folder/name into storage; empty when it does not fit. */
dd_string lb_samples_path(const lb_samples* s, size_t i, dd_slice_u8 storage);
/* Whether a name is a clip (.y4m or .mp4) rather than a still. */
bool lb_sample_is_clip(dd_string name);

/* Whether a path names its place from a root: "/x", "\x" or "C:...". */
bool lb_path_is_absolute(dd_string path);

/* Whether a name is a plain file name, which is all a name looked up in samples/ may be: not empty, with no folder
   separator, drive colon, NUL or dot segment, so folder/name never names anything outside the folder. */
bool lb_sample_name_ok(dd_string name);
/* folder/name into storage, as path, for a name lb_sample_name_ok accepts. DD_INVALID_ARGUMENT for any other name,
   DD_NOT_FOUND for no folder, and DD_TOO_LARGE when the path does not fit storage. */
dd_status lb_samples_resolve(dd_string folder, dd_string name, dd_slice_u8 storage, dd_string* path);
/* The first of folders that holds a file of that name, as lb_samples_resolve writes it. DD_INVALID_ARGUMENT for a name
   it refuses, and DD_NOT_FOUND when no folder holds the file. */
dd_status lb_samples_lookup(dd_view_string folders, dd_string name, dd_slice_u8 storage, dd_string* path);

#endif

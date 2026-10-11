#include "samples.h"

#include "engine.h"

#include "libdesktop/sys/path.h"
#include "libdesktop/text/compare.h"

#include <string.h>

enum
{
	FIRST_CAP = 32,
	ENTRIES_AT_ONCE = 16
};

static bool wanted(dd_string name, dd_view_string extensions)
{
	const dd_string extension = sys_path_extension(name);
	for (size_t i = 0; i < extensions.len; ++i)
	{
		if (extension.len != 0 && txt_icmp(extension, extensions.p[i]) == 0)
		{
			return true;
		}
	}
	return false;
}

static int32_t compare_names(const char* a, const char* b)
{
	const size_t na = strlen(a);
	const size_t nb = strlen(b);
	const int32_t c = (int32_t)memcmp(a, b, na < nb ? na : nb);
	if (c != 0)
	{
		return c;
	}
	return na < nb ? -1 : na > nb ? 1 : 0;
}

static bool grow(lb_samples* s)
{
	const size_t cap = s->cap == 0 ? FIRST_CAP : s->cap * 2;
	lb_sample* items = (lb_sample*)dd_alloc(s->alloc, cap * sizeof *items);
	if (items == NULL)
	{
		return false;
	}
	if (s->count != 0)
	{
		memcpy(items, s->items, s->count * sizeof *items);
	}
	if (s->items != NULL)
	{
		dd_free(s->alloc, s->items, s->cap * sizeof *s->items);
	}
	s->items = items;
	s->cap = cap;
	return true;
}

/* Inserted in its place by name, so the list is sorted as it is read. */
static bool add(lb_samples* s, dd_string name, uint64_t bytes)
{
	size_t at;
	if (name.len >= LB_SAMPLE_NAME_CAP)
	{
		return true;
	}
	if (s->count == s->cap && !grow(s))
	{
		return false;
	}
	at = s->count;
	{
		char text[LB_SAMPLE_NAME_CAP];
		memcpy(text, name.p, name.len);
		text[name.len] = 0;
		while (at > 0 && compare_names(s->items[at - 1].name, text) > 0)
		{
			s->items[at] = s->items[at - 1];
			--at;
		}
		memcpy(s->items[at].name, text, name.len + 1);
	}
	s->items[at].bytes = bytes;
	++s->count;
	return true;
}

dd_status lb_samples_find(const dd_allocator* alloc, dd_string folder, dd_view_string extensions, lb_samples* out)
{
	sys_dir_iter it;
	sys_dir_entry entries[ENTRIES_AT_ONCE];
	uint8_t names[ENTRIES_AT_ONCE * 64 + 1024];
	dd_status status = DD_OK;
	memset(out, 0, sizeof *out);
	out->alloc = alloc;
	/* The samples' paths are made from the folder kept here, so one too long to keep is not listed. */
	if (folder.len == 0 || folder.len >= sizeof out->folder)
	{
		return DD_OK;
	}
	memcpy(out->folder, folder.p, folder.len);
	out->folder[folder.len] = 0;
	out->folder_len = folder.len;
	if (sys_dir_open(folder, &it, NULL) != DD_OK)
	{
		return DD_OK;
	}
	for (;;)
	{
		size_t count = 0;
		if (sys_dir_next(&it, (sys_dir_entries){entries, ENTRIES_AT_ONCE}, dd_slice_u8_make(names, sizeof names),
		                 &count, NULL) != DD_OK ||
		    count == 0)
		{
			break;
		}
		for (size_t i = 0; i < count && status == DD_OK; ++i)
		{
			if (entries[i].info.kind == SYS_KIND_FILE && wanted(entries[i].name, extensions) &&
			    !add(out, entries[i].name, entries[i].info.size))
			{
				status = DD_NO_MEMORY;
			}
		}
		if (status != DD_OK)
		{
			break;
		}
	}
	sys_dir_close(&it);
	return status;
}

dd_status lb_samples_find_own(const dd_allocator* alloc, dd_view_string extensions, lb_samples* out)
{
	uint8_t storage[LB_PATH_CAP];
	return lb_samples_find(alloc, lb_samples_folder(dd_slice_u8_make(storage, sizeof storage)), extensions, out);
}

void lb_samples_free(lb_samples* s)
{
	if (s->items != NULL)
	{
		dd_free(s->alloc, s->items, s->cap * sizeof *s->items);
	}
	s->items = NULL;
	s->count = 0;
	s->cap = 0;
}

dd_string lb_samples_path(const lb_samples* s, size_t i, dd_slice_u8 storage)
{
	const size_t name = strlen(s->items[i].name);
	const size_t n = s->folder_len + 1 + name;
	if (n >= storage.len)
	{
		return dd_string_make(NULL, 0);
	}
	memcpy(storage.p, s->folder, s->folder_len);
	storage.p[s->folder_len] = '/';
	memcpy(storage.p + s->folder_len + 1, s->items[i].name, name);
	storage.p[n] = 0;
	return dd_string_make(storage.p, n);
}

bool lb_sample_is_clip(dd_string name)
{
	return lb_is_clip(name);
}

/* Whether a path names its place from a root: "/x", "\x" or "C:...". */
bool lb_path_is_absolute(dd_string path)
{
	if (path.len == 0)
	{
		return false;
	}
	if (path.p[0] == '/' || path.p[0] == '\\')
	{
		return true;
	}
	return path.len >= 2 && path.p[1] == ':' &&
	       ((path.p[0] >= 'A' && path.p[0] <= 'Z') || (path.p[0] >= 'a' && path.p[0] <= 'z'));
}

bool lb_sample_name_ok(dd_string name)
{
	bool only_dots = name.len > 0;
	if (name.len == 0)
	{
		return false;
	}
	for (size_t i = 0; i < name.len; ++i)
	{
		const uint8_t c = name.p[i];
		if (c == '/' || c == '\\' || c == ':' || c == '\0')
		{
			return false;
		}
		only_dots = only_dots && c == '.';
	}
	/* "." and ".." name the folder and its parent; a name of dots alone is none of a file. */
	return !only_dots;
}

dd_status lb_samples_resolve(dd_string folder, dd_string name, dd_slice_u8 storage, dd_string* path)
{
	*path = dd_string_make(NULL, 0);
	if (!lb_sample_name_ok(name))
	{
		return DD_INVALID_ARGUMENT;
	}
	if (folder.len == 0)
	{
		return DD_NOT_FOUND;
	}
	const size_t n = folder.len + 1 + name.len;
	if (n >= storage.len)
	{
		return DD_TOO_LARGE;
	}
	memcpy(storage.p, folder.p, folder.len);
	storage.p[folder.len] = '/';
	memcpy(storage.p + folder.len + 1, name.p, name.len);
	storage.p[n] = 0;
	*path = dd_string_make(storage.p, n);
	return DD_OK;
}

dd_status lb_samples_lookup(dd_view_string folders, dd_string name, dd_slice_u8 storage, dd_string* path)
{
	for (size_t i = 0; i < folders.len; ++i)
	{
		sys_file_info info;
		const dd_status status = lb_samples_resolve(folders.p[i], name, storage, path);
		if (status == DD_INVALID_ARGUMENT)
		{
			return status;
		}
		if (status == DD_OK && sys_path_info(*path, &info, NULL) == DD_OK && info.kind == SYS_KIND_FILE)
		{
			return DD_OK;
		}
	}
	*path = dd_string_make(NULL, 0);
	return DD_NOT_FOUND;
}

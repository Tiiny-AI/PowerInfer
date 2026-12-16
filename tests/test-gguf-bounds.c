// Regression tests for GGUF parsing of malformed files.
// Each case writes a small GGUF file and checks that gguf_init_from_file()
// either parses it correctly (valid files) or rejects it with NULL.
// Pass a case index to run a single case.

#include "ggml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FNAME "test-gguf-bounds.tmp.gguf"

#define T_U32    4
#define T_STRING 8
#define T_ARRAY  9

struct buf {
    uint8_t data[4096];
    size_t  n;
};

static void put(struct buf * b, const void * src, size_t n) {
    memcpy(b->data + b->n, src, n);
    b->n += n;
}
static void put_u32(struct buf * b, uint32_t v) { put(b, &v, sizeof(v)); }
static void put_u64(struct buf * b, uint64_t v) { put(b, &v, sizeof(v)); }
static void put_str(struct buf * b, const char * s) { put_u64(b, strlen(s)); put(b, s, strlen(s)); }
static void put_pad(struct buf * b, size_t align) { while (b->n % align) { b->data[b->n++] = 0; } }

static void put_header(struct buf * b, uint64_t n_tensors, uint64_t n_kv) {
    put(b, "GGUF", 4);
    put_u32(b, 3);
    put_u64(b, n_tensors);
    put_u64(b, n_kv);
}

// tensor info for a 1-d F32 tensor
static void put_tinfo(struct buf * b, const char * name, uint32_t n_dims, uint64_t ne0, uint32_t type, uint64_t offset) {
    put_str(b, name);
    put_u32(b, n_dims);
    for (uint32_t i = 0; i < n_dims; ++i) {
        put_u64(b, i == 0 ? ne0 : 1);
    }
    put_u32(b, type);
    put_u64(b, offset);
}

static void put_data(struct buf * b, int n, int pad_end) {
    put_pad(b, 32);
    for (int i = 0; i < n; ++i) {
        const float f = (float) i;
        put(b, &f, sizeof(f));
    }
    if (pad_end) {
        put_pad(b, 32);
    }
}

static void write_file(const struct buf * b) {
    FILE * f = fopen(FNAME, "wb");
    if (!f || fwrite(b->data, 1, b->n, f) != b->n) {
        fprintf(stderr, "failed to write %s\n", FNAME);
        exit(1);
    }
    fclose(f);
}

// load the file both with and without allocating tensor data; touch the tensor data like a consumer would
static int load(const struct buf * b, int expect_ok) {
    write_file(b);
    int ok = 1;
    for (int no_alloc = 1; no_alloc >= 0; --no_alloc) {
        struct ggml_context * ctx_data = NULL;
        struct gguf_init_params params = { /*.no_alloc =*/ (bool) no_alloc, /*.ctx =*/ &ctx_data };
        struct gguf_context * ctx = gguf_init_from_file(FNAME, params);
        if ((ctx != NULL) != expect_ok) {
            fprintf(stderr, "  no_alloc=%d: expected %s\n", no_alloc, expect_ok ? "success" : "failure");
            ok = 0;
        }
        if (ctx != NULL && ctx_data != NULL) {
            float sum = 0.0f;
            struct ggml_tensor * t = ggml_get_tensor(ctx_data, "t");
            if (t != NULL && !no_alloc) {
                for (int64_t i = 0; i < ggml_nelements(t); ++i) {
                    sum += ((const float *) t->data)[i];
                }
            }
            if (expect_ok && !no_alloc && sum != 6.0f) {
                fprintf(stderr, "  tensor data mismatch: sum = %f\n", (double) sum);
                ok = 0;
            }
        }
        if (ctx_data) {
            ggml_free(ctx_data);
        }
        gguf_free(ctx);
    }
    remove(FNAME);
    return ok;
}

static int test_valid(void) {
    struct buf b = {0};
    put_header(&b, 1, 2);
    put_str(&b, "general.name");      put_u32(&b, T_STRING); put_str(&b, "test");
    put_str(&b, "general.alignment"); put_u32(&b, T_U32);    put_u32(&b, 32);
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, 0);
    put_data(&b, 4, 1);
    return load(&b, 1);
}

static int test_str_len_wrap(void) {
    struct buf b = {0};
    put_header(&b, 0, 1);
    put_u64(&b, UINT64_MAX); // key length: n + 1 wraps to 0
    put(&b, "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", 32);
    return load(&b, 0);
}

static int test_str_len_huge(void) {
    struct buf b = {0};
    put_header(&b, 0, 1);
    put_u64(&b, (uint64_t) 1 << 40); // far larger than the file
    put(&b, "AAAA", 4);
    return load(&b, 0);
}

static int test_str_array_count(void) {
    struct buf b = {0};
    put_header(&b, 0, 1);
    put_str(&b, "arr"); put_u32(&b, T_ARRAY); put_u32(&b, T_STRING);
    put_u64(&b, (uint64_t) 1 << 61); // n * sizeof(struct gguf_str) overflows
    put_str(&b, "a");
    return load(&b, 0);
}

static int test_u32_array_count(void) {
    struct buf b = {0};
    put_header(&b, 0, 1);
    put_str(&b, "arr"); put_u32(&b, T_ARRAY); put_u32(&b, T_U32);
    put_u64(&b, ((uint64_t) 1 << 62) + 1); // n * 4 wraps to 4
    put_u32(&b, 1); put_u32(&b, 2); put_u32(&b, 3);
    return load(&b, 0);
}

static int test_partial_kv(void) {
    struct buf b = {0};
    put_header(&b, 0, 4);
    put_str(&b, "general.name"); put_u32(&b, T_STRING);
    put_u64(&b, 1000); // string runs past EOF, remaining kv entries are never read
    put(&b, "x", 1);
    return load(&b, 0);
}

static int test_tensor_offset_oob(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, 1u << 20); // data offset far past the end of the file
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_tensor_offset_wrap(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, UINT64_MAX - 31); // offset + size wraps around
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_tensor_offset_misaligned(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, 4);
    put_data(&b, 8, 1);
    return load(&b, 0);
}

static int test_tensor_data_truncated(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, 0);
    put_data(&b, 2, 0); // only 8 of 16 bytes present
    return load(&b, 0);
}

static int test_tensor_n_dims(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 64, 4, GGML_TYPE_F32, 0);
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_tensor_type(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_tinfo(&b, "t", 1, 4, 0x7fff, 0);
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_tensor_ne_overflow(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_str(&b, "t");
    put_u32(&b, 2);
    put_u64(&b, (uint64_t) 1 << 40);
    put_u64(&b, (uint64_t) 1 << 40); // ne0 * ne1 overflows int64_t
    put_u32(&b, GGML_TYPE_F32);
    put_u64(&b, 0);
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_tensor_empty(void) {
    struct buf b = {0};
    put_header(&b, 2, 0);
    put_tinfo(&b, "e", 1, 0, GGML_TYPE_F32, 0); // empty tensor, e.g. a gpu_bucket with no neurons
    put_tinfo(&b, "t", 1, 4, GGML_TYPE_F32, 0);
    put_data(&b, 4, 1);
    return load(&b, 1);
}

static int test_tensor_empty_ne_overflow(void) {
    struct buf b = {0};
    put_header(&b, 1, 0);
    put_str(&b, "t");
    put_u32(&b, 3);
    put_u64(&b, (uint64_t) 1 << 40);
    put_u64(&b, (uint64_t) 1 << 40); // ne0 * ne1 overflows int64_t before ne2 == 0 is applied
    put_u64(&b, 0);
    put_u32(&b, GGML_TYPE_F32);
    put_u64(&b, 0);
    put_data(&b, 4, 1);
    return load(&b, 0);
}

static int test_alignment_zero(void) {
    struct buf b = {0};
    put_header(&b, 0, 1);
    put_str(&b, "general.alignment"); put_u32(&b, T_U32); put_u32(&b, 0);
    return load(&b, 0);
}

static int test_short_magic(void) {
    struct buf b = {0};
    put(&b, "GG", 2);
    return load(&b, 0);
}

static int test_bad_magic(void) {
    struct buf b = {0};
    put(&b, "XXXX", 4);
    put_u32(&b, 3);
    return load(&b, 0);
}

static const struct {
    const char * name;
    int (*fn)(void);
} cases[] = {
    { "valid",                   test_valid                    },
    { "str_len_wrap",            test_str_len_wrap             },
    { "str_len_huge",            test_str_len_huge             },
    { "str_array_count",         test_str_array_count          },
    { "u32_array_count",         test_u32_array_count          },
    { "partial_kv",              test_partial_kv               },
    { "tensor_offset_oob",       test_tensor_offset_oob        },
    { "tensor_offset_wrap",      test_tensor_offset_wrap       },
    { "tensor_offset_misaligned",test_tensor_offset_misaligned },
    { "tensor_data_truncated",   test_tensor_data_truncated    },
    { "tensor_n_dims",           test_tensor_n_dims            },
    { "tensor_type",             test_tensor_type              },
    { "tensor_ne_overflow",      test_tensor_ne_overflow       },
    { "tensor_empty",            test_tensor_empty             },
    { "tensor_empty_ne_overflow",test_tensor_empty_ne_overflow },
    { "alignment_zero",          test_alignment_zero           },
    { "short_magic",             test_short_magic              },
    { "bad_magic",               test_bad_magic                },
};

int main(int argc, char ** argv) {
    const int n_cases = (int) (sizeof(cases)/sizeof(cases[0]));
    const int first   = argc > 1 ? atoi(argv[1]) : 0;
    const int last    = argc > 1 ? first + 1     : n_cases;

    int n_fail = 0;
    for (int i = first; i < last && i < n_cases; ++i) {
        fprintf(stderr, "[%2d] %-26s\n", i, cases[i].name);
        if (!cases[i].fn()) {
            fprintf(stderr, "[%2d] %-26s FAILED\n", i, cases[i].name);
            n_fail++;
        }
    }
    fprintf(stderr, "%d failed\n", n_fail);
    return n_fail == 0 ? 0 : 1;
}

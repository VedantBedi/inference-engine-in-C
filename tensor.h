#ifndef MICROINFER_TENSOR_H
#define MICROINFER_TENSOR_H

#include <stdbool.h>
#include <stdint.h>

// GGUF stores the GGML tensor type IDs on disk.
// Keep their numeric values compatible when adding supported formats.
#define GGML_MAX_DIMS 4

enum ggml_type {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    // GGML_TYPE_Q4_2 = 4, support has been removed
    // GGML_TYPE_Q4_3 = 5, support has been removed
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
    // GGML_TYPE_Q4_0_4_8 = 32,
    // GGML_TYPE_Q4_0_8_8 = 33,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
    // GGML_TYPE_IQ4_NL_4_4 = 36,
    // GGML_TYPE_IQ4_NL_4_8 = 37,
    // GGML_TYPE_IQ4_NL_8_8 = 38,
    GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
    GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_Q2_0    = 42,
    GGML_TYPE_F8_E4M3 = 43,
    GGML_TYPE_PTQ1_0  = 143, // ternary, group 128
    GGML_TYPE_COUNT   = 144,
};

struct tensor {
    enum ggml_type type;
    uint32_t n_dims;
    uint64_t dimensions[GGML_MAX_DIMS];
    uint64_t strides[GGML_MAX_DIMS];

    const void *data;
    void *owned_data;
};

// Return an empty tensor (data == NULL) on invalid arguments or allocation failure.
struct tensor tensor_create(uint32_t n_dims, const uint64_t *dimensions);
// The caller must keep borrowed F32 data alive for the lifetime of the view.
struct tensor tensor_view(uint32_t n_dims, const uint64_t *dimensions, const void *data);
uint64_t tensor_numel(const struct tensor *tensor);
bool tensor_compute_strides(struct tensor *tensor);
bool tensor_get_f32(const struct tensor *tensor, const uint64_t *indices, float *value);
bool tensor_set_f32(struct tensor *tensor, const uint64_t *indices, float value);
void tensor_free(struct tensor *tensor);
bool tensor_add(const struct tensor *a,
                const struct tensor *b,
                struct tensor *out);
bool tensor_mul(const struct tensor *a,
                const struct tensor *b,
                struct tensor *out);

// Storage traits shared with the GGUF parser.
uint64_t tensor_block_size(uint32_t type);
uint64_t tensor_block_bytes(uint32_t type);
// Borrow contiguous, encoded GGUF data. The caller owns its lifetime.
struct tensor tensor_view_typed(enum ggml_type type, uint32_t n_dims,
                                const uint64_t *dimensions, const void *data);
// Dot and matrix operations accept supported encoded weights as their first input.
// A is {K, M}, B is {N, K}, out is {N, M}; matvec uses {K}, {M}.
bool tensor_dot(const struct tensor *a, const struct tensor *b, float *out);
bool tensor_matvec(const struct tensor *a, const struct tensor *x, struct tensor *out);
bool tensor_matmul(const struct tensor *a, const struct tensor *b, struct tensor *out);
// Reshape is a borrowed F32 view; transpose writes a contiguous F32 matrix.
struct tensor tensor_reshape(const struct tensor *a, uint32_t n_dims, const uint64_t *dimensions);
bool tensor_transpose(const struct tensor *a, struct tensor *out);
// Normalize each contiguous dimension-zero row; weight may be NULL or a vector.
bool tensor_rmsnorm(const struct tensor *a, const struct tensor *weight, float eps, struct tensor *out);
bool tensor_silu(const struct tensor *a, struct tensor *out);
bool tensor_softmax(const struct tensor *a, struct tensor *out);
// Decode all weights to an independently allocated F32 output of the same shape.
bool tensor_dequantize(const struct tensor *a, struct tensor *out);

#endif

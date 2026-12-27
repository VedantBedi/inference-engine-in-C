// This file contains functionality related to "GGUF" files, the binary file format used by ggml.
// GGUF files have the following structure:
//
// 1. File magic "GGUF" (4 bytes).
// 2. File version (uint32_t).
// 3. Number of ggml tensors in file (int64_t).
// 4. Number of key-value-pairs in file (int64_t).
// 5. For each KV pair:
//   1. The key (string).
//   2. The value type (gguf_type).
//   3a. If the value type is GGUF_TYPE_ARRAY:
//     1. The type of the array (gguf_type).
//     2. The number of elements in the array (uint64_t).
//     3. The binary representation of each element in the array.
//   3b. Otherwise:
//     1. The binary representation of the value.
// 6. For each ggml tensor:
//   1. The tensor name (string).
//   2. The number of dimensions of the tensor (uint32_t).
//   3. For each dimension:
//     1. The size of the tensor in the dimension (int64_t).
//   4. The tensor data type (ggml_type).
//   5. The tensor data offset in the tensor data binary blob (uint64_t).
// 7. The tensor data binary blob (optional, aligned).
//
// Strings are serialized as the string length (uint64_t) followed by the C string without the null terminator.
// Keys and tensor names must not contain null bytes, string values can.
// All enums are stored as int32_t.
// All bool values are stored as int8_t.
// If the special key "general.alignment" (uint32_t) is defined it is used for alignment,
//   otherwise GGUF_DEFAULT_ALIGNMENT is used.
//
// Module maintainer: Johannes Gäßler (@JohannesGaessler, johannesg@5d6.de)

#ifndef MICROINFER_GGUF_H
#define MICROINFER_GGUF_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include "tensor.h"

#define GGUF_MAGIC "GGUF"
#define GGUF_VERSION 3
#define GGUF_KEY_GENERAL_ALIGNMENT "general.alignment"
#define GGUF_DEFAULT_ALIGNMENT 32

enum gguf_type {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
    GGUF_TYPE_COUNT,       // marks the end of the enum
};

struct gguf_tensor_info {
    char *name;
    uint32_t n_dims;
    uint64_t dimensions[GGML_MAX_DIMS];
    uint32_t type;
    uint64_t offset;
    uint64_t size_bytes; // Computed once from the tensor type and dimensions.
    void *owned_data;   // Buffered weights, allocated only when needed.
};

// The context owns the file, mapping, tensor descriptors and buffered weights.
struct gguf_context {
    FILE *file;
    uint64_t file_size;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_count;
    uint32_t alignment;
    uint64_t data_offset;
    const unsigned char *mapped_data;
    struct gguf_tensor_info *tensors;
};

// Open and validate the GGUF file. Returns NULL on failure.
struct gguf_context *gguf_open(const char *path);
void gguf_close(struct gguf_context *ctx);

uint64_t tensor_element_count(const struct gguf_tensor_info *tensor);
uint64_t tensor_block_size(uint32_t type);
uint64_t tensor_block_bytes(uint32_t type);
uint64_t tensor_size(const struct gguf_tensor_info *tensor);

// The returned descriptor belongs to the context.
struct gguf_tensor_info *find_tensor(struct gguf_tensor_info *tensors,
                                    uint64_t count, const char *name);

// Returns read-only bytes owned by the context. Pass a tensor from this context.
// The pointer remains valid until gguf_close(), and must not be freed by the caller.
const void *gguf_tensor_data(struct gguf_context *ctx,
                             struct gguf_tensor_info *tensor);

// Returns an independent allocated copy of the raw weights. The caller frees it.
void *gguf_load_tensor(struct gguf_context *ctx,
                       const struct gguf_tensor_info *tensor);

#endif

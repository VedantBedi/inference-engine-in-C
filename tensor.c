#include "tensor.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if !defined(MICROINFER_NO_SIMD) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif !defined(MICROINFER_NO_SIMD) && defined(__SSE2__)
#include <emmintrin.h>
#endif

uint64_t tensor_numel(const struct tensor *tensor){
    if(tensor == NULL || tensor->n_dims == 0 || tensor->n_dims > GGML_MAX_DIMS){
        return 0;
    }
    uint64_t count = 1;
    for(uint32_t i = 0; i < tensor->n_dims; i++){
        uint64_t dimension = tensor->dimensions[i];
        if(dimension == 0 || count > UINT64_MAX / dimension){
            return 0;
        }
        count *= dimension;
    }
    return count;
}

// Number of weights represented by one storage block.
uint64_t tensor_block_size(uint32_t type){
    switch(type){
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F64:
            return 1;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return 32;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            return 256;
        default:
            return 0;
    }
}

// Number of bytes occupied by one storage block, including its scales.
uint64_t tensor_block_bytes(uint32_t type){
    switch(type){
        case GGML_TYPE_F32:
            return 4;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return 2;
        case GGML_TYPE_F64:
            return 8;
        case GGML_TYPE_Q4_0:
            return 18;
        case GGML_TYPE_Q8_0:
            return 34;
        case GGML_TYPE_Q4_K:
            return 144;
        case GGML_TYPE_Q6_K:
            return 210;
        default:
            return 0;
    }
}

bool tensor_compute_strides(struct tensor *tensor){
    uint64_t count = tensor_numel(tensor);
    uint64_t block = tensor ? tensor_block_size(tensor->type) : 0;
    uint64_t bytes = tensor ? tensor_block_bytes(tensor->type) : 0;
    if(count == 0 || block == 0 || bytes == 0 ||
       tensor->dimensions[0] % block != 0 || count / block > SIZE_MAX / bytes){
        return false;
    }
    tensor->strides[0] = bytes; // Byte distance between storage blocks.
    uint64_t stride = bytes * (tensor->dimensions[0] / block);
    for(uint32_t i = 1; i < tensor->n_dims; i++){
        tensor->strides[i] = stride;
        stride *= tensor->dimensions[i];
    }
    return true;
}

static struct tensor tensor_init(enum ggml_type type, uint32_t n_dims, const uint64_t *dimensions){
    struct tensor tensor = {0};
    if(dimensions == NULL || n_dims == 0 || n_dims > GGML_MAX_DIMS){
        return tensor;
    }
    tensor.type = type;
    tensor.n_dims = n_dims;
    memcpy(tensor.dimensions, dimensions, n_dims * sizeof(*dimensions));
    if(!tensor_compute_strides(&tensor)){
        return (struct tensor){0};
    }
    return tensor;
}

struct tensor tensor_create(uint32_t n_dims, const uint64_t *dimensions){
    struct tensor tensor = tensor_init(GGML_TYPE_F32, n_dims, dimensions);
    if(tensor.n_dims == 0){
        return tensor;
    }
    tensor.owned_data = calloc((size_t)tensor_numel(&tensor), sizeof(float));
    if(tensor.owned_data == NULL){
        return (struct tensor){0};
    }
    tensor.data = tensor.owned_data;
    return tensor;
}

struct tensor tensor_view(uint32_t n_dims, const uint64_t *dimensions, const void *data){
    return tensor_view_typed(GGML_TYPE_F32, n_dims, dimensions, data);
}

struct tensor tensor_view_typed(enum ggml_type type, uint32_t n_dims,
                                const uint64_t *dimensions, const void *data){
    struct tensor tensor = tensor_init(type, n_dims, dimensions);
    if(tensor.n_dims == 0 || data == NULL){
        return (struct tensor){0};
    }
    tensor.data = data;
    return tensor;
}

static bool tensor_offset(const struct tensor *tensor, const uint64_t *indices, size_t *offset){
    if(tensor == NULL || indices == NULL || tensor->data == NULL ||
       tensor->type != GGML_TYPE_F32 || tensor->n_dims == 0 || tensor->n_dims > GGML_MAX_DIMS){
        return false;
    }
    *offset = 0;
    for(uint32_t i = 0; i < tensor->n_dims; i++){
        if(indices[i] >= tensor->dimensions[i]){
            return false;
        }
        *offset += (size_t)(indices[i] * tensor->strides[i]);
    }
    return true;
}

bool tensor_get_f32(const struct tensor *tensor, const uint64_t *indices, float *value){
    size_t offset;
    if(value == NULL || !tensor_offset(tensor, indices, &offset)){
        return false;
    }
    memcpy(value, (const unsigned char *)tensor->data + offset, sizeof(*value));
    return true;
}

bool tensor_set_f32(struct tensor *tensor, const uint64_t *indices, float value){
    size_t offset;
    if(!tensor_offset(tensor, indices, &offset) || tensor->owned_data == NULL){
        return false;
    }
    memcpy((unsigned char *)tensor->owned_data + offset, &value, sizeof(value));
    return true;
}

void tensor_free(struct tensor *tensor){
    if(tensor != NULL){
        free(tensor->owned_data);
        *tensor = (struct tensor){0};
    }
}

static bool tensor_same_shape(const struct tensor *a, const struct tensor *b){
    if(a == NULL || b == NULL || a->n_dims == 0 || b->n_dims == 0 ||
       a->n_dims > GGML_MAX_DIMS || b->n_dims > GGML_MAX_DIMS ||
       a->n_dims != b->n_dims){
        return false;
    }

    for(uint32_t i = 0; i < a->n_dims; i++){
        if(a->dimensions[i] == 0 || b->dimensions[i] == 0 ||
           a->dimensions[i] != b->dimensions[i]){
            return false;
        }
    }
    return true;
}

static bool tensor_validate_binary_operation(const struct tensor *a,
                                             const struct tensor *b,
                                             struct tensor *out){
    if(a == NULL || b == NULL || out == NULL ||
       a->data == NULL || b->data == NULL ||
       out->data == NULL || out->owned_data == NULL ||
       a->type != GGML_TYPE_F32 ||
       b->type != GGML_TYPE_F32 ||
       out->type != GGML_TYPE_F32 ||
       !tensor_same_shape(a, b) ||
       !tensor_same_shape(a, out)){
        return false;
    }

    uint64_t count = tensor_numel(a);
    if(count == 0 || count != tensor_numel(b) ||
       count != tensor_numel(out) ||
       count > SIZE_MAX / sizeof(float)){
        return false;
    }

    return out->data == out->owned_data;
}

bool tensor_add(const struct tensor *a, const struct tensor *b, struct tensor *out){
    if(!tensor_validate_binary_operation(a, b, out)){
        return false;
    }

    uint64_t count = tensor_numel(a);
    for(uint64_t i = 0; i < count; i++){
        size_t byte_offset = (size_t)i * sizeof(float);
        float a_value;
        float b_value;
        memcpy(&a_value, (const unsigned char *)a->data + byte_offset, sizeof(a_value));
        memcpy(&b_value, (const unsigned char *)b->data + byte_offset, sizeof(b_value));

        float result = a_value + b_value;
        memcpy((unsigned char *)out->owned_data + byte_offset, &result, sizeof(result));
    }
    return true;
}

bool tensor_mul(const struct tensor *a, const struct tensor *b, struct tensor *out){
    if(!tensor_validate_binary_operation(a, b, out)){
        return false;
    }

    uint64_t count = tensor_numel(a);
    for(uint64_t i = 0; i < count; i++){
        size_t byte_offset = (size_t)i * sizeof(float);
        float a_value;
        float b_value;
        memcpy(&a_value, (const unsigned char *)a->data + byte_offset, sizeof(a_value));
        memcpy(&b_value, (const unsigned char *)b->data + byte_offset, sizeof(b_value));

        float result = a_value * b_value;
        memcpy((unsigned char *)out->owned_data + byte_offset, &result, sizeof(result));
    }
    return true;
}

// Validate the contiguous layout promised by the constructors.
static bool tensor_valid(const struct tensor *t){
    if(t == NULL || t->data == NULL){
        return false;
    }
    struct tensor layout = *t;
    if(!tensor_compute_strides(&layout)){
        return false;
    }
    for(uint32_t i = 0; i < t->n_dims; i++){
        if(t->strides[i] != layout.strides[i]){
            return false;
        }
    }
    return true;
}

static bool f32_input(const struct tensor *t){
    return tensor_valid(t) && t->type == GGML_TYPE_F32;
}

static bool f32_output(const struct tensor *t){
    return f32_input(t) && t->owned_data != NULL && t->data == t->owned_data;
}

static size_t storage_bytes(const struct tensor *t){
    return (size_t)(tensor_numel(t) / tensor_block_size(t->type) * tensor_block_bytes(t->type));
}

static bool overlaps(const struct tensor *a, const struct tensor *b){
    uintptr_t x = (uintptr_t)a->data, y = (uintptr_t)b->data;
    return x <= y ? y - x < storage_bytes(a) : x - y < storage_bytes(b);
}

static bool unary_valid(const struct tensor *a, const struct tensor *out){
    return f32_input(a) && f32_output(out) && tensor_same_shape(a, out) &&
           (a->data == out->data || !overlaps(a, out));
}

static float read_float(const void *data, size_t i){
    float value;
    memcpy(&value, (const unsigned char *)data + i * sizeof(value), sizeof(value));
    return value;
}

static uint16_t read_u16(const unsigned char *p){
    return (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8);
}

static float half_to_float(uint16_t h){
    unsigned exponent = (h >> 10) & 31;
    unsigned fraction = h & 1023;
    float value;
    if(exponent == 0){
        value = ldexpf((float)fraction, -24);
    } else if(exponent == 31){
        value = fraction ? NAN : INFINITY;
    } else {
        value = ldexpf((float)(1024 + fraction), (int)exponent - 25);
    }
    return h & 0x8000 ? -value : value;
}

static int signed_byte(unsigned char b){
    return b < 128 ? b : (int)b - 256;
}

// Decode one GGML storage block into at most 256 floats.
static void decode_block(enum ggml_type type, const unsigned char *p, float *out){
    switch(type){
        case GGML_TYPE_F32:
            memcpy(out, p, sizeof(float));
            break;
        case GGML_TYPE_F16:
            out[0] = half_to_float(read_u16(p));
            break;
        case GGML_TYPE_BF16: {
            uint32_t bits = (uint32_t)read_u16(p) << 16;
            memcpy(out, &bits, sizeof(bits));
            break;
        }
        case GGML_TYPE_F64: {
            double value;
            memcpy(&value, p, sizeof(value));
            out[0] = (float)value;
            break;
        }
        case GGML_TYPE_Q4_0: {
            float d = half_to_float(read_u16(p));
            for(size_t i = 0; i < 16; i++){
                out[i] = d * ((int)(p[2+i] & 15) - 8);
                out[i+16] = d * ((int)(p[2+i] >> 4) - 8);
            }
            break;
        }
        case GGML_TYPE_Q8_0: {
            float d = half_to_float(read_u16(p));
            for(size_t i = 0; i < 32; i++){
                out[i] = d * signed_byte(p[2+i]);
            }
            break;
        }
        case GGML_TYPE_Q4_K: {
            float d = half_to_float(read_u16(p));
            float dmin = half_to_float(read_u16(p+2));
            const unsigned char *scales = p+4, *qs = p+16;
            for(unsigned group = 0; group < 8; group++){
                unsigned scale, min;
                if(group < 4){
                    scale = scales[group] & 63;
                    min = scales[group+4] & 63;
                } else {
                    scale = (scales[group+4] & 15) | ((scales[group-4] >> 6) << 4);
                    min = (scales[group+4] >> 4) | ((scales[group] >> 6) << 4);
                }
                for(unsigned i = 0; i < 32; i++){
                    unsigned q = qs[(group/2)*32+i];
                    q = group % 2 ? q >> 4 : q & 15;
                    out[group*32+i] = d * scale * q - dmin * min;
                }
            }
            break;
        }
        case GGML_TYPE_Q6_K: {
            const unsigned char *ql = p, *qh = p+128, *scales = p+192;
            float d = half_to_float(read_u16(p+208));
            for(unsigned half = 0; half < 2; half++){
                for(unsigned i = 0; i < 32; i++){
                    unsigned low0 = ql[half*64+i], low1 = ql[half*64+i+32];
                    unsigned high = qh[half*32+i];
                    int q[4] = {
                        (int)((low0 & 15) | ((high & 3) << 4)) - 32,
                        (int)((low1 & 15) | (((high >> 2) & 3) << 4)) - 32,
                        (int)((low0 >> 4) | (((high >> 4) & 3) << 4)) - 32,
                        (int)((low1 >> 4) | (((high >> 6) & 3) << 4)) - 32
                    };
                    for(unsigned group = 0; group < 4; group++){
                        out[half*128+group*32+i] = d * signed_byte(scales[half*8+group*2+i/16]) * q[group];
                    }
                }
            }
            break;
        }
        default:
            break;
    }
}

// memcpy keeps even unaligned GGUF inputs safe; compilers lower it to vector loads.
static float dot_f32(const unsigned char *a, const unsigned char *b, size_t n){
    size_t i = 0;
    float sum = 0;
#if !defined(MICROINFER_NO_SIMD) && defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0);
    for(; n-i >= 4; i += 4){
        float32x4_t x, y;
        memcpy(&x, a+i*4, 16); memcpy(&y, b+i*4, 16);
        acc = vaddq_f32(acc, vmulq_f32(x, y));
    }
    float lanes[4]; memcpy(lanes, &acc, sizeof(lanes));
    sum = lanes[0]+lanes[1]+lanes[2]+lanes[3];
#elif !defined(MICROINFER_NO_SIMD) && defined(__SSE2__)
    __m128 acc = _mm_setzero_ps();
    for(; n-i >= 4; i += 4){
        __m128 x, y;
        memcpy(&x, a+i*4, 16); memcpy(&y, b+i*4, 16);
        acc = _mm_add_ps(acc, _mm_mul_ps(x, y));
    }
    float lanes[4]; memcpy(lanes, &acc, sizeof(lanes));
    sum = lanes[0]+lanes[1]+lanes[2]+lanes[3];
#endif
    for(; i < n; i++){
        sum += read_float(a, i) * read_float(b, i);
    }
    return sum;
}

static float dot_row(enum ggml_type type, const unsigned char *a,
                     const unsigned char *b, size_t n){
    if(type == GGML_TYPE_F32){
        return dot_f32(a, b, n);
    }
    size_t block = (size_t)tensor_block_size(type), bytes = (size_t)tensor_block_bytes(type);
    float decoded[256], sum = 0;
    for(size_t i = 0; i < n; i += block){
        decode_block(type, a, decoded);
        sum += dot_f32((const unsigned char *)decoded, b+i*sizeof(float), block);
        a += bytes;
    }
    return sum;
}

bool tensor_dot(const struct tensor *a, const struct tensor *b, float *out){
    if(out == NULL || !tensor_valid(a) || !f32_input(b) ||
       a->n_dims != 1 || !tensor_same_shape(a, b)){
        return false;
    }
    *out = dot_row(a->type, a->data, b->data, (size_t)a->dimensions[0]);
    return true;
}

bool tensor_dequantize(const struct tensor *a, struct tensor *out){
    if(!tensor_valid(a) || !f32_output(out) || !tensor_same_shape(a, out)){
        return false;
    }
    if(a->type == GGML_TYPE_F32){
        memmove(out->owned_data, a->data, storage_bytes(a));
        return true;
    }
    if(overlaps(a, out)){
        return false;
    }
    size_t block = (size_t)tensor_block_size(a->type), bytes = (size_t)tensor_block_bytes(a->type);
    const unsigned char *p = a->data;
    float *dest = out->owned_data;
    uint64_t count = tensor_numel(a);
    for(uint64_t i = 0; i < count; i += block){
        decode_block(a->type, p, dest+i);
        p += bytes;
    }
    return true;
}

bool tensor_matvec(const struct tensor *a, const struct tensor *x, struct tensor *out){
    if(!tensor_valid(a) || !f32_input(x) || !f32_output(out) ||
       a->n_dims != 2 || x->n_dims != 1 || out->n_dims != 1 ||
       a->dimensions[0] != x->dimensions[0] || a->dimensions[1] != out->dimensions[0] ||
       overlaps(a, out) || overlaps(x, out)){
        return false;
    }
    const unsigned char *row = a->data;
    float *dest = out->owned_data;
    for(size_t i = 0; i < a->dimensions[1]; i++){
        dest[i] = dot_row(a->type, row, x->data, (size_t)a->dimensions[0]);
        row += a->strides[1];
    }
    return true;
}

bool tensor_matmul(const struct tensor *a, const struct tensor *b, struct tensor *out){
    if(!tensor_valid(a) || !f32_input(b) || !f32_output(out) ||
       a->n_dims != 2 || b->n_dims != 2 || out->n_dims != 2 ||
       a->dimensions[0] != b->dimensions[1] || out->dimensions[0] != b->dimensions[0] ||
       out->dimensions[1] != a->dimensions[1] || overlaps(a, out) || overlaps(b, out)){
        return false;
    }
    size_t k = (size_t)a->dimensions[0], m = (size_t)a->dimensions[1], n = (size_t)b->dimensions[0];
    // Pack a small panel of B's columns so both dot-product inputs are contiguous.
    const size_t tile = n < 16 ? n : 16;
    if(k > SIZE_MAX / sizeof(float) / tile){
        return false;
    }
    float *panel = malloc(tile*k*sizeof(float));
    if(panel == NULL){
        return false;
    }
    float *dest = out->owned_data;
    for(size_t col = 0; col < n; col += tile){
        size_t width = n-col < tile ? n-col : tile;
        for(size_t depth = 0; depth < k; depth++){
            for(size_t j = 0; j < width; j++){
                panel[j*k+depth] = read_float(b->data, depth*n+col+j);
            }
        }
        for(size_t i = 0; i < m; i++){
            const unsigned char *row = (const unsigned char *)a->data + i*a->strides[1];
            for(size_t j = 0; j < width; j++){
                dest[i*n+col+j] = dot_row(a->type, row, (const unsigned char *)(panel+j*k), k);
            }
        }
    }
    free(panel);
    return true;
}

struct tensor tensor_reshape(const struct tensor *a, uint32_t n_dims, const uint64_t *dimensions){
    if(!f32_input(a)){
        return (struct tensor){0};
    }
    struct tensor view = tensor_view(n_dims, dimensions, a->data);
    if(tensor_numel(&view) != tensor_numel(a)){
        return (struct tensor){0};
    }
    return view;
}

bool tensor_transpose(const struct tensor *a, struct tensor *out){
    if(!f32_input(a) || !f32_output(out) || a->n_dims != 2 || out->n_dims != 2 ||
       a->dimensions[0] != out->dimensions[1] || a->dimensions[1] != out->dimensions[0] || overlaps(a, out)){
        return false;
    }
    size_t cols = (size_t)a->dimensions[0], rows = (size_t)a->dimensions[1];
    float *dest = out->owned_data;
    // Tile the transpose to limit the active source and destination cache lines.
    for(size_t r = 0; r < rows; r += 32){
        for(size_t c = 0; c < cols; c += 32){
            size_t rend = rows-r < 32 ? rows : r+32;
            size_t cend = cols-c < 32 ? cols : c+32;
            for(size_t i = r; i < rend; i++){
                for(size_t j = c; j < cend; j++){
                    dest[j*rows+i] = read_float(a->data, i*cols+j);
                }
            }
        }
    }
    return true;
}

bool tensor_rmsnorm(const struct tensor *a, const struct tensor *weight, float eps, struct tensor *out){
    if(!unary_valid(a, out) || !isfinite(eps) || eps <= 0 ||
       (weight && (!f32_input(weight) || weight->n_dims != 1 ||
        weight->dimensions[0] != a->dimensions[0] || overlaps(weight, out)))){
        return false;
    }
    size_t width = (size_t)a->dimensions[0], count = (size_t)tensor_numel(a);
    float *dest = out->owned_data;
    for(size_t row = 0; row < count; row += width){
        double sum = 0;
        for(size_t j = 0; j < width; j++){
            double x = read_float(a->data, row+j);
            sum += x*x;
        }
        double scale = 1.0 / sqrt(sum/(double)width + eps);
        for(size_t j = 0; j < width; j++){
            double x = read_float(a->data, row+j);
            dest[row+j] = (float)(x*scale*(weight ? read_float(weight->data, j) : 1.0f));
        }
    }
    return true;
}

bool tensor_silu(const struct tensor *a, struct tensor *out){
    if(!unary_valid(a, out)){
        return false;
    }
    float *dest = out->owned_data;
    size_t count = (size_t)tensor_numel(a);
    for(size_t i = 0; i < count; i++){
        float x = read_float(a->data, i);
        if(x < 0){
            float e = expf(x);
            dest[i] = x == -INFINITY ? -0.0f : x * e / (1.0f + e);
        } else {
            dest[i] = x / (1.0f + expf(-x));
        }
    }
    return true;
}

bool tensor_softmax(const struct tensor *a, struct tensor *out){
    if(!unary_valid(a, out)){
        return false;
    }
    size_t width = (size_t)a->dimensions[0], count = (size_t)tensor_numel(a);
    float *dest = out->owned_data;
    // Validate every row before writing, including fully masked attention rows.
    for(size_t row = 0; row < count; row += width){
        bool any = false;
        for(size_t j = 0; j < width; j++){
            float x = read_float(a->data, row+j);
            if(isnan(x)) return false;
            any |= x != -INFINITY;
        }
        if(!any) return false;
    }
    for(size_t row = 0; row < count; row += width){
        float max = -INFINITY;
        for(size_t j = 0; j < width; j++){
            max = fmaxf(max, read_float(a->data, row+j));
        }
        double sum = 0;
        for(size_t j = 0; j < width; j++){
            float x = read_float(a->data, row+j);
            float e = max == INFINITY ? (float)(x == INFINITY) : expf(x-max);
            dest[row+j] = e;
            sum += e;
        }
        for(size_t j = 0; j < width; j++){
            dest[row+j] = (float)(dest[row+j]/sum);
        }
    }
    return true;
}

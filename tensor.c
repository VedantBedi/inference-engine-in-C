#include "tensor.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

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

bool tensor_compute_strides(struct tensor *tensor){
    uint64_t count = tensor_numel(tensor);
    if(count == 0 || tensor->type != GGML_TYPE_F32 || count > SIZE_MAX / sizeof(float)){
        return false;
    }
    uint64_t stride = sizeof(float);
    for(uint32_t i = 0; i < tensor->n_dims; i++){
        tensor->strides[i] = stride;
        stride *= tensor->dimensions[i];
    }
    return true;
}

static struct tensor tensor_init(uint32_t n_dims, const uint64_t *dimensions){
    struct tensor tensor = {0};
    if(dimensions == NULL || n_dims == 0 || n_dims > GGML_MAX_DIMS){
        return tensor;
    }
    tensor.type = GGML_TYPE_F32;
    tensor.n_dims = n_dims;
    memcpy(tensor.dimensions, dimensions, n_dims * sizeof(*dimensions));
    if(!tensor_compute_strides(&tensor)){
        return (struct tensor){0};
    }
    return tensor;
}

struct tensor tensor_create(uint32_t n_dims, const uint64_t *dimensions){
    struct tensor tensor = tensor_init(n_dims, dimensions);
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
    struct tensor tensor = tensor_init(n_dims, dimensions);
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

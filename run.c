#include "gguf.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#define FILE_PATH "/Users/vedantbedi/Desktop/Everything/Vedant-Career/8th Sem/Plan/Projects/microinfer/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

int main(int argc, char *argv[]){
    const char *path = FILE_PATH;
    if(argc > 1){
        path = argv[1];
    }

    struct gguf_context *ctx = gguf_open(path);
    if(ctx == NULL){
        return EXIT_FAILURE;
    }

    // Inspect the parsed tensor descriptors.
    for(uint64_t i = 0; i < ctx->tensor_count; i++){
        struct gguf_tensor_info *tensor = &ctx->tensors[i];
        printf("Tensor %" PRIu64 "/%" PRIu64 "\n", i + 1, ctx->tensor_count);
        printf("Name: %s\n", tensor->name);
        printf("Dimensions: %" PRIu32 "\n", tensor->n_dims);
        for(uint32_t j = 0; j < tensor->n_dims; j++){
            printf("%" PRIu64 "\n", tensor->dimensions[j]);
        }
        printf("Type: %" PRIu32 "\n", tensor->type);
        printf("Offset: %" PRIu64 "\n", tensor->offset);
        printf("Size: %" PRIu64 " bytes\n", tensor->size_bytes);
    }

    printf("File size: %" PRIu64 " bytes\n", ctx->file_size);
    printf("Alignment: %" PRIu32 "\n", ctx->alignment);
    printf("Tensor data starts at: %" PRIu64 "\n", ctx->data_offset);
    printf("Weight access: %s\n", ctx->mapped_data != NULL ? "memory mapped" : "buffered");

    // Load a tensor specified by the user, or inspect the first one.
    const char *name = NULL;
    if(argc > 2){
        name = argv[2];
    }
    else if(ctx->tensor_count > 0){
        name = ctx->tensors[0].name;
    }

    if(name != NULL){
        struct gguf_tensor_info *tensor = find_tensor(ctx->tensors, ctx->tensor_count, name);
        if(tensor == NULL){
            fprintf(stderr, "Tensor not found: %s\n", name);
            gguf_close(ctx);
            return EXIT_FAILURE;
        }

        const void *weights = gguf_tensor_data(ctx, tensor);
        if(weights == NULL){
            gguf_close(ctx);
            return EXIT_FAILURE;
        }
        printf("Loaded %s (%" PRIu64 " bytes).\n", tensor->name, tensor->size_bytes);

        if(tensor->type == GGML_TYPE_F32){
            struct tensor view = tensor_view(tensor->n_dims, tensor->dimensions, weights);
            if(view.data == NULL){
                gguf_close(ctx);
                return EXIT_FAILURE;
            }
            uint64_t count = tensor_numel(&view);
            printf("First F32 weights:\n");
            for(uint64_t i = 0; i < count && i < 5; i++){
                float value;
                uint64_t indices[GGML_MAX_DIMS] = {0};
                uint64_t remaining = i;
                for(uint32_t d = 0; d < view.n_dims; d++){
                    indices[d] = remaining % view.dimensions[d];
                    remaining /= view.dimensions[d];
                }
                if(!tensor_get_f32(&view, indices, &value)){
                    tensor_free(&view);
                    gguf_close(ctx);
                    return EXIT_FAILURE;
                }
                printf("%f\n", value);
            }
            tensor_free(&view);
        }
        else{
            const unsigned char *bytes = weights;
            uint64_t size = tensor->size_bytes;
            printf("First raw weight bytes:\n");
            for(uint64_t i = 0; i < size && i < 16; i++){
                printf("%02x ", (unsigned int)bytes[i]);
            }
            printf("\n");

            // Decode only the first storage block for inspection.
            uint64_t block = tensor_block_size(tensor->type);
            struct tensor view = tensor_view_typed((enum ggml_type)tensor->type, 1, &block, weights);
            struct tensor decoded = tensor_create(1, &block);
            if(!tensor_dequantize(&view, &decoded)){
                tensor_free(&view);
                tensor_free(&decoded);
                gguf_close(ctx);
                return EXIT_FAILURE;
            }
            printf("First decoded weights:\n");
            const float *values = decoded.data;
            for(uint64_t i = 0; i < block && i < 5; i++){
                printf("%f\n", values[i]);
            }
            tensor_free(&view);
            tensor_free(&decoded);
        }
    }

    gguf_close(ctx);
    return EXIT_SUCCESS;
}

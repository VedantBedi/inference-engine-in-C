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
            const unsigned char *bytes = weights;
            uint64_t count = tensor_element_count(tensor);
            printf("First F32 weights:\n");
            for(uint64_t i = 0; i < count && i < 5; i++){
                float value;
                memcpy(&value, bytes + i * sizeof(value), sizeof(value));
                printf("%f\n", value);
            }
        }
        else{
            const unsigned char *bytes = weights;
            uint64_t size = tensor->size_bytes;
            printf("First raw weight bytes:\n");
            for(uint64_t i = 0; i < size && i < 16; i++){
                printf("%02x ", (unsigned int)bytes[i]);
            }
            printf("\n");
        }
    }

    gguf_close(ctx);
    return EXIT_SUCCESS;
}

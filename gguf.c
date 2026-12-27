// Large-file support on POSIX systems.
#if !defined(_WIN32)
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#endif

#include "gguf.h"
#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#if !defined(MICROINFER_NO_MMAP) && defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#elif !defined(MICROINFER_NO_MMAP) && (defined(__unix__) || defined(__APPLE__))
#include <sys/mman.h>
#endif

// File offsets must be able to address models larger than 2 GB.
static bool seek_file(FILE *file, uint64_t offset, int origin){
    if(offset > INT64_MAX){
        return false;
    }
#if defined(_WIN32)
    return _fseeki64(file, (int64_t)offset, origin) == 0;
#elif defined(__unix__) || defined(__APPLE__)
    return fseeko(file, (off_t)offset, origin) == 0;
#else
    return offset <= LONG_MAX && fseek(file, (long)offset, origin) == 0;
#endif
}

static int64_t file_position(FILE *file){
#if defined(_WIN32)
    return _ftelli64(file);
#elif defined(__unix__) || defined(__APPLE__)
    return ftello(file);
#else
    return ftell(file);
#endif
}

static bool file_has_bytes(const struct gguf_context *ctx, uint64_t bytes){
    int64_t position = file_position(ctx->file);
    if(position < 0 || (uint64_t)position > ctx->file_size){
        return false;
    }
    return bytes <= ctx->file_size - (uint64_t)position;
}

static char *read_gguf_string(struct gguf_context *ctx){
    FILE *file = ctx->file;
    uint64_t str_length;
    if(fread(&str_length, sizeof(str_length), 1, file) != 1 || str_length >= SIZE_MAX ||
       !file_has_bytes(ctx, str_length)){
        return NULL;
    }
    char *str = malloc((size_t)str_length + 1);
    if(str == NULL){
        return NULL;
    }
    if(fread(str, 1, (size_t)str_length, file) != str_length){
        free(str);
        return NULL;
    }
    str[str_length] = '\0';
    return str;
}

static size_t gguf_type_size(uint32_t type){
    switch(type){
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
            return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return 8;
        default:
            return 0;
    }
}

// memcpy also allows printing elements from an unaligned byte buffer.
static void print_gguf_scalar(uint32_t type, const void *data){
    switch(type){
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_UINT8: {
            uint8_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRIu8 "\n", value);
            break;
        }
        case GGUF_TYPE_INT8: {
            int8_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRId8 "\n", value);
            break;
        }
        case GGUF_TYPE_UINT16: {
            uint16_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRIu16 "\n", value);
            break;
        }
        case GGUF_TYPE_INT16: {
            int16_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRId16 "\n", value);
            break;
        }
        case GGUF_TYPE_UINT32: {
            uint32_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRIu32 "\n", value);
            break;
        }
        case GGUF_TYPE_INT32: {
            int32_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRId32 "\n", value);
            break;
        }
        case GGUF_TYPE_FLOAT32: {
            float value;
            memcpy(&value, data, sizeof(value));
            printf("%f\n", value);
            break;
        }
        case GGUF_TYPE_UINT64: {
            uint64_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRIu64 "\n", value);
            break;
        }
        case GGUF_TYPE_INT64: {
            int64_t value;
            memcpy(&value, data, sizeof(value));
            printf("%" PRId64 "\n", value);
            break;
        }
        case GGUF_TYPE_FLOAT64: {
            double value;
            memcpy(&value, data, sizeof(value));
            printf("%f\n", value);
            break;
        }
    }
}

static bool read_gguf_array(struct gguf_context *ctx){
    FILE *file = ctx->file;
    uint32_t element_type;
    uint64_t element_count;
    if(fread(&element_type, sizeof(element_type), 1, file) != 1 ||
       fread(&element_count, sizeof(element_count), 1, file) != 1){
        return false;
    }

    printf("Array type: %" PRIu32 ", count: %" PRIu64 "\n", element_type, element_count);

    if(element_type == GGUF_TYPE_STRING){
        for(uint64_t i = 0; i < element_count; i++){
            char *value = read_gguf_string(ctx);
            if(value == NULL){
                return false;
            }
            if(i < 5){
                printf("%s\n", value);
            }
            free(value);
        }
        return true;
    }

    size_t element_size = gguf_type_size(element_type);
    if(element_size == 0){
        fprintf(stderr, "Unsupported array element type: %" PRIu32 "\n", element_type);
        return false;
    }
    if(element_count == 0){
        return true;
    }
    if(element_count > SIZE_MAX / element_size ||
       !file_has_bytes(ctx, element_count * element_size)){
        return false;
    }

    unsigned char *data = malloc((size_t)element_count * element_size);
    if(data == NULL){
        return false;
    }
    size_t elements_read = fread(data, element_size, (size_t)element_count, file);
    if(elements_read != element_count){
        free(data);
        return false;
    }
    for(size_t i = 0; i < elements_read && i < 5; i++){
        print_gguf_scalar(element_type, data + i * element_size);
    }
    free(data);
    return true;
}

static bool read_gguf_value(struct gguf_context *ctx, uint32_t type){
    FILE *file = ctx->file;
    if(type == GGUF_TYPE_STRING){
        char *value = read_gguf_string(ctx);
        if(value == NULL){
            return false;
        }
        printf("%s\n", value);
        free(value);
        return true;
    }
    if(type == GGUF_TYPE_ARRAY){
        return read_gguf_array(ctx);
    }

    size_t size = gguf_type_size(type);
    if(size == 0){
        fprintf(stderr, "Unsupported metadata value type: %" PRIu32 "\n", type);
        return false;
    }
    unsigned char data[8];
    if(fread(data, size, 1, file) != 1){
        return false;
    }
    print_gguf_scalar(type, data);
    return true;
}

// Returns zero if the dimensions are invalid or the count overflows.
uint64_t tensor_element_count(const struct gguf_tensor_info *tensor){
    if(tensor->n_dims == 0 || tensor->n_dims > GGML_MAX_DIMS){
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

// Returns the number of stored bytes, or zero if the tensor is invalid.
uint64_t tensor_size(const struct gguf_tensor_info *tensor){
    uint64_t element_count = tensor_element_count(tensor);
    uint64_t block_size = tensor_block_size(tensor->type);
    uint64_t block_bytes = tensor_block_bytes(tensor->type);

    if(element_count == 0 || block_size == 0 || block_bytes == 0){
        return 0;
    }
    // Each row of a quantized tensor must contain complete blocks.
    if(tensor->dimensions[0] % block_size != 0){
        return 0;
    }

    uint64_t block_count = element_count / block_size;
    if(block_count > UINT64_MAX / block_bytes){
        return 0;
    }
    return block_count * block_bytes;
}

struct gguf_tensor_info *find_tensor(
    struct gguf_tensor_info *tensors,
    uint64_t count,
    const char *name
){
    for(uint64_t i = 0; i < count; i++){
        if(strcmp(tensors[i].name, name) == 0){
            return &tensors[i];
        }
    }
    return NULL;
}

// Map the file read-only. Failure leaves buffered loading available.
static void map_gguf_file(struct gguf_context *ctx){
    if(ctx->file_size == 0 || ctx->file_size > SIZE_MAX){
        return;
    }
#if !defined(MICROINFER_NO_MMAP) && defined(_WIN32)
    intptr_t file_handle = _get_osfhandle(_fileno(ctx->file));
    if(file_handle == -1){
        return;
    }
    HANDLE mapping = CreateFileMappingW((HANDLE)file_handle, NULL, PAGE_READONLY, 0, 0, NULL);
    if(mapping != NULL){
        ctx->mapped_data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
    }
#elif !defined(MICROINFER_NO_MMAP) && (defined(__unix__) || defined(__APPLE__))
    void *mapping = mmap(NULL, (size_t)ctx->file_size, PROT_READ, MAP_PRIVATE,
                         fileno(ctx->file), 0);
    if(mapping != MAP_FAILED){
        ctx->mapped_data = mapping;
    }
#endif
}

static void unmap_gguf_file(struct gguf_context *ctx){
    if(ctx->mapped_data == NULL){
        return;
    }
#if !defined(MICROINFER_NO_MMAP) && defined(_WIN32)
    UnmapViewOfFile(ctx->mapped_data);
#elif !defined(MICROINFER_NO_MMAP) && (defined(__unix__) || defined(__APPLE__))
    munmap((void *)ctx->mapped_data, (size_t)ctx->file_size);
#endif
    ctx->mapped_data = NULL;
}

void gguf_close(struct gguf_context *ctx){
    if(ctx == NULL){
        return;
    }
    if(ctx->tensors != NULL){
        for(uint64_t i = 0; i < ctx->tensor_count; i++){
            free(ctx->tensors[i].name);
            free(ctx->tensors[i].owned_data);
        }
        free(ctx->tensors);
    }
    unmap_gguf_file(ctx);
    if(ctx->file != NULL){
        fclose(ctx->file);
    }
    free(ctx);
}

static bool read_gguf_header(struct gguf_context *ctx){
    char magic[4];
    FILE *file = ctx->file;
    if(fread(magic, 1, sizeof(magic), file) != sizeof(magic) ||
       memcmp(magic, GGUF_MAGIC, sizeof(magic)) != 0 ||
       fread(&ctx->version, sizeof(ctx->version), 1, file) != 1 ||
       ctx->version != GGUF_VERSION ||
       fread(&ctx->tensor_count, sizeof(ctx->tensor_count), 1, file) != 1 ||
       fread(&ctx->metadata_count, sizeof(ctx->metadata_count), 1, file) != 1){
        fprintf(stderr, "Invalid or unsupported GGUF header.\n");
        return false;
    }
    printf("GGUF\n%" PRIu32 "\n%" PRIu64 "\n%" PRIu64 "\n",
           ctx->version, ctx->tensor_count, ctx->metadata_count);
    return true;
}

static bool read_gguf_metadata(struct gguf_context *ctx){
    FILE *file = ctx->file;
    for(uint64_t i = 0; i < ctx->metadata_count; i++){
        char *key = read_gguf_string(ctx);
        uint32_t value_type;
        if(key == NULL || fread(&value_type, sizeof(value_type), 1, file) != 1){
            fprintf(stderr, "Failed to read metadata entry.\n");
            free(key);
            return false;
        }
        printf("%s\n%" PRIu32 "\n", key, value_type);

        bool success;
        if(strcmp(key, GGUF_KEY_GENERAL_ALIGNMENT) == 0){
            success = value_type == GGUF_TYPE_UINT32 &&
                fread(&ctx->alignment, sizeof(ctx->alignment), 1, file) == 1 &&
                ctx->alignment != 0 &&
                (ctx->alignment & (ctx->alignment - 1)) == 0;
            if(success){
                printf("%" PRIu32 "\n", ctx->alignment);
            }
        }
        else{
            success = read_gguf_value(ctx, value_type);
        }
        if(!success){
            fprintf(stderr, "Invalid metadata value for %s.\n", key);
            free(key);
            return false;
        }
        free(key);
    }
    return true;
}

static bool read_tensor_information(struct gguf_context *ctx){
    // Even a descriptor with an empty name and no dimensions needs 24 bytes.
    if(ctx->tensor_count > SIZE_MAX / sizeof(*ctx->tensors) ||
       ctx->tensor_count > ctx->file_size / 24){
        fprintf(stderr, "Invalid tensor count.\n");
        return false;
    }
    if(ctx->tensor_count == 0){
        return true;
    }

    ctx->tensors = calloc((size_t)ctx->tensor_count, sizeof(*ctx->tensors));
    if(ctx->tensors == NULL){
        fprintf(stderr, "Failed to allocate tensor descriptors.\n");
        return false;
    }

    FILE *file = ctx->file;
    for(uint64_t i = 0; i < ctx->tensor_count; i++){
        struct gguf_tensor_info *tensor = &ctx->tensors[i];
        tensor->name = read_gguf_string(ctx);
        if(tensor->name == NULL ||
           fread(&tensor->n_dims, sizeof(tensor->n_dims), 1, file) != 1 ||
           tensor->n_dims == 0 || tensor->n_dims > GGML_MAX_DIMS){
            fprintf(stderr, "Invalid tensor descriptor.\n");
            return false;
        }
        if(fread(tensor->dimensions, sizeof(tensor->dimensions[0]), tensor->n_dims, file) != tensor->n_dims ||
           fread(&tensor->type, sizeof(tensor->type), 1, file) != 1 ||
           fread(&tensor->offset, sizeof(tensor->offset), 1, file) != 1){
            fprintf(stderr, "Failed to read tensor information.\n");
            return false;
        }
        tensor->size_bytes = tensor_size(tensor);
    }
    return true;
}

static bool tensor_fits_file(const struct gguf_context *ctx,
                             const struct gguf_tensor_info *tensor, uint64_t size){
    if(size == 0 || ctx->alignment == 0 || tensor->offset % ctx->alignment != 0 ||
       ctx->data_offset > ctx->file_size){
        return false;
    }

    uint64_t data_size = ctx->file_size - ctx->data_offset;
    if(tensor->offset > data_size){
        return false;
    }
    // Subtract before comparing to avoid overflowing offset + size.
    return size <= data_size - tensor->offset;
}

static bool validate_tensors(const struct gguf_context *ctx){
    for(uint64_t i = 0; i < ctx->tensor_count; i++){
        const struct gguf_tensor_info *tensor = &ctx->tensors[i];
        if(!tensor_fits_file(ctx, tensor, tensor->size_bytes)){
            fprintf(stderr, "Unsupported type, invalid shape or invalid file range for tensor %s.\n", tensor->name);
            return false;
        }

        uint64_t end = tensor->offset + tensor->size_bytes;
        for(uint64_t j = 0; j < i; j++){
            const struct gguf_tensor_info *previous = &ctx->tensors[j];
            uint64_t previous_end = previous->offset + previous->size_bytes;
            if(tensor->offset < previous_end && previous->offset < end){
                fprintf(stderr, "Overlapping tensors: %s and %s.\n", tensor->name, previous->name);
                return false;
            }
        }
    }
    return true;
}

struct gguf_context *gguf_open(const char *path){
    struct gguf_context *ctx = calloc(1, sizeof(*ctx));
    if(ctx == NULL){
        return NULL;
    }
    ctx->alignment = GGUF_DEFAULT_ALIGNMENT;
    ctx->file = fopen(path, "rb");
    if(ctx->file == NULL){
        fprintf(stderr, "Failed to open %s.\n", path);
        gguf_close(ctx);
        return NULL;
    }

    if(!seek_file(ctx->file, 0, SEEK_END)){
        fprintf(stderr, "Failed to seek to the end of the file.\n");
        gguf_close(ctx);
        return NULL;
    }
    int64_t file_size = file_position(ctx->file);
    if(file_size < 0 || !seek_file(ctx->file, 0, SEEK_SET)){
        fprintf(stderr, "Failed to determine file size.\n");
        gguf_close(ctx);
        return NULL;
    }
    ctx->file_size = (uint64_t)file_size;

    if(!read_gguf_header(ctx) || !read_gguf_metadata(ctx) || !read_tensor_information(ctx)){
        gguf_close(ctx);
        return NULL;
    }

    int64_t position = file_position(ctx->file);
    if(position < 0){
        fprintf(stderr, "Failed to determine tensor information position.\n");
        gguf_close(ctx);
        return NULL;
    }
    uint64_t padding = 0;
    if(ctx->tensor_count != 0){
        padding = (ctx->alignment - ((uint64_t)position % ctx->alignment)) % ctx->alignment;
    }
    ctx->data_offset = (uint64_t)position + padding;

    if(ctx->data_offset > ctx->file_size || !validate_tensors(ctx)){
        fprintf(stderr, "Invalid tensor data section.\n");
        gguf_close(ctx);
        return NULL;
    }
    if(ctx->tensor_count > 0){
        map_gguf_file(ctx);
    }
    return ctx;
}

// Allocate and read a tensor when a mapped view is unavailable or a copy is requested.
static void *read_tensor_bytes(struct gguf_context *ctx,
                               const struct gguf_tensor_info *tensor, uint64_t size){
    if(size > SIZE_MAX){
        fprintf(stderr, "Tensor is too large for this system.\n");
        return NULL;
    }
    uint64_t position = ctx->data_offset + tensor->offset;
    if(!seek_file(ctx->file, position, SEEK_SET)){
        fprintf(stderr, "Failed to seek to tensor %s.\n", tensor->name);
        return NULL;
    }

    void *weights = malloc((size_t)size);
    if(weights == NULL){
        fprintf(stderr, "Failed to allocate tensor weights.\n");
        return NULL;
    }
    if(fread(weights, 1, (size_t)size, ctx->file) != size){
        fprintf(stderr, "Failed to read all weights for tensor %s.\n", tensor->name);
        free(weights);
        return NULL;
    }
    return weights;
}

const void *gguf_tensor_data(struct gguf_context *ctx,
                             struct gguf_tensor_info *tensor){
    if(ctx == NULL || tensor == NULL ||
       !tensor_fits_file(ctx, tensor, tensor->size_bytes)){
        fprintf(stderr, "Invalid tensor file range.\n");
        return NULL;
    }

    if(ctx->mapped_data != NULL){
        return ctx->mapped_data + ctx->data_offset + tensor->offset;
    }

    // The context keeps the buffered weights for subsequent requests.
    if(tensor->owned_data == NULL){
        tensor->owned_data = read_tensor_bytes(ctx, tensor, tensor->size_bytes);
    }
    return tensor->owned_data;
}

void *gguf_load_tensor(struct gguf_context *ctx,
                       const struct gguf_tensor_info *tensor){
    if(ctx == NULL || tensor == NULL){
        return NULL;
    }
    uint64_t size = tensor_size(tensor);
    if(!tensor_fits_file(ctx, tensor, size)){
        fprintf(stderr, "Invalid tensor file range.\n");
        return NULL;
    }
    return read_tensor_bytes(ctx, tensor, size);
}

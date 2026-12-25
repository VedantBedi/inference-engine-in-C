#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>
#include <stdlib.h>
#include <limits.h>

#include "gguf.h"
#include "ggml.h"

#define FILE_PATH "/Users/vedantbedi/Desktop/Everything/Vedant-Career/8th Sem/Plan/Projects/microinfer/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

char * read_gguf_string(FILE *file){
    uint64_t str_length;
    if(fread(&str_length, sizeof(str_length), 1, file) != 1 || str_length >= SIZE_MAX){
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

size_t gguf_type_size(uint32_t type){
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
void print_gguf_scalar(uint32_t type, const void *data){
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

bool read_gguf_array(FILE *file){
    uint32_t element_type;
    uint64_t element_count;
    if(fread(&element_type, sizeof(element_type), 1, file) != 1 ||
       fread(&element_count, sizeof(element_count), 1, file) != 1){
        return false;
    }

    printf("Array type: %" PRIu32 ", count: %" PRIu64 "\n", element_type, element_count);

    if(element_type == GGUF_TYPE_STRING){
        for(uint64_t i = 0; i < element_count; i++){
            char *value = read_gguf_string(file);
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
    if(element_count > SIZE_MAX / element_size){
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

bool read_gguf_value(FILE *file, uint32_t type){
    if(type == GGUF_TYPE_STRING){
        char *value = read_gguf_string(file);
        if(value == NULL){
            return false;
        }
        printf("%s\n", value);
        free(value);
        return true;
    }
    if(type == GGUF_TYPE_ARRAY){
        return read_gguf_array(file);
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

int main(void){
    FILE *file = fopen(FILE_PATH, "rb");

    if(file != NULL){
        
        // reading the GGUF file header
        char title[5];
        size_t bytes_read1 = fread(title, sizeof(char), 4, file);
        title[bytes_read1] = '\0'; 
        printf("%s\n", title); 

        uint32_t version;
        size_t bytes_read2 = fread(&(version), sizeof(version), 1, file);
        printf("%" PRIu32 "\n", version);

        uint64_t tensor_data;
        size_t bytes_read3 = fread(&(tensor_data), sizeof(tensor_data), 1, file);
        printf("%" PRIu64 "\n", tensor_data);

        uint64_t metadata;
        size_t bytes_read4 = fread(&(metadata), sizeof(metadata), 1, file);
        printf("%" PRIu64 "\n", metadata);        

        uint32_t alignment = GGUF_DEFAULT_ALIGNMENT;

        // reading the actual GGUF file metadata
        
        for(uint64_t metadata_count = 0; metadata_count < metadata; metadata_count++){
            char *key = read_gguf_string(file);
            uint32_t value_type;
            if(key == NULL || fread(&value_type, sizeof(value_type), 1, file) != 1){
                fprintf(stderr, "Failed to read metadata entry. Terminating parsing.\n");
                free(key);
                fclose(file);
                return EXIT_FAILURE;
            }
            printf("%s\n", key);
            printf("%" PRIu32 "\n", value_type);
            if(strcmp(key, GGUF_KEY_GENERAL_ALIGNMENT) == 0){
                if(value_type != GGUF_TYPE_UINT32 ||
                   fread(&alignment, sizeof(alignment), 1, file) != 1 ||
                   alignment == 0 || (alignment & (alignment - 1)) != 0){
                    fprintf(stderr, "Invalid GGUF alignment. Terminating parsing.\n");
                    free(key);
                    fclose(file);
                    return EXIT_FAILURE;
                }
                printf("%" PRIu32 "\n", alignment);
            }
            else if(!read_gguf_value(file, value_type)){
                fprintf(stderr, "Failed to read metadata value. Terminating parsing.\n");
                free(key);
                fclose(file);
                return EXIT_FAILURE;
            }
            free(key);
        }

        // Remember the first tensor descriptor for the F32 weight exercise.
        uint64_t first_tensor_offset = 0;
        bool first_tensor_is_f32_vector = false;

        // reading the tensor information
        for(uint64_t tensor_index = 0; tensor_index < tensor_data; tensor_index++){
            char *tensor_name = read_gguf_string(file);
            uint32_t no_of_dimensions;
            if(tensor_name == NULL ||
               fread(&no_of_dimensions, sizeof(no_of_dimensions), 1, file) != 1 ||
               no_of_dimensions > GGML_MAX_DIMS){
                fprintf(stderr, "Invalid tensor name or dimension count. Terminating parsing.\n");
                free(tensor_name);
                fclose(file);
                return EXIT_FAILURE;
            }

            uint64_t dimensions[GGML_MAX_DIMS];
            uint32_t tensor_type;
            uint64_t tensor_offset;
            if(fread(dimensions, sizeof(dimensions[0]), no_of_dimensions, file) != no_of_dimensions ||
               fread(&tensor_type, sizeof(tensor_type), 1, file) != 1 ||
               fread(&tensor_offset, sizeof(tensor_offset), 1, file) != 1){
                fprintf(stderr, "Failed to read tensor information. Terminating parsing.\n");
                free(tensor_name);
                fclose(file);
                return EXIT_FAILURE;
            }

            if(tensor_index == 0){
                first_tensor_offset = tensor_offset;
                first_tensor_is_f32_vector = tensor_type == GGML_TYPE_F32 &&
                    no_of_dimensions == 1 && dimensions[0] == 1024;
            }

            printf("Tensor %" PRIu64 "/%" PRIu64 "\n", tensor_index + 1, tensor_data);
            printf("Name: %s\n", tensor_name);
            printf("Dimensions: %" PRIu32 "\n", no_of_dimensions);
            for(uint32_t i = 0; i < no_of_dimensions; i++){
                printf("%" PRIu64 "\n", dimensions[i]);
            }
            printf("Type: %" PRIu32 "\n", tensor_type);
            printf("Offset: %" PRIu64 "\n", tensor_offset);
            free(tensor_name);
        }

        // Calculate the aligned starting position of the tensor data.
        long position = ftell(file);
        if(position == -1L){
            fprintf(stderr, "Failed to determine the tensor data position.\n");
            fclose(file);
            return EXIT_FAILURE;
        }
        uint64_t padding = (alignment - ((uint64_t)position % alignment)) % alignment;
        uint64_t start_position = (uint64_t)position + padding;
        printf("Tensor information ends at: %ld\n", position);
        printf("Alignment: %" PRIu32 "\n", alignment);
        printf("Padding: %" PRIu64 "\n", padding);
        printf("Tensor data starts at: %" PRIu64 "\n", start_position);

        // Read the first tensor, which is a vector of 1024 F32 weights in this model.
        if(!first_tensor_is_f32_vector){
            fprintf(stderr, "Expected the first tensor to contain 1024 F32 weights.\n");
            fclose(file);
            return EXIT_FAILURE;
        }
        if(start_position > (uint64_t)LONG_MAX ||
           first_tensor_offset > (uint64_t)LONG_MAX - start_position ||
           fseek(file, (long)(start_position + first_tensor_offset), SEEK_SET) != 0){
            fprintf(stderr, "Failed to seek to the first tensor.\n");
            fclose(file);
            return EXIT_FAILURE;
        }

        float weights[1024];
        size_t weights_read = fread(weights, sizeof(weights[0]), 1024, file);
        if(weights_read != 1024){
            fprintf(stderr, "Failed to read all 1024 tensor weights.\n");
            fclose(file);
            return EXIT_FAILURE;
        }
        printf("Read %zu F32 weights. First five:\n", weights_read);
        for(size_t i = 0; i < 5; i++){
            printf("%f\n", weights[i]);
        }

        
        fclose(file);

        //validating the gguf file
        if(strcmp(title, GGUF_MAGIC)==0 && version == GGUF_VERSION ){
            printf("yes");
        }
        else{
            printf("no");
        }

    }
    return 0;
}
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>

#include "gguf.h"

#define FILE_PATH "/Users/vedantbedi/Desktop/Everything/Vedant-Career/8th Sem/Plan/Projects/microinfer/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

int main(void){
    FILE *file = fopen(FILE_PATH, "rb");

    if(file != NULL){
        char title[5];
        size_t bytes_read1 = fread(title, sizeof(char), 4, file);
        title[bytes_read1] = '\0'; 
        printf("%s\n", title); 

        uint32_t version;
        size_t bytes_read2 = fread(&(version), sizeof(version), 1, file);
        printf("%" PRIu32 "\n", version);

        uint64_t tensor;
        size_t bytes_read3 = fread(&(tensor), sizeof(tensor), 1, file);
        printf("%" PRIu64 "\n", tensor);

        uint64_t metadata;
        size_t bytes_read4 = fread(&(metadata), sizeof(metadata), 1, file);
        printf("%" PRIu64 "\n", metadata);

        fclose(file);

        if(strcmp(title, GGUF_MAGIC)==0 && version == GGUF_VERSION ){
            printf("yes");
        }
        else{
            printf("no");
        }
    }
    return 0;
}
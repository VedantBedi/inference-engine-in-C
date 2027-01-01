#include "tensor.h"
#include <assert.h>
#include <math.h>
#include <string.h>
#include <stdio.h>

static void near(float a, float b){
    assert(fabsf(a-b) <= 1e-5f * fmaxf(1.0f, fabsf(b)));
}

static void check(const struct tensor *t, const float *expected){
    assert(t->data);
    for(uint64_t i=0; i<tensor_numel(t); i++){
        float value;
        memcpy(&value, (const unsigned char *)t->data+i*sizeof(float), sizeof(value));
        near(value, expected[i]);
    }
}

static void dense_tests(void){
    float a_data[]={1,2,3,4,5,6}, b_data[]={7,8,9,10,11,12};
    uint64_t ad[]={3,2}, bd[]={2,3}, od[]={2,2}, xd[]={3}, yd[]={2};
    struct tensor a=tensor_view(2,ad,a_data), b=tensor_view(2,bd,b_data);
    struct tensor out=tensor_create(2,od), y=tensor_create(1,yd);
    struct tensor x=tensor_view(1,xd,a_data);
    assert(tensor_matvec(&a,&x,&y)); check(&y,(float[]){14,32});
    assert(tensor_matmul(&a,&b,&out)); check(&out,(float[]){58,64,139,154});
    struct tensor tr=tensor_create(2,bd);
    assert(tensor_transpose(&a,&tr)); check(&tr,(float[]){1,4,2,5,3,6});
    struct tensor flat=tensor_reshape(&a,1,(uint64_t[]){6});
    assert(flat.data==a.data && !flat.owned_data);
    assert(!tensor_reshape(&a,1,xd).data);
    float dot; assert(tensor_dot(&x,&x,&dot)); near(dot,14);
    assert(!tensor_dot(&a,&a,&dot)); assert(!tensor_matmul(&a,&b,&a));
    assert(!tensor_transpose(&a,&a));
    struct tensor norm=tensor_create(2,ad);
    assert(tensor_rmsnorm(&a,&x,1e-5f,&norm));
    for(size_t r=0;r<2;r++){
        double sum=0; for(size_t j=0;j<3;j++) sum+=a_data[r*3+j]*a_data[r*3+j];
        for(size_t j=0;j<3;j++) near(((float*)norm.data)[r*3+j],(float)(a_data[r*3+j]*a_data[j]/sqrt(sum/3+1e-5)));
    }
    assert(tensor_silu(&a,&norm));
    for(size_t i=0;i<6;i++) near(((float*)norm.data)[i],a_data[i]/(1+expf(-a_data[i])));
    assert(tensor_softmax(&a,&norm));
    for(size_t i=0;i<2;i++){
        float *row=(float*)norm.owned_data+i*3;
        near(row[0]+row[1]+row[2],1);
        near(row[2]/row[1],expf(1));
    }
    struct tensor mask=tensor_view(1,xd,(float[]){10000,-INFINITY,10000});
    struct tensor probs=tensor_create(1,xd);
    assert(tensor_softmax(&mask,&probs)); check(&probs,(float[]){.5,0,.5});
    assert(tensor_softmax(&probs,&probs));
    struct tensor bad=tensor_view(1,xd,(float[]){-INFINITY,-INFINITY,-INFINITY});
    assert(!tensor_softmax(&bad,&probs));
    struct tensor tail=tensor_view(1,(uint64_t[]){5},a_data);
    assert(tensor_dot(&tail,&tail,&dot)); near(dot,55);
    tensor_free(&out); tensor_free(&y); tensor_free(&tr); tensor_free(&flat); tensor_free(&norm); tensor_free(&probs);
}

static void encoded_test(enum ggml_type type, const unsigned char *bytes, const float *expected){
    uint64_t n=tensor_block_size(type);
    struct tensor encoded=tensor_view_typed(type,1,&n,bytes), decoded=tensor_create(1,&n);
    assert(tensor_dequantize(&encoded,&decoded)); check(&decoded,expected);
    float dot, expected_dot=0;
    struct tensor x=tensor_view(1,&n,expected);
    assert(tensor_dot(&encoded,&x,&dot));
    for(size_t i=0;i<n;i++) expected_dot+=expected[i]*expected[i];
    near(dot,expected_dot);
    struct tensor matrix=tensor_view_typed(type,2,(uint64_t[]){n,1},bytes);
    struct tensor y=tensor_create(1,(uint64_t[]){1});
    assert(tensor_matvec(&matrix,&x,&y)); near(*(const float*)y.data,expected_dot);
    struct tensor col=tensor_view(2,(uint64_t[]){1,n},expected);
    struct tensor product=tensor_create(2,(uint64_t[]){1,1});
    assert(tensor_matmul(&matrix,&col,&product)); near(*(const float*)product.data,expected_dot);
    tensor_free(&decoded); tensor_free(&y); tensor_free(&product);
}

static void quant_tests(void){
    unsigned char q8[34]={0,0x3c}, q4[18]={0,0x3c};
    float e[256];
    for(int i=0;i<32;i++){q8[i+2]=(unsigned char)(i-16); e[i]=(float)(i-16);}
    encoded_test(GGML_TYPE_Q8_0,q8,e);
    for(int i=0;i<16;i++){q4[i+2]=(unsigned char)(i | ((15-i)<<4)); e[i]=(float)(i-8); e[i+16]=(float)(7-i);}
    encoded_test(GGML_TYPE_Q4_0,q4,e);
    unsigned char q4k[144]={0,0x3c,0,0x3c};
    // Eight groups: scale=1, min=2; high groups use packed scale/min nibbles.
    memset(q4k+4,1,4); memset(q4k+8,2,4); memset(q4k+12,0x21,4);
    memset(q4k+16,0x53,128);
    for(int i=0;i<256;i++) e[i]=i/32%2 ? 3 : 1;
    encoded_test(GGML_TYPE_Q4_K,q4k,e);
    unsigned char q6k[210]={0};
    memset(q6k,0x21,128); memset(q6k+128,0xe4,64);
    for(int i=0;i<16;i++) q6k[192+i]=(unsigned char)(i+1);
    q6k[209]=0x3c;
    for(int i=0;i<256;i++){
        int group=(i%128)/32, scale=i/16+1;
        int q[]={-31,-15,2,18}; e[i]=(float)(scale*q[group]);
    }
    encoded_test(GGML_TYPE_Q6_K,q6k,e);
    encoded_test(GGML_TYPE_F16,(unsigned char[]){0,0x3e},(float[]){1.5});
    encoded_test(GGML_TYPE_BF16,(unsigned char[]){0xc0,0x3f},(float[]){1.5});
    double d=1.5; encoded_test(GGML_TYPE_F64,(unsigned char*)&d,(float[]){1.5});
    assert(!tensor_view_typed(GGML_TYPE_Q8_0,1,(uint64_t[]){31},q8).data);
}

int main(void){
    dense_tests(); quant_tests();
    puts("Tensor tests passed");
}

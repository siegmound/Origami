/* CPU-only test double. Explicit injection in test_diag.py, never a production library. */
#include <stdlib.h>
#include <string.h>
int cudaSetDevice(int n){return n!=0;}
int cudaMalloc(void** p,size_t n){*p=malloc(n);return *p==NULL;}
int cudaFree(void* p){free(p);return 0;}
int cudaMemcpy(void*dst,const void*src,size_t bytes,int kind){
    if(kind!=1 && kind!=2)return 1;
    memcpy(dst,src,bytes);return 0;
}
int cudaDeviceSynchronize(void){return 0;}
int cudaMemGetInfo(size_t *f,size_t *t){*f=*t=1024u*1024u*1024u;return 0;}
int cublasCreate_v2(void **h){*h=malloc(1);return *h==NULL;}
int cublasDestroy_v2(void*h){free(h);return 0;}
int cublasSetMathMode(void*h,int mode){return !h||mode!=2;}
int cublasGetVersion_v2(void*h,int*v){*v=-1;return !h;}
int cublasSgemm_v2(void *h,int ta,int tb,int m,int n,int k,
    const float*alpha,const float*A,int lda,const float*B,int ldb,
    const float*beta,float*C,int ldc){
    if(!h||ta!=1||tb||lda!=k||ldb!=k||ldc!=m||*alpha!=1||*beta!=0)return 1;
    for(int j=0;j<n;j++)for(int i=0;i<m;i++){
        float y=0;
        for(int p=0;p<k;p++)y+=A[p+i*lda]*B[p+j*ldb];
        C[i+j*ldc]=y;
    }
    return 0;
}

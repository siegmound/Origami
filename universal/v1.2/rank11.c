/* Origami Universal. Codifica adattiva di lunghezze e ranghi sulle sequenze BWT.
   Il decodificatore usa le stesse operazioni intere del codificatore. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef uint8_t u8;
typedef uint32_t u32;
typedef struct { uint16_t c[2]; } model;
typedef struct {
    u32 lo,hi,value;
    int dec,bad;
    model global[2][128];
    model coarse[2][64][128];
    model local[2][512][128];
    const u8 *src;
    u8 *out;
    size_t pos,bound;
} coder;
static void bump(model *m,unsigned b,int limit){
    ++m->c[b];
    if(m->c[0]+m->c[1]>=limit){
        m->c[0] = (m->c[0]+1)>>1;
        m->c[1] = (m->c[1]+1)>>1;
    }
}
static unsigned bit(coder *s,int kind,unsigned ctx,unsigned node,unsigned b){
    if(s->bad)return 0;
    model *a=&s->global[kind][node],*m=&s->coarse[kind][ctx&63][node],*q=&s->local[kind][ctx][node];
    unsigned p=(4096U*a->c[0]+2048U)/(a->c[0]+a->c[1]+1);
    p=(4096U*m->c[0]+6*p)/(m->c[0]+m->c[1]+6);
    p=(4096U*q->c[0]+10*p)/(q->c[0]+q->c[1]+10);
    if(p<1)p=1;
    if(p>4095)p=4095;
    u32 mid=s->lo+(u32)(((uint64_t)(s->hi-s->lo)*p)>>12);
    if(s->dec)b=s->value>mid;
    if(b)s->lo=mid+1;else s->hi=mid;
    bump(a,b,4096);bump(m,b,512);bump(q,b,128);
    while((s->lo>>24)==(s->hi>>24)){
        if(s->pos>=s->bound){s->bad=1;return 0;}
        if(s->dec)s->value=(s->value<<8)|s->src[s->pos++];
        else s->out[s->pos++]=(u8)(s->lo>>24);
        s->lo<<=8;s->hi=(s->hi<<8)|255U;
    }
    return b;
}
static unsigned width(unsigned v){
    unsigned t=0;
    while(v>1){++t;v>>=1;}
    return t;
}
static unsigned number(coder *s,int kind,unsigned ctx,unsigned value,unsigned limit){
    unsigned bits=0,w=width(value);
    while(bits<limit && bit(s,kind,ctx,bits,w>bits))++bits;
    unsigned t=1;
    for(unsigned j=bits;j>0;--j){
        unsigned node=32+8*(bits>11?11:bits)+(t>7?7:t);
        t=(t<<1)|bit(s,kind,ctx,node,(value>>(j-1))&1);
    }
    return t;
}
API size_t rank11(const u8 *src,size_t input,u8 *dst,size_t cap,int dec){
    coder *s=(coder*)calloc(1,sizeof(coder));if(!s)return 0;
    s->hi=0xffffffffu;s->src=src;s->out=dst;s->dec=dec;s->bound=dec?input:cap;
    if(dec){
        if(input<4)goto bad;
        for(int i=0;i<4;i++)s->value=(s->value<<8)|src[s->pos++];
    }
    size_t n=dec?cap:input,at=0;
    u8 map[256],prev[256]={0};
    for(int j=0;j<256;j++)map[j]=(u8)j;
    unsigned mean=16,last=0,skip=0;
    while(at<n){
        unsigned r=0,len=1;
        if(!dec){
            u8 ch=src[at];
            while(map[r]!=ch)++r;
            while(at+len<n && src[at+len]==ch)++len;
        }
        unsigned scale=mean>>3;
        if(scale>7)scale=7;
        unsigned rank=number(s,0,last+8*scale+64*skip,r+(at==0),8);
        r=rank-(at==0);
        if(s->bad||r>=256||(!r&&at))goto bad;
        u8 ch=map[r];
        memmove(map+1,map,r);
        map[0]=ch;
        unsigned order=width(rank);if(order>7)order=7;
        len=number(s,1,order+8*scale+64*prev[ch],len,23);
        if(s->bad||len>n-at)goto bad;
        if(dec)memset(dst+at,ch,len);
        unsigned w=width(len);
        skip=w>7?7:w;
        prev[ch]=(u8)skip;
        last=order;
        mean=mean-((mean+4)>>3)+order;
        at+=len;
    }
    if(dec){
        if(s->pos!=input||s->value!=s->lo)goto bad;
        free(s);return cap;
    }
    if(s->pos+4>cap)goto bad;
    for(int j=3;j>=0;--j)dst[s->pos++]=(u8)(s->lo>>(8*j));
    size_t size=s->pos;free(s);return size;
bad:
    free(s);return 0;
}

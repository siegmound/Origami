/* Origami v0.8. rANS statico a byte, ordine 0 o 1, precisione 12 bit. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
# define API __declspec(dllexport)
#else
# define API __attribute__((visibility("default")))
#endif
enum { BITS=12, R=1<<BITS, L=1<<23 };
typedef struct { uint16_t f,b; } Symbol;

/* Frequenze intere positive per i simboli presenti. Corregge in ordine
   deterministico gli arrotondamenti. I prodotti richiedono 64 bit. */
static void quantize(const uint32_t *h, uint32_t n, Symbol *s) {
    int used=0;
    int64_t e[256];
    for(int j=0;j<256;j++) {
        uint64_t v=(uint64_t)h[j]*R;
        uint32_t f=(uint32_t)((v+n/2)/n);
        if(h[j] && !f) f=1;
        s[j].f=(uint16_t)f;
        e[j]=(int64_t)v-(int64_t)f*n;
        used+=(int)f;
    }
    while(used!=R) {
        int d=(used<R)?1:-1, k=-1;
        for(int j=0;j<256;j++)
            if(s[j].f>(d<0) && (k<0 || d*e[j]>d*e[k])) k=j;
        s[k].f=(uint16_t)(s[k].f+d);
        e[k]-=(int64_t)d*n;
        used+=d;
    }
    unsigned b=0;
    for(int j=0;j<256;j++){ s[j].b=(uint16_t)b; b+=s[j].f; }
}

/* Numero di simboli meno uno. Seguono elenco o maschera, poi le
   frequenze in LEB128. L'ultima si deduce dalla somma obbligatoria R. */
static uint8_t *put_model(uint8_t *p,const Symbol *s) {
    int count=0,last=0;
    for(int j=0;j<256;j++) if(s[j].f){count++;last=j;}
    *p++=(uint8_t)(count-1);
    if(count<=32){
        for(int j=0;j<=last;j++) if(s[j].f)*p++=(uint8_t)j;
    }else{
        memset(p,0,32);
        for(int j=0;j<=last;j++) if(s[j].f)p[j>>3]|=(uint8_t)(1u<<(j&7));
        p+=32;
    }
    for(int j=0;j<last;j++) if(s[j].f){
        unsigned f=s[j].f;
        if(f>=128){*p++=(uint8_t)(128|(f&127));f>>=7;}
        *p++=(uint8_t)f;
    }
    return p;
}

API size_t rg_encode(const uint8_t *src, size_t n, unsigned order, uint8_t *dst, size_t cap) {
    if(!src || !dst || order>1 || n>UINT32_MAX || n>(SIZE_MAX-150000)/2 ||
       cap<2*n+150000) return 0;
    unsigned rows=order?256:1;
    uint32_t (*h)[256]=calloc(rows,sizeof(*h));
    Symbol (*s)[256]=malloc(rows*sizeof(*s));
    uint32_t totals[256]={0};
    if(!h || !s){free(h);free(s);return 0;}
    unsigned ctx=0;
    if(order){
        for(size_t i=0;i<n;i++){uint8_t c=src[i];h[ctx][c]++;totals[ctx]++;ctx=c;}
    }else{
        for(size_t i=0;i<n;i++)h[0][src[i]]++;
        totals[0]=(uint32_t)n;
    }
    if(!n) totals[0]=h[0][0]=1;
    uint8_t *p=dst;
    *p++=(uint8_t)(0xa0|order);
    unsigned count=0;
    if(order)p++;
    for(unsigned k=0;k<rows;k++)if(totals[k]){
        if(order)*p++=(uint8_t)k;
        quantize(h[k],totals[k],s[k]);
        p=put_model(p,s[k]);
        count++;
    }
    if(order)dst[1]=(uint8_t)(count-1);
    free(h);
    uint8_t *ptr=dst+cap;
    uint32_t state=L;
    for(size_t i=n;i>0;){
        --i;
        ctx=(order && i)?src[i-1]:0;
        Symbol code=s[ctx][src[i]];
        uint32_t f=code.f;
        while(state>=f<<19){ *--ptr=(uint8_t)state; state>>=8; }
        uint32_t q=state/f;
        state=(q<<BITS)+(state-q*f)+code.b;
    }
    free(s);
    for(int i=0;i<4;i++){*p++=(uint8_t)state;state>>=8;}
    size_t written=(size_t)((dst+cap)-ptr);
    memmove(p,ptr,written);
    return (size_t)(p-dst)+written;
}

/* LUT a 32 bit. Per ogni posizione contiene simbolo, frequenza meno
   uno e resto. Il decoder rifiuta modelli malformati e code residue. */
static const uint8_t *get_model(const uint8_t *p,const uint8_t *end,uint32_t *tab) {
    if(p>=end)return NULL;
    int count=(int)(*p++)+1;
    unsigned char syms[256];
    if(count<=32){
        if(end-p<count)return NULL;
        for(int j=0;j<count;j++){
            syms[j]=*p++;
            if(j && syms[j]<=syms[j-1])return NULL;
        }
    }else{
        if(end-p<32)return NULL;
        int n=0;
        for(unsigned j=0;j<256;j++)if(p[j>>3]&(1u<<(j&7)))syms[n++]=(uint8_t)j;
        if(n!=count)return NULL;
        p+=32;
    }
    uint32_t cum=0;
    for(int j=0;j<count;j++){
        uint32_t f=R-cum;
        if(j<count-1){
            if(p>=end)return NULL;
            f=*p++;
            if(f>=128){
                if(p>=end || !*p || *p>=32)return NULL;
                f=(f&127)|((unsigned)(*p++)<<7);
            }
            if(!f || cum+f>=R)return NULL;
        }
        uint32_t entry=syms[j]|((f-1)<<8);
        for(uint32_t x=0;x<f;x++)tab[cum++]=entry|(x<<20);
    }
    return p;
}

API int rg_decode(const uint8_t *src,size_t len,uint8_t *out,size_t expected){
    if(!src || !out || len<7 || expected>UINT32_MAX || (src[0]&254)!=0xa0)return 0;
    const uint8_t *p=src+1,*end=src+len;
    unsigned order=src[0]&1;
    int rows=order?((int)(*p++)+1):1,prev=-1,ok=0;
    uint32_t *tab=malloc((size_t)rows*R*sizeof(*tab)),*model[256]={0};
    if(!tab)return 0;
    for(int i=0;i<rows;i++){
        if(p>=end)goto done;
        int k=order?*p++:0;
        if(k<=prev)goto done;
        prev=k;
        model[k]=tab+(size_t)i*R;
        p=get_model(p,end,model[k]);
        if(!p)goto done;
    }
    if(end-p<4)goto done;
    uint32_t state=0;
    for(int i=0;i<4;i++)state|=(uint32_t)(*p++)<<(8*i);
    if(state<L || state>=((uint32_t)L<<8))goto done;
    unsigned ctx=0;
    for(size_t i=0;i<expected;i++){
        uint32_t *row=model[ctx];
        if(!row)goto done;
        uint32_t e=row[state&(R-1)],f=((e>>8)&(R-1))+1;
        out[i]=(uint8_t)e;
        state=f*(state>>BITS)+(e>>20);
        while(state<L){
            if(p>=end)goto done;
            state=(state<<8)|*p++;
        }
        if(order)ctx=(uint8_t)e;
    }
    ok=(state==L && p==end);
done:
    free(tab);
    return ok;
}

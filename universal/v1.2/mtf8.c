/* Move to front. RUNA/RUNB sui ranghi nulli. Escape 255 per 254 e 255. */
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
# define API __declspec(dllexport)
#else
# define API __attribute__((visibility("default")))
#endif
API size_t runmtf(const uint8_t* d,size_t n,uint8_t* o, size_t limit,int inv) {
 uint8_t map[256];
 for (int j=0;j<256;j++) map[j]=(uint8_t)j;
 size_t pos=0,run=0;
 if (!inv) {
  for (size_t i=0;i<=n;i++) {
   if(i<n && d[i]==map[0]){run++;continue;}
   while(run){run--;o[pos++]=run&1;run>>=1;}
   if(i==n)break;
   int x=1;while(map[x]!=d[i])x++;
   if(x>=254){o[pos++]=255;o[pos++]=x-254;}else o[pos++]=x+1;
   memmove(map+1,map,x);map[0]=d[i];
  }
 }else{
  size_t mul=1;
  for(size_t i=0;i<n;i++){
   int x=d[i];
   if(x<2){
    size_t cnt=mul*(x+1);
    if(cnt>limit-pos||mul>limit)return 0;
    memset(o+pos,map[0],cnt);pos+=cnt;mul*=2;
   }else{
    mul=1;
    if(x==255){if(++i>=n||d[i]>1)return 0;x=254+d[i];}else x--;
    if(pos>=limit)return 0;
    uint8_t v=map[x];o[pos++]=v;memmove(map+1,map,x);map[0]=v;
   }
  }
 }
 return pos;
}
/* Ricostruisce l'interlacciamento usando solo i sette ranghi precedenti. */
API int ctxdecode(const uint8_t* src,size_t n,const uint32_t* sizes,uint8_t* out){
 size_t pos[8],end[8],p=0;uint8_t width[256];unsigned int s=0;
 for(unsigned i=0;i<256;i++){unsigned x=i,w=0;while(x){x>>=1;w++;}width[i]=w;}
 for(unsigned i=0;i<8;i++){pos[i]=p;p+=sizes[i];end[i]=p;}
 if(p!=n)return 0;
 for(size_t j=0;j<n;j++){
  unsigned k=(s>=2)+(s>=5)+(s>=10)+(s>=15)+(s>=20)+(s>=28)+(s>=40);
  if(pos[k]>=end[k])return 0;
  out[j]=src[pos[k]++];
  s+=width[out[j]];
  if(j>=7)s-=width[out[j-7]];
 }
 return 1;
}

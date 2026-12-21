#include <cmath>
#include <algorithm>
extern "C" void rast(int n,int *f,float *p,float *z,int w,int h){
for(int i=0;i<n;i++,f+=3){
float *a=p+3*f[0], *b=p+3*f[1], *c=p+3*f[2];
float d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);
if(fabs(d)<1.e-7 || std::min({a[2],b[2],c[2]})<=0)continue;
int y1=std::max(0,(int)ceil(std::min({a[1],b[1],c[1]}))),y2=std::min(h-1,(int)floor(std::max({a[1],b[1],c[1]})));
int x1=std::max(0,(int)ceil(std::min({a[0],b[0],c[0]}))),x2=std::min(w-1,(int)floor(std::max({a[0],b[0],c[0]})));
for(int y=y1;y<=y2;y++)for(int x=x1;x<=x2;x++){
float r=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d;
float s=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d;
float t=1-r-s;
if(std::min({r,s,t})<-.00001)continue;
r/=a[2];s/=b[2];t/=c[2];float depth=1/(r+s+t);
int j=y*w+x;if(z[j]>0 && z[j]<=depth)continue;z[j]=depth;
}
}
}

// Rasterize the two URDF arms alone. One independent z-buffer per frame.
// Packed z + shaded RGB permits atomic nearest-surface writes without cracks.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdint.h>
using U = unsigned long long;
static const int W=320,H=240,S=W*H;
__device__ float dot3(const float *a,const float *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
__global__ void draw(const float* triangles,const float* poses,int n,U* z){
    int i=blockIdx.x*blockDim.x+threadIdx.x, b=blockIdx.y;
    if(i>=n)return;
    auto tri=triangles+i*16;
    auto R=poses+12*(20*b+int(tri[15]));
    float u[3],v[3],iz[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        auto p=tri+3*j;
        float x=dot3(R,p)+R[3]+.032f;
        float y=dot3(R+4,p)+R[7], h=dot3(R+8,p)+R[11];
        float d=.6f*y-.8f*h+1.35f;
        if(d<=.005f)return;
        iz[j]=1.f/d;
        u[j]=358.64218f*x*iz[j]+160;
        v[j]=358.64218f*(-.8f*y-.6f*h+.45f)*iz[j]+120;
    }
    int x0=max(0,__float2int_ru(fminf(u[0],fminf(u[1],u[2]))-.5f));
    int y0=max(0,__float2int_ru(fminf(v[0],fminf(v[1],v[2]))-.5f));
    int x1=min(W-1,__float2int_rd(fmaxf(u[0],fmaxf(u[1],u[2]))-.5f));
    int y1=min(H-1,__float2int_rd(fmaxf(v[0],fmaxf(v[1],v[2]))-.5f));
    if(x1<x0 || y1<y0)return;
    float a=u[1]-u[0],c=v[1]-v[0],d=u[2]-u[0],e=v[2]-v[0],det=a*e-c*d;
    if(fabsf(det)<1e-9f)return;
    float light=.42f+.58f*fabsf(.32f*dot3(R,tri+9)-.48f*dot3(R+4,tri+9)+.815f*dot3(R+8,tri+9));
    unsigned color=unsigned(tri[12]*light)|(unsigned(tri[13]*light)<<8)|(unsigned(tri[14]*light)<<16);
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        float X=x+.5f-u[0],Y=y+.5f-v[0];
        float r=(X*e-Y*d)/det, s=(Y*a-X*c)/det, t=1-r-s;
        if(fminf(r,fminf(s,t))<-.00001f)continue;
        float depth=1/(t*iz[0]+r*iz[1]+s*iz[2]);
        atomicMin(z+b*S+y*W+x,(U(__float_as_uint(depth))<<32)|color);
    }
}
__global__ void pack(const U* z,const float* openings,unsigned *out){
    int b=blockIdx.y,i=b*S+blockIdx.x*blockDim.x+threadIdx.x;
    U v=z[i];
    if(v==~U(0)){
        out[i]=unsigned(255*openings[b*2]+.5f)|(unsigned(255*openings[b*2+1]+.5f)<<8);
    }else{
        // Normalized metric depth in [0,1.5m]. Reserve zero exclusively for background.
        int dep=min(255,max(1,int(__uint_as_float(v>>32)*170.f+.5f)));
        out[i]=unsigned(v)|(unsigned(dep)<<24);
    }
}
#define OK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));return int(e);}}while(0)
extern "C" int render(const float *tri,int n,const float* xf,const float* grip,int F,unsigned* dst){
    const int B=32;
    static float *T=nullptr,*P,*G;
    static U *Z;
    static unsigned *O;
    if(!T){
        OK(cudaMalloc(&T,n*64)); OK(cudaMemcpy(T,tri,n*64,cudaMemcpyHostToDevice));
        OK(cudaMalloc(&P,B*20*48)); OK(cudaMalloc(&G,B*8)); OK(cudaMalloc(&Z,B*S*8)); OK(cudaMalloc(&O,B*S*4));
    }
    for(int f=0;f<F;f+=B){
        int count=F-f<B?F-f:B;
        OK(cudaMemset(Z,255,count*S*8));
        OK(cudaMemcpy(P,xf+f*240,count*960,cudaMemcpyHostToDevice));
        OK(cudaMemcpy(G,grip+f*2,count*8,cudaMemcpyHostToDevice));
        draw<<<dim3((n+255)/256,count),256>>>(T,P,n,Z);
        OK(cudaGetLastError());
        pack<<<dim3(S/256,count),256>>>(Z,G,O);
        OK(cudaMemcpy(dst+f*S,O,count*S*4,cudaMemcpyDeviceToHost));
    }
    return 0;
}

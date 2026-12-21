// Rasterize the two URDF arms alone. One independent z-buffer per frame.
// Packed z + shaded RGB permits atomic nearest-surface writes without cracks.
#include <cuda_runtime.h>
#include <cstdio>
#include <stdint.h>
using U = unsigned long long;
static const int AA=3,W=AA*320,H=AA*240,S=W*H,SM=320*240;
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
        u[j]=(358.64218f*x*iz[j]+160)*AA;
        v[j]=(358.64218f*(-.8f*y-.6f*h+.45f)*iz[j]+120)*AA;
    }
    int x0=max(0,__float2int_ru(fminf(u[0],fminf(u[1],u[2]))-.5f));
    int y0=max(0,__float2int_ru(fminf(v[0],fminf(v[1],v[2]))-.5f));
    int x1=min(W-1,__float2int_rd(fmaxf(u[0],fmaxf(u[1],u[2]))-.5f));
    int y1=min(H-1,__float2int_rd(fmaxf(v[0],fmaxf(v[1],v[2]))-.5f));
    if(x1<x0 || y1<y0)return;
    float a=u[1]-u[0],c=v[1]-v[0],d=u[2]-u[0],e=v[2]-v[0],det=a*e-c*d;
    if(fabsf(det)<1e-9f)return;
    // Encode the first two normal coordinates, signed, plus the camera-facing component.
    float nx=dot3(R,tri+9), ny=dot3(R+4,tri+9), nz=dot3(R+8,tri+9);
    float nyc=-.8f*ny-.6f*nz, nzc=.6f*ny-.8f*nz;
    auto normal=[](float t){return unsigned(127.5f*(1.f+fminf(1.f,fmaxf(-1.f,t)))+.5f);};
    unsigned color=normal(nx)|(normal(nyc)<<8)|(normal(nzc)<<16)|(unsigned(tri[15])<<24);
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        float X=x+.5f-u[0],Y=y+.5f-v[0];
        float r=(X*e-Y*d)/det, s=(Y*a-X*c)/det, t=1-r-s;
        if(fminf(r,fminf(s,t))<-.00001f)continue;
        float depth=1/(t*iz[0]+r*iz[1]+s*iz[2]);
        atomicMin(z+b*S+y*W+x,(U(__float_as_uint(depth))<<32)|color);
    }
}
__global__ void pack(const U* z,const float* openings,U *out){
    int b=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=SM)return;
    int x=i%320,y=i/320;
    int n=0,nx=0,ny=0,nz=0,l=0,finger=0;
    float d=0;
    #pragma unroll
    for(int v=0;v<AA;++v)for(int u=0;u<AA;++u){
        U w=z[b*S+(AA*y+v)*W+AA*x+u];
        if(w==~U(0))continue;
        unsigned p=unsigned(w);
        nx+=p&255;ny+=(p>>8)&255;nz+=(p>>16)&255;
        unsigned link=p>>24;
        l+=link;
        finger+=((link%10)==7||(link%10)==8);
        d+=__uint_as_float(w>>32);
        ++n;
    }
    U r=0;
    if(n){
        int depth=min(65535,max(0,int(32768.*d/n+.5f)));
        r=U(nx/n)|U(ny/n)<<8|U(nz/n)<<16|U((n*255+4)/9)<<24|U(depth)<<32|U(l*12/n)<<48|U((finger*255+4)/9)<<56;
    }
    out[b*SM+i]=r;
}
#define OK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));return int(e);}}while(0)
extern "C" int surface_render(const float *tri,int n,const float* xf,const float* grip,int F,U* dst){
    const int B=32;
    static float *T=nullptr,*P,*G;
    static U *Z;
    static U *O;
    if(!T){
        OK(cudaMalloc(&T,n*64)); OK(cudaMemcpy(T,tri,n*64,cudaMemcpyHostToDevice));
        OK(cudaMalloc(&P,B*20*48)); OK(cudaMalloc(&G,B*8)); OK(cudaMalloc(&Z,B*S*8)); OK(cudaMalloc(&O,B*SM*8));
    }
    for(int f=0;f<F;f+=B){
        int count=F-f<B?F-f:B;
        OK(cudaMemset(Z,255,count*S*8));
        OK(cudaMemcpy(P,xf+f*240,count*960,cudaMemcpyHostToDevice));
        OK(cudaMemcpy(G,grip+f*2,count*8,cudaMemcpyHostToDevice));
        draw<<<dim3((n+255)/256,count),256>>>(T,P,n,Z);
        OK(cudaGetLastError());
        pack<<<dim3(SM/256,count),256>>>(Z,G,O);
        OK(cudaMemcpy(dst+f*SM,O,count*SM*8,cudaMemcpyDeviceToHost));
    }
    return 0;
}


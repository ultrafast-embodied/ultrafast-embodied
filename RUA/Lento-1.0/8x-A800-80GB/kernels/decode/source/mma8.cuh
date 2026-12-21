// SM80 BF16 matrix multiply for eight fixed activation rows. A warp
// owns sixteen output channels and a stripe of the contraction. Four
// lanes per row read 32 weight elements with two vector instructions
// for the two row groups. The K permutation is shared by both operands.
#pragma once
namespace stripe8 {
__device__ __forceinline__ void mma8(float4& c,unsigned a0,unsigned a1,unsigned a2,unsigned a3,
                                    unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
         : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
         : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// Every group of four lanes owns two consecutive tokens per lane for
// one channel. Read the committed history before overwriting any slot.
template<bool FUSE=false>
__device__ __forceinline__ void mix_column(int col,int e,float x0,float x1,
        const float* kernel,const float* A,const float* bias,bf* hist,
        const int* control,bf* proj,bf* mixed,float* decay,float* beta){
    int t=2*e;
    bf d0=__float2bfloat16(x0),d1=__float2bfloat16(x1);
    if(col<1280){
        auto d=__halves2bfloat162(d0,d1);
        unsigned bits=*reinterpret_cast<unsigned*>(&d);
        unsigned prev=__shfl_up_sync(0xffffffff,bits,1,4);
        unsigned older=__shfl_up_sync(0xffffffff,bits,2,4);
        const bf* anchor=hist+control[26]*3840+col;
        bf a=e>=2?reinterpret_cast<bf*>(&older)[1]:(e?anchor[2560]:anchor[0]);
        bf b=e?reinterpret_cast<bf*>(&prev)[0]:anchor[1280];
        bf c=e?reinterpret_cast<bf*>(&prev)[1]:anchor[2560];
        float4 w=reinterpret_cast<const float4*>(kernel)[col];
        __syncwarp();
        #pragma unroll
        for(int j=0;j<2;j++){
            bf n=j?d1:d0;
            float v=float(__float2bfloat16(float(a)*w.x))+float(__float2bfloat16(float(b)*w.y));
            v+=float(__float2bfloat16(float(c)*w.z));
            v+=float(__float2bfloat16(float(n)*w.w));
            mixed[(t+j)*1280+col]=__float2bfloat16(v/(1.f+expf(-v)));
            bf* next=hist+(t+j+1)*3840+col;
            next[0]=b;
            next[1280]=c;
            next[2560]=n;
            a=b;b=c;c=n;
        }
    }else if(col<2048){
        if constexpr(FUSE){
            float a=float(d0),b=float(d1);
            float* gate=reinterpret_cast<float*>(proj);
            gate[t*768+col-1280]=a*(1.f/(1.f+expf(-a)));
            gate[(t+1)*768+col-1280]=b*(1.f/(1.f+expf(-b)));
        }else{
            proj[t*768+col-1280]=d0;
            proj[(t+1)*768+col-1280]=d1;
        }
    }else if(col<2054){
        int h=col-2048;
        beta[t*6+h]=1.f/(1.f+__expf(-float(d0)));
        beta[(t+1)*6+h]=1.f/(1.f+__expf(-float(d1)));
    }else if(col<2060){
        int h=col-2054;
        if constexpr(FUSE){
            auto* arrive=reinterpret_cast<unsigned*>(decay+48);
            arrive[t*6+h]=0;
            arrive[(t+1)*6+h]=0;
        }
        float z0=float(d0)+bias[h],z1=float(d1)+bias[h];
        decay[t*6+h]=__expf(A[h]*(z0>20.f?z0:logf(1.f+__expf(z0))));
        decay[(t+1)*6+h]=__expf(A[h]*(z1>20.f?z1:logf(1.f+__expf(z1))));
    }
}

}

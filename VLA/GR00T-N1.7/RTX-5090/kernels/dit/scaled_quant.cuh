#include <cuda_runtime.h>
#include <stdint.h>
// d is a positive finite E4M3 scale (or 1 for a zero scale).
// Products with these binary thresholds are exact in FP32. The half-ULP
// quotient-rounding interval is narrower than one representable input step.
struct ScaledQuant {
 float b0,b1,b2,b3,b4,b5,b6;
 __device__ explicit ScaledQuant(float d):b0(d*.25f),b1(d*.75f),b2(d*1.25f),b3(d*1.75f),b4(d*2.5f),b5(d*3.5f),b6(d*5.f){}
 __device__ __forceinline__ uint8_t operator()(float x)const{
  float a=fabsf(x);
#ifdef LINEAR_QUANT
  uint8_t c=0;if(a>b0)c=1;if(a>=b1)c=2;if(a>b2)c=3;if(a>=b3)c=4;if(a>b4)c=5;if(a>=b5)c=6;if(a>b6)c=7;
#else
  bool upper=a>=b3;
  bool middle=a>=(upper?b5:b1);
  float edge=upper?(middle?b6:b4):(middle?b2:b0);
  uint8_t c=(upper?4:0)+(middle?2:0)+(a>edge);
#endif
  return c|((__float_as_uint(x)>>28)&8);
 }
};

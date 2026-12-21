#pragma once
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool same_support(const unsigned char* label,int w,int h,int x,int y,unsigned char center) {
    // 255 is reserved for the unmodified binary-mask control.
    if (center == 255) return true;
    return x>=0 && x<w && y>=0 && y<h && label[y*w+x]==center;
}

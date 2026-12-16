// Reference CUDA kernels. Launch contracts are tested by tools/gpu_check.py.
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// A[M,K], B[K,N] and C[M,N] are row major. All dimensions are multiples of 16.
// Launch one warp per tile with grid (N/16, M/16).
extern "C" __global__ void wmma_gemm(const half* a, const half* b, float* c,
                                       int n, int k) {
    const int row = blockIdx.y * 16;
    const int col = blockIdx.x * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int p = 0; p < k; p += 16) {
        wmma::load_matrix_sync(fa, a + row * k + p, k);
        wmma::load_matrix_sync(fb, b + p * n + col, n);
        wmma::mma_sync(acc, fa, fb, acc);
    }
    wmma::store_matrix_sync(c + row * n + col, acc, n, wmma::mem_row_major);
}

// One 256-thread block per row. The second pass fuses scaling with normalization.
extern "C" __global__ void rmsnorm(const float* x, const float* gamma, float* out,
                                     int width, float eps) {
    __shared__ float sums[256];
    const int t = threadIdx.x, row = blockIdx.x * width;
    float sum = 0;
    for (int i = t; i < width; i += 256) {
        float v = x[row + i];
        sum = fmaf(v, v, sum);
    }
    sums[t] = sum;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (t < s) sums[t] += sums[t+s];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int i = t; i < width; i += 256)
        out[row + i] = x[row + i] * inv * gamma[i];
}

// One warp per query, head width 32. Page table maps logical to physical KV rows.
// A running max rescales both accumulated quantities, with no global score array.
extern "C" __global__ void paged_decode32(const float* q, const float* k, const float* v,
                                           const int* table, float* out, int length, int page) {
    const int lane = threadIdx.x;
    const int i = blockIdx.x * 32 + lane;
    float m = -__int_as_float(0x7f800000), z = 0.0f, acc = 0.0f;
    for (int s = 0; s < length; ++s) {
        int row = table[s / page] * page + s % page;
        float dot = q[i] * k[row * 32 + lane];
        for (int step = 16; step; step >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, step);
        dot *= 0.1767766952966369f;
        float top = fmaxf(dot, m);
        float a = expf(m-top), p = expf(dot-top);
        acc = a * acc + p * v[row * 32 + lane];
        z = a * z + p;
        m = top;
    }
    out[i] = acc / z;
}

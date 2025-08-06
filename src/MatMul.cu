#include <cuda_runtime.h>
#define SIZE_T 16

__global__ void batch_matrix_mul(float* A, float* B, float* output, int batch, int M, int N, int K) {
    int cols = blockIdx.x * blockDim.x + threadIdx.x;
    int rows = blockIdx.y * blockDim.y + threadIdx.y;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = blockIdx.z; // Vi tri so batch dinh nghia bang block Id theo chieu z

    __shared__ float sh_A[SIZE_T][SIZE_T];
    __shared__ float sh_B[SIZE_T][SIZE_T];

    float sum = 0.0f;
    for (int tile_k = 0; tile_k < (K + SIZE_T - 1) / (SIZE_T); tile_k += 1) {
        if (tz < batch) {
            int index_A = (tile_k * SIZE_T + tx);
            int index_B = (tile_k * SIZE_T + ty);
            sh_A[ty][tx] = (rows < M && index_A < K) ? A[tz * M * K + rows * K + index_A] : 0.0f;  // A[tz][rows][index_A]
            sh_B[ty][tx] = (cols < N && index_B < K) ? B[tz * K * N + index_B * N + cols] : 0.0f;    //B[tz][index_B][cols]
        }
        __syncthreads();
        for (int i = 0; i < SIZE_T; i++) {
            sum += sh_A[ty][i] * sh_B[i][tx];
        }
        __syncthreads();
    }
    if (cols < N && rows < M) {
        output[tz * M * N + rows * N + cols] = sum;
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K) {
    size_t size_A = BATCH * M * K * sizeof(float);
    size_t size_B = BATCH * K * N * sizeof(float);
    size_t size_C = BATCH * M * N * sizeof(float);

    float* d_A, * d_B, * d_C;
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);

    cudaMemcpy(d_A, A, size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size_B, cudaMemcpyHostToDevice);

    dim3 threads(SIZE_T, SIZE_T);
    dim3 blocks((N + SIZE_T - 1) / SIZE_T, (M + SIZE_T - 1) / SIZE_T, BATCH);

    batch_matrix_mul <<<blocks, threads>>> (d_A, d_B, d_C, BATCH, M, N, K);

    cudaMemcpy(C, d_C, size_C, cudaMemcpyDeviceToHost);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}
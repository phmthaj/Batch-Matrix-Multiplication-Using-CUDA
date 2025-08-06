#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <cuda_runtime.h>
#include "include.h"  

int main() {
    std::ifstream fin("data_mat.txt");
    if (!fin.is_open()) {
        std::cerr << "Không thể mở file data_mat.txt\n";
        return 1;
    }

    int BATCH, M, N, K;
    fin >> BATCH >> M >> N >> K;

    size_t size_A = BATCH * M * K;
    size_t size_B = BATCH * K * N;
    size_t size_C = BATCH * M * N;

    std::vector<float> A(size_A);
    std::vector<float> B(size_B);
    std::vector<float> C(size_C);

    for (size_t i = 0; i < size_A; ++i) fin >> A[i];
    for (size_t i = 0; i < size_B; ++i) fin >> B[i];

    solve(A.data(), B.data(), C.data(), BATCH, M, N, K);

    for (int b = 0; b < BATCH; ++b) {
        std::cout << "Batch " << b << ":\n";
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                std::cout << C[b * M * N + i * N + j] << " ";
            }
            std::cout << "\n";
        }
        std::cout << "\n";
    }

    return 0;
}

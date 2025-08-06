# CUDA Batch Matrix Multiplication

This project implements **batch matrix multiplication** on the GPU using **CUDA**. It is designed to multiply batches of matrices in parallel for high-performance computing and deep learning workloads.

## 🚀 Features

- Multiply `BATCH` pairs of matrices `A` (size `M x K`) and `B` (size `K x N`)
- Output is a batch of `BATCH` matrices of size `M x N`
- Fully implemented in CUDA for GPU acceleration
- Uses shared memory tiling optimization
- Simple I/O via a `data_mat.txt` file

## 📁 File Structure

```bash
.
├── main.cpp         # Entry point: reads input, calls GPU solver
├── kernel.cu        # CUDA kernel for batch matrix multiplication
├── data_mat.txt     # Input file: contains matrix data
├── out_mat.txt      # Output file: results written here
└── README.md        # Project documentation

📦 Input Format (data_mat.txt)
The input file must follow the format:
	BATCH M N K
	... A values (BATCH * M * K floats)
	... B values (BATCH * K * N floats)
🧾 Output Format (out_mat.txt)
The result will be a list of BATCH matrices of size M x N, each written row-wise.

🛠️ How to Compile
Make sure you have nvcc installed (from CUDA Toolkit). Then run:
nvcc main.cpp kernel.cu -o matmul

⚙️ Performance
Tile size: 16x16 threads per block
3D grid launch: (ceil(N/16), ceil(M/16), BATCH)
Shared memory used for tiling A and B

📝 Notes
The kernel assumes matrices are stored in row-major order
All floating-point values are in float precision
No external dependencies


// CUDA Device Query & Vector Addition Bandwidth Benchmark
// Validates CUDA driver/runtime ABI compatibility, global memory bandwidth,
// and thread/block/grid execution on NVIDIA GPUs.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

__global__ void vector_add_kernel(const float *a, const float *b, float *c, size_t n) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    c[i] = a[i] + b[i];
  }
}

int main(int argc, char **argv) {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    fprintf(stderr, "No CUDA-capable devices found.\n");
    return EXIT_FAILURE;
  }

  for (int dev = 0; dev < device_count; ++dev) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    double mem_gib = (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    printf("Device %d: %s | Compute %d.%d | SMs: %d | VRAM: %.2f GiB | ECC: %s\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           mem_gib, prop.ECCEnabled ? "ON" : "OFF");
  }

  CUDA_CHECK(cudaSetDevice(0));

  size_t n = (argc > 1) ? strtoull(argv[1], NULL, 10) : (1ULL << 26); // 64M elements (~256 MiB/array)
  size_t bytes = n * sizeof(float);

  float *h_a = (float *)malloc(bytes);
  float *h_b = (float *)malloc(bytes);
  float *h_c = (float *)malloc(bytes);
  if (!h_a || !h_b || !h_c) {
    fprintf(stderr, "Host allocation failed.\n");
    return EXIT_FAILURE;
  }

  for (size_t i = 0; i < n; ++i) {
    h_a[i] = 1.0f;
    h_b[i] = 2.0f;
  }

  float *d_a = NULL, *d_b = NULL, *d_c = NULL;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));

  CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  int block_size = 256;
  int grid_size = 4096;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  // Warmup
  vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(start));
  const int iters = 20;
  for (int i = 0; i < iters; ++i) {
    vector_add_kernel<<<grid_size, block_size>>>(d_a, d_b, d_c, n);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

  CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) {
    if (fabsf(h_c[i] - 3.0f) > 1e-5f) {
      fprintf(stderr, "Verification mismatch at index %zu: got %f\n", i, h_c[i]);
      return EXIT_FAILURE;
    }
  }

  // 3 memory transactions per element (2 reads + 1 write)
  double total_gb = (double)(3ULL * bytes * iters) / 1e9;
  double bw_gbs = total_gb / (elapsed_ms / 1000.0);
  printf("Verified %zu elements across %d iterations in %.2f ms (Effective HBM Bandwidth: %.2f GB/s)\n",
         n, iters, elapsed_ms, bw_gbs);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  free(h_a);
  free(h_b);
  free(h_c);
  return EXIT_SUCCESS;
}

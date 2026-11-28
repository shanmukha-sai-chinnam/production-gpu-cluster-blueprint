FROM nvidia/cuda:12.9.0-devel-ubuntu24.04 AS builder

WORKDIR /src
COPY vector_add.cu .
# Target Ampere (sm_80), Hopper (sm_90), and Blackwell (sm_100) + PTX forward compatibility
RUN nvcc -O3 -arch=sm_80 \
    -gencode=arch=compute_80,code=sm_80 \
    -gencode=arch=compute_90,code=sm_90 \
    -gencode=arch=compute_100,code=sm_100 \
    -gencode=arch=compute_100,code=compute_100 \
    -o /usr/local/bin/cuda_vector_add vector_add.cu

FROM nvidia/cuda:12.9.0-runtime-ubuntu24.04

COPY --from=builder /usr/local/bin/cuda_vector_add /usr/local/bin/cuda_vector_add
ENTRYPOINT ["/usr/local/bin/cuda_vector_add"]

// Bounded, non-destructive HIP/CPU microbenchmarks. Run with model requests idle.
// Reports measured medians, not model throughput. No power/clock changes.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HIP_OK(expr) do { auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "HIP failure: %s (%d)\n", hipGetErrorString(rc), int(rc)); return 1; } } while (0)
#define BLAS_OK(expr) do { auto rc = (expr); if (rc != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "hipBLAS failure: %d\n", int(rc)); return 1; } } while (0)

__global__ void fill_ones(__half* p, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2half(1.0f);
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[2] + v[3]) / 2.0; // exactly six samples
}

int main() {
    constexpr size_t MiB = 1024 * 1024;
    constexpr size_t cpu_size = 96 * MiB;
    unsigned char* src = static_cast<unsigned char*>(std::malloc(cpu_size));
    unsigned char* dst = static_cast<unsigned char*>(std::malloc(cpu_size));
    if (!src || !dst) return 1;
    std::memset(src, 0x5a, cpu_size);
    std::memset(dst, 0, cpu_size);
    std::vector<double> cpu_rates;
    for (int sample = -1; sample < 6; ++sample) {
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < 80; ++j) {
            std::memcpy(dst, src, cpu_size);
            asm volatile("" ::: "memory");
        }
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (sample >= 0) cpu_rates.push_back(double(cpu_size) * 80 / seconds / 1e9);
    }
    if (dst[cpu_size - 1] != 0x5a) return 1;
    std::free(src); std::free(dst);

    HIP_OK(hipSetDevice(0));
    constexpr size_t device_size = 128 * MiB, host_size = 16 * MiB;
    void *a = nullptr, *b = nullptr, *host = nullptr;
    HIP_OK(hipMalloc(&a, device_size)); HIP_OK(hipMalloc(&b, device_size));
    HIP_OK(hipHostMalloc(&host, host_size));
    std::memset(host, 0x36, host_size);
    HIP_OK(hipMemset(a, 0x36, device_size)); HIP_OK(hipMemset(b, 0, device_size));
    hipEvent_t start, end;
    HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&end));
    // Warm transfer engines; exclude warmup and allocation from timing.
    for (int i = 0; i < 1000; ++i) HIP_OK(hipMemcpyAsync(b, a, device_size, hipMemcpyDeviceToDevice));
    HIP_OK(hipDeviceSynchronize());
    std::vector<double> device_rates, pcie_rates;
    for (int sample = 0; sample < 6; ++sample) {
        HIP_OK(hipEventRecord(start));
        for (int i = 0; i < 200; ++i) HIP_OK(hipMemcpyAsync(b, a, device_size, hipMemcpyDeviceToDevice));
        HIP_OK(hipEventRecord(end)); HIP_OK(hipEventSynchronize(end));
        float ms = 0; HIP_OK(hipEventElapsedTime(&ms, start, end));
        device_rates.push_back(double(device_size) * 200 / (ms / 1000) / 1e9);
        HIP_OK(hipEventRecord(start));
        for (int i = 0; i < 100; ++i) HIP_OK(hipMemcpyAsync(a, host, host_size, hipMemcpyHostToDevice));
        HIP_OK(hipEventRecord(end)); HIP_OK(hipEventSynchronize(end));
        HIP_OK(hipEventElapsedTime(&ms, start, end));
        pcie_rates.push_back(double(host_size) * 100 / (ms / 1000) / 1e9);
    }
    unsigned char check = 0;
    HIP_OK(hipMemcpy(&check, a, 1, hipMemcpyDeviceToHost));
    if (check != 0x36) return 1;
    HIP_OK(hipHostFree(host)); HIP_OK(hipFree(a)); HIP_OK(hipFree(b));

    constexpr int n = 4096;
    constexpr size_t elements = size_t(n) * n, matrix_bytes = elements * sizeof(__half);
    __half *x = nullptr, *y = nullptr, *z = nullptr;
    HIP_OK(hipMalloc(&x, matrix_bytes)); HIP_OK(hipMalloc(&y, matrix_bytes)); HIP_OK(hipMalloc(&z, matrix_bytes));
    hipLaunchKernelGGL(fill_ones, dim3((elements + 255) / 256), dim3(256), 0, 0, x, elements);
    hipLaunchKernelGGL(fill_ones, dim3((elements + 255) / 256), dim3(256), 0, 0, y, elements);
    HIP_OK(hipGetLastError()); HIP_OK(hipMemset(z, 0, matrix_bytes));
    hipblasHandle_t handle; BLAS_OK(hipblasCreate(&handle));
    const float alpha = 1, beta = 0;
    auto gemm = [&]() { return hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
        n, n, n, &alpha, x, HIP_R_16F, n, y, HIP_R_16F, n, &beta, z, HIP_R_16F, n,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT); };
    for (int i = 0; i < 30; ++i) BLAS_OK(gemm());
    HIP_OK(hipDeviceSynchronize());
    std::vector<double> gemm_rates;
    for (int sample = 0; sample < 6; ++sample) {
        HIP_OK(hipEventRecord(start));
        for (int i = 0; i < 20; ++i) BLAS_OK(gemm());
        HIP_OK(hipEventRecord(end)); HIP_OK(hipEventSynchronize(end));
        float ms = 0; HIP_OK(hipEventElapsedTime(&ms, start, end));
        gemm_rates.push_back(2.0 * n * n * n * 20 / (ms / 1000) / 1e12);
    }
    __half value; HIP_OK(hipMemcpy(&value, z, sizeof(value), hipMemcpyDeviceToHost));
    float numeric_check = __half2float(value);
    if (numeric_check != 4096.0f) { std::fprintf(stderr, "GEMM validation failed\n"); return 1; }
    BLAS_OK(hipblasDestroy(handle)); HIP_OK(hipFree(x)); HIP_OK(hipFree(y)); HIP_OK(hipFree(z));
    HIP_OK(hipEventDestroy(start)); HIP_OK(hipEventDestroy(end));
    std::printf("{\"samples\":6,\"cpu_memcpy_logical_gb_s\":%.3f,\"cpu_memcpy_read_plus_write_gb_s\":%.3f,"
                "\"device_memcpy_logical_gb_s\":%.3f,\"device_memcpy_read_plus_write_gb_s\":%.3f,"
                "\"pinned_pcie_h2d_gb_s\":%.3f,\"fp16_gemm_4096_tflops\":%.3f,\"gemm_first_value\":%.1f}\n",
                median(cpu_rates), 2 * median(cpu_rates), median(device_rates), 2 * median(device_rates),
                median(pcie_rates), median(gemm_rates), numeric_check);
    return 0;
}

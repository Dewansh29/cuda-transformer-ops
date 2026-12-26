#include <torch/extension.h>

torch::Tensor vector_add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor naive_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor tiled_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor reg_blocked_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor vec4_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor smem_padded_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor double_buffered_matmul_cuda(torch::Tensor A, torch::Tensor B);
torch::Tensor softmax_cuda(torch::Tensor x);
torch::Tensor gelu_exact_cuda(torch::Tensor x);
torch::Tensor gelu_tanh_cuda(torch::Tensor x);
torch::Tensor gelu_tanh_vec4_cuda(torch::Tensor x);
torch::Tensor flash_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale, bool is_causal);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("vector_add", &vector_add_cuda, "Elementwise vector addition (CUDA)");
    m.def("relu", &relu_cuda, "ReLU activation (CUDA)");
    m.def("naive_matmul", &naive_matmul_cuda, "Naive 2D matrix multiplication (CUDA)");
    m.def("tiled_matmul", &tiled_matmul_cuda, "Shared-memory tiled 2D matrix multiplication (CUDA)");
    m.def("reg_blocked_matmul", &reg_blocked_matmul_cuda,
          "2D register-blocked (8x8/thread) matrix multiplication (CUDA)");
    m.def("vec4_matmul", &vec4_matmul_cuda,
          "float4 vectorized global-to-shared register-blocked matrix multiplication (CUDA)");
    m.def("smem_padded_matmul", &smem_padded_matmul_cuda,
          "Bank-conflict-free padded SMEM + float4 register-blocked matrix multiplication (CUDA)");
    m.def("double_buffered_matmul", &double_buffered_matmul_cuda,
          "Double-buffered padded SMEM + float4 register-blocked matrix multiplication (CUDA)");
    m.def("softmax", &softmax_cuda, "Numerically safe row-wise softmax (CUDA)");
    m.def("gelu_exact", &gelu_exact_cuda, "Exact GELU using erff (CUDA)");
    m.def("gelu_tanh", &gelu_tanh_cuda, "Tanh-approximate GELU (CUDA)");
    m.def("gelu_tanh_vec4", &gelu_tanh_vec4_cuda, "128-bit float4 vectorized tanh GELU (CUDA)");
    m.def("flash_attention", &flash_attention_cuda,
          "FlashAttention-style single-pass online-softmax fused attention (CUDA)");
}

import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root_dir = os.path.dirname(os.path.abspath(__file__))
cxx_flags = ["/O2"] if os.name == "nt" else ["-O3"]

setup(
    name="cuda-transformer-ops",
    version="0.1.0",
    description="Custom CUDA kernels for Transformer primitives exposed as a PyTorch C++ extension",
    packages=find_packages(include=["cuda_ops", "cuda_ops.*"]),
    ext_modules=[
        CUDAExtension(
            name="cuda_ops._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/elementwise.cu",
                "csrc/matmul.cu",
                "csrc/softmax.cu",
                "csrc/gelu.cu",
                "csrc/attention.cu",
            ],
            include_dirs=[os.path.join(root_dir, "csrc")],
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": ["-O3"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)

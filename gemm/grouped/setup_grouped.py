"""Build moe_grouped_cuda for sm_89 and sm_90.

Packed row-major FP16 X[R,K], W[E,N,K] -> out[R,N] with FP32 accumulation.
Matrix rows and INT32 task descriptors are 16-byte aligned. GPU-built tasks
keep host synchronization off the critical path for small expert groups.
"""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


# PyTorch expands decimal capabilities into native sm_89 and sm_90 targets.
# Respect explicit targets on machines used for cross-compilation.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.9;9.0")
source_dir = Path(__file__).resolve().parent

# vs moe_permute / gemm_pipelined: a logical (task, n_tile) uses the table
# to select the expert and packed M rows. Compile the binding and GEMM with
# identical flags so both see the same header-defined table implementation.
# NVCC's --use_fast_math is a presence flag. Leave it off (false) and spell
# out the precise defaults while retaining fused multiply-add.
setup(
    name="moe_grouped_cuda",
    ext_modules=[
        CUDAExtension(
            name="moe_grouped_cuda",
            sources=[str(source_dir / name) for name in ("binding_grouped.cu", "gemm_grouped.cu", "gemm_grouped_v2.cu", "gemm_grouped_v3.cu")],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

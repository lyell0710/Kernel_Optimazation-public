cmake_minimum_required(VERSION 3.18)
project(cuda_fa2 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")
set(CMAKE_CUDA_ARCHITECTURES 89)
include_directories(include)
add_executable(fa2_bench
    src/main.cu src/fa2_v0.cu src/fa2_v1.cu src/fa2_v2.cu src/fa2_v3.cu src/fa2_v4.cu src/fa2_v5.cu src/ref_naive.cu)

# EXP-K12:FA2 backward 简化版(CUDA-core)。单独一个可执行文件,
# 不碰 forward 的 fa2_bench(那里的性能锚是 EXP-K03 的权威口径)。
add_executable(fa2_bwd_bench
    src/main_bwd.cu src/fa2_bwd.cu src/fa2_v5.cu src/ref_naive.cu)

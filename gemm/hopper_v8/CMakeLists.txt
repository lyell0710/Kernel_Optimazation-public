cmake_minimum_required(VERSION 3.18)
# Suppress CMake's implicit architecture list, including during compiler checks.
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(hopper_v8 LANGUAGES CXX CUDA)

if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
    message(FATAL_ERROR "Hopper v8 requires NVIDIA nvcc >= 12.0 for sm_90a")
endif()
find_package(CUDAToolkit 12.0 REQUIRED)

foreach(target IN ITEMS gemm_v8a_wgmma_largeN gemm_v8b_tma_ws gemm_v8c_swizzle gemm_v8d_128x256_4s gemm_v8e_tmastore)
    add_executable(${target} ${target}.cu)
    set_target_properties(${target} PROPERTIES
        CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode;arch=compute_90a,code=sm_90a;--ptxas-options=-v;-lineinfo>")
    target_link_libraries(${target} PRIVATE CUDA::cublas CUDA::cuda_driver)
endforeach()

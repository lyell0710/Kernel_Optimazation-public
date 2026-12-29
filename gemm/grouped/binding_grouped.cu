// Single-GPU MoE dispatch for sm_89 / sm_90. Packed row-major FP16 X[R,K],
// W[E,N,K] -> Y[R,N], Y_e = X_e @ W_e^T with FP32 accumulation. Matrix
// bases and row strides are 16-byte aligned. INT32 counts[E] -> tasks[U,4]
// (16 bytes per descriptor), Q[1], offsets[E+1] on the current CUDA stream.
// Small groups expose launch overhead and idle CTAs. Keep Q device-resident.
// The caller guarantees nonnegative counts summing to R, valid descriptors,
// Q <= capacity, and exact_q == Q for tight launches. Reading these values
// here would serialize GPU table construction with host dispatch.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <limits>
#include <tuple>

#include "gemm_grouped.h"
#include "gemm_grouped_table.cuh"

namespace py = pybind11;
namespace {
using namespace moe_grouped;
using at::Tensor;
static_assert(sizeof(GroupedTaskItem) == 4 * sizeof(int32_t));
static_assert(alignof(GroupedTaskItem) == 16);
static_assert(kHiddenK % kAlignElems == 0 && kOutN % kAlignElems == 0);

void check_tensor(const Tensor& t, const char* name, at::Device device,
                  at::ScalarType dtype, int rank, size_t alignment) {
    TORCH_CHECK(t.is_cuda() && t.device() == device, name, " must be on CUDA device ", device);
    TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype);
    TORCH_CHECK(t.dim() == rank && t.is_contiguous(), name, " must be contiguous with rank ", rank);
    // A contiguous slice can still start at a misaligned storage offset.
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0,
                name, " requires ", alignment, "-byte alignment");
}

int32_t checked_rows(int64_t rows) {
    // The frozen ceil division adds BM-1 in signed int32 arithmetic.
    TORCH_CHECK(rows >= 0 && rows <= std::numeric_limits<int32_t>::max() - (kBlockM - 1),
                "total_rows outside int32 tiling range");
    return static_cast<int32_t>(rows);
}

auto build_task_table(const Tensor& expert_counts, int64_t total_rows) {
    check_tensor(expert_counts, "expert_counts", expert_counts.device(), at::kInt, 1, alignof(int32_t));
    TORCH_CHECK(expert_counts.size(0) == kNumExperts, "expected 60 expert counts");
    const auto rows = checked_rows(total_rows);
    const c10::cuda::CUDAGuard guard(expert_counts.device());
    const auto options = expert_counts.options();
    auto tasks = at::empty({max_m_tiles(rows), 4}, options);
    auto num_tasks = at::empty({1}, options);
    auto offsets = at::empty({kNumExperts + 1}, options);
    // Expert e owns rows [offsets[e], offsets[e+1]). Its tile i starts at
    // offsets[e] + i*BM. Stream ordering makes the scan visible to GEMM.
    C10_CUDA_CHECK(launch_build_grouped_task_table(
        expert_counts.data_ptr<int32_t>(),
        reinterpret_cast<GroupedTaskItem*>(tasks.data_ptr<int32_t>()),
        num_tasks.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
        kNumExperts, c10::cuda::getCurrentCUDAStream().stream(), rows));
    return std::make_tuple(tasks, num_tasks, offsets);
}

auto build_task_table_generic(const Tensor& expert_counts, int64_t total_rows) {
    check_tensor(expert_counts, "expert_counts", expert_counts.device(), at::kInt, 1, alignof(int32_t));
    const int64_t E = expert_counts.size(0);
    TORCH_CHECK(E >= 1 && E <= 1024, "num_experts must be in [1, 1024], got ", E);
    const auto rows = checked_rows(total_rows);
    const int32_t num_experts = static_cast<int32_t>(E);
    const c10::cuda::CUDAGuard guard(expert_counts.device());
    const auto options = expert_counts.options();
    auto tasks = at::empty({max_m_tiles(rows, num_experts, kBlockM), 4}, options);
    auto num_tasks = at::empty({1}, options);
    auto offsets = at::empty({num_experts + 1}, options);
    C10_CUDA_CHECK(launch_build_grouped_task_table(
        expert_counts.data_ptr<int32_t>(),
        reinterpret_cast<GroupedTaskItem*>(tasks.data_ptr<int32_t>()),
        num_tasks.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(),
        num_experts, c10::cuda::getCurrentCUDAStream().stream(), rows));
    return std::make_tuple(tasks, num_tasks, offsets);
}

void grouped_gemm_v3_dispatch(const Tensor& x, const Tensor& w, const Tensor& tasks,
                              const Tensor& num_tasks, const Tensor& out,
                              int mode, int blocks_per_sm) {
    const auto device = x.device();
    const auto dtype = x.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "v3 requires fp16 or bf16");
    check_tensor(x, "x", device, dtype, 2, 16);
    check_tensor(w, "w", device, dtype, 3, 16);
    check_tensor(tasks, "tasks", device, at::kInt, 2, alignof(GroupedTaskItem));
    check_tensor(num_tasks, "num_tasks", device, at::kInt, 1, alignof(int32_t));
    check_tensor(out, "out", device, dtype, 2, 16);
    const auto rows = checked_rows(x.size(0));
    const int32_t E = static_cast<int32_t>(w.size(0));
    const int32_t N = static_cast<int32_t>(w.size(1));
    const int32_t K = static_cast<int32_t>(w.size(2));
    TORCH_CHECK(E >= 1 && E <= 1024, "E must be in [1, 1024]");
    TORCH_CHECK(x.size(1) == K && out.size(0) == rows && out.size(1) == N, "shape mismatch");
    TORCH_CHECK(K % kBlockK == 0 && N % kAlignElems == 0, "K%32==0 and N%8==0 required");
    TORCH_CHECK(tasks.size(1) == 4 && num_tasks.numel() == 1, "expected tasks[U,4] and num_tasks[1]");
    TORCH_CHECK(tasks.size(0) >= max_m_tiles(rows, E, kBlockM), "tasks capacity too small");
    TORCH_CHECK(blocks_per_sm > 0, "blocks_per_sm must be > 0");
    if (rows == 0) return;

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int32_t sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const auto* table = reinterpret_cast<const GroupedTaskItem*>(tasks.data_ptr<int32_t>());
    const auto* q = num_tasks.data_ptr<int32_t>();
    // mode: 0=persistent(64x128), 1=small(64x64), 2=auto (small for rows<=1024 else persistent)
    const bool use_small = (mode == 1) || (mode == 2 && rows <= 1024);
    const int bps = use_small ? std::max(blocks_per_sm, 3) : blocks_per_sm;
    if (dtype == at::kHalf) {
        const auto* X = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
        const auto* W = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
        auto* Y = reinterpret_cast<half*>(out.data_ptr<at::Half>());
        C10_CUDA_CHECK((use_small ? launch_grouped_gemm_v3_small<half>
                                  : launch_grouped_gemm_v3_persistent<half>)(
            X, W, Y, table, q, E, K, N, sm_count, bps, stream));
    } else {
        const auto* X = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        const auto* W = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        auto* Y = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        C10_CUDA_CHECK((use_small ? launch_grouped_gemm_v3_small<__nv_bfloat16>
                                  : launch_grouped_gemm_v3_persistent<__nv_bfloat16>)(
            X, W, Y, table, q, E, K, N, sm_count, bps, stream));
    }
}

void grouped_gemm_v3_gate_up_swiglu(const Tensor& x, const Tensor& w_gate, const Tensor& w_up,
                                    const Tensor& tasks, const Tensor& num_tasks,
                                    const Tensor& out, int blocks_per_sm) {
    const auto device = x.device();
    const auto dtype = x.scalar_type();
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16, "swiglu requires fp16 or bf16");
    check_tensor(x, "x", device, dtype, 2, 16);
    check_tensor(w_gate, "w_gate", device, dtype, 3, 16);
    check_tensor(w_up, "w_up", device, dtype, 3, 16);
    check_tensor(tasks, "tasks", device, at::kInt, 2, alignof(GroupedTaskItem));
    check_tensor(num_tasks, "num_tasks", device, at::kInt, 1, alignof(int32_t));
    check_tensor(out, "out", device, dtype, 2, 16);
    const auto rows = checked_rows(x.size(0));
    const int32_t E = static_cast<int32_t>(w_gate.size(0));
    const int32_t N = static_cast<int32_t>(w_gate.size(1));
    const int32_t K = static_cast<int32_t>(w_gate.size(2));
    TORCH_CHECK(w_up.sizes() == w_gate.sizes(), "w_up shape must match w_gate");
    TORCH_CHECK(x.size(1) == K && out.size(0) == rows && out.size(1) == N, "shape mismatch");
    TORCH_CHECK(K % kBlockK == 0 && N % kAlignElems == 0, "K%32==0 and N%8==0 required");
    TORCH_CHECK(tasks.size(0) >= max_m_tiles(rows, E, kBlockM), "tasks capacity too small");
    if (rows == 0) return;

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const int32_t sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const auto* table = reinterpret_cast<const GroupedTaskItem*>(tasks.data_ptr<int32_t>());
    const auto* q = num_tasks.data_ptr<int32_t>();
    if (dtype == at::kHalf) {
        C10_CUDA_CHECK(launch_grouped_gemm_v3_gate_up_swiglu<half>(
            reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(w_gate.data_ptr<at::Half>()),
            reinterpret_cast<const half*>(w_up.data_ptr<at::Half>()),
            reinterpret_cast<half*>(out.data_ptr<at::Half>()),
            table, q, E, K, N, sm_count, blocks_per_sm, stream));
    } else {
        C10_CUDA_CHECK(launch_grouped_gemm_v3_gate_up_swiglu<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_gate.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            table, q, E, K, N, sm_count, blocks_per_sm, stream));
    }
}

enum class Schedule { Static, Tight, Persistent };

// vs v6: the M tile now indexes a descriptor (expert_id, row_start, valid_rows).
// Each logical (task, n_tile) selects W[expert_id,n_tile*BN:,k] and the
// corresponding packed X rows. The CUDA kernels own warp/lane mapping,
// shared-memory layout, cp.async waits and CTA barriers before stage reuse.
template <bool V2 = false>
void grouped_gemm(const Tensor& x, const Tensor& w, const Tensor& tasks,
                  const Tensor& num_tasks, const Tensor& out, Schedule schedule,
                  int64_t parameter = 0) {
    const auto device = x.device();
    check_tensor(x, "x", device, at::kHalf, 2, 16);
    check_tensor(w, "w", device, at::kHalf, 3, 16);
    check_tensor(tasks, "tasks", device, at::kInt, 2, alignof(GroupedTaskItem));
    check_tensor(num_tasks, "num_tasks", device, at::kInt, 1, alignof(int32_t));
    check_tensor(out, "out", device, at::kHalf, 2, 16);
    const auto rows = checked_rows(x.size(0));
    const auto upper = max_m_tiles(rows);
    TORCH_CHECK(x.size(1) == kHiddenK, "x must be [R,2048]");
    TORCH_CHECK(w.size(0) == kNumExperts && w.size(1) == kOutN && w.size(2) == kHiddenK,
                "w must be [60,1408,2048] (row-major transposed weights)");
    TORCH_CHECK(out.size(0) == rows && out.size(1) == kOutN, "out must be [R,1408]");
    TORCH_CHECK(tasks.size(1) == 4 && num_tasks.numel() == 1, "expected tasks[N,4] and num_tasks[1]");
    if (schedule == Schedule::Tight) {
        TORCH_CHECK(parameter >= (rows + kBlockM - 1) / kBlockM && parameter <= upper &&
                    parameter <= rows && parameter <= tasks.size(0), "invalid exact_q");
    } else {
        TORCH_CHECK(tasks.size(0) >= upper, "tasks capacity must cover max_m_tiles(R)");
    }
    if (schedule == Schedule::Persistent) {
        TORCH_CHECK(parameter > 0 && parameter <= std::numeric_limits<int32_t>::max(),
                    "blocks_per_sm must be a positive int32");
    }
    if (rows == 0) return;
    for (const auto* input : {&x, &w, &tasks, &num_tasks}) {
        const auto a = reinterpret_cast<uintptr_t>(input->data_ptr());
        const auto b = reinterpret_cast<uintptr_t>(out.data_ptr());
        TORCH_CHECK(a + input->nbytes() <= b || b + out.nbytes() <= a, "out overlaps an input");
    }
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto* X = reinterpret_cast<const half*>(x.data_ptr<at::Half>());
    const auto* W = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
    auto* Y = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const auto* table = reinterpret_cast<const GroupedTaskItem*>(tasks.data_ptr<int32_t>());
    const auto* q = num_tasks.data_ptr<int32_t>();
    switch (schedule) {
        case Schedule::Static:
            C10_CUDA_CHECK((V2 ? launch_grouped_gemm_v2_static : launch_grouped_gemm_static)(X, W, Y, table, q, rows, stream));
            break;
        case Schedule::Tight:
            C10_CUDA_CHECK((V2 ? launch_grouped_gemm_v2_tight : launch_grouped_gemm_tight)(
                X, W, Y, table, static_cast<int32_t>(parameter), stream));
            break;
        case Schedule::Persistent: {
            const int32_t sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
            C10_CUDA_CHECK((V2 ? launch_grouped_gemm_v2_persistent : launch_grouped_gemm_persistent)(
                X, W, Y, table, q, sm_count, static_cast<int32_t>(parameter), stream));
            break;
        }
    }
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Packed FP16 X[R,K] @ W[e,N,K].T -> out[R,N] in place. Counts must sum to R.";
    m.def("build_task_table", &build_task_table, py::arg("expert_counts"), py::arg("total_rows"),
          "Return (tasks[U,4], num_tasks[1], expert_offsets[E+1]). Q=-1 signals invalid counts.");
    m.def("grouped_gemm_static", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                    const Tensor& num_tasks, const Tensor& out) {
        grouped_gemm(x, w, tasks, num_tasks, out, Schedule::Static);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"));
    m.def("grouped_gemm_tight", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                   const Tensor& num_tasks, int64_t exact_q, const Tensor& out) {
        grouped_gemm(x, w, tasks, num_tasks, out, Schedule::Tight, exact_q);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("exact_q"),
       py::arg("out"), "Caller supplies the exact host value of num_tasks[0].");
    m.def("grouped_gemm_persistent", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                        const Tensor& num_tasks, const Tensor& out, int blocks_per_sm) {
        grouped_gemm(x, w, tasks, num_tasks, out, Schedule::Persistent, blocks_per_sm);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
       py::arg("blocks_per_sm") = 2);
    m.def("grouped_gemm_v2_static", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                    const Tensor& num_tasks, const Tensor& out) {
        grouped_gemm<true>(x, w, tasks, num_tasks, out, Schedule::Static);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"));
    m.def("grouped_gemm_v2_tight", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                   const Tensor& num_tasks, int64_t exact_q, const Tensor& out) {
        grouped_gemm<true>(x, w, tasks, num_tasks, out, Schedule::Tight, exact_q);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("exact_q"),
       py::arg("out"), "Caller supplies the exact host value of num_tasks[0].");
    m.def("grouped_gemm_v2_persistent", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                        const Tensor& num_tasks, const Tensor& out, int blocks_per_sm) {
        grouped_gemm<true>(x, w, tasks, num_tasks, out, Schedule::Persistent, blocks_per_sm);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
       py::arg("blocks_per_sm") = 2);
    m.def("build_task_table_generic", &build_task_table_generic,
          py::arg("expert_counts"), py::arg("total_rows"),
          "Arbitrary E in [1, 1024] zero-D2H GPU exclusive-scan table builder.");
    m.def("grouped_gemm_v3_persistent", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                           const Tensor& num_tasks, const Tensor& out, int blocks_per_sm) {
        grouped_gemm_v3_dispatch(x, w, tasks, num_tasks, out, 0, blocks_per_sm);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
       py::arg("blocks_per_sm") = 2);
    m.def("grouped_gemm_v3_small", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                      const Tensor& num_tasks, const Tensor& out, int blocks_per_sm) {
        grouped_gemm_v3_dispatch(x, w, tasks, num_tasks, out, 1, blocks_per_sm);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
       py::arg("blocks_per_sm") = 3);
    m.def("grouped_gemm_v3_auto", [](const Tensor& x, const Tensor& w, const Tensor& tasks,
                                     const Tensor& num_tasks, const Tensor& out, int blocks_per_sm) {
        grouped_gemm_v3_dispatch(x, w, tasks, num_tasks, out, 2, blocks_per_sm);
    }, py::arg("x"), py::arg("w"), py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
       py::arg("blocks_per_sm") = 2);
    m.def("grouped_gemm_v3_gate_up_swiglu", &grouped_gemm_v3_gate_up_swiglu,
          py::arg("x"), py::arg("w_gate"), py::arg("w_up"),
          py::arg("tasks"), py::arg("num_tasks"), py::arg("out"),
          py::arg("blocks_per_sm") = 3);
}

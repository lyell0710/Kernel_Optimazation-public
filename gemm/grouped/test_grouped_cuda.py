"""单 GPU MoE grouped GEMM 全量验错与 compute-sanitizer memcheck 入口。

sm_89 / sm_90。连续 FP16 X[R,2048]、W[60,1408,2048]、Y[R,1408]，
首地址及行跨度均按 16 B 对齐。counts[60] 为 CUDA int32，R 为 counts 之和。
FP32 参考禁用 TF32。验证成本主要来自参考 GEMM、全量读回归约与同步。

默认导入 moe_grouped_cuda，可用 GROUPED_GEMM_CUDA_MODULE 指定适配模块。
每个用例调用 build_task_table 建表，v1 和 v2 的三种调度共用该表，在当前流原地写出 Y_e = X_e @ W_e^T。

python3 test_grouped_cuda.py --mode full --seed 123
compute-sanitizer --tool memcheck --error-exitcode 21 python3 test_grouped_cuda.py --mode memcheck
memcheck 与 full 使用相同用例，外层工具补查非法读写及未对齐访问。
"""

import argparse
import importlib
import os
import sys

import torch


E, TOP_K, K, N = 60, 4, 2048, 1408
BM = 64
GUARD = 4096
L2_LIMIT, ROW_LIMIT = 0.002, 0.005
OK, INVALID, NUMERICAL, MEMORY = 0, 10, 20, 21
IMPLEMENTATIONS = ('static', 'tight', 'persistent', 'v2_static', 'v2_tight', 'v2_persistent')


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(INVALID, f'{self.prog}: {message}' + chr(10))


def cases(mode, seed):
    # vs v6: 同一 CTA 的尾块可能紧邻下一专家，混排可暴露跨专家覆盖。
    yield 'tile_edges', [0, 1, BM - 1, BM, BM + 1] + [0] * (E - 5)
    yield 'single_last', [0] * (E - 1) + [2 * BM + 1]
    yield 'all_one', [1] * E
    if mode == 'smoke':
        return

    # 契约仅固定分布名。balanced 轮转，hotspot 让首专家权重为其余的 20 倍，
    # concentrated 只激活前四位。每个 token 无放回选择四个专家。
    for tokens in (32, 512, 4096):
        rows = tokens * TOP_K
        balanced = [rows // E + int(i < rows % E) for i in range(E)]
        yield f'T{tokens}_balanced', balanced
        generator = torch.Generator().manual_seed(seed + tokens)
        weights = torch.ones(tokens, E)
        weights[:, 0] = 20
        ids = torch.multinomial(weights, TOP_K, replacement=False, generator=generator)
        yield f'T{tokens}_hotspot', torch.bincount(ids.flatten(), minlength=E).tolist()
        yield f'T{tokens}_concentrated', [tokens] * TOP_K + [0] * (E - TOP_K)


def reference(x, w, counts):
    # vs moe_permute / gemm_pipelined: X 已按专家打包，独立用 CPU 前缀和定位行，
    # 不复用被测任务表。每个描述符覆盖 [row_start, row_start + valid_rows)，
    # N 方向 v1 为 22 个 64 列块，v2 为 11 个 128 列块，K 方向累加 64 个 32 元素块。空专家不产生任务。
    ref = torch.empty((len(x), N), device=x.device, dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end].float(), w[expert].float().t(), out=ref[start:end])
            start = end
    return ref


def relative_l2(error_sq, ref_sq):
    # 零范数参考只接受精确零误差，避免 epsilon 掩盖小行的错误。
    if ref_sq == 0:
        return 0.0 if error_sq == 0 else float('inf')
    return (error_sq / ref_sq) ** 0.5


def verify(out, ref, counts, label):
    # 每行所有 N 列均参与归约，仅将逐行平方和及非有限值计数传回 CPU。
    finite = torch.isfinite(out) & torch.isfinite(ref)
    bad = (~finite).sum().item()
    if bad:
        print(f'{label} nonfinite={bad}', file=sys.stderr)
        return NUMERICAL
    error_sq = (out.float() - ref).square().sum(dim=1, dtype=torch.float64).cpu()
    ref_sq = ref.square().sum(dim=1, dtype=torch.float64).cpu()
    batch = relative_l2(error_sq.sum().item(), ref_sq.sum().item())
    worst_row, row_id = max((relative_l2(a, b), i) for i, (a, b) in
                            enumerate(zip(error_sq.tolist(), ref_sq.tolist())))
    worst_expert, expert_id = 0.0, -1
    start = 0
    for expert, count in enumerate(counts):
        if count:
            end = start + count
            ratio = relative_l2(error_sq[start:end].sum().item(), ref_sq[start:end].sum().item())
            if ratio >= worst_expert:
                worst_expert, expert_id = ratio, expert
            start = end
    passed = batch <= L2_LIMIT and worst_expert <= L2_LIMIT and worst_row <= ROW_LIMIT
    print(f'{label} batch={batch:.7g} expert[{expert_id}]={worst_expert:.7g} '
          f'row[{row_id}]={worst_row:.7g} pass={passed}', flush=True)
    return OK if passed else NUMERICAL


def run_kernel(module, name, x, w, counts, tasks, num_tasks, ref, label):
    # 4096 个 half 保持向量对齐。内部 NaN 捕获漏写，外部两种精确可表示的
    # magic 值捕获分配内越界，这类写入可能仍落在 sanitizer 认可的地址范围。
    storage = x.new_full((ref.numel() + 2 * GUARD,), float('nan'))
    front, back = storage[:GUARD], storage[-GUARD:]
    front.fill_(12344)
    back.fill_(-23456)
    out = storage[GUARD:-GUARD].view_as(ref)
    kernel = getattr(module, f'grouped_gemm_{name}')
    if name.endswith('tight'):
        exact_q = sum((count + BM - 1) // BM for count in counts)
        kernel(x, w, tasks, num_tasks, exact_q, out)
    elif name.endswith('persistent'):
        kernel(x, w, tasks, num_tasks, out, 2)
    else:
        kernel(x, w, tasks, num_tasks, out)
    torch.cuda.synchronize(x.device)
    before = (front != 12344).sum().item()
    after = (back != -23456).sum().item()
    if before or after:
        print(f'{label} damaged_guard front={before} back={after}', file=sys.stderr)
        return MEMORY
    return verify(out, ref, counts, label)


@torch.inference_mode()
def main():
    parser = Parser(description=__doc__)
    parser.add_argument('--mode', choices=('full', 'memcheck', 'smoke'), default='full')
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**64 - 1 - 4096:
        parser.error('seed outside supported range')
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    module_name = os.environ.get('GROUPED_GEMM_CUDA_MODULE', 'moe_grouped_cuda')
    try:
        module = importlib.import_module(module_name)
        getattr(module, 'build_task_table')
        for name in IMPLEMENTATIONS:
            getattr(module, f'grouped_gemm_{name}')
    except (ImportError, AttributeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    options = dict(device='cuda', dtype=torch.float16, generator=generator)
    w = torch.randn(E, N, K, **options)
    status = OK
    for case, counts in cases(args.mode, args.seed):
        x = torch.randn(sum(counts), K, **options)
        ref = reference(x, w, counts)
        label = f'seed={args.seed} {case} build_task_table'
        try:
            device_counts = torch.tensor(counts, device=x.device, dtype=torch.int32)
            tasks, num_tasks, _ = module.build_task_table(device_counts, x.size(0))
            for name in IMPLEMENTATIONS:
                label = f'seed={args.seed} {case} {name}'
                result = run_kernel(module, name, x, w, counts, tasks, num_tasks, ref, label)
                # 数值失败后继续查其余入口，确保守卫错误优先报告。
                status = max(status, result)
        except RuntimeError as exc:
            print(f'{label} {exc}', file=sys.stderr)
            if any(msg in str(exc).lower() for msg in ('illegal memory access', 'misaligned address')):
                return MEMORY
            return INVALID
    return status


if __name__ == '__main__':
    sys.exit(main())

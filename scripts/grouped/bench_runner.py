#!/usr/bin/env python3
"""Single-GPU variable-length expert GEMM, sm_89 / sm_90.
Contiguous 16-byte aligned FP16 X[R,2048], W[60,1408,2048] -> Y[R,1408],
FP32 accumulation. A isolates tail occupancy, B includes GPU scheduling,
C includes routing, padding, dispatch and synchronized host latency.
"""
import argparse
import csv
from datetime import datetime, timezone
import gc
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
E, TOP, K, N, BM = 60, 4, 2048, 1408, 64
FIELDS = ('run_id gpu_name sm_arch git_commit seed round tokens dist regime impl '
          'total_rows active_experts total_m_tiles_Q static_upper_U latency_ms '
          'tflops_effective rel_l2 max_row_l2 pass_gate').split()
REP = (512, 'hotspot', 123)


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def manifest():
    import triton
    props = torch.cuda.get_device_properties(0)
    actual = f'sm_{props.major}{props.minor}'
    if actual != opt.arch:
        raise ValueError(f'cuda:0 reports {actual}, requested {opt.arch}')
    now = datetime.now(timezone.utc).isoformat()
    data = dict(run_id=f'{actual}-{now}', timestamp=now, gpu_name=props.name,
                sm_arch=actual, mode=opt.mode, git_commit=command('git', 'rev-parse', 'HEAD'),
                routing=dict(balanced='uniform without replacement', hotspot='2 or 3 of experts 0..5 (60/40)',
                             concentrated='only experts 0..4'),
                driver=command('nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader').splitlines()[0],
                cuda=torch.version.cuda, nvcc=command('nvcc', '--version'),
                pytorch=torch.__version__, triton=triton.__version__)
    (OUT / 'env_manifest.json').write_text(json.dumps(data, indent=2))


def cpu_boundaries():
    # vs moe_permute / gemm_pipelined: scan ceil(count/64) separately from row offsets.
    rng = random.Random(42)
    for case in range(4096):
        rows = (128, 2048, 16384)[case % 3]
        counts = [0] * E
        remaining = rows
        for i in range(E - 1):
            count = min(remaining, rng.choice((0, 1, 63, 64, 65, 127, 128, 129)))
            counts[i] = count
            remaining -= count
        counts[-1] = remaining
        rng.shuffle(counts)
        offsets = list(itertools.accumulate(counts, initial=0))
        table = [(e, start, min(BM, offsets[e+1] - start), 0)
                 for e in range(E) for start in range(offsets[e], offsets[e+1], BM)]
        cursor = 0
        for e, start, valid, pad in table:
            if start != cursor or not 1 <= valid <= BM or start + valid > offsets[e+1] or pad:
                raise SystemExit(21)
            cursor += valid
        if cursor != rows or len(table) > (rows + 63)//64 + E - 1:
            raise SystemExit(21)
    print('4096 CPU boundary cases passed')


def extension():
    sys.path.insert(0, str(OUT / 'build'))
    if opt.phase == 'build':
        setup = ROOT / 'gemm' / 'grouped' / 'setup_grouped.py'
        if setup.is_file():
            subprocess.run([sys.executable, setup.name, 'build_ext', '--build-lib', str(OUT/'build'),
                            '--build-temp', str(OUT/'build'/'obj')], cwd=setup.parent, check=True)
    else:
        sys.path.insert(0, str(Path((OUT/'extension.path').read_text()).parent))
    if opt.phase != 'build' or setup.is_file():
        module = importlib.import_module('moe_grouped_cuda')
    else:
        from torch.utils.cpp_extension import load
        headers = list(ROOT.rglob('grouped_gemm_contract.h'))
        if len(headers) != 1:
            raise ValueError(f'expected one grouped_gemm_contract.h, found {headers}')
        sources = [p for p in ROOT.rglob('*grouped*') if p.suffix in ('.cu', '.cpp')]
        for folder in {p.parent for p in sources}:
            sources.extend(p for p in folder.glob('*.cpp') if p not in sources and 'PYBIND11_MODULE' in p.read_text())
        sources = sorted(str(p) for p in sources if not re.search(r'\bmain\s*\(', p.read_text()))
        module = load('moe_grouped_cuda', sources, extra_include_paths=[str(headers[0].parent)],
                      extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v'], verbose=True)
    if opt.phase == 'build':
        (OUT/'extension.path').write_text(module.__file__)
    return module


def bind_cuda(fn, variant):
    def project(x, w, counts, table, out, exact_q):
        tasks, num_tasks, _ = table
        if variant == 'tight':
            fn(x, w, tasks, num_tasks, exact_q, out)
        elif variant == 'persistent':
            fn(x, w, tasks, num_tasks, out, 2)
        else:
            fn(x, w, tasks, num_tasks, out)
        return out
    return project


def bind_triton(fn, seed=None):
    def project(x, w, counts, table, out, exact_q):
        tasks, num_tasks, _ = table
        if seed is None:
            return fn(x, w, tasks, num_tasks, out)
        return fn(x, w, tasks, num_tasks, out, seed=seed)
    return project


def backends(cuda):
    sys.path.insert(0, str(ROOT.parent / 'triton-kernels' / 'src'))
    from grouped_gemm import triton_grouped_gemm_matched, triton_grouped_gemm_tuned
    kernels = {}
    for variant in ('static', 'tight', 'persistent'):
        fn = getattr(cuda, f'grouped_gemm_{variant}')
        kernels['cuda_'+variant] = bind_cuda(fn, variant)
        v2 = getattr(cuda, f'grouped_gemm_v2_{variant}', None)
        if callable(v2):
            kernels['cuda_v2_' + variant] = bind_cuda(v2, variant)
    return cuda.build_task_table, kernels, triton_grouped_gemm_matched, triton_grouped_gemm_tuned


def route(x, logits):
    ids = logits.topk(TOP, dim=1).indices.flatten()
    order = ids.argsort(stable=True)
    counts = torch.zeros(E, device='cuda', dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    return x[order // TOP], counts, order


def unpack(y, order):
    return torch.empty_like(y).index_copy_(0, order, y)


def check(y, ref):
    if y.shape != ref.shape or y.dtype != torch.float16 or y.data_ptr() % 16 or not y.is_contiguous():
        raise SystemExit(21)
    diff = (y.float() - ref).norm(dim=1)
    scale = ref.norm(dim=1).clamp_min(1e-20)
    rel, worst = (diff.norm()/scale.norm()).item(), (diff/scale).max().item()
    if not (rel <= .002 and worst <= .005):
        print('numerical failure', rel, worst)
        raise SystemExit(20)
    return rel, worst


def inputs_for(cell):
    from grouped_gemm.workload_gen import generate_routes
    tokens, dist, seed = cell
    torch.manual_seed(seed)
    x = torch.randn(tokens, K, device='cuda', dtype=torch.half)
    w = torch.randn(E, N, K, device='cuda', dtype=torch.half)
    ids = torch.tensor(generate_routes(tokens, dist, seed), device='cuda')
    logits = torch.zeros(tokens, E, device='cuda')
    scores = torch.arange(TOP, 0, -1, device='cuda', dtype=logits.dtype)
    logits.scatter_(1, ids, scores.expand_as(ids))
    return x, w, logits


def calibrate(tokens, dist, builder, tuned):
    x, w, logits = inputs_for((tokens, dist, 42))
    packed, counts, _ = route(x, logits)
    table = builder(counts, packed.shape[0])
    out = packed.new_empty((packed.shape[0], N))
    project = bind_triton(tuned, seed=42)
    project(packed, w, counts, table, out, table[1].item())
    torch.cuda.synchronize()
    del x, w, logits, packed, counts, table, out, project
    torch.cuda.empty_cache()


def prepare(cell, builder, cuda_kernels, matched, tuned):
    from grouped_gemm.ref_and_baselines import (grouped_gemm_fp32_ref, grouped_gemm_torch_mm,
                                                grouped_gemm_torch_bmm_padded)
    tokens, dist, seed = cell
    x, w, logits = inputs_for(cell)
    packed, counts, order = route(x, logits)
    sizes = counts.tolist()
    rows = tokens * TOP
    upper = (rows + BM - 1)//BM + E - 1
    table = builder(counts, rows)
    tasks, q, offsets = table
    expected = []
    boundaries = list(itertools.accumulate(sizes, initial=0))
    start = 0
    for e, size in enumerate(sizes):
        expected.extend([e, start+i, min(BM, size-i), 0] for i in range(0, size, BM))
        start += size
    if (tasks.dtype != torch.int32 or not tasks.is_cuda or not tasks.is_contiguous()
            or tasks.data_ptr() % 16 or tasks.ndim != 2 or tasks.size(1) != 4
            or not q.is_cuda or q.dtype != torch.int32 or q.numel() != 1
            or tasks.shape != (upper, 4) or offsets.tolist() != boundaries
            or q.item() != len(expected) or len(expected) > upper
            or tasks[:len(expected)].tolist() != expected):
        raise SystemExit(21)
    exact_q = len(expected)
    kernels = dict(cuda_kernels)
    kernels['triton_matched'] = bind_triton(matched)
    kernels['triton_tuned'] = bind_triton(tuned, seed)
    outputs = {name: packed.new_empty((rows, N)) for name in kernels}
    ref = grouped_gemm_fp32_ref(packed, w, boundaries)
    original = unpack(ref, order)
    # pid_m -> tasks[pid_m] -> expert, packed row range. pid_n spans 22 columns
    # of tiles. Device kernels own lane mapping, shared-memory swizzle, cp.async
    # staging and barriers. B never reads Q on the host in the runner.
    def native_mm(inputs, hist):
        offs = torch.cumsum(hist, 0, dtype=torch.int32)
        return torch._grouped_mm(inputs, w.transpose(1, 2), offs=offs)

    def e2e(name):
        inputs, hist, permutation = route(x, logits)
        if name == 'torch_grouped_mm':
            result = native_mm(inputs, hist)
        elif name in ('torch.mm', 'torch.bmm'):
            baseline = grouped_gemm_torch_mm if name == 'torch.mm' else grouped_gemm_torch_bmm_padded
            result = baseline(inputs, w, list(itertools.accumulate(hist.tolist(), initial=0)))
        else:
            result = kernels[name](inputs, w, hist, builder(hist, rows), outputs[name], exact_q)
        return unpack(result, permutation)
    operations = {}
    for name, kernel in kernels.items():
        operations['A', name] = lambda fn=kernel, out=outputs[name]: fn(packed, w, counts, table, out, exact_q)
        operations['B', name] = lambda fn=kernel, out=outputs[name]: fn(
            packed, w, counts, builder(counts, rows), out, exact_q)
    for name in [*kernels, 'torch.mm', 'torch.bmm']:
        operations['C', name] = lambda impl=name: e2e(impl)
    if callable(getattr(torch, '_grouped_mm', None)):
        operations['B', 'torch_grouped_mm'] = lambda: native_mm(packed, counts)
        operations['C', 'torch_grouped_mm'] = lambda: e2e('torch_grouped_mm')
    metadata = [rows, sum(s > 0 for s in sizes), len(expected), upper]
    return operations, ref, original, metadata, outputs


def timed_average(regime, operation, repeat):
    if regime == 'C':
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeat):
            operation()
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000 / repeat
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeat):
        operation()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / repeat


def measure(regime, operation):
    if opt.mode == 'smoke':
        return timed_average(regime, operation, 1)
    est_ms = timed_average(regime, operation, 3)
    repeat = max(20, min(400, int(15.0 / max(est_ms, 0.01))))
    return timed_average(regime, operation, repeat)


def checkpoint(records):
    # Publish only complete rounds. TERM during serialization leaves the last snapshot intact.
    with (OUT/'round.tmp').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(records)
        file.flush()
        os.fsync(file.fileno())
    os.replace(OUT/'round.tmp', OUT/'results.csv.tmp')


def run_gpu(cuda):
    builder, kernels, matched, tuned = backends(cuda)
    env = json.loads((OUT/'env_manifest.json').read_text())
    prefix = [env[key] for key in FIELDS[:4]]
    cells = itertools.product((32, 512, 4096), ('balanced', 'hotspot', 'concentrated'), (123, 456, 789))
    if opt.mode == 'smoke' or opt.phase == 'profile':
        cells = [REP]
    elif opt.phase == 'memcheck':
        # Cover sparse/empty experts, short tails, hotspot skew, and concentrated tiles
        # without exhausting compute-sanitizer's allocation quarantine on 24 GB GPUs.
        cells = [
            (32, 'balanced', 123),
            (32, 'concentrated', 123),
            (512, 'hotspot', 123),
            (512, 'concentrated', 123),
        ]
    records = []
    unstable = False
    calibrated = set()
    for cell in cells:
        print(opt.phase, cell, flush=True)
        if opt.phase != 'profile' and cell[:2] not in calibrated:
            calibrate(*cell[:2], builder, tuned)
            calibrated.add(cell[:2])
        operations, ref, original, metadata, outputs = prepare(cell, builder, kernels, matched, tuned)
        if opt.phase == 'profile':
            operation = operations['B', 'cuda_persistent']
            operation()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            operation()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        errors = {}
        for key, operation in operations.items():
            print('checking', key)
            if key[1] in outputs:
                outputs[key[1]].fill_(float('nan'))
            errors[key] = check(operation(), original if key[0] == 'C' else ref)
        if opt.phase != 'benchmark':
            del operations, ref, original, outputs, errors
            gc.collect()
            torch.cuda.empty_cache()
            continue
        tokens, dist, seed = cell
        order = list(operations)
        rng = random.Random(seed)
        samples = {key: [] for key in order}
        for operation in operations.values():
            for _ in range(3 if opt.mode == 'smoke' else 8):
                operation()
        torch.cuda.synchronize()
        for r in range(1, 6):
            rng.shuffle(order)
            for key in order:
                ms = measure(key[0], operations[key])
                if not math.isfinite(ms) or ms <= 0:
                    raise SystemExit(30)
                throughput = 2 * metadata[0] * K * N / (ms * 1e9)
                row = [*prefix, seed, r, tokens, dist, *key, *metadata, ms, throughput, *errors[key], '']
                samples[key].append(row)
                records.append(row)
            if r == 5:
                for key, group in samples.items():
                    times = [row[14] for row in group]
                    cv = 100 * statistics.stdev(times) / statistics.mean(times)
                    passed = cv <= 5.0
                    unstable |= not passed
                    print(cell, key, 'CV %', cv)
                    for row in group:
                        row[-1] = bool(passed)
            checkpoint(records)
        del operations, ref, original, outputs, errors, samples
        gc.collect()
        torch.cuda.empty_cache()
    if unstable:
        raise SystemExit(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', choices=('sm_89', 'sm_90'), required=True)
    parser.add_argument('--mode', choices=('full', 'smoke'), required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('phase', choices=('manifest', 'build', 'cpu', 'verify', 'memcheck', 'benchmark', 'profile'))
    opt = parser.parse_args()
    OUT = opt.out_dir
    try:
        if opt.phase == 'cpu':
            cpu_boundaries()
        else:
            import torch
            if opt.phase == 'manifest':
                manifest()
            elif opt.phase == 'build':
                extension()
            else:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
                with torch.inference_mode(), torch.cuda.stream(torch.cuda.default_stream(0)):
                    run_gpu(extension())
    except (ValueError, ImportError, TypeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(10)

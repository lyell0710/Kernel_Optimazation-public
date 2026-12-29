#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python3 - "$@" <<'PY'
import argparse
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

started = time.monotonic()
parser = argparse.ArgumentParser(prog='run_hopper_v8.sh')
parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke',
                    help='smoke runs 4096 only, full runs 2048/4096/8192')
parser.add_argument('--max-hours', type=float, default=6, help='total wall time, at most 6 hours')
try:
    args = parser.parse_args()
except SystemExit as exc:
    sys.exit(10 if exc.code else 0)
if not 0 < args.max_hours <= 6:
    sys.exit(10)
deadline = started + args.max_hours * 3600
sizes = [4096] if args.mode == 'smoke' else [2048, 4096, 8192]
targets = ['gemm_v8a_wgmma_largeN', 'gemm_v8b_tma_ws', 'gemm_v8c_swizzle', 'gemm_v8d_128x256_4s', 'gemm_v8e_tmastore']
header = ('run_id,gpu_name,sm_arch,cuda_ver,driver_ver,git_sha,impl,stage,tile_bmbnbk,'
          'stages,wgmma_shape,m,n,k,round,latency_ms,tflops,pct_of_live_cublas,'
          'rel_l2,max_row_l2,max_abs_over_refmax,cv_pct,gate_status,correctness_pass').split(',')
root = Path.cwd()
out = Path(tempfile.mkdtemp(prefix=datetime.datetime.utcnow().strftime('hopper_v8_%Y%m%dT%H%M%SZ_'), dir=str(Path.cwd())))
build = out / 'build'
manifest = dict(vars(args), sizes=sizes, rounds=5, state='running', steps=[], profiles={}, results=[])
rows = []
print(out, flush=True)


def checkpoint():
    manifest['elapsed_seconds'] = time.monotonic() - started
    for name in ('results.csv', 'env_manifest.json'):
        tmp = out / (name + '.tmp')
        with tmp.open('w', newline='') as stream:
            if name.endswith('.csv'):
                writer = csv.DictWriter(stream, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(out / name)


class Stop(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def interrupt(signum, frame):
    if signum == signal.SIGALRM:
        raise Stop(35, 'H100 wall-clock budget exhausted')
    raise Stop(128 + signum, 'Interrupted by signal %d' % signum)


def run(label, command, optional=False, cwd=root):
    log = out / (label + '.log')
    step = dict(label=label, log=log.name, status='running')
    manifest['steps'].append(step)
    print(label, flush=True)
    with log.open('wb') as stream:
        try:
            proc = subprocess.Popen(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except FileNotFoundError:
            step['status'] = 127
        else:
            try:
                step['status'] = proc.wait()
            except Stop:
                # Include nvcc children, profiler wrappers and the GPU workload.
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    if sig == signal.SIGTERM:
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                proc.wait()
                step['status'] = 'interrupted'
                raise
    rc = step['status']
    if rc and not optional:
        raise Stop(rc if rc > 0 else 128 - rc, f'{label} failed, see {log}')
    return rc, log.read_text(errors='replace')


# Query CUDA ordinal zero in a supervised process so CUDA_VISIBLE_DEVICES and
# CUDA_DEVICE_ORDER match the benchmark, even on mixed GPU hosts.
device_query = '''
import ctypes as ct
import json
cuda = ct.CDLL('libcuda.so.1')
def check(rc):
    if rc:
        raise RuntimeError('CUDA driver error %d' % rc)
check(cuda.cuInit(0))
dev, major, minor, driver = [ct.c_int() for _ in range(4)]
name = ct.create_string_buffer(256)
check(cuda.cuDeviceGet(ct.byref(dev), 0))
check(cuda.cuDeviceGetName(name, len(name), dev))
check(cuda.cuDeviceComputeCapability(ct.byref(major), ct.byref(minor), dev))
check(cuda.cuDriverGetVersion(ct.byref(driver)))
print(json.dumps(dict(name=name.value.decode(), sm=major.value*10+minor.value, driver_api=driver.value)))
'''


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value) or value < 0:
        raise Stop(20, f'Invalid {key} in {row["impl"]}')
    return value


def collect(path, target, size, status):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != header:
            raise Stop(20, f'CSV schema mismatch in {path}')
        data = list(reader)
    groups = [{}, {}]
    for row in data:
        if None in row or None in row.values() or any(int(row[k]) != size for k in ('m','n','k')):
            raise Stop(20, f'Malformed row or wrong shape in {path}')
        group = groups[int(not row['impl'].lower().startswith('cublas'))]
        round_id = int(row['round'])
        if round_id in group:
            raise Stop(20, f'Duplicate round in {path}')
        group[round_id] = row
    baseline, candidate = groups
    if set(baseline) != set(range(1, 6)) or baseline.keys() != candidate.keys() or len({r['run_id'] for r in data}) != 1:
        raise Stop(20, f'Expected five paired live cuBLAS and kernel rounds in {path}')
    means = []
    issues = {status} if status else set()
    for group in groups:
        timings = []
        for row in group.values():
            latency = number(row, 'latency_ms')
            rate = number(row, 'tflops')
            if min(latency, rate) <= 0:
                raise Stop(20, 'Non-positive timing or throughput')
            if rate > 989.4:
                issues.add(22)
            if row['correctness_pass'].lower() not in ('1','true','pass') or any(
                number(row, key) > limit for key, limit in
                [('rel_l2', .002), ('max_row_l2', .005), ('max_abs_over_refmax', .015)]):
                issues.add(20)
            timings.append(latency)
        cv = 100 * statistics.pstdev(timings) / statistics.mean(timings)
        if cv > 3:
            issues.add(30)
        for row in group.values():
            row['cv_pct'] = f'{cv:.6f}'
        means.append(2 * size**3 / (statistics.mean(timings) * 1e9))
    pct = 100 * means[1] / means[0]
    gate = 'N/A'
    if size == 4096:
        gate = 'BELOW_GATE1'
        for threshold, label in [(35.9,'PASS_GATE1_BEAT_V6_35P9'), (53.4,'PASS_GATE2_CUTLASS_53P4'),
                                 (70,'PASS_STRETCH_70PCT')]:
            if pct >= threshold:
                gate = label
    if issues:
        gate = 'INVALID'
    for rid, row in candidate.items():
        ref = baseline[rid]
        ref.update(pct_of_live_cublas='100', gate_status='BASELINE')
        row.update(pct_of_live_cublas='%.6f' % (100 * float(row['tflops']) / float(ref['tflops'])),
                   gate_status=gate)
        rows.extend([ref, row])
    result = dict(target=target, size=size, mean_tflops=means[1], live_cublas=means[0],
                  pct_of_live_cublas=pct, gate=gate, issues=sorted(issues))
    manifest['results'].append(result)
    print(result, flush=True)
    checkpoint()
    return issues


def benchmark(target, size, csv_path):
    # Each executable runs its own cuBLAS reference before the kernel, checks
    # every output by default and emits both implementations in the same CSV.
    return [str(build / target), '--size', str(size), '--rounds', '5', '--csv', str(csv_path)]


def profile(target, fallback):
    info = manifest['profiles'][target] = {}
    rc, sass = run(target + '_sass', ['cuobjdump', '--dump-sass', build / target], True)
    if not rc:
        ops = re.findall(r'/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Za-z0-9_.]*)', sass)
        counts = {key: sum(op.startswith(prefixes) for op in ops) for key, prefixes in
                  [('WGMMA', ('HGMMA','WGMMA')), ('UTMA', ('UTMA',)), ('LDGSTS', ('LDGSTS',)),
                   ('STL', ('STL',)), ('LDL', ('LDL',))]}
        info.update(counts, large_n=any(re.search(r'^[HW]GMMA\.64x(?:128|256)x16\b', op, re.I) for op in ops),
                    tma_load=any(op.startswith('UTMALDG') for op in ops),
                    tma_store=any(op.startswith('UTMASTG') for op in ops))
    else:
        info['sass'] = 'unavailable'
    if not fallback:
        rc, report = run(target + '_ncu', ['ncu', '--set', 'basic', '--launch-count', '1',
                          '--kernel-name', 'regex:.*(gemm|kernel).*', *benchmark(target, 4096, out / (target+'_ncu.csv'))], True)
        fallback = bool(rc or 'ERR_NVGPUCTRPERM' in report or 'No kernels were profiled' in report)
    if fallback:
        manifest['profiler_marker'] = 40
        rc, _ = run(target + '_nsys', ['nsys', 'profile', '--trace=cuda,nvtx', '-o', out / target,
                    *benchmark(target, 4096, out / (target+'_nsys.csv'))], True)
        info['profiler'] = 'nsys' if not rc else 'failed'
    else:
        info['profiler'] = 'ncu'
    print(target, info, flush=True)
    checkpoint()
    return fallback


def main():
    rc, raw = run('device', [sys.executable, '-c', device_query], True)
    if rc:
        raise Stop(12, 'Unable to access CUDA device 0; requires H100 sm_90. See device.log')
    gpu = manifest['gpu'] = json.loads(raw)
    if gpu['sm'] != 90 or not re.search(r'\bH100\b', gpu['name']):
        raise Stop(12, f"Requires H100 sm_90, got {gpu['name']} sm_{gpu['sm']}")
    git_rc, sha = run('git', ['git', 'rev-parse', 'HEAD'], True)
    manifest['git_sha'] = sha.strip() if not git_rc else 'unknown'
    _, version = run('nvcc', ['nvcc', '--version'])
    manifest['nvcc'] = version.strip()
    fallback = False  # The first ncu invocation checks counter permissions.
    checkpoint()
    run('configure', ['cmake', '-S', Path.cwd(), '-B', build, '-DCMAKE_BUILD_TYPE=Release'])
    manifest['ptxas'] = {}
    for target in targets:
        _, log = run(target + '_build', ['cmake', '--build', build, '--target', target, '--config', 'Release'])
        spills = re.findall(r'(\d+) bytes spill stores,\s*(\d+) bytes spill loads', log)
        manifest['ptxas'][target] = [dict(store_bytes=int(s), load_bytes=int(l)) for s,l in spills] or None
        print(target, 'ptxas spill bytes', manifest['ptxas'][target], flush=True)
    issues = set()
    for size in sizes:
        for target in targets:
            label = f'{target}_{size}'
            path = out / (label + '.raw.csv')
            rc, _ = run(label, benchmark(target, size, path), True, out)
            if rc and rc not in (20, 22, 30):
                raise Stop(rc if rc > 0 else 128 - rc, f'{label} failed, see {label}.log')
            if rc:
                issues.add(rc)
            if path.exists():
                issues.update(collect(path, target, size, rc))
            elif not rc:
                raise Stop(20, f'Missing {path}')
    for target in targets:
        fallback = profile(target, fallback)
    return min(issues, default=0)


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
    signal.signal(sig, interrupt)
try:
    signal.setitimer(signal.ITIMER_REAL, max(1e-6, deadline - time.monotonic()))
    code = main()
except Stop as exc:
    code = exc.code
    manifest['error'] = str(exc)
except (OSError, ValueError, csv.Error, KeyError) as exc:
    code = 20
    manifest['error'] = str(exc)
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
manifest.update(exit_code=code, state='finished' if not code else 'stopped')
checkpoint()
if 'error' in manifest:
    print(manifest['error'], file=sys.stderr)
sys.exit(code)
PY

#!/usr/bin/env bash
# Single-GPU MoE collection on sm_89 / sm_90. FP16 X[R,2048], W[60,1408,2048]
# -> FP16 Y[R,1408], 16-byte aligned, FP32 accumulation. Measure launch and tail costs.
# vs v6: the runner maps each M tile through a GPU expert table before GEMM.
set -euo pipefail
invalid() {
    echo 'Usage: run_oneshot.sh --arch sm_89|sm_90 --out-dir DIR [--mode full|smoke] [--max-hours 7]' >&2
    exit 10
}
arch='' mode=full out='' hours=7
while (( $# )); do
    (( $# >= 2 )) || invalid
    case "$1" in
        --arch) arch=$2 ;;
        --mode) mode=$2 ;;
        --out-dir) out=$2 ;;
        --max-hours) hours=$2 ;;
        *) invalid ;;
    esac
    shift 2
done
[[ $arch == sm_89 || $arch == sm_90 ]] || invalid
[[ $mode == full || $mode == smoke ]] || invalid
[[ -n $out && $hours =~ ^[0-9]+([.][0-9]+)?$ ]] || invalid
seconds=$(awk -v h="$hours" -v a="$arch" 'BEGIN {
    if (a == "sm_90" && h > 7) h=7
    if (h*3600 < 1) exit 10
    print int(h*3600)
}') || invalid
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd -P)
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
# Exclusive run directory prevents stale profiler reports or CSV rows entering a bundle.
[[ -z $(ls -A -- "$out") ]] || invalid
mkdir "$out/build"
export TORCH_EXTENSIONS_DIR="$out/build"
export TORCH_CUDA_ARCH_LIST="${arch:3:1}.${arch:4:1}"
runner=(python3 -u scripts/grouped/bench_runner.py --arch "$arch" --mode "$mode" --out-dir "$out")
SECONDS=0
stage=init
finish() {
    local status=$?
    trap - EXIT
    cd "$out"
    if [[ -s results.csv.tmp ]]; then
        mv results.csv.tmp results.csv
    fi
    printf '{"stage":"%s","exit_code":%d,"elapsed_s":%d}\n' "$stage" "$status" "$SECONDS" > status.json
    tar --exclude=build --exclude=round.tmp -czf bundle.tar.gz -- *
    tar -tzf bundle.tar.gz >/dev/null
    sha256sum bundle.tar.gz > bundle.sha256
    sha256sum -c bundle.sha256
    exit "$status"
}
trap finish EXIT
# Bound entire process groups, including compiler and sanitizer descendants. Each completed
# timing round has already been flushed before TERM. Reserve KILL for stuck CUDA calls.
run_stage() {
    stage=$1
    shift
    local remaining=$((seconds - SECONDS))
    (( remaining > 0 )) || exit 124
    timeout --kill-after=15s "${remaining}s" "$@" >"$out/$stage.log" 2>&1
}
run_stage manifest "${runner[@]}" manifest
run_stage build "${runner[@]}" build
run_stage cpu "${runner[@]}" cpu
run_stage verify "${runner[@]}" verify
run_stage memcheck compute-sanitizer --tool memcheck --error-exitcode 21 "${runner[@]}" memcheck
bench_status=0
run_stage benchmark "${runner[@]}" benchmark || bench_status=$?
case $bench_status in 0|30) ;; *) exit "$bench_status" ;; esac
probe=0
run_stage probe bash scripts/probe_ncu_permission.sh || probe=$?
printf '{"probe_exit":%d,"degraded_code":0}\n' "$probe" > "$out/profiling.json"
if (( probe == 0 )); then
    run_stage ncu ncu --set full --target-processes all --profile-from-start off \
        --export "$out/representative" "${runner[@]}" profile || probe=$?
    if [[ $probe != 0 ]] && grep -q ERR_NVGPUCTRPERM "$out/ncu.log"; then probe=2; fi
fi
if (( probe != 0 )); then
    # Counter denial is nonfatal. Record each fallback independently even on a minimal image.
    degraded=0
    if (( probe == 2 )); then degraded=40; fi
    printf '{"probe_or_ncu_exit":%d,"degraded_code":%d}\n' "$probe" "$degraded" > "$out/profiling.json"
    trace=0 sass=0 resources=0
    run_stage nsys nsys profile --trace=cuda,nvtx --output="$out/representative" "${runner[@]}" profile || trace=$?
    binary=$(cat "$out/extension.path")
    run_stage sass cuobjdump --dump-sass "$binary" || sass=$?
    run_stage resources cuobjdump --dump-resource-usage "$binary" || resources=$?
    grep -Ei 'HMMA|HGMMA|LDSM|LDGSTS|LDL|STL|REG:|spill|registers'         "$out/"{sass,resources,build}.log > "$out/instructions.txt" || true
    printf 'nsys=%d sass=%d resources=%d\n' "$trace" "$sass" "$resources" > "$out/fallback.status"
fi
stage=complete
exit "$bench_status"

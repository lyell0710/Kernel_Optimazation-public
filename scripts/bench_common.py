"""三个 LLM 融合算子(fused-norm / rope / activation)共用的 bench 工装。

抽出来的理由不是省代码行数,而是保证三个算子的数字可以横向比较:
计时口径(warmup 轮数、event 包段方式、是否同步)一旦各写各的,
「rope 比 fused-norm 更贴带宽」这类跨算子结论就不成立了。

同理,手写 CUDA / PyTorch eager / torch.compile / Triton 四类臂也全部
走下面同一个 timeit —— 本仓早期「vs 别人」的数字是跨 harness 对比,
只能标注「推断级」;单一 harness 是把它升级为实测级的前提。
"""
import datetime
import os
import pathlib
import subprocess
import sys

import torch

# 硬件常量可用环境变量覆盖,默认保持 4090 口径(Ada 侧复现不受影响);
# 换机时必须覆盖这两项:PEAK_GBPS 错则 pct_peak 列全错,CUDA_ARCH 错则编出
# 别代的码(靠驱动 JIT 才能跑,时延不可比 —— 本仓 Hopper 一轮踩过)。
PEAK_GBPS = float(os.environ.get("PEAK_GBPS", "1008.0"))
CUDA_ARCH = os.environ.get("CUDA_ARCH", "sm_89")


def build_ext(name, here, sources, include=None):
    """JIT 编译 torch 扩展。

    踩坑:构建被中断会在 ~/.cache/torch_extensions/<pyver_cuver>/<name>/ 下
    残留 lock 文件,之后每次 load() 都无限等锁(现象是卡住且没有编译进程)。
    这里主动清理陈旧 lock —— 只清本扩展自己的,不动别人的。
    """
    from torch.utils.cpp_extension import load, _get_build_directory
    try:
        lock = pathlib.Path(_get_build_directory(name, False)) / "lock"
        if lock.exists():
            lock.unlink()
    except Exception:
        pass
    return load(name=name,
                sources=[str(pathlib.Path(here) / "src" / f) for f in sources],
                extra_include_paths=[str(pathlib.Path(here) / "include")]
                                     + list(include or []),
                # 不开 --use_fast_math:这几个算子都是访存主导,快速数学
                # 没有性能价值,却会让超越函数的舍入偏离 PyTorch,给「与 eager
                # 的数值差异」引入无法归因的来源。与本仓其他子项目的 -O3 一致。
                # 架构用 CUDA_ARCH 覆盖(默认 sm_89 = 4090 口径)。换代硬件必须显式
                # 指定:不设时编出来的码在目标卡上只能靠驱动 JIT,时延不可比。
                extra_cuda_cflags=["-O3", f"-arch={CUDA_ARCH}"],
                verbose=False)


def timeit(fn, iters, warmup=10):
    """CUDA-event 计时:一对 event 包住整段循环,再除以次数。

    为什么不逐次记 event:每对 event 有 ~1us 记录开销,而本组算子最快形状
    只有几微秒,逐次计时会让开销成为被测量本身。整段包住则被 iters 摊薄。
    warmup 驱走冷时钟与 JIT/懒初始化(triton-kernels#EXP-T02（流水线 GEMM）的 JIT 伪影教训:
    新 Triton config 首跑必须预热,否则测到的是编译时间)。
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def provenance(here, cmd):
    """CORE 铁律 4:文本结果文件首行写清环境/代码版本/命令/硬件。

    driver 取 nvidia-smi 的真实内核驱动版本,不是 cudaDriverGetVersion
    (后者是 CUDA driver-API 版本,本仓 raw 曾因此误填,勘误在各
     project-proof/data/manifest.txt)。
    """
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    try:
        drv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).splitlines()[0].strip()
    except Exception:
        drv = "unknown"
    # 跨代溯源要求把「哪一代硬件 + 编了哪个架构」写进文件本身,不能只靠路径推断:
    # L2 容量区分两代卡(4090=72MB / H100=50MB),arch 区分码是原生还是驱动 JIT 的。
    cc = torch.cuda.get_device_capability(0)
    l2 = torch.cuda.get_device_properties(0).L2_cache_size / 1024 / 1024
    envl = os.environ.get("BENCH_ENV", f"venv:{sys.prefix}")
    return (f'# provenance: env={envl} sha={sha} cmd="{cmd}" date={ts} '
            f'gpu="{torch.cuda.get_device_name(0)}" cc={cc[0]}.{cc[1]} '
            f'L2={l2:.1f}MB driver={drv} cuda={torch.version.cuda} '
            f'torch={torch.__version__} arch={CUDA_ARCH}')


def open_csv(default_path, here, cmd, header):
    """按 BENCH_OUT 落盘(CORE 铁律 5:只写 UTC 前缀新文件,永不覆盖历史)。"""
    out_path = os.environ.get("BENCH_OUT", default_path)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    f = open(out_path, "w")
    f.write(provenance(here, cmd) + "\n")
    f.write(header + "\n")
    return f, out_path


def load_triton(module_attr):
    """按需 import 姊妹仓 triton-kernels 的实现(单一事实源:不复制一份)。

    找不到时静默返回 None,本 bench 仍可独立运行 —— Triton 臂是可选的
    对照,不是依赖。
    """
    src = os.environ.get("TRITON_KERNELS_SRC", "/root/projects/triton-kernels/src")
    try:
        if src not in sys.path:
            sys.path.insert(0, src)
        mod = __import__("llm_fused")
        return getattr(mod, module_attr)
    except Exception:
        return None


def rel_err(out, ref):
    """相对误差:分母用参考输出的全局 absmax,而不是逐元素。

    逐元素相对误差在近零元素上会无意义地爆炸(与 gemm/src/main.cu 同一处理)。
    """
    denom = ref.abs().max().float().clamp_min(1e-30)
    return ((out.float() - ref.float()).abs().max() / denom).item()

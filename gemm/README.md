# CUDA Tensor Core GEMM 版本梯(fp16 in / fp32 acc,4096³)

我要解决的问题是：在 fp16 输入、fp32 累加下，手写 Tensor Core GEMM 从 naive 一路改到能追多近真 cuBLAS（`cublasGemmEx`，调用点验真）。

我怎么证明：六级版本每级只动一处，都在 4096³ 同一形状上测多轮均值，并用 SASS 把每一级的增量归因到具体改动。完整记录见 EXP-K02（v0→v4）与 EXP-K11（v5/v6 与 codegen 归因）。

边界在哪：现行口径是相对真 cuBLAS 的百分比，不是「超过/追平」；而且这个数字对工具链敏感，引用一律要带工具链与归因限定——本文末尾的措辞表把这些说法逐条钉死。

## 版本梯与关键数字(4090;v0–v5 为 3 轮,v6 为 5 轮;数据权威 = project-proof/data/)

| 版本 | 优化点 | TFLOPS | vs cuBLAS |
|---|---|---|---|
| v0 | naive,1 thread/输出 | 5.2 | 3.4% |
| v1 | 32×32 smem tile(CUDA core) | 6.5 | 4.2% |
| v2 | wmma 16³ fragment,4 warp | 89.5 | 57.6% |
| v3 | + cp.async 双缓冲 | 95.5 | 61.4% |
| v4 | + 128² 大 tile,8 warp | **133.1** | **85.6%** |
| v5 | mma PTX + `ldmatrix` + smem padding | 135.1±2.1 | 88.1%（与 v4 持平:差值仅 1.1× 合并 std） |
| v6 | 四层 policy 分层模板 + epilogue 融合 + split-K | **140.5±0.2** | **91.6%** |

一句话读法：fp16 GEMM 的性能台阶来自指令世代（v1→v2 一步就是 ×13.8），不是访存微调（v0→v1 只有 +25%）；v4 的理论 occupancy 33% 全梯最低却跑得最快——它不靠线程数遮蔽延迟，靠 fragment 级 ILP 喂满 Tensor Core。

负结果先说：v5 用 `ldmatrix` 加 padding 消掉 smem bank conflict 后**性能持平**——冲突波前占比高，不等于它就是瓶颈。v6 相对 v5 的 +4.9% 经 SASS 归因到 **cp.async 拷贝循环被展开这一编译期副作用（+6.4%）**，分层模板本身的残差只有 −1.3%（在噪声内）。v6 另交付两项正交能力：epilogue 融合（bias+SiLU 进写回段，2048³ 省 **48.8%**）与 tall-K split-K（1024²×8192 从 68.3 → **120.4 TFLOPS，1.76×**）。

## 复现

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
BENCH_OUT=project-proof/data/$(date -u +%Y%m%dT%H%M)_gemm4096_r1.csv ./build/gemm_bench
```

## 对外措辞约束

| 约束 | 状态 | 说明 |
|---|---|---|
|「超过/追平 cuBLAS」 | 禁用（现状 **91.6%**） | 无（Triton 版数字不得挪用） |
| 引用 91.6% 的写法 | 必须与归因限定同报 | 限定为「相对 v5 的 +4.9% 经 SASS 归因＝cp.async 拷贝循环展开的编译期副作用（+6.4%），分层模板本身残差 −1.3%（噪声内）」；**禁止**简写成「分层模板让 GEMM 快 4.9%」 |
|「swizzle/bank conflict 是剩余差距主因」 | **已证伪**（v5 消冲突后性能持平） | 无 |

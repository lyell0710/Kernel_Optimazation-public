// vs v6: 专家尾块不能跨专家拼接。分别扫描实际行数和向上取整的块数，
// 前者定位 packed X/C 的起始行，后者定位该专家在任务表中的首个槽位。
__global__ void build_grouped_table(const int32_t* counts, int rows,
                                    GroupedTaskItem* table, int32_t* q) {
    static_assert(kNumExperts <= 64, "two warps cover the experts");
    __shared__ long long warp_rows[2];
    __shared__ long long warp_tiles[2];
    const int expert = threadIdx.x;
    const int lane = expert & 31;
    const int warp = expert / 32;
    // 补零的 lane 也参与 shuffle 和块同步，保证两个 warp 都使用完整掩码。
    const int count = expert < kNumExperts ? counts[expert] : 0;
    const long long tiles = (static_cast<long long>(count) + kBlockM - 1) / kBlockM;
    long long row_sum = count;
    long long tile_sum = tiles;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const auto prev_rows = __shfl_up_sync(0xffffffffu, row_sum, offset);
        const auto prev_tiles = __shfl_up_sync(0xffffffffu, tile_sum, offset);
        if (lane >= offset) {
            row_sum += prev_rows;
            tile_sum += prev_tiles;
        }
    }
    if (lane == 31) {
        warp_rows[warp] = row_sum;
        warp_tiles[warp] = tile_sum;
    }
    // 同步发布两组总和并汇总负数标记。先用 64 位校验，再缩窄索引和写表，
    // 避免错误 counts 的求和回绕后通过校验。合法时 Q <= ceil(rows/BM) + E - 1。
    const int invalid = __syncthreads_or(count < 0);
    if (invalid || warp_rows[0] + warp_rows[1] != rows) {
        if (expert == 0) *q = -1;
        return;
    }
    // 同一 stream 上后续 GEMM 由 kernel 边界保证同时看见 Q 和所有表项。
    if (expert == 0) *q = static_cast<int32_t>(warp_tiles[0] + warp_tiles[1]);

    // warp 内含自身的前缀减去本专家贡献，再加上前一 warp 的总和，得到排他前缀。
    const int row_base = static_cast<int>(row_sum - count + (warp ? warp_rows[0] : 0));
    const int slot_base = static_cast<int>(tile_sum - tiles + (warp ? warp_tiles[0] : 0));
    for (int tile = 0; tile < tiles; ++tile) {
        const int offset = tile * kBlockM;
        const int remaining = count - offset;
        const int valid = remaining < kBlockM ? remaining : kBlockM;
        table[slot_base + tile] = {expert, row_base + offset, valid, 0};
    }
}

void launch_build(const int32_t* counts, int rows, GroupedTaskItem* table,
                  int32_t* q, cudaStream_t stream) {
    build_grouped_table<<<1, 64, 0, stream>>>(counts, rows, table, q);
}

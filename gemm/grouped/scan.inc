// vs v6: Expert tail tiles cannot be concatenated across experts. Scan actual row
// counts and rounded-up tile counts separately: the former gives each expert's
// starting row in packed X/C, and the latter gives its first task-table slot.
__global__ void build_grouped_table(const int32_t* counts, int rows,
                                    GroupedTaskItem* table, int32_t* q) {
    static_assert(kNumExperts <= 64, "two warps cover the experts");
    __shared__ long long warp_rows[2];
    __shared__ long long warp_tiles[2];
    const int expert = threadIdx.x;
    const int lane = expert & 31;
    const int warp = expert / 32;
    // Zero-padded lanes still participate in shuffles and block sync so both warps use full masks.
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
    // Publish both warp totals and aggregate negative-count flags. Validate in 64-bit before
    // narrowing indices and writing table entries so malformed counts cannot wrap past checks.
    // Valid inputs satisfy Q <= ceil(rows / BM) + E - 1.
    const int invalid = __syncthreads_or(count < 0);
    if (invalid || warp_rows[0] + warp_rows[1] != rows) {
        if (expert == 0) *q = -1;
        return;
    }
    // Subsequent GEMMs on the same stream observe both Q and all table items via kernel boundary.
    if (expert == 0) *q = static_cast<int32_t>(warp_tiles[0] + warp_tiles[1]);

    // Exclusive prefix = inclusive intra-warp prefix minus self + previous warp total.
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

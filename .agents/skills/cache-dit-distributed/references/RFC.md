# 分布式后续优化方向（RFC）

路径相对 `src/cache_dit/distributed/`。本文件只记录**尚未实现、但已有明确技术判断**的方向；已实现的行为写进 `context-parallel.md` / `architecture.md`，不要在这里维护现状文档。

| 编号 | 方向 | 状态 |
|---|---|---|
| RFC-001 | UAA × 量化通信 × Head Chunk | 未排期 |

状态取值：`未排期` / `评估中` / `实施中` / `已完成` / `已否决`。RFC 编号不复用。

## RFC-001 UAA × 量化通信 × Head Chunk

### 结论

三者逻辑正交，可以组合：

- Head Chunk 切的是 head 轴：每个 chunk 仍是“完整序列 × 不相交 head 子集”的 attention，softmax 归一化不变，chunk 之间不需要 LSE 合并。
- UAA 处理的是 rank 间 `S_LOCAL` 不等长：只改变 all-to-all 的 split sizes，不改变“每个 rank 最终拿到完整序列”的语义。
- 量化通信只改变 QKVO 的数值表示（FP4/FP6/FP8 + scale），不改变布局与 attention 语义。

因此组合后的数学目标与“标准 UAA + 同精度通信量化”一致。当前 `ulysses_head_chunk` 与 `ulysses_anything` / `quant_communicate_kwargs` 互斥，是**实现与门禁**层面的限制，不是数学冲突。

### 现状（2026-12-03）

- 门禁：`config.py::_validate_ulysses_head_chunk` 与 `parallel/config.py::_validate_ulysses_head_chunk` 直接拒绝 UAA 与量化通信；用户文档的互斥表在 `docs/user_guide/CONTEXT_PARALLEL.md`。
- Head Chunk 通信器 `communicate/head_chunk.py::_All2AllHeadChunkComm` 按固定矩形打包 `(G, W, B, S_LOCAL, 3, HC, D)`，`dist.all_to_all_single` 不带 `input_split_sizes/output_split_sizes`，默认所有 rank 的 `S_LOCAL` 相同。
- UAA × 量化的原语已经存在：
  - `_all_to_all_single_any_qkv_fN_async`（`communicate/primitives.py`）：变长 `S_LOCAL` + FP4/6/8 的 QKV all-to-all。
  - `_all_to_all_single_any_o_fN_async`（`communicate/primitives.py`）：变长 `S_LOCAL` + FP4/6/8 的 O all-to-all。
  - `_FusedAll2AllComm` 仅在 `quant_communicate_kwargs.bits in (4,6,8)` 且 `ulysses_anything` 时启用 fused QKV（`communicate/primitives.py`）。
- Head Chunk 目前不支持 LSE、backward、mask/causal/dropout、CUDA Graph；量化通信只支持 FP4 `per_group_16` 与 FP6/FP8 的既定 group 规则。

### 目标语义

目标配置组合：

```python
ParallelismConfig(
  ulysses_size=4,
  ulysses_head_chunk=True,
  ulysses_head_chunk_groups=0,
  ulysses_anything=True,
  quant_communicate_kwargs={"bits": 4, "quant_type": "per_group_16"},
)
```

- 每个 head chunk 仍是 full-seq attention；`H_GLOBAL % (ulysses_size * G) == 0` 仍是硬约束。
- 结果对照：与“标准 UAA + 同量化配置”逐位（FFPA）或容差（FA2/FlashInfer）一致。
- `quantize_k=False` 时 K 保持 BF16，其余 Q/V/O 走量化。

### 实现路线

**路线 A（原型优先，复用现成原语）**

每个 chunk 把该 chunk 的 `W*HC` 个头重排成连续张量，直接调用 `_all_to_all_single_any_qkv_fN_async` / `_all_to_all_single_any_o_fN_async`，把 `H_GLOBAL` 设为 `W*HC`、`H_LOCAL` 设为 `HC`；O 方向需要 `NUM_QO_HEAD` / `Q_S_LOCAL` 元数据。

重排的必要性：Head Chunk 让 rank `r` 的 chunk `g` 包括每个源 rank 本地 head block 的第 `g` 段；标准 Ulysses A2A 按“每个源 rank 送自己的一段、目的 rank 收固定一段”工作，所以要把各源的同一 chunk 段按 destination rank 顺序拼成连续的 `W*HC` 个头，才能复用现成原语。

- 优点：复用已验收的 UAA fN 通信，改动集中在 head chunk 的打包/调度层。
- 代价：多一次 head 重排拷贝；每 chunk 的 `W*HC` 较小，量化/反量化与 scale 交换占比会上升。

**路线 B（性能版，扩展通信器）**

保留 `_All2AllHeadChunkComm` 的直连布局，增加每轮的 split sizes：

- QKV：发送段等长（`B * S_LOCAL_self * 3 * HC * D`），接收段按各 rank 的 `S_LOCAL` 不等。
- O：发送段按各 dst 的 `S_LOCAL` 不等，接收段等长（`B * S_LOCAL_self * HC * D`）。
- 量化：复用 fN per-token quant/dequant 或 `_launch_fused_qkv_fN`，每 chunk 单独交换 scale；以上元素数要按 packed 行宽换算成字节。

优点是没有额外 head 重排；代价是要自己维护量化后的 packed plane、scale 和对齐。

### 约束与风险

- `H_GLOBAL % (W*G) == 0` 不变；UAA 不解决 head 整除。
- FP4 只支持 `per_group_16`；`_fN_packed_row_width` 会按实际 split sizes 搜索 16B 对齐的行宽，对齐可满足但会引入 padding。
- 每轮仍是 `2G` 次 collective；chunk 变小后 quant/dequant、scale 交换与 launch 开销占比上升。
- Head Chunk 在 compile 下的 FFPA 收益只有 1.5–7.7%（见 `context-parallel.md` §4.4）；三者叠加是否正收益必须实测，不能从“逻辑可行”推“性能划算”。
- 不支持项不变：LSE、backward、mask/causal/dropout、CUDA Graph、GQA。

### 验证矩阵

| 维度 | 取值 |
|---|---|
| CP | 2、4 |
| G | 1、2、3、4 与 auto |
| 序列 | 可整除、不可整除（UAA 路径）、各 rank `S_LOCAL` 不等 |
| 量化 | bits 4/6/8，`quantize_k` True/False，FP4 仅 `per_group_16` |
| Backend | native SDPA、FA2、FFPA fp16/bf16、FFPA FP8/FP8 per-block/FP4 |
| 对照 | 标准 UAA + 同量化配置；FFPA 逐位，FA2/FlashInfer 容差 |
| 端到端 | 小尺寸 FLUX（如 512²、4-step）standard/A2A 出图对比 |

### 实施顺序

1. UAA × Head Chunk（通信 bf16）：先验证变长 split、调度与 O 回散语义。
2. 加 FP8 通信量化（对齐简单）。
3. 加 FP4（16B 对齐、padding、`per_group_16`）。
4. 性能验收；若无正收益，保留能力但文档标注 opt-in，不设为默认。

### 状态

未排期。当前 `ulysses_head_chunk` 的互斥门禁保持不变，不阻塞现有 PR；实现时拆独立 PR。

## 新增 RFC

按 `RFC-<三位编号> <方向>` 追加，至少包含：结论、现状、目标语义、实现路线、约束与风险、验证矩阵、实施顺序、状态。不要把临时实验记录写进来；实验数据放对应 reference 或 PR。

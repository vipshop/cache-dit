# Context Parallelism：plan、hook、通信

路径相对 `src/cache_dit/distributed/`。

## 1. CP plan DSL

一个 plan 是 `dict[module_id, subplan]`：

```python
from ...distributed.context_parallel import (
  _ContextParallelInput, _ContextParallelModelPlan, _ContextParallelOutput,
)

_cp_plan: _ContextParallelModelPlan = {
  "": {
    "hidden_states": _ContextParallelInput(split_dim=1, expected_dims=3),
    "img_ids": _ContextParallelInput(split_dim=0, expected_dims=2),
  },
  "rope": {
    0: _ContextParallelInput(split_dim=1, expected_dims=4, split_output=True),
    1: _ContextParallelInput(split_dim=1, expected_dims=4, split_output=True),
  },
  "proj_out": _ContextParallelOutput(gather_dim=1, expected_dims=3),
}
```

规则：

| 形态 | 语义 |
|---|---|
| `""` | 根模块（transformer 本身）的 forward 入参 |
| `"blocks.*"` | 通配符只能出现一次，且父模块必须是 `ModuleList` |
| 值为 `dict` | split 计划：键是 forward 参数名（或输出槽位索引），值是 `_ContextParallelInput` |
| 值为 `_ContextParallelOutput` | gather 计划 |
| 值为 `(out_a, out_b)` | **一个** gather hook，处理 tuple 返回的多个槽位；`None` 表示该槽不处理 |
| 值为 `[dict_plan, output_plan]` | **两个** hook（subplan）：先 split 输入再 gather 输出，名字带 `---0` / `---1` |
| `split_output=True` | 不是切输入，而是切**该模块的返回值**（例如 `rope` 返回 `(cos, sin)`） |
| `expected_dims` 不匹配 | 只 `warning_once` 并跳过 split，不报错（所以 shape 写错会静默不切） |

`_iter_cp_module_plans` 区分「subplan 容器」和「tuple 输出计划」的判据：list/tuple 里**全部**是 dict 或 output plan 才当 subplan；纯 output tuple 视为一个 gather hook。

## 2. split / gather 的真实行为

`_ContextParallelSplitHook.pre_forward`：

- 按 `inspect.signature(cls.forward)` 把参数名映射到位置/关键字；`kwargs` 优先。
- 计划里的参数这次调用没提供（例如 t2i 不传 `image_cond_hidden_states`）→ 只 warning 并跳过。**陷阱**：如果模型内部从已经切过的本地张量重新推导同一个输入，跳过就等于没切。
- 张量按 `ulysses_anything` 二选一：普通模式 `_EquipartitionSharder`（要求整除，`chunk`）；UAA 模式 `_PartitionAnythingSharder`（`tensor_split`，允许不整除）。
- list/tuple 输入逐个套对应计划；长度必须与计划长度一致。

`_ContextParallelGatherHook.post_forward`：

- 输出槽位数必须等于计划长度；计划为 `None` 的槽原样透传。
- 计划要求 gather 但该槽返回 `None` → 直接 raise（"A plan that skips an optional stream must carry `None` in that slot as well"）。
- gather 用 `_AllGatherFunction`（autograd-aware，反向按 rank 取 chunk）；UAA 用 `_AllGatherAnythingFunction`，先 `_gather_size()` 收各 rank 的实际长度再 `all_gather` + `cat`。`_gather_size` 有真实通信，已用 `@torch.compiler.disable` 排除在 dynamo 之外。

## 3. 挂载入口 `_enable_context_parallelism`

```text
assert torch.distributed.is_initialized()
config = _normalize_parallel_config(config)          # 接受 diffusers 风格配置
validate_context_parallel_attention_backend(model)   # 后端必须 CP-capable，否则 raise
config._mesh is None → init_device_mesh((ring, ulysses)) → config.setup(rank, world, device, mesh)
model._cp_config = model._parallel_config = config
每个 attention processor 也写 _cp_config / _parallel_config
cp_plan = 参数 或 model._cp_plan，两者都空 → ValueError
_apply_context_parallel(model, config, cp_plan)      # 逐模块注册 hook
```

`_ContextParallelConfig.setup()` 会校验 `ring_degree * ulysses_degree <= world_size`，并从 mesh 派生 `_ring_mesh` / `_ulysses_mesh` / 两个 local rank。hybrid 下由 `ParallelismConfig` 预先 `setup(mesh=_cp_mesh)`，runtime 不会重建。

## 4. 三种 attention 拓扑

### 4.1 Ulysses（`ulysses.py`）

```text
Q/K/V (B, S_LOCAL, H_GLOBAL, D)
  → all-to-all: (B, S_GLOBAL, H_LOCAL, D)     # 切 head，拼序列
  → forward_op 在整条序列上算
  → all-to-all back: (B, S_LOCAL, H_GLOBAL, D)
```

- 默认分别 `send_q/send_k/send_v`；`_FusedAll2AllComm.fused_enabled` 时改一次 `send_qkv`（融合只在「量化 + UAA」同时成立且未设 `CACHE_DIT_DISABLE_ULYSSES_FUSED_QKV=1` 时启用；BF16 下 FLUX 的 Q-first 调度重叠更好，所以不融合）。
- `cp_gqa_strategy == "replicate_kv_sequence"`：Q 走 a2a，KV 用 `gather_replicated_kv_for_local_q` 复制成 MHA 布局，并强制 `enable_gqa=False`。
- `cp_gqa_strategy == "group_aligned_flash_varlen"`：走 `send_group_aligned_gqa_qkv/o`，禁止 `return_lse`。
- Ulysses 自身不需要 LSE；只有 USP/Ring 需要。

### 4.2 Ring（`ring.py`）

```text
for step in range(world_size):
  如果还有下一跳：P2P 把当前 K/V 发给 next、从 prev 收下一对
  out, lse = forward_op(..., return_lse=True, _save_ctx=False)
  与 prev_out/prev_lse 做 online-softmax 合并
```

- **强制 `return_lse=True`**：backend 不支持 LSE 就不能用 Ring（`sol_attn` / `sage3` / `flash_varlen` / cudnn 路径都会在 forward op 里 raise）。
- 合并默认走 `fused_merge_attn_states`（`_C_ops`）；缺失时用 `sigmoid/logsigmoid` 的纯 torch 公式，`convert_to_fp32=True` 时先升 fp32。
- KV 收发用双缓冲的两个 slot（world_size>2 才建第二个）；`_RingP2PComm` 只支持 `p2p`，`rotate_method != "p2p"` 在 `_ContextParallelConfig.__post_init__` 就被拒。
- forward op 里的 `attn_mask` 永远是非空即报错（Ring 不做 mask 语义）。

### 4.3 USP（`usp.py`）

Ulysses 的 all-to-all 收 Q/K/V → 调 `RingAttention` → all-to-all 把输出换回来。LSE 同样走 a2a（`send_lse`），`lse` 形状 `[B,S,H,1]`。是 `--parallel-config 'ulysses=2,ring=2'` 的实现。

### 4.4 Generalize Async Ulysses with Head Chunk（`ulysses.py`）

`ulysses_head_chunk=True` 时 `_context_parallel_attention` 的**纯 Ulysses 分支**改派到 `UlyssesAttentionHeadChunk`（`register.py` 里唯一的改派点，默认路径不动）。流水逻辑直接内联在该 CP 模板的 `forward`，不存在独立的 `_ulysses_head_chunk_attention` backend。通信由 `communicate/head_chunk.py::_All2AllHeadChunkComm` 管理；每组调用与 standard Ulysses 完全相同的普通 `forward_op(ctx,...)`，backend 不感知 packed plane，也不需要专用 capability。

它不是 `ulysses_async`（逐模型 async QKV overlap planner/wrapper）的替代实现：不需要为每个模型注册方法补丁，只要该模型已有 standard Ulysses CP + dense MHA 契约；两者严格互斥，不能同时开启。PRO 5000 的 FLUX 实测推荐 **FFPA + head chunk**：28-step compile 下 FFPA BF16 CP2/CP4=1.0150/1.0771x、FP8 CP2=1.0545x、FP4 CP2=1.0533x，优于测过的 native SDPA/FA2/FlashInfer；但 FFPA BF16 CP2 的 existing async=1.0341x 仍高于 head chunk=1.0150x，按 backend/CP 选择。

数据契约（红线，改动前先读）：

```text
本地 Q/K/V:        [B, S_LOCAL, H_GLOBAL, D]
bf16 packed send:  [G, W, B, S_LOCAL, 3, HC, D]     # HC = H_GLOBAL / (W*G)
bf16 packed recv:  [G, W, B, S_LOCAL, 3, HC, D]     # 等长；ragged 时退化为 [G, B*ΣS*3*HC*D] 1-D
普通 backend QKV:  [B, ΣS_GLOBAL, HC, D]            # NHD
O send/recv:       [G, W, B, S_LOCAL, HC, D]        # 等长；ragged 时 1-D
最终输出:          [B, S_LOCAL, H_GLOBAL, D]
```

**head 划分是「连续全局块」**：chunk `g` 覆盖全局 head `[g*W*HC, (g+1)*W*HC)`，rank `r` 占其中第 `r` 个子块 `[g*W*HC + r*HC, +HC)`。

- 每个 `send[gi,dst]` 填 `(gi*W + dst)*HC` 开始的 head band（**不是**旧的 `(dst*G+gi)*HC` 交错式）。这个约定的意义：chunk 的 QKV 输入就是一次 head 轴切片，天然 partition(dst)-major 且连续，fused fN quantizer 用 `(p*heads+n)*stride_h` 直接按 stride 取址，零 head 重排。
- `send_qkv` 在单循环里 `pack(g)->post(g)`，返回前 G 个输入 collective 全部入队；之后逐组 `wait -> 普通 forward_op -> send_o(g)`。`send_o` 必须严格按 `0..G-1`，bf16 路径总 collective 数严格为 `2G`。
- B1 的 receive plane 用 `as_strided` 零拷贝变成 NHD；连续 NHD O 直接 view 成 send-major，非连续 O 显式物化。B>1 的 `(w,b,s)` 不能由一个 4-D stride 表示，输入 `permute+reshape`、输出 `reshape+permute+contiguous`，不要误写成 view。
- 合并：`out_recv[G,W,B,S,HC,D].permute(2,3,0,1,4,5)` 后 reshape 为 `[B,S,H_GLOBAL,D]`，与 `(gi*W+dst)*HC` 互逆。旧交错约定的 `permute(2,3,1,0,4,5)` 已随约定一起改掉。
- `G=1` 时该布局与标准 Ulysses 完全同构，是「约定改错」与「量化改错」的第一分离开关。
- `_HeadChunkQKVHandle` 消费后在 `wait()` 中立即清零 `_wait_fn`/`_send_buffer`/`_recv_buffer`；`_make_bf16_wait` 不捕获 `self`（避免循环引用）。输出侧仅 `_out_works` 与 bf16 `_out_sends` 持有待完成缓冲（不滞留原始 `out`），`wait_o()` 通过 `merged.view(...)` 直接写槽；异常路径不盲目 wait/finally。
- `@torch.compiler.disable` 位于 `UlyssesAttentionHeadChunk.forward`，不支持 CUDA Graph capture。2026-12-03 实测不得贸然移除：最终 dist 版本的 PRO 5000 FLUX 28-step native CP2 compile standard / A2A 为 8.61 / 8.73s（0.9863x），收益不明确；fc functional collective + host-only 校验边界虽能通过小型 CP2 compile 数值用例，但 fc 实验的 standard / A2A eager 边界 / A2A 全追踪分别为 8.53 / 8.77 / 9.51s，CP2 4608-token compile 微基准最好的 G1 也只有 0.9449x、auto G3 为 0.8139x。用户已裁定不采用 fc 改写，恢复 `dist.all_to_all_single(async_op=True)` + `Work.wait()`，不要在没有端到端正收益证据时重开；`EXAMPLES.md` 现推荐 CP4 FFPA + head chunk 示例。

`G` 解析：`_auto_head_chunk_groups` 使用 `blocks=ceil(W*S_LOCAL/128)`，CTA 总数包含 B。整组 attention 一波能放下且至少余出 `SM//8` 时直接用 G1；否则优先保留最后一波至少余出 `SM//8` 给 NCCL 的候选，再按 `heads_target=max(1, SM//blocks)` 取 `H_LOCAL/G` 最接近 target 者，并列取大 G。没有候选满足 headroom 时退回原距离规则；G 上限为 4。128 只是调度启发式，不是 backend 或序列合法性的约束；FP4 等场景要保留手工 G。外层 `_resolve_head_chunk_groups` 另有一条实测保守策略：仅 PRO 5000、B1、CP4、全局序列>4096 时，所有非 FFPA op auto 取 G1（4608-token eager：native/FA2/FlashInfer G1=1.0294/1.0334/1.0353x）；其他设备/B>1 和 FFPA 仍走上述 auto（FFPA G3=1.1663–1.2939x），手工 G 始终优先。`_FFPA_FORWARD_OP_NAME` 与真实 closure 名有单测守护。

跨 rank 一致性：每个 ProcessGroup 首次调用前 `all_gather_object((group_name, device_name, SM, B, S_local_or_sizes, H_GLOBAL, D, dtype, forward_op_name, W, G, bits, quant_type, quantize_k))`，不一致就在任何 A2A 前集体 raise。量化三项必须进 schedule：它们决定 packed 行宽却**不进 split sizes**，rank 间不一致不会触发 NCCL 报错，只会静默换错数据。memo 按 ProcessGroup 对象，而不是 rank-dependent shape；后续沿用标准 Ulysses 的同 shape/schedule 调用契约，不再每次付 host 开销。

首版正式验收的 backend：`native`（PyTorch SDPA）、`flash`（FA2）、普通 `ffpa` / `ffpa_fp8` / `ffpa_fp8_per_block` / `ffpa_fp4`；`flashinfer` 是独立 opt-in，走普通 FlashInfer FA2 API且只支持 B1。FFPA 的 FP8/FP4 是 attention 内部量化，和 `quant_communicate_kwargs` 的 QKVO 通信量化不同，两者正交可叠加。全局不再限制 sm_120、固定 D 或 `S_LOCAL%128`，由各 backend 普通 API 执行自身约束。

硬拒绝（配置或运行时）：ring>1、`ulysses_async`、CP∉{2,4}、diffusers 代理后端、6 个自持 all-to-all planner（`causvid`/`hy_nomas`/`longlive2`/`magi2`/`qwen_image21`/`wan_animate_2`）、mask/causal/dropout/LSE/GQA/`cp_gqa_strategy`、非 fp16/bf16 通信 tensor、非 CUDA、`H_GLOBAL%(W*G)!=0`、量化通信配 fp16、`groups` 非 `[0, 4]` 整数或为 `bool`。**TP 不拒绝**：hybrid（先 CP 后 TP）下 head chunk 切的是 TP 分片后的 head 数，运行期约束变成 `(H_GLOBAL/tp) % (W*G) == 0`；纯 TP（`ulysses_size=1`）因「requires ulysses_size > 1」自然不支持。FlashInfer 另外拒绝 B>1、Ring/USP 和 CP-GQA。

### 4.5 UAA × 量化通信 × Head Chunk（RFC-001 已完成）

三者逻辑正交，组合已打通并通过逐位验收。`_cp_config.ulysses_anything` / `quant_communicate_kwargs` 由 `_All2AllHeadChunkComm.__init__` 读取，分出三条 payload 路径：

| 场景 | QKV | O | buffer |
|---|---|---|---|
| bf16 等长 | 一次 `torch.stack(planes, dim=3)` 打成 `[W,B,S,3,HC,D]` + `_a2a_async`（B1 收端 gapped 零拷贝 view） | `_attention_output_to_send_major` + `_a2a_async` | 由 collective 返回，不再预分配 |
| bf16 ragged(UAA) | 同打包，1-D flat + **元素级** split sizes | 逐 dst 段拼 flat | 收端 1-D，按 src 偏移切视图 `cat(dim=1)` |
| 量化(等长/ragged) | `_all_to_all_fused_qkv_{any_,}fN_async(q[:,:,lo:lo+W*HC], …)` | `_all_to_all_single_{any_,}o_fN_async(out, NUM_QO_HEAD=W*HC, Q_S_LOCAL=…)` | 不分配 bf16 缓冲 |

- **compile 下必须自己拿原始 collective**：`fc.all_to_all_single` 在 tracing 时由 `_functional_collectives._maybe_wrap_tensor` 直接 `return wait_tensor(self)`，即 compile 下 collective 立刻同步，G>1 的 chunk 流水线被彻底串行化（实测 q8 G3 5.30s vs eager 4.81s）。因此 `primitives._a2a_async` 在 `is_compiling()` 时改调 `torch.ops._c10d_functional.all_to_all_single` 并把 `wait_tensor` 留到 `_wait_a2a`（eager 仍走 `fc`，拿 `AsyncCollectiveTensor` 延迟 wait）。此外必须把这两个 ATen op 注册为 `EffectType.ORDERED`，否则 Inductor 会把后一个 chunk 的 post 移到前一个 chunk 的 attention 后面，再次破坏流水顺序。

- **split sizes 必须是 dim0 份数**：`all_to_all_single` 的 `output_split_sizes/input_split_sizes` 以 dim0 计，`[W,B,S,…]` 5-D 缓冲表达不了 ragged，只能走 1-D + 元素计数（范式对齐 `_all_to_all_single_qkv_custom_heads`）。
- **ragged 的 G 必须 rank 无关**：`S_LOCAL` 各 rank 不同会让 `_auto_head_chunk_groups` 选出不同 G，进而 split sizes 不一致直接错数据。`forward` 里先 gather 一次 sizes，用 `sum(sizes)//W`（等长时恰等于 `S_LOCAL`）喂启发式，并把 sizes 传给 communicator 与原语（`sizes=` kwarg），省掉每 chunk 一次阻塞 `_gather_size`。
- **量化强制 bf16**：fN kernel 只吃 BF16，fp16+量化在 `forward` 与 `_validate_qkv` 双点报可读错误。
- **量化 O 前 `out.stride(3) != 1` 要 contiguous**：`*_o_permute_quant` 硬要求最后一维连续。
- **`CACHE_DIT_DISABLE_ULYSSES_FUSED_QKV`** 只影响标准 UAA 路径；head chunk 的量化 QKV 固定走 fused（每 chunk 1 次 collective，退回 3 次会破坏 2G 计数）。
- 验收口径：与「标准 UAA + 同量化配置」**逐位**。量化按 `(b,s,h)` 行独立，同一行的 packed 字节与它落在哪个 chunk/partition 无关；reference attention 逐 head 做 fp32 以消除 head 数相关的归约顺序差异。`G ∈ {1,2,4}` × `bits ∈ {none,8,6,4}` × `quantize_k` × `uneven` × W∈{2,4} 全绿（`tests/parallelism/test_ulysses_head_chunk.py::*combinations*`）。
- E2E（FLUX.1-dev，FFPA，512²/4step）与标准 Ulysses 出图**逐字节相同**：bf16 / FP8 / FP4+UAA / CP4 528² ragged 四档全 `PSNR=inf`。native SDPA 因 head 数变化导致 SDPA 归约顺序不同，只能到容差级（512²/4step 约 35.7dB，高于 native↔ffpa 换 backend 自身的 30.7dB），不是通信缺陷。
- **compile 的 graph break 是真正的性能杀手**（2026-12 定位）：head chunk 区域原来整体 `@torch.compiler.disable`，且 `forward` 顶部有 `torch.cuda.is_current_stream_capturing()`、schedule 校验里有 `get_device_name`/`get_device_properties` 与「可变 set + ProcessGroup 成员测试」。这些让每个 block 反复 graph break/重编译。修法：capture 查询只在 `not is_compiling()` 时做；schedule 校验整体进 `@torch.compiler.disable` 的一次性 helper，用模块级 bool 做快路径（Dynamo 当常量剪枝）；memo 改为按 `group.group_name`（opaque ProcessGroup 不能 hash）。修完 hc q8 G3 5.29→4.92，bf16 G3 5.59→5.45，graph break 28→0（稳态）。
- **G1 直接委派标准 Ulysses**：单 group 就是标准协议，走 chunked 路径只是白付一次 pack/unpack（实测 +2~3%）。`forward` 在 `head_groups == 1` 时调 `UlyssesAttention.forward`。
- **auto-G 的实测范围**：PRO 5000 + B1 + >4096 global tokens 下，FFPA CP4 与 native CP2 走 SM-wave heuristic；其余 backend/shape 保持 G1。native CP2 的 FLUX 4608 global-token 目标形状解析为 G3；显式 G 始终优先。
- **⚠️ 旧的「小 head 慢 / native NCCL 总量守恒所以无 bug」结论已推翻**：kernel sum 会重复计入并发 stream，既不能表示 exposed NCCL，也不能换算 wall time。不得再拿 `1731.9→1709.5µs` 这组 kernel-union 数字当最终根因；SM 争用、TMA、到达偏斜等猜测均不是本次修复点。
- **✅ native CP2 NCCL 慢 40%+ 的可修复根因 = Inductor 调度破坏 deferred-wait 流水**：compute-free、真实 payload 的 CP2 对照中 std/G2 QKV = 0.801/0.789ms、O = 0.277/0.296ms，独立 buffer 与 packed slice 等价，所以不是 NCCL 本身或 chunk 布局慢。生成的 Inductor 代码却把 chunk1 的 pack/A2A 放到 chunk0 attention 后面；正确顺序应是「先发全部 QKV，再 wait 第一组」。
- **修复**：首次 head-chunk schedule validation 时，将现有 `torch.ops._c10d_functional.all_to_all_single` 与 `wait_tensor` 惰性注册为 `EffectType.ORDERED`；PyTorch 2.7–2.9 走 `torch._higher_order_ops.effects` 旧 API，避免 import 期破坏兼容性。不需要自定义 alias op、`allow_buffer_reuse=False` 或 overlap-scheduling 开关。生成顺序恢复为 `a2a0 → a2a1 → wait0 → attn0 → a2aO0 → wait1`；ORDERED G3 的 nsys 为 **684/684 NCCL kernel 与 attention 重叠**，exposed NCCL 从约 203–216ms 降至 132–138ms。
- **overlap 四象限事实**：初始 CP2/G2 nsys 中 native eager 456/456、native compile 380/456；FFPA eager 456/456、FFPA compile 约 454–456/456。**不能说 compile 没有 overlap**；FFPA 统计只算 `persist_d`，不含独立 `flash_fwd`。
- **剩余抵销来自 attention wave**：native CP2 的 12/6/4/3-head 时间为 0.621/0.315/0.315/0.159ms；G3 的 3×4-head 比 std 多约 314µs/layer，足以吃掉通信收益。仅在 autograd ctx 明确标记「处于 chunk 内」且每 chunk 为 3/4 heads 时优先选 cuDNN，保留 Flash/Efficient/Math 回退，G1/std 不受影响；4-head 降到 0.291ms。fresh-cache 单 attention：std/G2/G3 = 1.798/1.676/1.532ms，G3+cuDNN = 1.479ms；G3+cuDNN 与 std eager 为 `max_abs=0.0009765625`、rel-L2 `0.003013`，不是逐位相等。
- **E2E（PRO 5000，FLUX 1024²/28step/compile，fresh cache，warmup2+repeat3）**：native std/auto/G3 = **8.64/8.54/8.58s**；native+FP8 std/G3 = **8.23/8.10s**。收益只有约 1–2%，G2/G4 仍因 attention/NCCL 抵销为负，不得外推。FFPA std/G2 = 8.86/8.82s，属于噪声；FFPA 四个 CP2 eager 数值用例仍逐位通过。
- **出图精度必须单列**：本轮 native G3 vs std 为 36.53dB（bf16）、29.52dB（FP8 通信）；auto vs 显式 G3 为 31.79dB（auto 在 ≤4096 token 的 block 选 G1，且 compile 有 run-to-run 漂移）。不能用「协议 eager 逐位」代替 compiled E2E 精度结论。
- **nsys 取证坑**：`conda run` 会吃掉 nsys 的 `--trace`，必须用绝对路径调 nsys 与 torchrun。`cuda_gpu_kern_sum` 的 kernel-union 会重复计入并发 stream，**不能换算 wall time**；必须按 stream 的 merged interval 计算 NCCL 独跑/并发，并用 E2E wall time 验证。
- **已否决的路线**：one-pass pack、全局 `allow_buffer_reuse=False`、Inductor `enable_overlap_scheduling`、自定义 alias/copy op；均不需要保留。G2/G4 不是当前推荐解，auto native CP2 只应宣传已实测的 G3 目标形状。
- 已知坑：`cli/ray.py::_free_port()` 先 bind(0) 再关闭，连续快速起多进程会 `EADDRINUSE`（TIME_WAIT）；bench 连跑时用 `torchrun --master_port=<固定不同端口>` 绕开，不是本次改动引入。

### 4.x Code Review 修掉的 6 个 SHOULD-FIX（2026-12-04）

1. **`_gather_size` 不能在 G1 早退前无条件跑**：UAA 下每次 forward 多一次 all_gather + D2H 同步，且结果被丢弃。even Ulysses 的显式 G 与 G1 可跳过；UAA 必须在 schedule validation 前 gather，显式 G 也不能省略，否则各 rank 的 `S_LOCAL` 会被误判为 schedule 分歧。另加 `_gather_size_for_head_chunk`（`@torch.compiler.disable` 包装）——`_gather_size` 自身**没有** disable，裸调在 traced path 上会 break 图。
2. **模块级 `_head_chunk_schedule_validated` 不能当唯一判据**：原实现把「按 group 校验」退化成「只有第一个 group 校验」，docstring 的 "memoized per process group" 已不成立。新增 `_needs_head_chunk_schedule_validation`：eager 走 `group.group_name not in _validated_groups` 精确判断，compiled 才走 flag 快路径（Dynamo 拿它当常量剪枝）。**残留边界**：compiled 跑完第一个 group 后，同进程新建的第二个 group 不会被重校验。
3. **校验必须在 G1 早退之前**（死锁）：原来 G1 rank 发标准 a2a、G>1 rank 发 chunked a2a + `all_gather_object`，直接挂而不是报错。
4. **CUDA Graph 防护在编译路径原本已失效**：capture 期执行编译产物不跑 Python，`is_current_stream_capturing()` 与「a captured stream is also a first call」都不成立。改为仅在 `torch.compiler.is_compiling()` 时把 cudagraph 配置传入 schedule 校验并前置拒绝；纯 eager 不再读取 Inductor 配置，实际 capture 仍由 `is_current_stream_capturing()` 拦截。
5. **测试替身不能 patch `torch.ops._c10d_functional.all_to_all_single`**：Dynamo 通过 `default` overload 解析它，换成普通函数会报 `AttributeError: 'function' object has no attribute 'default'`（fake tensor 阶段炸）。改为 wrap `head_chunk._a2a_async`（注意它是从 primitives `from ... import` 进来的名字，patch `primitives._a2a_async` 无效）并记录是否观测到 compiling 帧。
6. **compiled 档不要求逐位**：inductor 会融合参考 attention 的 matmul/softmax 链并重排 fp32 归约，与 eager 差 1 个 bf16 ulp（`max_abs=2.44e-4`）。判据用 `<= 2 * finfo(bf16).eps`；collective 本身的逐位性由 eager 用例覆盖。

## 5. 通信原语（`communicate/primitives.py`）

### 5.1 选择矩阵

`_All2AllComm.__init__` 一次性选好 5 个实现，后续调用不再判断：

| 维度 | 取值 | 实现 |
|---|---|---|
| 序列/head 是否均匀 | `ulysses_anything=False` | `_all_to_all_single_qkv_async` / `_all_to_all_single_o_async` |
| | `ulysses_anything=True` | `_all_to_all_single_any_*_async`（外层 `_maybe_pad_qkv_head` 补齐） |
| 是否量化 | `bits ∈ {4,6,8}` | `_all_to_all_single_*_fN_async`（打包 + 量化 kernel） |
| | `bits=0` | BF16 路径 |
| K 单独控制 | `quantize_k=False` | K 用 `bits=0` 的实现，Q/V/O 仍量化 |
| O 的 LSE | 始终 `bits=0` | `send_lse` 不量化 |

元数据只有 `NUM_QO_HEAD` 与 `Q_S_LOCAL`（`_init_comm_metadata`），一旦 init 就复用；`send_q/k/v` 允许隐式 init，`send_o` 不允许（必须先有 metadata）。

### 5.2 低精度通信

```python
ParallelismConfig(
  ulysses_size=4,
  quant_communicate_kwargs={"bits": 8, "quant_type": "per_group_16", "quantize_k": True},
)
```

- `bits` 只能 4/6/8，默认 8；`quant_type` 只能 `per_token` / `per_group_16` / `per_group_32`，默认 `per_group_16`；**FP4 只允许 `per_group_16`**。
- 必须 `ulysses_size > 1`，否则 `__post_init__` 直接 raise。
- kernel 是 `_C_ops` 里的 `ulysses_fN_*_quant/dequant`；没编译时报 "Build cache_dit._C_ops with CACHE_DIT_BUILD_CUDA=1, or disable quant_communicate_kwargs"。
- 有专门的 `_FusedAll2AllComm` 融合 QKV 通道，但只在「量化 + UAA」时启用（见 §4.1）。

### 5.3 Ring P2P

`_RingP2PComm` 用 `batch_isend_irecv` 组一对 `isend`/`irecv`；`send_recv_kv` 一次提交 K 与 V，`batch_send_recv_kv` 把 K/V `cat` 成一条消息（返回时只做 view，**不要 contiguous**，否则会拷空张量导致数值错）。

## 6. Async Ulysses（`transformers/async_ulysses/`）

- `AsyncUlyssesRegistry` 保存 `(类, 方法名) → wrapper`，由 planner 在 `_apply` 里显式 `AsyncUlyssesRegistry.apply(transformer)` 触发（例如 FLUX 的 planner 在 `ulysses_async` 时调用）。
- 它替换的是**模型类的方法**（attention 的 qkv 投影与 attn 调用），用来把通信和计算重叠；只支持 diffusers 模型，非 diffusers 类直接 `ValueError`。
- 已注册：flux / flux2 / qwen_image / zimage / longcat_image / ovis_image / controlnets（含 zimage_controlnet）。
- 与 `_All2AllComm` 的关系：wrapper 内部仍调 `send_q/k/v`，只是把 wait 挪到计算之后。

## 7. CP × cache 的三条交互

1. **`Bn_compute_blocks` 下限**：planner 若在最后一块 gather（MOVA / Kandinsky6 / StableAudio3 设了 `_cp_requires_min_bn_blocks = 1`），`DBCacheConfig(Bn_compute_blocks=0)` 会直接 raise。原因：cache 命中时只执行 `[Fn, N-Bn)` 里的尾部块，`Bn=0` 意味着最后一块永不执行，gather 不发生。
2. **split/gather 只能有一个 owner**：hook 是模块级常驻，`mock.patch` 只换 block 列表不会摘 hook。既手工切又挂 hook = 双切；既手工 all-gather 又挂 gather hook = 双 gather。
3. **compile**：UAA 依赖 `capture_scalar_outputs`（torch≥2.10 在 `compile/utils.py` 自动开）；`_all_gather_anything` 被 `@torch.compiler.disable` 包住，因为它的 `_gather_size` 是真实通信、dynamo 无法 fake。

## 8. 排障表

| 症状 | 先查 |
|---|---|
| `Context parallelism requires a cache-dit registered attention backend` | `--attn-config type=X` 是不是 diffusers-only 名字（`_native_cudnn`）；换成 `native`/`flash`/`sage`/`ffpa*` |
| `... which does not support context parallelism` | 该 backend 的 `supports_context_parallel=False`（如 `_flash_3` 之外的假想 backend、或未注册的 proxy） |
| 形状对但数值错 | 双切/双 gather；processor 自己做了 a2a 又传了 `parallel_config` |
| `Tensor size along dimension to be sharded must be divisible by mesh size` | 非 UAA 下序列/head 不整除；在该 CP 命令里追加 `ulysses_anything=true`（如 `--parallel-config 'ulysses=2,ulysses_anything=true'`）或换 mesh |
| `Cannot create a submesh from a submesh` | torch < 2.10 的 hybrid mesh |
| `_All2AllComm metadata is not initialized` | 直接调了 `send_o` 而没有先 `send_q/k/v` 或 `init_meta` |
| Ring 报 `return_lse is not supported` | backend 无 LSE，或 `cp_gqa_strategy` 用了 group-aligned |
| `send_o requires chunk_id=...` / `wait_o requires ... output chunks` | head-chunk 必须严格按 chunk 顺序 wait QKV→forward→send O；每个 comm 只服务一轮 forward |
| `ulysses_head_chunk ... dense MHA` / `fp16 or bf16` | 该通用流水仍限制 dense MHA 与 FP16/BF16 通信；具体 head_dim、序列和硬件限制看所选普通 backend |
| `flashinfer ... requires B=1` / `pure Ulysses` | FlashInfer opt-in 首版只接 B1 dense FA2 和纯 Ulysses；不要传 B2、Ring 或 CP-GQA |
| `every rank ... same head-group schedule` | CP 组内各 rank 解出的 `G`/形状不一致（卡型号、SM 数、B、S_LOCAL、head 数、CP 度），A2A 次数会不匹配 |
| `Bn_compute_blocks >= 1` 报错 | 见 §7.1，设 `Bn_compute_blocks=1` |

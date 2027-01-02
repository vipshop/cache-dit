---
name: cache-dit-quantization
description: 'Use when choosing, using, extending, or debugging Cache-DiT quantization: TorchAO FP8/INT8/INT4/NVFP4, cache-dit native FP8/NVFP4, SVDQuant PTQ/DQ, QuantizeConfig / backend selection / regional quantize / precision plan / per_tensor_fallback, per-layer accuracy observers, and the cache-dit-convert quantized-pipeline serialization/reload workflow. User docs: docs/user_guide/QUANTIZATION.md.'
argument-hint: 'Describe the target model and GPU, the quantization type or backend, the accuracy/memory/latency goal, and whether serialization, observers, or a new backend is involved.'
user-invocable: true
---

# Cache-DiT 量化与后端接入

## 0. 任务路由

| 任务 | 判断依据 | 读哪里 |
|---|---|---|
| 选一种量化 / 跑通量化 | 只是调用 `enable_cache` / `quantize` | §2、§3；用户文档以 `docs/user_guide/QUANTIZATION.md` 为唯一权威 |
| 调精度与显存 | 要动 regional / exclude / precision plan / fallback / observer | §4–§6 |
| 接入新量化后端或新 PTQ 工作流 | 要新增 `src/cache_dit/quantization/<backend>/` 或改共享 config/dispatch | §7–§11 |
| 改 SVDQ 算子或 GEMM 本身 | 动 `csrc/kernels/svdq/` | 走 `cache-dit-custom-kernel`，本 skill 只管工作流与配置 |
| 推进下一步路线图 / ConvRot-NVFP4 原型 / 修量化断链 bug | 用户要求「逐个做」或问后续规划 | §13（含已拍板排除项，避免重复立项或做 ModelOpt 导入） |

代码、文档、CLI 三处描述同一个量化能力时，**先改 `docs/user_guide/QUANTIZATION.md`，再同步本 skill**；本 skill 只做索引与判据，不复制整段用户文档。

## 1. 代码地图

| 位置 | 职责 |
|---|---|
| `src/cache_dit/quantization/config.py` | `QuantizeConfig` 全部字段 + `svdq_kwargs` 的集中校验（`_resolve_svdq_*`）、`DEFAULT_EXCLUDE_LAYERS` |
| `src/cache_dit/quantization/backend.py` | `QuantizeBackend` 枚举（`AUTO`/`TORCHAO`/`CACHE_DIT`/`MINDIESD`/`NONE`）与字符串别名解析 |
| `src/cache_dit/quantization/dispatch.py` | 公共 `quantize()` / `load()` / `remove_quantization_stats()`，按 backend 分派 |
| `src/cache_dit/quantization/torchao/` | TorchAO online 路径：`quantize_ao.py`（quant_type → AO config、过滤与 fallback）、`scaled_mm.py` |
| `src/cache_dit/quantization/mindiesd.py` | Ascend 动态 INT8 的运行时检查、BF16 层筛选和 `fallback_layers` 映射 |
| `src/cache_dit/quantization/fp8/` | cache-dit 自有 online FP8：`quantize.py`（regional/exclude/precision plan/observer）、`linear.py`（`QW8A8Linear`、权重离线量化）、`passes.py`/`fused.py`（`fp8_fused_mlp` 结构 pass 与运行时融合，含 FLUX.2 gate-first 与单流 SwiGLU+concat） |
| `src/cache_dit/quantization/svdquant/` | SVDQuant：`ptq.py`（校准 + 序列化 + load）、`quantizer.py`（DQ/PTQ 量化数学）、`linear.py`/`fused.py`（运行模块）、`fused_w8a8.py`（SVDQ-FP8/W8A8 fused_mlp 运行时与 block 级融合）、`packing.py`/`lowrank.py`/`passes.py`/`dtensor.py` |
| `src/cache_dit/quantization/observers.py` | 逐层精度观察器（默认关闭） |
| `src/cache_dit/quantization/serialization.py` | TorchAO/native/SVDQ 的 component/pipeline manifest、权重与 tensor state 序列化/恢复 |
| `src/cache_dit/quantization/converter.py` | 独立完整 pipeline 转换 CLI（`cache-dit-convert`，TorchAO FP8/NVFP4、native FP8/NVFP4、SVDQ `_dq`） |
| `src/cache_dit/cli/quantize.py` | CLI 参数与 `maybe_quantize_transformer`（`--quantize-config` / `--svdq-config` → `QuantizeConfig`） |
| `docs/user_guide/QUANTIZATION.md` | 用户文档：类型总表、各路径示例、observer 与 converter |
| `tests/quantization/` | 配置、observer、torchao、SVDQ（ptq/dq/quantizer/compile/padding/imports/offload）测试 |

## 2. 支持面（quant_type）

按后端和算法区分量化路径：

- **TorchAO online quantization**（`quant_type` 直接是 torchao 类型）：`float8_per_row`（推荐）、`float8_per_tensor`、`float8_per_block`、`float8_weight_only`、`int8_per_row`、`int8_per_tensor`、`int8_weight_only`、`int4_weight_only`、`nvfp4`、`nvfp4_weight_only`。
- **MindIE-SD online INT8**（`quant_type="w8a8_npu"`，默认选择 MindIE-SD）：Ascend 单卡原生 `generate`、Ray `generate` 与 `serve`。适用范围和示例见 `QUANTIZATION.md` 的 “MindIE-SD dynamic INT8 on Ascend”。
- **cache-dit native FP8 / NVFP4**（`backend="cache_dit"` + 三种 `float8_*` 或 `nvfp4`）：自有量化与 CuTe GEMM；`per_row` = 激活 per-token + 权重 per-output-channel，`per_block` = 激活 `(1,128)` + 权重 `(128,128)` 且逐 K block 重标定。无 torchao runtime 依赖；默认普通 `tp=N` 保留 PyTorch DTensor TP，online native FP8 同时支持 legacy DTensor（`quantization/fp8/dtensor.py`）与显式 native zero-DTensor TP（`tp_overlap=true` / `tp_sequence_parallel=true`，纯本地 `TensorParallelLinear` + `quantization/shard.py`），已序列化的 native checkpoint 支持本地分片重量化；NVFP4（`nvfp4`/`nvfp4_weight_only`，`backend="cache_dit"`）在线路径同样同时支持 legacy DTensor TP（`native_shard.py` 的 `quantize_fp4_linear` 把本地 `Shard(0)/Shard(1)/Replicate` 量化为 `NVFP4ShardLinear`/`NVFP4WeightOnlyShardLinear`，rowwise 本地 GEMM 后 `all_reduce` 再加 bias、恒输出 Replicate 且输入按宽度启发式切片，非 rowwise 仅在 `Shard(0)` 且 `output_replicate` 时 `all_gather`）与 native zero-DTensor TP；`tp_overlap=true` 重叠本身仍需显式 native opt-in；TP 下 `fp4_fused_mlp=True` 在有分片目标时报 `ValueError`，模块内只要有 mesh size > 1 的 `DTensor` 权重（含被 exclude 的层）`QuantizeObserver` 即报 `NotImplementedError`，均在替换前失败；colwise `Shard(0)` 全量 `out_features` 不整除 `tp` 的层与 `_StridedShard`/多维 mesh placement 直接 skip；rowwise 按本地 K 分片量化所以与单卡非逐位一致（colwise 整行量化、逐行 scale 与单卡一致）；`native_shard.dequantize_native_weights` 对 `TpShardLinearMixin` 抛 `ValueError` 防二次 TP re-shard，`save_quantized_component` 目前无分片守卫（会静默存本地分片）故不可直接用于在线 TP 分片模块；TorchAO 默认后端继续支持 DTensor TP（依赖 `per_tensor_fallback` 回退）。在线 TP/2D SP 的 `fp8_fused_mlp=True`（及 `QuantizeObserver`）只支持显式 native zero-DTensor TP，默认 DTensor TP 会拒绝；SM120 TP2/TP4 可通过 `tp_overlap=true` 开启 GEMM + PCIe AR/RS/AG 重叠。`per_tensor_fallback` 仅对 legacy DTensor / TorchAO TP 路径有效。`fp8_fused_mlp=True` 的 pass 返回 `gelu_mlp/gelu_proj/swiglu/swiglu_parallel` 四个计数键：除传统 GELU 与 value-first SwiGLU 外，还支持 FLUX.2（含 FLUX.2-klein）双流 gate-first `Flux2FeedForward`（计入 `swiglu`，走新算子 `fp8_quantize_swiglu_gate_first` 零拷贝读 `[gate|value]`）与单流 `Flux2ParallelSelfAttention`（计入 `swiglu_parallel`，走 `fp8_quantize_swiglu_concat` 一次产出 `to_out` 的 `(qx, sx)`，不拆 QKV/`to_out` GEMM，eager 与 unfused eager 逐位一致）。FLUX.2 这两条 pass 只匹配 plain 非 TP `QW8A8Linear`（`flux2_klein_fused` 下 `swiglu_parallel=0` 仅融合双流；TP-sharded 层全部跳过、模块无其他可融合目标时抛 `ValueError: ... found no supported ...`）；两条 FLUX.2 pass 均在安装时校验 `Flux2SwiGLU.forward` gate-first 源码指纹（换半区或源码不可读则跳过）；单流还要求 stock `Flux2ParallelSelfAttnProcessor` 并校验其 `__call__` 源码指纹（含 QKV/MLP 切分与 `torch.cat` 顺序，不符或源码不可读则跳过并记 `upstream processor source changed`），且未打 async Ulysses patch（KV/`flux2_klein_fused` fused processor/async Ulysses/源码指纹不符跳过并打印一条聚合 skip 日志，运行时遇到 kwargs/training/processor 或类 `__call__` 变化回退 `self._fp8_original_forward`）。两个新 pybind 符号不进全局 `required`（老 `.so` 其余 FP8 功能不受影响），但 pass 安装时缺符号立即报错并给出重编命令。
- **cache-dit native FP6**（`backend="cache_dit"` + `fp6_weight_only` / `fp6_w6a6`，别名 `mxfp6_*` / `w6a6`）：OCP MXFP6 E2M3 packed 代码 + 每 32 K 一个 UE8M0 micro-scale，canonical CUTLASS 128x128 scale atom。`fp6_weight_only` 权重离线打包、激活保持 BF16，由原生 dequant kernel 展开后 `F.linear`；`fp6_w6a6` 动态量化激活并走 SM120 CUTLASS block-scaled collective。两者均为 online-only `QuantizeConfig`（拒绝 `calibrate_fn`/`serialize_to`/`precision_plan`），checkpoint 通过 `save_quantized_component`/`load_quantized_component` 与 `cache-dit-convert --torch-dtype bfloat16` 往返；仅 BF16 源权重、不支持 DTensor/TP 与 fused MLP。
- **SVDQuant W4A4 / W8A8 / W4A8 / W1A4 / W2A4 / W3A4**（`svdq_{int4,nvfp4,fp8,w4a8,w1a4,w2a4,w3a4}_r{rank}[_dq]`，A8 格式 rank 为 32/64/128，W1/W2A4 为 0/32/64/128/256/512）：有 `_dq` 后缀是 DQ（无校准），无后缀是 PTQ（需要校准）。七者共用 `{quant_type}.safetensors + quant_config.json` 与 `cache_dit.load`；manifest 的 `precision` 决定运行时模块与解包路径，不能混用。`config.py::SVDQ_FAMILY_RANKS` 是唯一 rank 权威表（`QuantizeConfig` 在 `serialize_to` 建目录前校验 rank，报错含 `supports rank`）；`w8a8` 归一为 `fp8`、`fp6` 归一为 `w6a6`（`canonical_svdq_manifest_precision`），save/load 按 `(canonical_precision, rank, is_dq)` 比较，别名可交叉加载。8 个家族在线 runtime TP 全部支持 legacy DTensor（`SVDQW4A4ShardLinear` / `SVDQW8A8ShardLinear` / `SVDQW4A8ShardLinear` / `SVDQW6A6ShardLinear` / `SVDQWNA4ShardLinear`）与 native zero-DTensor `TensorParallelLinear`；colwise TP 下非 identity `smooth_strategy` 的 weight span 经 `quantizer.py::compute_local_weight_span` 在 TP group 内 `all_reduce(MAX)` 共享（W4A4 用 `math_dtype`、A8/packed 固定 float32），`smooth_factor`/`smooth_factor_orig` 在各 rank `torch.equal`（规则表 `smooth_factor`/`smooth_factor_orig` 全部 `replicate`）；W4A4/W4A8/W6A6/W1-W3 的分片规则在 `dtensor.py::_SVDQ_PADDED_FAMILY_RULES`，TP 保存/加载按 `(canonical_precision, rank, is_dq)` 比较并按家族规则表拼接/堆叠各 rank 本地 padded shard（拼好的 checkpoint 绑定保存时的 TP degree，必须用相同 TP degree 的目标加载——`load_svdq` 对不匹配的 target TP size 抛 `ValueError`；各 rank 本地形状不一致时 legacy gather 抛 `NotImplementedError`，改用 `_tp_baked_local_shards` / converter `--parallel-config tp=N` 的 per-rank baked checkpoint，仅 `_dq`，也是 rank 本地直读的唯一路径）；`is_offline_svdq_dq_tp_supported` 是 converter `--parallel-config tp=N` 的唯一白名单。W4A8 是 E4M3 激活 + packed E2M1 残差权重；W1/2/3A4 是 E2M1 激活 + 1/2/3-bit packed 残差权重，持久 checkpoint 保持低位宽，forward 用单层瞬时 E2M1 workspace 与 producer 双流并行，再走 W4A4。W1/W2 默认 `packed_a4_stages=3`，在 per-16 FP8 scale 之外增加 2-bit E2M1 exponent（`wmicroscales`）；`packed_a4_inner_group` 默认 4，可显式设 2 让每 2 个 K 元素共享 exponent（W1/W2 三阶段限定，micro 行宽翻倍）。显式 stages=2 回到标准 NVFP4，W3 固定 stages=2/inner_group=4。FLUX 实测 W2 r32+g2 可正常出图（约 5.15GiB/6.78s），但 W1 r32/r64+g2 仍无效。FLUX 实测 rank512 的 LoRA 占 23.2%，W2r512s3 总权重约 9.27GiB 高于 W4A4r32 6.53GiB，只承诺质量救援，不作为省显存配置。唯一公共模块级量化入口是 `wNaN.py::quantize_svdq_wNaN`，加载入口为 `load_svdq`；A4/A8 共用的 PTQ/DQ/checkpoint 家族实现是 `wNaN.py::_quantize_svdq_wNaN`。单层量化器均为私有语义函数：`wNa4.py` 提供 `_quantize_svdq_w1a4/_w2a4/_w3a4/_wNa4`，`wNa8.py` 提供 `_quantize_svdq_w8a8/_w4a8`；A4/A8 注册表统一返回 `(module, config) -> module` 处理器，INT4/NVFP4 由 `wNa4.py::_quantize_svdq_w4a4` 在同一函数内按 config 选择 DQ/PTQ，通用入口不再特判调用约定，也不包含格式量化逻辑；`partial` 仅存在于各格式注册表，用于把私有单层量化器绑定成模块处理器。`wNa4.py` 含 W4A4/W1A4/W2A4/W3A4，`wNa8.py` 含 W8A8/W4A8，`linear.py` 仅为所有 SVDQ Linear 的公共 facade；W8A8 明确拒绝 INT8 源权重。SVDQ-FP8 现支持 `svdq_kwargs["fused_mlp"]=True`（PR #1559，仅 `svdq_fp8_r{32|64|128}_dq`）：W8A8 GEMM epilogue/producer 融合 + FLUX/Qwen block 级融合；full-chain 需 `smooth_strategy="identity"`，`weight`/PTQ `activation` 仅 epilogue 级；不支持 TP-sharded 层；与 W4A4/NVFP4 `fused_mlp` 的差异见 §5.5。

门槛与依赖（细节与最新版本要求见 `QUANTIZATION.md` 的 Overview）：

| 类型 | GPU | 额外依赖 |
|---|---|---|
| float8_*（TorchAO，默认） | >=sm89 | torchao>=0.17 |
| float8_*（显式 `backend="cache_dit"`） | sm120 | 统一 `cache_dit._C_ops` 扩展 |
| nvfp4 / nvfp4_weight_only（显式 `backend="cache_dit"`） | sm120 | 统一 `cache_dit._C_ops` 扩展；在线支持 legacy DTensor TP 本地分片与 native TP |
| int8_* | >=sm80 | torchao（int8 kernel 走 mslk，需另装） |
| int4_weight_only | >=sm90（w4a16 需要 TMA） | torchao（int4 kernel 走 mslk，需另装） |
| nvfp4 / nvfp4_weight_only | >=sm100 | torchao（nvfp4 kernel 走 mslk，需另装；Triton 激活量化 + 动态 per-tensor scale） |
| svdq_int4_* | >=sm89 且排除 sm90（无 INT4 MMA；统一 `_C_ops` 扩展的门槛） | cache-dit CUDA 扩展；支持 default DTensor TP 本地分片与 native TP |
| svdq_nvfp4_* | >=sm120 | cache-dit CUDA 扩展；支持 default DTensor TP 本地分片与 native TP |
| svdq_fp8_*（含 `svdq_w8a8_*` 别名） | >=sm120 | cache-dit CUDA 扩展；仅 BF16 源权重，在线支持 default DTensor TP 本地分片（`SVDQW8A8ShardLinear`）与 native `TensorParallelLinear`；TP 下可保存/加载（各 rank 本地 padded 形状一致时按家族规则拼接/堆叠，须用相同 TP degree 加载；否则用 `_tp_baked_local_shards` / converter `--parallel-config tp=N` 的 per-rank baked checkpoint，仅 `_dq`） |
| svdq_w4a8_* / svdq_w6a6_*（含 `svdq_fp6_*` 别名）/ svdq_w1a4_* / svdq_w2a4_* / svdq_w3a4_* | >=sm120 | cache-dit CUDA 扩展；仅 BF16 源权重，在线支持 default DTensor TP 本地分片（`SVDQW4A8ShardLinear` / `SVDQW6A6ShardLinear` / `SVDQWNA4ShardLinear`）与 native `TensorParallelLinear`；TP 保存/加载规则同 `svdq_fp8_*`（非均匀本地分片须走 baked）；`tp_overlap=true` 下这些家族 fail-closed 抛专用 `ValueError`（仅 W8A8 有 overlap spec） |
| fp6_weight_only / fp6_w6a6（含 `mxfp6_*`、`w6a6` 别名） | sm120（12.0，精确 C++ gate） | cache-dit CUDA 扩展；仅 BF16 源权重，不支持 DTensor/TP 与 fused MLP；支持 component checkpoint 往返 |

分布式（CP/TP）场景优先 float8，避免 TorchAO int4/nvfp4 的运行时不兼容；TorchAO 路径下需避开 **`float8_per_block`**（DTensor + bias 层会被跳过；`per_tensor_fallback` 只覆盖 `float8_per_row` 或显式 `precision_plan`），若需在 TP 下使用 `float8_per_block` 请改用 `backend="cache_dit"` 的 native FP8 路径（default DTensor TP 走 `quantization/fp8/dtensor.py`，native zero-DTensor TP 走 `quantization/shard.py` 本地分片）。

## 3. 公共 API 表面

```python
from cache_dit import QuantizeConfig, QuantizationObserverConfig

cache_dit.enable_cache(pipe, quantize_config=QuantizeConfig(quant_type="float8_per_row"))
quantized = cache_dit.quantize(module, quantize_config)      # 底层入口
restored = cache_dit.load(module, "path/to/cache_dit_quant/component")  # 带 component_manifest 的所有格式；旧 SVDQ file/dir 也支持
```

`QuantizeConfig` 主要字段：

| 字段 | 作用 |
|---|---|
| `backend` | `AUTO`（`quant_type` 以 `svdq` 开头 → `CACHE_DIT`，其余 → `TORCHAO`）/`TORCHAO`/`CACHE_DIT`/`NONE`；显式 `CACHE_DIT` + 三种 `float8_*` 进入自有 FP8，其他组合配置期报错 |
| `quant_type` | 见 §2 |
| `exclude_layers` | 按 state_dict 名排除（默认带 `DEFAULT_EXCLUDE_LAYERS`） |
| `regional_quantize` | 只量化 repeated blocks（默认 True） |
| `repeated_blocks` | 非 diffusers 模型手动指定块名 |
| `filter_fn` | `(module, name) -> bool`，指定后忽略 `exclude_layers` |
| `components_to_quantize` | `list[str]` 或 `{组件: {quant_type: ...}}`，跨 transformer/text_encoder/controlnet |
| `per_tensor_fallback` | fp8 per-row/per-block 不受支持时回退 per-tensor（默认 True；仅默认 PyTorch DTensor TP / TorchAO 路径需要，native zero-DTensor TP 忽略） |
| `precision_plan` | `{层名片段: quant_type}`，粒度最细；TorchAO 下不再依赖 `regional_quantize=True`（`regional_quantize=False` 也生效），值不允许 `bf16`（保留 BF16 用 `exclude_layers`）；native FP8/NVFP4 限各自后端类型；与 `fp8_fused_mlp`/`fp4_fused_mlp` 混格式跳过统计见 §13.3 B-5 |
| `auto_precision` | native FP8/NVFP4 自动 role-group 混合精度；observer 可用 Python-only `score_aggregation=weighted/mean/median/max`（仅 observer）与 `allocator=score/density`（observer/gradient 通用、fixed_role 拒绝；CLI/YAML 仅 fixed_role/replay），默认 weighted+score 保持旧计划；density 用逐层平均相对误差之和并按预算比较 first-fit 与最佳单组；报告记录 `calibration_steps`，exact plan 可持久化并重放（streaming 转换拒绝 `auto_precision` 配置块含 replay；流式 exact-plan 重放走 `--auto-precision-plan JSON`，要求 `--streaming`，与 SVDQ streaming 和 `exact_targets` 互斥，仅普通 `nn.Linear`，源 `topology.world_size` 为 1 或 baked TP 度，manifest 记录按写出 checkpoint topology/层元数据重建的 strict `auto_precision` plan 并哈希进 binding `config_digest` 绑定 resume，loader 校验 schema/几何/native layer map 但不对源 `report` 跑 gradient schema 重校验）；分布式规划在 `S0-bootstrap`（WORLD 上对称解析/校验 group 划分；覆盖整个 WORLD 的 native TP 组仍算 native、不折叠成 WORLD，混合即对称 GroupResolutionMismatch）后按对称 S0..S5 阶段跑在共享 native TP group（否则 WORLD）上，S0 指纹同时覆盖候选元数据与影响生成/执行的 run config，rank0 独选并广播 exact plan/report、replay 仅 rank0 读 plan 文件、world-size-1 已初始化 PG 零 collective；native row-wise 只报 local-row-partial 启发式，legacy DTensor 行/复制 shard 对 live observer fail-closed 且 legacy plan 任何 high=bf16 层一律 S0 拒绝，CP 树内任何 `cp_output---*` gather 使 token 域不可静态证明（`token_domain="unprovable"`）并对 live observer fail-closed；live calibration 可挂起 **pending** cache v2 installer（校准回调期间不 lazy install、不 begin/finish/abort、不记 cached step，挂起是线程局部的，校准前向必须在调用线程执行——跨线程 forward 会在 S2 结束时被发现 installer 已不在 pending、先 release 该 installer（installed=False/released=True，release 失败仅 add_note 不遮蔽主错误）再 fail-closed），已装 cache v2 / cache v1 / compile / offload 与 fused MLP 仍 fail-closed；exact plan 记录逐层 `layer_metadata`（`candidate_names`/`num_params`/`weight_shape`/`low_reason`/`high_reason`/`shard_mode`/`tp_size`/`has_bias` 共 8 键）与 `topology.world_size`，保存/加载与 replay 按 plan 记录和实际模块 native layer map 交叉校验；FP4 recipe 单一规则（base quant_type 声明即保留，high 只看 `plan.high_layers` 实际值，plan 类型集无 nvfp4 而 config 有 recipe 则在生成阶段就报错，与 replay 同源校验），广播 report 与 exact plan 强绑定（`high_quant_type` 由 plan high_layers 推导、`policy`/`exclude_layers`/数值标量校验，S5 从 plan 取 high type 且要求 `plan.fp4_kwargs` 等于由 plan 量化类型与本配置推导的 recipe，fixed_role/observer 日志的 selected 数取自 report.groups[].selected）；**AP-6 `policy="gradient"`（experimental，Python-only）**：单模块/单 rank/非 fused native FP8/NVFP4，候选必须是裸 BF16 `nn.Linear`；`gradient_steps`（默认 1，一步 = 三相位 reference→quantized→reference_grad，`phase_forwards=3*gradient_steps`）、`gradient_consistency=warn|error`（窗口 [0.7,1.3]，不取绝对值、不回落 observer；SM120 实测 consistency 低于窗口（早期 smoke≈0.57–0.69；AP-9 S1 实测 FLUX 0.543–0.594、Qwen 0.443–0.495）会触发 warn，默认阈值故意不放宽）、`gradient_max_host_bytes`/`gradient_max_device_bytes`（host cap 约束本次校准 stash；device cap 约束每个相位**相对相位起点 `allocated` 基线新增的峰值 CUDA allocated 字节** `allocated_delta`，常驻权重与进程先前 allocator 已缓存 `reserved` 块不计入，原始 `allocated`/`reserved` peak 与 `allocated_delta` 一并记录；phase 结束后判定，**不限制用户回调两次测量点之间的瞬时超配**；无 CUDA 设备时设 device cap 直接 fail-closed；`host_stash` ≠ 进程 RSS，`process_memory` 另记 rss/smaps_rollup）；`allocator=score|density` 通用、`score_aggregation` 仍仅 observer；per-layer `score=mean|signed_dot|`、`signed_benefit=mean signed_dot` 仅诊断不参与选择，组 score/benefit 均为成员层幅值之和（density 除以参数），与 observer 同名字段（high/low/budget/groups/selected/total/exclude）并存于 report 且 JSON-safe 有界（不落逐步矩阵），可 dump/load/replay 逐位一致且 replay 不触发任何回调（gradient plan 记 `topology.world_size=1`，更宽拓扑重放按 topology 拒绝）；**replay 侧同样 fail-closed**：plan 载入后的每条重放路径（S0 广播校验 `_validate_replay_plan_data`、`prepare_auto_precision_replay`、`execute_auto_precision_plan`、组件 manifest `_validate_plan_binding`）都重跑梯度 report 有界 schema（顶层与 `gradient` 键集固定、`consistency == mean(consistency_per_step)`、`groups[].selected` 必须与 plan `high_layers` 一致、report high/low 映射须等于 plan），observer/fixed_role 的 replay 兼容性不变；`groups[]` 行在 score/density 两种 allocator 下都带 `benefit`（成员层幅值 score 之和）；unobserved 组 ineligible（`unobserved_gradient`），observed 零梯度仍 eligible，全 no_signal/无观测则硬失败；S0 在变更前 fail-closed：world_size≠1（含 native TP 组）、native/legacy TP、CP output gather/cp_size>1、预量化 all-gather、TP overlap、fused MLP、installed cache v2（含仅由 `_cache_dit_v2_installer_ref` 持有的 installed installer）、cache v1、compile、offload、候选 HookRegistry、脏 `.grad`；pending cache v2 的挂起只包每个 phase 回调（每步 3 次），校准后仍须 pending（跨线程安装则 release 并保主错误）；低面重建逐字节指纹（FP8 `qweight`/`wscales`、NVFP4 另加 `wglobal_scales`），`_finish_live_calibration` 由 observer/gradient 共用，`transaction.commit()` 仍只在 S5 全成功后；CLI/YAML 仍只 fixed_role/replay |
| `calibrate_fn` / `serialize_to` | SVDQ PTQ 的校准回调与落盘路径；Ray 下 `calibrate_fn` 在每个 worker/rank 对称执行（返回值忽略，统计靠 forward hook），多 rank 落盘只由 global rank 0 写 |
| `svdq_kwargs` | SVDQ 后端专用参数（经 `_resolve_svdq_*` 统一校验，含 `streaming`/`calibrate_precision`/`runtime_kernel`/`quantize_device`/`smooth_strategy` 等） |
| `observer` | `QuantizationObserverConfig`（或 CLI dict），默认 `None` = 关闭；多 rank `dump()` 自动写 `<stem>.rank{r}<ext>` 原子落盘并返回真实路径 |
| `verbose` | 打印逐层量化信息 |

CLI：`--quantize-config "k=v,k=v"`（`quant_type`（省略时默认 `float8_per_row`）、`backend torchao|cache_dit`（省略 = AUTO）、`regional_quantize`、`per_tensor_fallback`、`exclude_layers=a+b`、`precision_plan=pattern1:type1+pattern2:type2`（pattern 与 type 间只用 `:` 分隔（首个 `:` 切分）、`+` 分隔多对，不能含 `,`，值不允许 `bf16`；CLI 校验跨后端白名单，Python API `__post_init__` 只查非空字符串与非 `bf16`、具体类型由各后端量化时校验）、`observer=true` 或 `observer=enabled=true+json_path=./obs.json+max_steps=1+keep_refs_on_gpu=false`（CLI 仅支持这 4 个键，`layer_name_patterns` 用 Python `QuantizationObserverConfig`）、`text_encoder=<type>|true`、`verbose`、`fp8_fused_mlp`、`fp4_fused_mlp`、`mxfp4_quantize_device`；除 `text_encoder` 外的任意键都会开启 transformer 量化，`text_encoder` 单独出现时只量化文本编码器；launch YAML `quantize:` 段的 `precision_plan`/`observer` 既可写字符串也可写 mapping，且不会被转成 repr 字符串）/ `--svdq-config "k=v,k=v"`（键 = `svdq_kwargs` 字段，仅 `svdq_*` 类型；layerwise 键不写则继承 `--layerwise-*`）。`--quantize` 开关、类型快捷开关、`--quantize-type`、`--quantize-backend` 等逐项 flag 已移除。转换独立模型用 `cache-dit-convert --svdq-config`（§5.4）。

常用别名：`float8` / `fp8` = `float8_per_row`；追加 `torchao` 或 `cache_dit` 选后端（`float8,cache_dit`、`nvfp4,cache_dit`）；`SVDQ,rank=32` 在 sm120 展开为 `svdq_nvfp4_r32_dq`，否则 `svdq_int4_r32_dq`；`text:float8_wo` = `float8_weight_only`。

## 4. TorchAO online 路径

- 入口：`quantize_ao()` + `QuantizeAOContext`（`torchao/quantize_ao.py`），负责 quant_type → AO config、`filter_fn`/fallback 过滤、模块替换。
- `int8/int4/nvfp4` 的 kernel 由 mslk 提供（torchao 侧依赖，本仓不 import）；`nvfp4` 固定 `use_triton_kernel=True`、`use_dynamic_per_tensor_scale=True`，与 `svdq_nvfp4_*` 是两条不同实现，精度/性能结论不能互相套用。
- `per_tensor_fallback` 只对 fp8 生效（int8 未实现回退）；默认 DTensor TP 下 `RowwiseParallel` 层常需要它。native zero-DTensor TP（`tp_overlap=true` / `tp_sequence_parallel=true`）直接量化本地层，无需该回退。
- 可直接 online quantize，也可通过 `cache-dit-convert` 序列化 FP8（per_row/per_tensor/per_block/weight_only）与 NVFP4（动态/weight_only）。TorchAO INT8/INT4 不可走该 checkpoint 工作流。
- 保存用 TorchAO tensor-subclass flatten/unflatten；加载 component dir 时恢复真实 tensor subclass。TorchAO 0.18 的 allowlist 缺 `PerBlock`，loader 必须注册官方 `torchao.quantization.PerBlock`，不能自造替代类。
- `cache_dit.load(module, component_dir)` 只认带 `component_manifest.json` 的通用组件目录；单个旧 SVDQ 文件/目录仍走原入口。不要对 `QuantizeConfig(backend=TORCHAO)` 调 `load()`。

## 5. SVDQuant W4A4 / W8A8：PTQ 与 DQ

### 5.1 选 PTQ 还是 DQ

| | PTQ（`svdq_*_r{rank}`） | DQ（`svdq_*_r{rank}_dq`） |
|---|---|---|
| 需要校准数据 | 是（`calibrate_fn`） | 否 |
| 产物 | 可 `serialize_to` 落盘并 `load` | 可直接运行，也可 `serialize_to` 落盘并 `load`（few-shot 延迟路径除外） |
| 适用 | 想要更高精度、可复现交付 | 想零数据、直接开箱 |

两者共享 runtime：`runtime_kernel` 只接受 `None/native/cute`；`None` 一律解析为 `native`（`svdquant/linear.py` 实际实现；`config.py` 里 "NVFP4 -> CuTe" 的注释是过期描述，别照抄），`cute` 是显式 opt-in 验证路径，且要求 `precision="nvfp4"` + `torch_dtype=bfloat16`。SVDQ-FP8 的 `fused_mlp=True` 不使用这两个 selector：`runtime_kernel`/`lora_layout` 必须保持默认（走 CuTe W8A8 runtime），显式设置会被 config 拒绝（见 §5.5）。

### 5.2 PTQ 流程要点

1. 用 float 模型 + 校准回调收集统计（回调签名见 `QUANTIZATION.md` 的 PTQ 示例）；或者用 `svdq_kwargs["calibration_spans_path"]` 指向 `build_svdq_calibration_spans` 产出给 calibration-span sidecar（二者互斥、缺一报错，见 §5.4.1）。sidecar 路径下量化不跑任何 forward、不注册 hook，且 8 个 family 都允许 `serialize_to=None`（纯内存）。
2. `QuantizeConfig(quant_type="svdq_int4_r128", calibrate_fn=..., serialize_to=...)` → `cache_dit.quantize`。
3. 落盘是确定性文件名 + colocated manifest（`quant_config.json`）；`cache_dit.load(module, path)` 支持 config / 文件 / 目录三种输入，**先校验元数据再改模块**。checkpoint 里 `calibration_spans_path` 一律被剥离，只记 `calibration_spans_sha256`，所以删掉 sidecar 目录后仍可加载。
4. 量化完成后释放校准产物（`remove_quantization_stats`）。

### 5.3 smooth 策略（PTQ 与 DQ 不同）

`smooth_strategy` 总体合法值：`activation`、`identity`、`weight`、`weight_inv`、`few_shot`，但两侧可用集是互斥的：

- **PTQ 只接受 `activation`**（校准派生平滑）；传其他四个值会在 config 校验阶段直接 `ValueError`。
- **DQ 不接受 `activation`**（`quantizer.py` 会拒绝），只能用 `identity`（DQ 的默认）/`weight`/`weight_inv`/`few_shot`。

`few_shot` 是"先跑若干次真实 forward 再量化"，其 `few_shot_steps` 计数是**累积在同一 armed 模块上的**（同一 pipeline 跑两次 50 步 ≈ 100 次 forward），relax 策略见 `_SVDQ_FEW_SHOT_RELAX_STRATEGIES`。`few_shot` 与 `--compile-config 'transformer'` 组合时有专门的延迟 compile 顺序，改动前先看 `QUANTIZATION.md` 对应小节。

### 5.4 converter CLI

`cache-dit-convert`（或 `python3 -m cache_dit.convert`）一步完成"加载 float pipeline → 量化 transformer(s) / 可选主 text encoder → 保存完整 pipeline"。普通（非 `--streaming`）转换里 SVDQ 仍只支持 `_dq`，无需校准数据；PTQ 走 Python 校准流程，或用 `--streaming` + calibration-span sidecar 走 bounded-memory 流式 PTQ（见 §5.4.1）。参数与示例见 `QUANTIZATION.md` 的 "Quantized Pipeline Converter CLI"。重载直接 `cache_dit.generate/serve <save_dir>`，不可再次传 `--quantize-config`。TorchAO checkpoint 支持 `tp=N` 与 `ulysses=N,tp=N`：不带 `--parallel-config` 时，加载会反量化、按 TP 计划切 bf16、再对各 rank 的本地 shard 重新量化（shard 级 scale 可能与单卡略有差异）；native FP8/NVFP4 checkpoint 走同样的本地 shard 重量化路径。加 `--parallel-config 'tp=N'` 则在 convert 阶段完成切分与量化（目前仅 TorchAO NVFP4），按 `cache_dit_quant/<component>/tp{N}/rank{R}/` 存 per-rank 分片并把 layer plan 写进 component manifest，serve 时必须同 `tp=N`（CP 可运行时追加），加载只按 plan 还原分片、不再反量化/重量化/重跑 planner；convert 的 TP worker 自动拉起，不需要手写 torchrun。

- 独立 `--save-dir`：先预检磁盘，再完整复制源目录；逐字节校验后只删除已量化组件的旧模型权重和分片索引。空间不足时复制前退出并提示原地命令。
- 原地 `--save-dir MODEL_DIR`：不复制、不删除、不改写源文件，只新增 `cache_dit_quant/` 与根 `quant_manifest.json`；原浮点权重保留，总磁盘占用增加。
- 两种模式都把量化 config、manifest 和权重写到 `cache_dit_quant/<component>/`。`source_model` 只用于模型选择与溯源；搬迁后不读取原源目录或 Hub 权重。

### 5.4.1 流式转换（`--streaming`）

`cache-dit-convert --streaming` 原地把 float transformer 逐层量化成多分片 streaming checkpoint，全程只用 `safe_open.get_slice` + 逐张量 SHA-256 索引 + journal，不物化整层 float 权重。支持面：native FP8/NVFP4、**全部 8 个 SVDQ family 的 DQ**（`smooth_strategy` 取 `identity`/`weight`/`weight_inv`），以及**全部 8 个 family 的 PTQ + calibration-span sidecar**（见本节末尾「streaming SVDQ PTQ」）。

`--quantize-config` 的 `quant_type` 白名单（`config_specs.py` 的 `TRANSFORMER_QUANT_TYPES`，来自 `config.SVDQ_PTQ_QUANT_TYPES`）已包含 SVDQ PTQ 拼写（`svdq_<family>_r<rank>`，无 `_dq`），所以 PTQ 请求能走到专用 gate：**缺 sidecar 时 `converter._gate_svdq_ptq_conversion` 用 `parser.error` 报 exit 2**（无 traceback，文案含 `calibration_spans_path` 与 `build_svdq_calibration_spans`）；`--svdq-config calibration_spans_path=<dir>` 存在时该 gate 构造 config 并跑 `support.svdq_streaming_ptq_supported` + sidecar manifest 的 provenance/拓扑/dtype 校验 + `model_index.json` 恰好一个 transformer 组件检查（stub 组件类名也安全），任一不符同样 exit 2。**非 streaming 的 SVDQ PTQ 仍被 converter 拒绝（exit 2）**；只有彻底未知的 quant_type 字符串才在参数解析阶段 exit 1。generate/serve 路径的 `_resolve_cli_quantization` 在模型加载前用 `SvdqPtqCliQuantizationError`（`ValueError` 子类）拒绝 56 个 PTQ 名（`generate.get_model_args`/`serve get_serve_args` 捕获后转 `parser.error` exit 2，converter 通过 `args._allow_svdq_ptq_quantize` 放行到自己的 gate）；`prepare_cli_transformer_quantize_config`/`maybe_quantize_transformer` 也有同一道守卫。`converter._get_args` 里 224 行的 `_dq` 检查现在只拦非 streaming 请求。CLI 的 `_base_svdq_kwargs` 对 PTQ 把 `smooth_strategy` 默认设为 `activation`（DQ 仍是 `identity`），所以 `--svdq-config calibration_spans_path=<dir>` 不必再写 `smooth_strategy=`。

streaming 一律拒绝：`few_shot`、`fused_mlp`、`--auto-precision-plan`、observer、`serialize_to`、`calibrate_fn`、`components_to_quantize`；`--save-dir` 必须等于 `MODEL_DIR`。

落点与契约（改这里前先读）：

- `quantization/streaming/support.py`：唯一支持谓词 `streaming_quant_supported(config, *, serialization_kind=None)`；converter 两个 gate、runner `_validate_streaming_config` 都调它，别在别处复制条件。
- `quantization/streaming/svdq.py`：目标布局来自 `device="meta"` 的真实 family 模块（`build_svdq_layer_entry` 的 `buffers`，含 `shape`/`dtype`/`kind`，绝不硬编码 key 集）；单层量化入口 `quantize_svdq_local_linear` 逐 family 调 online 同一个函数（int4/nvfp4 → `_quantize_from_activation_span`；fp8/w4a8 → `_quantize_svdq_w8a8`/`_w4a8`；w6a6 → `_quantize_svdq_w6a6`；w1a4~w3a4 → `_quantize_svdq_wNa4`，packed 不传 `linear_cls`）。
- colwise span：`runner._reduce_svdq_colwise_spans` 在 Phase C 之后、Phase D 之前（`_sync_phase(..., "svdq-weight-span", _phase_e0)`，仅 `config.is_svdq()` 时插入）。**两步**：先 `svdq.local_svdq_colwise_weight_span`（等价 `compute_local_weight_span(..., colwise_tp_group=None)`，本地 max，无 collective），每层把本地读/形状校验结果经 `all_gather_object` 在 TP group 内交换（`runner._require_tp_group_success`），任意 rank 失败则**所有 rank 干净抛错、不进入 span all_reduce**（单 rank / 无 TP group 时没有对端需要同步，直接把原异常原样抛出，不包成 `RuntimeError`）；全部成功后才 `svdq.reduce_svdq_colwise_weight_span` 做**唯一一次** MAX all_reduce（单 rank 直接返回本地 span，digest 与 TP>1 相同）。Phase E 用 `precomputed_weight_span`，**转换阶段零 collective**；摘要写 journal/digest 的 `colwise_spans`（校验消息固定为 `Resume colwise smooth span digest mismatch`）。摘要公式是 `svdq.colwise_spans_digest(component, [(layer, span), ...])`（payload = `{"component": ..., "layers": [[layer, storage_tensor_sha256(span)]]}`，按 job 顺序）：只有需要预归约 span 的 colwise 非 identity 层才进列表，identity 平滑以及 row/replicate 层都不进；当一个 component 里没有任何层需要共享 span 时，摘要就是空列表的 `colwise_spans_digest(component, [])`。**Phase E0 的 journal 摘要比较只在 `resume=True` 时做**，否则留给 Phase D 的 "artifacts already exist … pass --resume"——所以非 resume 的 `--streaming` 会在 Phase D 报 `FileExistsError` 之前先读一遍本地 colwise 权重算摘要（只读，Phase D 的碰撞守卫之前不写任何东西）；`--resume` 则在重算前就拒绝摘要不符。
- journal：`digests` 现在固定 7 个 key（原 5 个仍严格 `str`；`sidecar`/`colwise_spans` 允许 `None` 或 64-hex）；缺这两个 key 的旧 journal 仍可 resume，native streaming 两者记 `null`。
- manifest：`manifest["svdq"]`（`format_version: 1`）+ `quantized_layers`；索引 key 为 `{_serialize_layer_name(layer)}.{buffer}`（root 用 `__root__`）；每层另记 `shard_mode`（replicate 层不在 `tp_plan["layers"]` 里，loader 靠它区分 replicate 与「plan 缺条目」）；`resolved_svdq_kwargs["quantize_device"]` 记**实际**量化设备，且**每层的 `resolved_svdq_kwargs` 与 block 级完全同一份**（含实际设备；loader 校验两者相等）。
- 直接加载：`serialization._load_streaming_svdq_component`（`_load_svdq_component` 里 `manifest.get("streaming")` 早分支）。加载前先按 meta 布局、tp_plan（含 replicate 层）、index key 集合做 preflight，再逐张量 `get_slice` + 校验 sha256，`load_state_dict(strict=True)` 后 `_apply_identity_smooth_flag`、钩子迁移，最后 `_replace_tp_bf16_shells` + base 张量赋值；TP>1 由运行时 `apply_tp_plan` 包 `TensorParallelLinear`。`svdq_overrides` 只允许 `runtime_kernel`/`lora_layout`（与 `load_svdq` 同规则，合并后过 `_validate_svdq_runtime_kwargs`）；**其他 key 直接 `ValueError`（列出允许 key），不再静默忽略**；合并后的 kwargs 还要过 `support.svdq_streaming_kwargs_reason(..., recorded=True)`：`fused_mlp=True`、`smooth_strategy='few_shot'`、或 `quantize_device` 不在 `{None, 'auto', 'cuda', 'cpu'}`（manifest 里 `cpu` 是 CPU 转换的合法记录设备）一律 fail-closed。绝不要退回整文件 `load_svdq`。
- 资源报告新增 `svdq_quantized_payload_bytes`/`svdq_source_weight_bytes`/`svdq_payload_byte_ratio`/`colwise_weight_span_source_bytes` 与 `timing.colwise_weight_span_seconds`；`weight_ratio_scope` 自适配 SVDQ 文案。
- 测试：`tests/quantization/test_streaming_svdq.py`（CPU：布局/spec、单层与整组件 state 逐张量 `torch.equal`、journal 摘要、loader preflight、CLI gate）、`test_streaming_svdq_collectives.py`（CPU Gloo 2 rank：colwise span 阶段成功路径、非均匀权重 MAX 归约、迟到/不同层/准备阶段故障、`_sync_phase` 包装与无 colwise 层 component）、`test_streaming_svdq_tp_wrap.py`（CPU Gloo 2 rank：TP2 local_shard 加载 + `apply_tp_plan` 包裹结构，含 `exclude_layers` 的 BF16 分片混合）与 `test_streaming_svdq_tp.py`（GPU：TP1/TP2 parity、resume 矩阵与不对称 resume；TP4/TP8 留作用户窗口）。worker：`_streaming_svdq_worker.py`。
- 已知边界：`int4/nvfp4` 的量化 dtype 由设备决定（`_normalize_dtype(None, device)`，CUDA→bf16，CPU→fp16），所以 CPU 上做 parity 必须显式传 `torch_dtype=torch.bfloat16`；`quantize_device` 在转换配置上只接受 `auto`/`cuda`（streaming 在它运行的设备上分解打包，`cpu` 会在 CLI gate 前被谓词拒绝），但 manifest 记录的实际设备可以是 `cpu`（CPU 转换），load 允许该记录值。

#### streaming SVDQ PTQ（`calibration_spans_path` sidecar）

streaming 永不跑 calibration forward，所以 PTQ 的 per-layer activation span 来自**单独的 sidecar 产物**：`quantization/svdquant/calibration_spans.py::build_svdq_calibration_spans(module, quantize_config, calibrate_fn, sidecar_dir, *, source_fingerprint=None)`。它复用 online 的 collector（W4A4 → `SVDQPTQCalibrator`；其余 7 family → `wNaN.collect_svdq_activation_spans`，两者现在共用同一份 hook 算术），所以 online 消费同一 sidecar 与 `calibrate_fn` 逐位一致。producer 需要 float 模型 + 用户回调，峰值显存 = float 模型 + 有界 span 缓冲，**不受 streaming 内存包络约束**（返回 dict 里给 `producer_peak_rss_bytes`）。

- sidecar 布局：`manifest.json` + 每 rank 一个 `spans_rank<r>.safetensors`（key = `_serialize_layer_name(layer)`，root 是 `__root__`）。`layers[layer]` 记 rank 不变的 `serialize_prefix`/`span_width_kind`/`full_in_features`，**每 rank 细节放在 `layers[layer]["ranks"][str(r)]`**（`local_in_features`/`span_numel`/`span_dtype`/`sha256`）——native TP rowwise 的本地宽度和每 rank span 值本来就不同，扁平 schema 表达不了。`rank_files` 记每个 rank 文件的 SHA-256。其余字段：`schema_version`、quant/canonical 类型、`rank`、`smooth_strategy="activation"`、`calibrate_precision`、`math_dtype`、`torch_dtype`、`alpha=0.5`、`tp_path`（`none`/`native`/`legacy`）、`tp_size`、`tp_group_ranks`、`source_fingerprint`（缺省是模块类名 + 排序后 `(name, shape, dtype)` 参数签名的 SHA-256，只标识结构）、`unobserved_layers`、`producer_cache_dit_version`。
- `sidecar_digest`（`sidecar_manifest_digest`/`calibration_spans_sha256`）= canonical JSON `{schema_version, tp_path, tp_size, tp_group_ranks, manifest_canonical_sha256, rank_files}` 的 SHA-256（`journal.canonical_digest`，`sort_keys=True, separators=(",",":")`）。**只含 hash、不含路径**，所以同一个 sidecar 换目录 digest 不变；它同时写进 journal `digests.sidecar` 与 manifest `svdq.sidecar_sha256`（DQ 仍为 `null`）。`digests` 仍是 **7 个 key**，别加第 8 个。
- 消费侧（online）：`resolve_svdq_sidecar_spans`（`calibration_spans.py`）在量化第一层之前校验 manifest（family/rank/`calibrate_precision`/`math_dtype`/`torch_dtype`/`span_dtype`/`alpha`/拓扑）并验证全部 candidate 层，缺失或 `unobserved_layers` 里的一律 fail-closed（不像 hook 路径那样静默 skip）。span dtype 规则：W4A4 存 `math_dtype`（`low` 为校准 `torch_dtype`，`medium`/`high` 为 `float32`），非 W4A4 存激活本身 dtype（消费侧取候选 linear 权重 dtype，因此 bf16 sidecar 喂 fp32 模型会按 dtype 不符拒绝）。`wNaN._quantize_svdq_wNaN` 与 `wNa4._quantize_svdq_w4a4` 在 `calibration_spans_path` 存在时只换数据来源（后者同样在 `module.eval()` 下量化并在 `finally` 恢复 `training`，且 `calibrate_fn is None` 且无 sidecar 时抛清晰 `ValueError`）。legacy DTensor rowwise 用 `span_width_kind="global"`（producer 按 `local_chunk_bounds` rank 序 `all_gather`+`cat`），切片仍由现有 `slice_rowwise_input` / `SVDQW4A4ShardLinear.slice_input` 做。
- producer TP collective 安全：初始化 dist 后只支持单一 TP 组覆盖整个 world（`dist.get_world_size() == tp_size` 且 `tp_group_ranks == [0..world-1]`），所有 collective 显式传 `group=...`；DP×TP 或不覆盖全 world 的 `tp_group_ranks` 在任何 collective 之前抛 `ValueError`。`rank_payload["layer_shapes"]` 携带本 rank 真实 `local_in_features`/`span_numel`/`span_dtype`/`full_in_features`，`layers[...]["ranks"]` 按各 rank payload 组装（`_build_sidecar_layers`）。`calibrate_fn` 参数可为 `None`（回退到 `quantize_config.calibrate_fn`），与 config 回调不同则抛 `ValueError`。
- 消费侧（streaming）：`streaming/svdq.py::SidecarSpanProvider`（`load_svdq_sidecar_spans` 一次性验证整份 rank 文件，只对 1-D span key 调 `get_tensor`），`SvdqJobContext.activation_span(layer)` → `quantize_svdq_local_linear(..., activation_span=...)` 作为 family worker 的第 2 个位置参数。拓扑规则：`--parallel-config tp=N`（`N>1`）要求 sidecar `tp_path="native"` + 匹配 `tp_size`/`tp_group_ranks`；无 `--parallel-config` 或 `--parallel-config tp=1` 都归一为要求 `tp_path="none", tp_size==1`（`runner.py` 与 `converter.py` 均按 `tp_size > 1` 推导 `tp_path`）；`tp_path="legacy"` 永不流式。两个 sidecar preflight 步骤都包在 `_sync_phase` 里（`_open_streaming_svdq_sidecar_synced` label `"sidecar-preflight"` 在 Phase A 前；`_preflight_streaming_svdq_sidecar_layers_synced` label `"sidecar-layer-preflight"` 在 Phase C 后、Phase E0/D 前），并用 `_consensus_sidecar_digest` 对所有 rank 的 `provider.digest` 做 `all_gather_object` 结果一致性比对（不一致抛含 `sidecar` 和 `digest mismatch across ranks` 的 `RuntimeError`）；layer preflight 用 `manifest=provider.manifest` 消除 TOCTOU 并断言等于 `provider.digest`，journal `sidecar` 与 manifest `sidecar_sha256` 均写这一共识 digest。PTQ streaming 要求**恰好一个 transformer component**（一个 sidecar 覆盖一个模块）。
- 路径剥离：`svdq_path_free_kwargs`（`build_svdq_layer_entry`/`_svdq_manifest_block`）与 `serialization._config_snapshot` 都去掉 `calibration_spans_path`；`ptq._filter_serialized_svdq_kwargs` 也 pop 它，并新增 `_calibration_spans_digest` → `calibration_spans_sha256` 写进 safetensors metadata 与 `quant_config.json`。因此 config/journal digest 不含绝对路径：sidecar 搬到新目录后 `--resume` 仍成功（有测试）。
- inference load：manifest 快照里既没有 `calibrate_fn` 也没有 sidecar 路径，所以 `_restore_config` 用私有 `QuantizeConfig._svdq_inference_load`（不在 `QUANTIZE_PARAM_SPECS`，`_config_snapshot` 视作 transient，`__post_init__` 末尾复位；`_restore_config` 从 snapshot 里先 pop 再按参数写入，防止 manifest 自助开启）跳过 PTQ 的 calibration-source 校验；`_load_streaming_svdq_component` 和非 streaming 的 `_load_svdq_component` 都用 `_is_svdq_ptq_quant_type` 判断传入 `svdq_inference_load`，因此 `save_quantized_component`/`save_quantized_pipeline` 保存的 PTQ 组件在删掉 sidecar 后也能由 `load_quantized_component`/`load_quantized_pipeline_components` 加载。`_load_streaming_svdq_component` 放宽 DQ-only gate 到 `is_svdq_dq() or is_svdq_ptq()`，`_validate_streaming_svdq_block` 要求 PTQ manifest 的 `sidecar_sha256` 非空。
- 配置面：`_SVDQ_KWARGS_DEFAULTS["calibration_spans_path"]=None` + `SVDQ_PARAM_SPECS` 同序新增（`test_param_specs_match_quantize_config` 靠它过）；**不要放进 `config.py` 的 `unsupported` dict**（那个 dict 会禁止非默认值）。PTQ 分支：`calibrate_fn` 与 `calibration_spans_path` 互斥、二者缺一报错（文案提 `build_svdq_calibration_spans`）、`serialize_to=None` 只在 `calibration_spans_path` 存在时放开（FAMILY 白名单外仍保留原 `serialize_to must be set for SVDQuant PTQ workflow.`）、sidecar 目录/manifest/schema 在 `os.makedirs` **之前**校验。DQ 分支拒绝 `calibration_spans_path`。
- `wNa4.py` 的保存守卫改成 `if quantize_config.serialize_to is not None:`（原来 `if not is_dq or ...` 会让 PTQ 在 `serialize_to=None` 时崩）；现在 8 个 family 的 in-memory PTQ 都可用。
- 测试：`tests/quantization/test_svdq_calibration_spans.py`（CPU：config 矩阵/XOR/makedirs spy、span 算术三方 `torch.equal`、sidecar 布局与篡改矩阵、8 family online sidecar vs `calibrate_fn` 逐位、`serialize_to=None`、删 sidecar 后 `cache_dit.load`、alias 拼写互换）、`tests/quantization/test_svdq_streaming_ptq.py`（CPU：谓词、binding 路径剥离与 `expected_geometry`、8 family 整组件 state 逐张量 `torch.equal`、manifest/journal sidecar digest、sidecar 搬迁与 `Resume sidecar mismatch`、preflight 拓扑/层覆盖、CLI gate）、`test_streaming_svdq_ptq_tp.py` + `_streaming_svdq_ptq_worker.py`（GPU：TP1/TP2 8 family parity、TP2 同 sidecar `--resume` 与 fresh 逐张量 `torch.equal` + 换不同内容 sidecar `--resume` 子进程失败且报 `Resume sidecar mismatch`、worker argv/env 纯函数 CPU 单测、TP4/TP8 硬件窗口默认 skip；CPU Gloo `mp.spawn` 2-rank sidecar `_sync_phase` / 跨 rank digest 一致性测试在 `test_svdq_streaming_ptq.py`）。

### 5.5 SVDQ fused_mlp：W8A8（FP8）vs W4A4（INT4/NVFP4）

使用方式：`QuantizeConfig(quant_type="svdq_fp8_r128_dq", svdq_kwargs={"fused_mlp": True, "smooth_strategy": "identity"})`，或 CLI `--quantize-config quant_type=svdq_fp8_r128_dq --svdq-config fused_mlp=true`；`cache_dit.load(float_model, config)` 在 `fused_mlp=True` 时自动重放 pass（load 时在 eval 下应用再恢复 training 标志）。`fused_mlp` 只对 `precision="fp8"` 放开，`w4a8`/`fp6`/`w6a6`/`w1a4~w3a4` 仍拒绝。

| 维度 | SVDQ-FP8（W8A8） | SVDQ-W4A4（INT4/NVFP4） |
|---|---|---|
| 格式 / runtime | 仅 `svdq_fp8_r32/r64/r128_dq`；CuTe W8A8 runtime；拒绝 `runtime_kernel`/`lora_layout` 非默认、`layerwise_offload`；TP-sharded 层跳过 | `svdq_int4_*`/`svdq_nvfp4_*`；`runtime_kernel=native/cute`、`lora_layout=native/row_major` 可选；FlashInfer runtime 拒绝 `fused_mlp` |
| 结构 pass | **3 个**：`fused_gelu_mlp`（tanh GELU）、`fused_gelu_proj`（tanh GELU，single-stream concat）、`fused_swiglu_mlp`（仅独立 gate `proj/gate_layer/out` + SiLU） | **4 个**：上述 3 个 + `fused_geglu_mlp`；`fused_swiglu_mlp` 还覆盖 half-split、FLUX2/3 gate-first packed、更多投影别名，`gate_act` 支持 silu/gelu_tanh/exact gelu |
| 模型专属 block 级融合 | ✅ FLUX 双流/单流与 Qwen-Image 2.1 block forward 重绑：复用 qk norm+RoPE、LN+modulation 核，把 attention 输出和 MLP 输出的 residual gate 折进 GEMM epilogue；Qwen 还有 QKV 共享 producer + merged QKV（eager） | ❌ 仅 MLP 级 forward 替换，无 block 级 attention/norm/residual 融合 |
| GEMM epilogue 模式 | **7 种**：0 plain、1 GELU、2 SiLU、3 `BF16(acc)*side`、4 residual gate（`svdq_gemm_w8a8_residual`）、5 merged gate+up（`svdq_gemm_w8a8_gate_up`）、6 fused QKV（`svdq_gemm_w8a8_qkv`，eager；compile 禁用） | GELU dense/qout epilogue（`qout/oscales` 4-bit pack，`write_dense=False`）、低层 `fuse_silu` dense-only；无 residual gate / merged gate+up / QKV |
| Producer 融合 | **3 类**：plain + `partial_amax`（消费上一层局部 amax，跳过独立 amax kernel）、concat（`svdq_quantize_w8a8_concat`）、D-only（`svdq_lora_down_w8a8`） | **1 类**：`fuse_glu`（gate 在 down producer 内，`gate_act` + `gate_first`） |
| 全链约束 | `smooth_strategy="identity"` 才有 merged gate+up / partial_amax / concat / QKV 共享；`weight` 与 PTQ `activation` 仅 epilogue 级融合；训练态/active dropout/非 BF16/非 CUDA 回退原 forward | 行主序 D 链要求 identity per-rank scales；native/CuTe 与 native/row_major 均支持 |
| 显存 / 数值要点 | merged gate+up 为非持久 buffer，复制 gate+up 权重（Qwen-Image 2.1 32 层约 3.0 GiB，实测 compile 峰值 +3.25 GiB，预算 ≤4 GiB）；Qwen 复用算子遵守 `CACHE_DIT_FUSED_OPS`；FLUX norm 核只在 `torch.compiler.is_compiling()` 下启用；Qwen gated residual 保留 eager 表达式（compile 由 inductor 融合），避免现有 kernel 的 FMA 单舍入 1 ulp 差异 | 无 merged 权重复制；e2e 图像 PSNR 受 SVDQ 原子顺序噪声影响，不能作为等价性判据 |

实现落点：`svdquant/fused_w8a8.py`（block/MLP 融合与运行时）、`passes.py`（block/MLP pass 绑定）、`kernels/svdquant.py`（新 W8A8 op wrapper）、`csrc/kernels/svdq/cute/fp8/`（epilogue/producer）。验收测试见 `tests/kernels/test_svdquant_fp8_fused.py`、`test_svdquant_fp8_fused_chain.py`、`tests/quantization/test_svdquant_fp8_fused_passes.py`。

## 6. 逐层精度观察器（默认关闭）

`QuantizeConfig(observer=QuantizationObserverConfig(...))` 会把每个量化 linear 用 bf16 重算并统计误差：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `False` | 唯一开关，关闭时零开销（不做模块遍历、不挂 hook） |
| `json_path` | `None`（落到 `./quant_observer.json`） | 聚合结果落盘位置 |
| `max_steps` | `1` | 每 N 次 transformer forward 刷新一次，`<=0` 只在退出时 dump；退出时若自上次刷新后还有新样本会补写一次 |
| `keep_refs_on_gpu` | `False` | 参考权重常驻显存（快，但约翻倍权重显存） |
| `layer_name_patterns` | `None`（观察全部量化 linear） | 正则（`re.search`）过滤层名，过滤发生在快照之前 |

用途是定位"哪个层掉精度"，不是质量门禁；报告产物不要写进 pass/fail 判据。
MindIE-SD W8A8 通过 Python API 启用观察器，按量化资格和层名正则共同过滤。
运行方法见 [MindIE-SD dynamic INT8 on Ascend](../../../docs/user_guide/QUANTIZATION.md#mindie-sd-dynamic-int8-on-ascend)。

## 7. 接入新量化后端 / 新 PTQ 工作流：设计原则

`torchao`（tensor-subclass checkpoint）、cache-dit native（packed buffer checkpoint）与 `svdquant`（PTQ/DQ 原生 checkpoint + base weights）共用完整 pipeline manifest，但底层格式不同，**按格式选参照，不要机械照搬或混用 loader**。

1. **公共 API 对称**：`quantize` / `load` / `QuantizeConfig` 同一层；有 save 就必须有对等的 load。
2. **后端参数集中校验**：新增字段优先进 `svdq_kwargs` 式的作用域字典（配 `_resolve_*` 校验），不要往顶层堆字段。
3. **内部机制私有**：calibrator、observer、context、packer 不进 docs 与集成测试。
4. **序列化确定**：确定性文件名 + manifest + 元数据先校验再改模块；load 路径解析收敛到一处。
5. **慢测必须 opt-in**：默认跑快的公共 API 测试；pipeline/compile/大模型对比用环境变量门控。

同时明确：cache-dit 的量化算子目前全是 CUDA/CuTe C++ 实现（详见 `cache-dit-custom-kernel` 的算子形态说明），不要引入 Triton 后端；CuTe DSL 若将来引入，需按该 skill 的要求补齐注册与构建链，而不是在量化路径里单独加一条。

## 8. 文件落点

| 改动 | 位置 |
|---|---|
| 通用配置字段与校验 | `src/cache_dit/quantization/config.py` |
| 后端解析 | `src/cache_dit/quantization/backend.py` |
| 公共分派 | `src/cache_dit/quantization/dispatch.py` |
| 包导出（公共 API 变化时） | `src/cache_dit/quantization/__init__.py`、`src/cache_dit/__init__.py` |
| 后端实现 | `src/cache_dit/quantization/<backend>/{ptq.py,quantizer.py,...}` |
| SVDQ calibration-span sidecar（producer / loader / 校验） | `src/cache_dit/quantization/svdquant/calibration_spans.py` |
| 用户文档 | `docs/user_guide/QUANTIZATION.md` |
| 测试 | `tests/quantization/test_<backend>_*.py` |

只有跨多个测试文件复用时才新建共享测试工具（现状：`tests/quantization/_svdq_test_utils.py`、TP 保存/加载子进程 worker `_svdq_tp_save_load_worker.py`）。

## 9. 序列化与 load checklist

1. checkpoint 文件名确定性；
2. 目录加载时同目录有 manifest；
3. load 接受 config / 文件 / 目录，但只有能无歧义解析时才接受；
4. 元数据校验先于模块改写；
5. quant_type 不匹配报清晰错误；
6. manifest 缺失/损坏报清晰错误；
7. 往返测试证明 load 后输出与量化后一致。

## 10. 测试策略

现有文件（按用途）：

| 文件 | 覆盖 |
|---|---|
| `test_quantize_config.py` | `QuantizeConfig` 字段与校验、`svdq_kwargs` 拒绝非法值 |
| `test_quantize_observers.py` | observer 开关、正则过滤、dump 内容 |
| `test_torchao_int8.py` / `test_torchao_nvfp4.py` | TorchAO int8 / nvfp4 路径 |
| `test_fp4_backend.py` | native NVFP4 online / weight-only / fused MLP、DTensor TP 本地分片单测与 2 卡 SM120 集成（逐位 oracle / compile） |
| `test_svdquant_ptq.py` | PTQ 公共 API、序列化与 load 往返、元数据失败 |
| `test_svdquant_dq.py` | DQ 公共 API、CLI 映射、smooth 策略、layerwise offload 相关 |
| `test_svdquant_fp8_serialization.py` | FP8 DQ/PTQ checkpoint 往返、三种 load 入参、CPU 格式路径、坏 manifest、compile |
| `test_svdquant_fp8_fused.py` / `test_svdquant_fp8_fused_chain.py` | W8A8 epilogue/producer/merged gate+up/QKV 数值对拍与 FLUX/Qwen block 级融合链（含 compile） |
| `test_svdquant_fp8_fused_passes.py` | W8A8 结构 pass 命中/跳过、merged buffer 生命周期、`install_fused_modules` 与 `remove_quantization_stats` 交互 |
| `test_svdquant_w4a8.py` / `test_svdquant_w4a8_serialization.py` | packed E2M1 位型、混合 GEMM、producer、compile 与 W4A8 checkpoint 往返 |
| `test_svdquant_wNa4.py` | W1/W2/W3 pack/unpack 与 packed GEMM 对展开 W4A4 的逐位 oracle |
| `test_svdquant_quantizer.py` / `test_svdquant_padding.py` | 量化数学、padding 行为 |
| `test_svdquant_compile.py` | 量化 + `torch.compile` 组合 |
| `test_svdquant_imports.py` | 扩展缺失时的 import/错误路径 |
| `test_layerwise_offload.py` | layerwise offload 交互 |
| `test_serialization.py` | TorchAO/native/SVDQ 组件与完整 pipeline 往返、meta materialization、RoPE 属性、坏 manifest |
| `test_convert_cli.py` | convert 参数、完整 pipeline 落盘与非法组合 |
| `test_quantized_pipeline_cli.py` | generate/serve/Ray 的量化目录选择、恢复与重复量化/TP/LoRA 等守卫 |
| `_svdq_test_utils.py` / `_svdq_tp_save_load_worker.py` | 共享测试工具；TP 保存/加载用的子进程 worker |

要求：

- 快测默认跑：公共 API 替换了预期层、save/load 往返、配置拒绝非法组合、目录/文件/config 三种 load、坏元数据、exclude/filter 行为。
- 慢测 env-gated 且分开：真实 pipeline 集成、序列化+重载闭环、一个主质量门、性能/显存单列报告。
- compile 测单独门控，不与慢测混跑。
- 大产物落 `.tmp/tests/...`；确定性 seed；benchmark 表只是报告，不做 pass/fail。

## 11. 常见坑

1. **`QuantizeConfig` 与旧 kwargs 混用**：同时传 `quantize_config` 和 kwargs 时 kwargs 被忽略（只 warn），会被误当成生效。
2. **通用 `load` 的目录层级**：TorchAO/native/SVDQ 都可用 `cache_dit.load(module, cache_dit_quant/<component>)`；不要把完整 pipeline 根目录传给单组件 `load`，完整目录交给 generate/serve。TorchAO INT8/INT4、MXFP4 与 few-shot 仍不可离线转换。
3. **`per_tensor_fallback` 只管 fp8**，且默认开启；关闭后默认 DTensor TP 的 `RowwiseParallel` 层不再量化（保持 bf16 并被跳过，覆盖率下降）；native zero-DTensor TP（`tp_overlap`/`tp_sequence_parallel` 显式 opt-in）不受该开关影响。
4. **TorchAO int4/nvfp4 对分布式组合限制较多**（native `backend="cache_dit"` 的 `nvfp4`/`nvfp4_weight_only` 与 native FP8 均已支持 legacy DTensor TP 本地分片与 native TP），复杂 CP/TP 组合先降到 float8 验证框架再谈低比特；TorchAO float8 下避开 `float8_per_block`（TorchAO 分布式暂不支持），native `backend="cache_dit"` 的 `float8_per_block` 已支持 TP 本地重量化。
5. **`few_shot` 的 forward 计数是累积的**，同一模块多次 pipeline 调用会提前触发物化。
6. **`svdq_int4_*` 在 Hopper（sm90）不可用**，构建期就会被 SKIP。
7. **observer 默认关闭且不在质量门禁里**，别把它的 JSON 当成验收数据。
8. **fp8 × compile 组合要单独验证语义**（历史上有过数值/图像语义异常），不要只看 latency。
9. **PTQ 与 DQ 的 `smooth_strategy` 互斥**：PTQ 只认 `activation`，DQ 只认 identity/weight/weight_inv/few_shot。
10. 文档与 skill 的 quant_type 表会漂移：发现不一致以 `QUANTIZATION.md` 为准并回来修本 skill。

## 12. 参考触点

- `docs/user_guide/QUANTIZATION.md`（用户视角的唯一权威）
- `src/cache_dit/quantization/config.py`、`backend.py`、`dispatch.py`
- `src/cache_dit/quantization/torchao/quantize_ao.py`
- `src/cache_dit/quantization/svdquant/{ptq.py,quantizer.py,linear.py,fused.py,fused_w8a8.py,passes.py}`
- `src/cache_dit/quantization/observers.py`
- `src/cache_dit/quantization/converter.py`
- `tests/quantization/`

## 13. 下一步路线图与 ConvRot-NVFP4 原型（2026-12-30 用户拍板归档）

本节是已核实的候选队列，供后续会话**按用户指定顺序逐个执行**。

**跟踪 issue**：`#1632`（总路线与进度跟踪；单项 PR 用 `Refs #1632` 关联，不要在部分项未完成时用 `Closes #1632` 提前关掉总 issue）。

每完成一项：

1. 把对应项的 `[ ]` 改为 `[x]`，并在该项后补一行 commit hash / PR 号 / 关键实测数字（若被探针否定而放弃，标 `[~]` 并写明否定证据，不要删除记录）；勾选状态的更新随该项代码 PR 或独立 docs PR 走。
2. 若涉及公开能力或 CLI/序列化语义，同步改 `docs/user_guide/QUANTIZATION.md` 与本 skill 前面的支持面表。
3. 每个任务仍按仓库工作流走：Plan（代码任务过 Review-Plan）→ 实现 → 测试（含「旧实现必须 FAILED」或 spy/反证）→ Code-Review → 本地 commit（push/PR 由用户决定）。

### 13.1 已拍板的边界与定位（不可偏离）

- **cache-dit 定位是自有原生 / PyTorch 原生量化**：新增量化能力优先落在 `backend="cache_dit"`（native FP8/NVFP4/FP6）与 SVDQ，不以 TorchAO 私有 tensor subclass 为新特性主战场（不删已有 TorchAO 兼容）。
- **第 1 波明确不做 ModelOpt 相关项**（2026-12-30 用户明确排除）：不做 `--from-modelopt` checkpoint 导入桥、不消费 `diffusion_step_policy` 元数据、不引入 `nvidia-modelopt` 依赖，也不做 GGUF / AutoRound(GPTQ) 离线导入。
- **不做 INT8（含 ConvRot INT8）**：SM120 上 INT8 与 FP8 E4M3 的 `mma.sync` 同为 `m16n8k32`（同 K 粒度与指令几何），INT8 无算力优势；SM120 无 CUTLASS 3.x INT8 collective（vLLM `scaled_mm_c3x_sm120.cu` 对 INT8 传 `nullptr` 硬报错），`torch._int_mm` 未融合路径在 Ada/5090 实测仅 0.46–0.90× BF16。SGLang ConvRot INT8 宣传的 1.19–1.32× 是 GB200 上对比 BF16，不是对比 FP8/NVFP4。
- **不做 ConvRot-FP8**：E4M3 是浮点（3 位尾数相对精度在正常范围恒定，`amax/448` 后覆盖到约 `amax/28000`），10–50× outlier 不会像 INT8 那样摧毁常规量级元素的精度；本仓 SmoothQuant×FP8（中性/略负）与 QAT 学 scale（0.0–0.11 dB）均已佐证。想降 FP8 误差用现成的 `float8_per_block` 或敏感层 `float8_weight_only`（消掉整个激活量化项）。

### 13.2 ConvRot-NVFP4 原型思路（先看原型探针，再决定写 CUDA）

**为什么只考虑 NVFP4（E2M1）而不是 FP8**：E2M1 正值只有 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` 共 8 档、正常动态范围仅 12×，组内一根尖峰撑大 scale 会把其余 `< amax/12` 的元素直接舍入成 0。DiT 激活的通道 outlier 固定在某些列跨 token 冒尖，切 16 列一组后块间 `block_amax` 不均；组内正交旋转可把固定列尖峰均摊到所有列，使各 16 子块的 `block_amax` 均匀化。反作用也必须正视：E2M1 码表本身的非均匀台阶（Four Over Six §5.1 指出 NVFP4 误差很大部分来自近最大值区间的码表空洞而非 outlier）旋转改不了，且旋转可能把尖峰扩散进原本干净的块抬高其 scale——**净收益必须实测，不能靠推演宣称**。

**原始论文事实核查（勿引二手误读）**：ConvRot（arXiv:2512.03673）正文只有 INT8/INT4/NF4，**没有 FP8 或 NVFP4 实验**。它约 20% 保 INT8 的混合层在**附录里是人工逐层试出的敏感性选择（选最后若干 block 的 `to_out`/`to_v`/`proj_out`/`ff_net_2` 等特定角色），不是纯随机**；且作者发现这些敏感层**没有明显激活 outlier**（重要性来自网络角色）。原文 W8A8 上 Standard(Sylvester) 与 Regular Hadamard 的 PSNR 几乎相同（22.64 vs 22.62 dB）。Four Over Six（2512.02010）也**没有**做 NVFP4 旋转对比实验（§5.2 讲的是 MXFP4 E8M0 scale 表达不了 4/6 比例）。

#### A. 数学与复用契约

- **正则 Hadamard**：基矩阵未归一化 `H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`（每行/列和为 2 = √4），做 Kronecker 幂后整体除以 `sqrt(G)`。`H_G` 对称正交（`H H^T = I`），行列元素和归一化后为 1（把组均值 `μ` 均匀铺到每个坐标，不像 Sylvester 第一行全 1 那样产生 `√G·μ` 尖峰）。**首版只支持 4 的幂 `{64, 256}`**，避免非 4 幂宽度在外部框架构造不一致。
- **group_size 只决定旋转分块宽度，不改量化 scale 粒度**：旋转后仍走 native NVFP4 原有两级 recipe（激活 per-row `gx = row_amax/(6*448)` + per-16 E4M3 `block_scales`，权重同理）。
- **代数恒等**：`(X H_blk)(W H_blk)^T = X W^T`（`H_blk` 为组对角块阵），因此 **GEMM 主循环完全不用改**：在线 producer 输出与 `fp4_quantize` 同格式、同 swizzle 的 `(qdata, block_scales, global_scales)`，直接喂现有 `fp4_gemm` / `torch._scaled_mm`；TP collective、fake tensor、manifest 全部继承。
- **不可绕过的代数约束**：权重离线乘了 `H`，激活在线就必须乘同一个 `H`——**不存在「离线只转权重、运行时零开销」的旋转版本**（若只想离线动权重、运行时零开销，走 §13.3 的 scale 搜索路线）。由于 AdaLN 的逐通道 `γ/β` 与非线性激活不与 `H` 交换，激活旋转必须在线做。

#### B. 第 0 波原型探针（`[~]` P-ConvRot，零新 CUDA）

- [~] **P-ConvRot：ConvRot-NVFP4 纯 Python 原型探针（2026-12-30 探针否定，按红线放弃）**
  - 做法（直接调生产 CUDA 算子，不写 Python 近似量化器）：
    1. 权重离线旋转：`W_rot = (reshape(W.float(), N, K/G, G) @ H_G).reshape(N, K).to(torch.bfloat16)`，包进临时 `nn.Linear` 调生产 `NVFP4Linear.from_linear(...)` 得到 `qweight/wscales/wglobal_scales`。
    2. 激活在线旋转后走生产 kernel：`x_rot = (reshape(x, ..., G) @ H_G).to(torch.bfloat16)`，调生产 `fp4_quantize` 与现有 Linear/GEMM 路径对拍（探针做了 BF16 中间舍入，属于保守下界；生产 producer 可在 FP32 直接量化只会更好）。
    3. 同步用直接矩阵乘/生产 GEMM 检查数值：对拍 `X W^T` 与 `X_rot W_rot^T` 的未量化 BF16 误差应在浮点容差内（验证 `H` 正交与 Kronecker 索引方向无误）。
  - 对比臂（固定模型、固定初始 latent、固定 timestep 与 prompt）：BF16、现有 native `nvfp4`（无旋转）、`float8_per_row`、Regular `G=64`、Regular `G=256`、Sylvester `G=256`（检验 regular 是否真优于标准矩阵）。
  - 三层判据：
    1. 机制指标：每行 `block_amax`（块 scale）变异系数变化、被量化为 0 的小元素比例；
    2. **主判据**：全模型单步 velocity 相对 L2（固定 `(x_t, t, cond)` 跑完整 transformer 对 BF16，不看单层 MSE 单独下结论，更不看单图 PSNR）；
    3. **Go / No-Go 红线**：相对无旋转 native NVFP4 的单步模型误差相对下降 **<15–20% → 标 `[~]` 放弃**（不值在线旋转开销）；**>30% 且显著缩小与 FP8 差距 → 在至少两个不同结构模型（如 FLUX.1-dev 与 Qwen-Image-2.1-Turbo）复核仍成立后，才进入 Wave 1 写融合 producer**。
  - **探针结论（2026-12-30，`[~]` 放弃，未进入 W1-A）**：FLUX.1-dev 固定 5 个 timestep（0/7/14/21/27，1024²×28-步固定 prompt/seed 0）全 496 个 target linear（11.853B 参数，`regional_quantize=False`；权重离线旋转 BF16 舍入 + 生产 `NVFP4Linear.from_linear`，激活在线旋转 BF16 舍入 + 生产 `fp4_quantize`）。恒等校验 `||X_rot W_rot^T − X W^T|| / ||X W^T||` rel-L2 = **0.00230–0.00235**（H 正交/索引方向正确）。机制指标明显改善：8 个代表层激活 block_amax CV **0.970 → 0.330 (R256) / 0.422 (R64) / 0.334 (Syl256)**，非零激活被量化为 0 比例 **20.58% → 6.18% (R256) / 5.86% (R64) / 6.16% (Syl256)**；权重 block_amax CV 0.267 → 0.235–0.239、零量化比例 7.67% → 6.78–6.80%。但主判据全模型单步 velocity rel-L2（无旋转 native NVFP4 基线 **0.10519**，同批 FP8 `float8_per_row` **0.04202**）：Regular G64 **0.10268 (−2.38%)**、Regular G256 **0.10123 (−3.77%)**、Sylvester G256 **0.09879 (−6.08%)**，全部远低于 15–20% 放弃红线（且离 FP8 仍差 0.057）；加权主要由 step27（各臂 ~0.161–0.163）主导、步间方差大，Sylvester 略优于 regular 不具显著性。**判定：机制有效但端到端收益不足，按红线放弃 W1-A**（不触发第二模型复核）。探针脚本/结果：`.tmp/quant_probes/probe_convrot.py`、`results/p_convrot_flux.json`。

#### C. 第 1 波生产融合 producer（仅 P-ConvRot 过线后做）

- **新 CUDA producer（放 `csrc/kernels/fp4/`，接入单一 `_C_ops` registrar，走 `cache-dit-custom-kernel` 完整接入链）**：一个 kernel 完成 BF16 读入 → 组内 radix-4 蝶形旋转（`O(K log G)`，shuffle/smem 实数加减，**不要**用 `x @ H` 稠密小矩阵乘的 `O(KG)`）→ 行 global scale 归约 → per-16 E4M3 scale + E2M1 量化（严格保持 `__fdiv_rn`/`__fmul_rn` IEEE 舍入，不能因全局 `--use_fast_math` 改变舍入）→ 直接写 packed E2M1 与 canonical 128×4 swizzle scales。**中间旋转结果严禁以 BF16 落 HBM 再调旧 `fp4_quantize`**（会多约 50 MB/层的读写往返，吃掉收益）。目标开销增量控制在现有 `fp4_quantize`（~30 µs @4096×3072）之上 5–20 µs 内。
- **配置落点**：新增 scoped kwargs（如 `fp4_kwargs` 配 `_resolve_fp4_kwargs`，遵循 §7 原则不往 `QuantizeConfig` 顶层堆字段；或并入已有合适作用域，Plan 阶段定），含 `rotation_group_size`（`0` 表示关闭，合法 `{64, 256}`）、`rotation_type="regular"`。
  - **只允许 `quant_type="nvfp4"`（W4A4）开启**，**必须拒绝 `nvfp4_weight_only`**（激活不量化，单边旋转权重会破坏 `X W^T` 恒等式）。
  - **`fp4_fused_mlp` 初版与旋转显式互斥报错**：现有 `fp4_quantize_swiglu` 在 producer 内做 `value * silu(gate)`，若旋转必须作用在非线性**之后**的激活上，直接套现有 SwiGLU producer 会旋转错位置；除非后续把 SwiGLU 算进 rotate producer 内再做旋转，初版直接拒绝两者同开（含结构 pass 安装前预检）。
- **模块与序列化**：`NVFP4Linear` 开启 rotation 时激活量化改调 `fp4_rotate_quantize`（custom op 带 `register_fake` 进 `torch.compile` 图，**不要**在 compile 下退回纯 Torch matmul 旋转）；manifest 写 `rotation_group_size`（矩阵本体不存），load 时先校验与 config 一致（老 checkpoint 缺字段视为 `0` 关闭），不一致 fail-closed。
- **TP/DTensor 约束**：旋转是组对角块阵，只要组不跨 rank 就可在本地 K 分片独立旋转。rowwise `Shard(1)` 要求 `local_in_features % G == 0`（即 `(K/tp) % G == 0`），各 rank 本地旋转+本地量化+本地 GEMM+`all_reduce` 与全局旋转 GEMM 数学等价（`gx` 按本地分片 row amax，口径与现有 native rowwise 本地分片量化一致）；colwise `Shard(0)` 只要求 `K % G == 0`。不满足整除时 fail-fast 拒绝，不静默关闭 rotation。`precision_plan` 混合有/无旋转层时 fused pass 与 rank-uniform 规则同第 0 波修复项对齐。

### 13.3 第 0 波：现存 bug 防呆修复 + 零 kernel 探针（后续优先清这批）

测试要求：优先在**已有测试文件**里新增用例（不新建/修改 `.github/workflows/` 或 GPU CI matrix 脚本）；每个 bug 修复附 revert 反证（或旧实现必 FAIL 断言）。测试环境用独立临时 venv（以会话内用户最新指定为准）、跑 GPU 前先 `nvidia-smi` 确认卡空闲。若指定 env（如本次 `cdit-latest`）未安装 `cache_dit` 包，须直接调用该 env 的 python（`<env>/bin/python -B -m pytest -p no:cacheprovider`）并显式设 `PYTHONPATH=<repo>/src`（引用 `tests.*` 辅助模块时再加 `<repo>`），运行前打印/断言 `cache_dit.__file__` 指向目标 worktree，避免误测到默认环境或别的 worktree 代码。

**防呆 bug 队列**：

> B-1..B-6 已完成（Refs #1632；未包含 P-* 探针与 W1-* 项）。验证环境：`cdit-latest`（torch 2.15.0+cu132、torchao 0.18），SM120（RTX PRO 5000 72GB）。合并节点 ID 反证（36 个新测试函数展开 44 个用例项，同一节点清单分别跑在未改 `src/` 的基线 worktree `2b5644e4` 与修复分支）：**基线 42 failed, 2 passed**（仅有的 2 个 passed 正是两个显式正对照 `test_v2_quantize_config_before_first_forward_still_allows_top_level_pass` 与 `test_torchao_precision_plan_regional_true_with_repeated_blocks_keeps_behavior`，其余 42 项全 FAIL），**修复分支 44 passed**。经 2 轮 Code-Review（首轮 3 位 reviewer 各报 1 个 BLOCKER 共 3 个全部修复；第二轮 2 位独立验证 reviewer 均给出 `BLOCKERS=0`；第二轮期间全量回归另暴露 3 个交互回归——2 个 `clear_fused_mlp_patches` offload 槽位恢复、1 个 `svdq_few_shot` 误读已物化 `_quantize_config`——已修复并重跑全绿）。冻结最终代码全量回归（pre-commit flake8/pydocstyle/yapf/docformatter 全过后）：`tests/api/` **3093 passed, 17 skipped**；`tests/quantization/` **825 passed, 7 skipped**；`tests/kernels/test_tp_overlap.py`（2×SM120）**15 passed, 1 skipped**；`mkdocs build --strict` 通过。

- [x] **B-1 `few_shot` × SVDQ `fused_mlp=True` × cache v2 旁路缓存**（Refs #1632）
  - 证据链（已确认）：cache v2 在首个 forward pre-hook 懒装 `block.forward` dispatcher（`caching/v2/installer.py` `install()`），few-shot 在 post-hook 物化并把顶层 `block.forward` 直接赋成 fused forward（`svdquant/passes.py` 3 处块级 pass；native `fp8/passes.py` 只换内层 Linear、不改顶层 `block.forward`）→ dispatcher 被旁路，`cached_steps=0`，`release()`/`disable_cache` 状态不一致。
  - 已落地修法：`installer.replace_block_forward()` 原地更新 `record.original_forward`/`signature`/`wrapper`（保持 `BlockCall` 身份并置 `had_instance_forward=True`，校验 `new_forward` 绑定到本 block 且记录未脱钩），block 上挂弱引用 `_cache_dit_v2_installer_ref`；`_block_forward_attribute` 统一选路（offload `_hf_hook.pre_forward` + `_old_forward` 时写 `_old_forward`，否则写 `forward`），被 `install()`、`_patch_top_level_block_forward` 回退分支与 `clear_fused_mlp_patches` 共用；`BlockCall.outer_forward` 记录 offload 外层 `hooked_forward`，`verify_dispatch_wrappers` 与 `replace_block_forward` 经 `_record_detached` 同时检查所属槽位与外层 `forward` 是否被非 sanctioned 改写（同 block 多条 record 按最后一条判，不误报）；`svdquant/passes.py` 保存真正的 pre-patch 原 forward 供回退与 `clear_fused_mlp_patches`（恢复成功后再删原指针）；`guards.py` 识别一层 `functools.partial.__wrapped__` 使 `surface_signature_baseline_digest` 正常解析；`quantize()`、`load_svdq`、SVDQ 物化收尾与 `_load_native_component` 调 `verify_dispatch_wrappers()` 对非 sanctioned 改写 fail-fast `RuntimeError`。注意契约：`disable_cache` 会连带 `remove_quantization_stats`/`clear_fused_mlp_patches` 恢复 stock `forward`（仅 `installer.release()` 保留 fused forward）。Qwen 仍需 `qwen_image21` normalization pass 先于 SVDQ fused patch（`enable_cache(..., quantize_config=...)` 时 normalization recipe 在 `CachedAdapter.cachify` 阶段先跑，天然满足）。
  - 实测：单测 FLUX toy 5 项（含 offload 下 install 前 pass 写 `_old_forward` 保 hooked 外层且缓存命中、install 后改外层 `forward` 或 `_old_forward` 均 fail-fast）+ Qwen GPU 1 项（旧实现全 FAIL）。FLUX.1-dev 1024²×28（`DBCache mode=v2, rdt=0.12` + `svdq_fp8_r32_dq few_shot,fused_mlp=True`）：基线物化后 `block.forward is wrapper` 为 **0/57**，第 2 次 28 步调用 `dispatch_blocks=0, cached_steps=0`（7.77s）；修复后 **57/57** 保持 wrapper 且 `record.original_forward` 全为 fused forward，第 2 次调用 `dispatch_blocks=1596, cached_steps=12`（**5.00s**，约 1.55×），`disable_cache` 干净恢复。Qwen-Image 2.1 toy GPU 验证物化后缓存命中、disable/re-enable 正常。
- [x] **B-2 native 非持久 `qweight` 在普通 `load_state_dict` 下静默丢权重**（Refs #1632）
  - 证据：`QW8A8Linear`/`QW8A16Linear`/`NVFP4*`/`FP6*` 的 `qweight` 等为 `persistent=False`，`state_dict()` 不含它们；普通 `load_state_dict(strict=True)`（`strict=False` 同理）静默留下空壳/meta buffer。
  - 已落地修法：新增 `quantization/native_guard.py` 的 `NativeQuantizedLinearMixin`（无 `__init__`/`forward`，避免 MRO 冲突），覆写 `_load_from_state_dict` 在 `super()` **之前**校验并向 `error_msgs` 推错（`assign=True` 也不会被先写坏），基于 `_cache_dit_native_buffers_ready` 标志区分真实就绪模块与 `torch.empty` 空壳，contextvar `native_component_load()` 豁免 `_load_native_component` 内部加载（含 `bias=False`）；`_load_native_component` 事后 `mark_native_buffers_ready()` 并校验非 meta。文档已写明与 MXFP4（persistent）的差异。
  - 实测：6 类 native Linear（`QW8A8`、`QW8A16`、`NVFP4`、`NVFP4WeightOnly`、`FP6`、`FP6W6A6`）旧实现全静默通过、新实现全 `RuntimeError`；`load_quantized_component` 豁免与 `bias=False` 往返正常（`test_serialization.py`）。
- [x] **B-3 TP overlap rank-local 资格判定、TP shape skip 与 `few_shot` 门禁**（Refs #1632）
  - 证据（已修正原判断）：`QW8A8Linear.tp_overlap_spec` 与 BF16 overlap 发现读了 rank 本地 `is_cuda`；TorchAO localize 后按本地 shard shape 判 `%16`/`too small`；**SVDQ `few_shot` 在 legacy DTensor TP 下对 W4A4 和 W8A8 都会坏**（不只是非 W8A8），而 native zero-DTensor TP 的 W8A8 `few_shot`（`TensorParallelLinear` 纯本地权重）可用。
  - 已落地修法：`tp_overlap_spec`（FP8/NVFP4/W8A8）与 BF16 发现去掉 `is_cuda`（纯几何）；`_collect_entries` 按 `entry.name` 排序；`open_gc_tp_session` 与 `gc_tp_plans` 均新增 keyword-only `extra_error` 传入 `_negotiate_group`（**不新增 collective 轮次**，`_negotiate_group` 先查 `request_error` 再查 signature，因此所有 rank 都抛带具体原因的 `ValueError`；`extra_error is None` 或非 dist `enable_tp_overlap` 保持原 2 参调用兼容 mock），`enable_tp_overlap` 与 `tp_overlap_context` 都调 `_device_error_for_layers` 查本地权重 CUDA 常驻（非 dist 本地抛 `ValueError`，dist 延迟进同一次握手，rank-local CPU 权重不会到 forward 才挂死）；TorchAO `_all_rank_local_weight_shapes` 显式映射 legacy `col/row/replicate` 与 native `ShardMode`（`colwise/rowwise/...`）并对全部 TP rank 的本地 shape 做 rank-uniform shape skip（量化结束清空 `tp_local_weight_shapes` 防 `id()` 复用）；`validate_tp_compatibility`、`_validate_tp_quantize_configs`（`par_configs` 含 `pc.tp_enabled()`；`svdq_few_shot` 只看当前传入 `quantize_config` 与 `_svdq_pending_quantization`，不能用 `_quantize_config` 的 `is_svdq_dq_few_shot()`——后者在 few-shot 物化完成后仍为 True，会误拒已物化模型后续开 `tp_overlap`）与底层 SVDQ 入口（arm 前 `_validate_few_shot_dtensor_tp` 查 `DTensor` 且 mesh>1）拒绝 legacy DTensor TP + 任意精度 `few_shot`。
  - 实测：CPU/NCCL 单测基线全 FAIL（含 2 参 `open_gc_tp_session` 兼容与 `tp_overlap_context` CPU 权重 NCCL 不挂死且报 `weights on CUDA` 新用例）。真实双卡 NCCL（GPU 6/7 `torchrun`）：legacy TP2 + W4A4/W8A8 `few_shot` 高层与底层均在 arm 前抛可读 `ValueError` 不挂死；legacy TP2 + W4A4 非 `few_shot` 正对照 2/2 量化并前向有限；native TP2 + `tp_overlap=True` FP8 与非 overlap 输出 `rel_l2=0.0`。
- [x] **B-4 `save_quantized_component` 加 TP 分片守卫**（Refs #1632）
  - 已落地修法：`shard.py` 新增 `has_tp_sharded_weights`（`TensorParallelLinear`、`TpShardLinearMixin`、`_cache_dit_tp_spec`/`_tp_spec` 且 `tp_size>1` 且非 `replicate`、mesh>1 且含 `Shard` placement 的 `DTensor` 参数/buffer——纯 `Replicate` 不误拒）；`save_quantized_component` 在 `mkdir` 之前检查，`tp_plan is None and not allow_tp_shards` 时抛 `ValueError`；`save_quantized_pipeline` 在**写入循环之前**用独立预检循环检查全部 `component_configs`（任何组件被拒都不会留下前几个组件已写一半的目录），写入循环里仅对 `name in sharded and tp_size > 1` 传 `allow_tp_shards=True`。同步删改了 `QUANTIZATION.md` 中「无守卫」的过时说明。
  - 实测：`test_serialization.py` 守卫用例在旧实现 FAIL（静默写分片），新实现通过且未创建目录，`tp_plan`/baked 导出与单卡保存不受影响。
- [x] **B-5 `precision_plan` 静默丢弃与 fused 混合格式统计补齐**（Refs #1632）
  - 证据修正：TorchAO `quantize_ao.py` 的 plan 只在 `regional_quantize=True` 且找到 repeated blocks 分支执行；native `fp8_fused_mlp` 与 `fp4_fused_mlp` **原本就都在零目标时 raise**（`match="found no supported"` 已有测试锁定，原草案「fp4 只返回 0」不成立），缺的是 `Skipped candidates` 明细与 `mixed_quant_format` 计数。
  - 已落地修法：TorchAO `precision_plan` 与 `regional_quantize` 解耦（无 repeated blocks 或 `regional_quantize=False` 时 `regions=[module]`，plan 依然生效并附 warning 后缀 `precision_plan still applies across the whole module.`），非 plan 的 `regional_quantize=False` 路径不变；native FP8/FP4 pass 写 `module._fp8_fused_mlp_skipped`/`_fp4_fused_mlp_skipped`（返回值 dict 键保持不变），`mixed_quant_format` 定义为「一侧激活量化、另一侧 weight-only/未量化」（TP 分片单列 `tp_sharded`；`per_row`+`per_block` 均激活量化仍融合），部分 `mixed_quant_format` 跳过时打 warning，零目标 `ValueError` 附 `Skipped candidates: ...`；`remove_quantization_stats` 与 `shard.py`/`native_shard.py` 的 `_restore_fused_mlp_forwards` 清理 `_skipped`。
  - 实测：Qwen-Image-2.1 默认尺寸 **1024²×40**（`float8_per_row, backend=cache_dit, regional_quantize=False, fp8_fused_mlp=True`）：attention-only plan（`attn.to_k`/`to_v` → `float8_per_block`）下 **32/32 SwiGLU 全融合、0 mixed 跳过**，PSNR vs BF16 = **30.96 dB**；降档 block 0 `gate_layer` → `float8_weight_only` 时 **31/32 融合、`mixed_quant_format=1`** 并告警，PSNR = **31.59 dB**（视觉构图均正常）；全降档小 Qwen block 触发带 `mixed_quant_format=1` 的 `ValueError`。TorchAO 侧 `float8_weight_only`+`int8_weight_only` plan 在 `regional_quantize=False` 下也生效。
- [x] **B-6 CLI/YAML 配置面、文档顺序表述与 auto/Ray/多 rank 写盘门禁**（Refs #1632）
  - 已落地 CLI/YAML：`QUANTIZE_PARAM_SPECS` 增加 `precision_plan`（`pattern:type+pattern:type` 或 Mapping，`:` 也可用于 pair 内，禁 `bf16`、禁重复 pattern、限制类型白名单）与 `observer`（`true`/`false` 或 `enabled/json_path/max_steps/keep_refs_on_gpu` 的 `k=v+...` 或 Mapping；`layer_name_patterns` 仅 Python API）；修复 `launch_config.py` 的 `_raw_mapping` 把 YAML dict 转 Python repr 字符串导致 `precision_plan`/`observer` 在 YAML 与 `apply_to_args` 往返中坏掉的隐藏 bug（新增量化专用 `_quantize_raw_mapping` 保留 Mapping，caster 幂等接受 Mapping）；`build_quantize_config`、CLI `entrypoint.py` `--quantize-config` help 与文档/skill 键表已同步。
  - 已落地顺序表述修正（Code-Review 复核源码确认）：非 deferred 的 `_enable_cache_impl` 先在 `CachedAdapter.apply`（`cache_interface.py:863`）安装 cache hooks 并在 `CachedAdapter.cachify` 中执行注册的 `v2_normalization` recipe，再应用 parallelism，最后才 `quantize`（`:1016`）；cache v2 的 block dispatcher 在首次 root forward 的 `_pre_forward` 里懒装 `install()`，而 `few_shot` 控制器因注册更晚其 root post-hook 排在 cache v2 `_post_forward` 之后，所以 few-shot 物化发生在 installer 已安装之后。PTQ/few-shot 校准观察前向都带已装 cache hooks 执行（`enable_cache` 并不绕过 cache），`calibrate_fn` 返回值被忽略、统计由 hook 收集；`auto=True` 在 pipeline 上走 `AutoCacheAdapter` 延迟路径，探针与装 cache 推迟到首次推理（在 `enable_cache` 已做完 parallelism/quantization 之后）。Qwen `qwen_image21` normalization 在 `CachedAdapter.cachify` 阶段就跑完，因此 `enable_cache(..., quantize_config=...)` 天然满足 normalization 先于 SVDQ fused patch；据此改写 `QUANTIZATION.md`、`CACHE_API_V2.md`、`CACHE_API.md` 与 `cache_interface.py` docstring/注释（删去过严或反向顺序表述），并写明 native FP8/FP4 `fused_mlp` 只改内层 Linear。**AP-8 补充例外**：`auto_precision` live calibration（`policy="observer"`）在 **pending** cache v2 installer 上会挂起（`installer.suspend_calibration()`），校准前向不 install、不 begin/finish/abort、不记 cached step；已装 cache v2、cache v1、compile、offload 与 fused MLP 仍在变更前拒绝（对齐 `QUANTIZATION.md`「Ordering with caching」与 auto_precision 支持边界两处）。
  - 已落地 auto/Ray/多 rank：新增 `utils.has_quantized_modules`（识别 `_is_quantized`/`_is_inner_quantized`/`qweight`/`weight_packed`/TorchAO 子类/float8 weight，部分量化也命中），`_probe_fake_for` 在命中时强制 real probe，`_probe_input_dtype` 仅在含已量化层时优先选 bf16/fp16 而非首位 FP32 参数（未量化模型保持原 `first_param.dtype` 行为不变）；Ray 在 `copy.deepcopy` **之前**做 cloudpickle 序列化预检（不可序列化闭包抛可读 `ValueError`），并在有 `calibrate_fn` 时打 driver warning 明确它在每 worker 对称执行且禁止只在 rank 0 跑 forward（否则 TP/CP 死锁）——修正原草案「rank-0 共享校准结果」设想：因校准靠 forward hook 收统计，rank-0-only forward 既错又会挂死集合通信；改为修真实并发写盘问题：SVDQ `_save_quantized_module`/`_save_quant_config_snapshot` 仅在集合通信后由 global rank 0 写（非 rank0 返回 False 使调用方跳过快照），`observer.dump()` 在 `world_size>1` 时写 `<stem>.rank{r}<ext>` 并用临时文件 + `os.replace` 原子替换、返回实际写入路径。
  - 实测：Qwen-Image-2.1 真实 CLI 跑通字符串 `--quantize-config '...,precision_plan=attn.to_k:float8_per_block+attn.to_v:float8_per_block,observer=enabled=true+json_path=...'` 与 launch YAML `precision_plan` mapping 两种形式。FLUX.1-dev `auto=True` 延迟探针跑在已量化 native FP8 模型上：修复分支打印「contains quantized linear layers; auto probe runs with real tensors instead of FakeTensorMode.」并正常出图，基线走 FakeTensorMode（该例未报错），两分支产出 PNG 逐字节相同。FLUX.1-dev TP2 `tp_overlap=True` + native `float8_per_row` + `fp8_fused_mlp=True` 1024²×28 跑通（494/494 量化、38 个 GELU MLP 融合、114 层 overlap、命中 12 步、第二轮 3.48s）。

**第 0 波探针队列（产物落 `.tmp/` 下，脚本不入主库，数字写回 §13）**：

- [x] **P-NVFP4-Scale：离线权重 scale 精修（0 运行时开销、0 GEMM 改动）（2026-12-30 完成）**
  - 测两组纯离线打包方法对 native NVFP4 权重的提升（对照默认 RTN）：
    1. **4-over-6（Four Over Six，arXiv:2512.02010）**：每 16 块分别按 `M=6`（`Δ=block_amax/6`）和 `M=4`（`Δ=block_amax/4`）量化取块内 MSE 小者。**关键防 E4M3 溢出**：权重全局 scale 分母改用 **256**（`wglobal = amax/(6*256)`），使 `M=4` 时块 scale 最大码值为 `256*6/4 = 384 ≤ 448`（`M=6` 时约 256）。`wglobal_scales` 按新值常量广播填充即可，激活 `gx` 仍按原 `row_amax/(6*448)` 算——GEMM 乘 `gx[m]*wglobal[n]` 完全不用改。
    2. **连续范围 MSE 搜索**：候选块 scale 倍率（如 `0.8×`–`1.8×` 原始块尺度扫约 100 个候选）逐个模拟 E4M3 舍入与 E2M1 量化后选 QDQ MSE 最小者；检查 `wscales ≤ 448` 过滤溢出候选。`llm-compressor` 的 `nvfp4_expanded_mse` 注释称其在对比 PR #2950 中优于离散 4/6，在本仓 DiT 上自行 A/B 验证，不盲信。
  - 顺带测 SVDQ 已有但默认 `0` 从未实测的 `svd_refine_iters`（`src/cache_dit/quantization/config.py` 与 `svdquant/quantizer.py` `_refine_lowrank_split`）取 `1/2/3` 的收益与打包耗时。
  - 判据：单层权重重构误差只是初筛，**必须看固定噪声多 timestep 的全模型单步 velocity 相对 L2**（SVDQ 涉及原子累加时不拿跨进程 e2e PSNR 当判据）。
  - **探针结论（2026-12-30，FLUX 496 target linears / 11.853B 参数，固定 5-timestep velocity vs BF16，GPU 1）**：Python 离线打包器已与生产 `fp4_quantize` 逐位一致（qweight/wscales/wglobal_scales 全相等，含全零行与精确 E2M1 中点；除法需 float64 舍入模拟 `__fdiv_rn`，见 `.tmp/quant_probes/nvfp4_offline.py`）。全模型结果（weight rel-L2 / velocity rel-L2 / pack time / replace+pack wall）：
    - RTN 基线：weight **0.09449**、velocity **0.10519**、pack **0.40s**（replace_all 2.67s）。
    - **4-over-6**（block 内 M=6/M=4 取 MSE 小者，global denom 6×256）：weight **0.08601**、velocity **0.09888（−6.00%）**、pack **2.67s**（replace_all 4.65s）。
    - **连续范围 MSE 搜索**（0.8×–1.8× 101 候选，过滤 >448 溢出候选）：weight **0.08106**、velocity **0.10199（−3.04%）**、pack **158.88s**（replace_all 160.59s）。
    - 注意 MSE 搜索的权重误差更小但 velocity 反而差于 4o6（权重 MSE 与全模型 velocity 排序不一致）；4o6/连续搜索相对 RTN 的单步 velocity 降幅只有 6.0%/3.0%，远不及 FP8 `float8_per_row` 的 0.04202。→ **W1-B 结论：仅 4o6 有 −6% 零运行时收益（pack 2.7s），MSE 搜索完全不值得（−3% 且 pack 159s）；是否把 4o6 固化为可选打包档位由用户拍板。**
  - **`svd_refine_iters` 顺带实测（同一探针，`svdq_nvfp4_r32_dq`，`smooth_strategy="identity"`）**：单层初筛（4 个层 × iters 0/1/2/3）权重 rel-L2 单调小幅改善，to_q 0.08282→0.08147→0.08052→0.07983（−3.6%），ff.proj 0.08971→0.08752（−2.4%），to_v 0.09543→0.09192（−3.7%），proj_mlp 0.09864→0.09629（−2.4%），单层 quantize 约 0.31→0.37s。全模型 496 层（`regional_quantize=False`）velocity rel-L2：iters 0 **0.08814**（quantize **9.20s**）、iters 1 **0.08584（−2.61%，15.60s）**、iters 2 **0.08559（−2.89%，22.13s）**、iters 3 **0.08346（−5.31%，29.00s）**。→ 收益真实但边际递减且打包/量化耗时近线性增长（3 轮约 3.15×）；默认保持 0，若用户愿意接受 3× 离线量化耗时可推荐 `svd_refine_iters=3`（−5.3% 单步误差），否则 1 档已拿 −2.6%（该推荐为当时单步 velocity 探针口径；全模型确定性标定见下条）。脚本/结果：`.tmp/quant_probes/probe_nvfp4_scale.py`、`probe_svd_refine.py`、`results/p_nvfp4_scale.json`、`results/p_svd_refine.json`。
  - **QN11 补充标定（2027-01-02，FLUX.1-dev 494 层，确定性 W-metric + sim-E2E，4 prompt 1024²×28 seed 42）**：runtime W4A4 GEMM 在 M≥512 非逐位确定（同配置 3 次 CLI A/A PSNR 仅 29.8 dB 均值/28.1 dB 最小，BF16 A/A 则逐字节相同），故主判据改用 `PSNR_w = -10log10(Σ‖W−Ŵ‖²/Σ‖W‖²)` 与 BF16 权重重构 sim-E2E（sim BF16 PNG 与 CLI BF16 逐字节相同）。`svd_refine_iters` 相对同 rank it0：r64 it1/it2 `ΔPSNR_w=+0.20/+0.35 dB`（均低于 +0.5 dB 采用门）、sim `+2.61/+1.35 dB`；r32 it1/it2 `ΔPSNR_w=+0.11/+0.19 dB`、sim `−2.15/−3.28 dB`（SSIM 与 min PSNR 同步下降）→ **不推荐改默认**（保持 `0`），it1 仅作 rank64 实验性 opt-in 旋钮。`calibrate_precision`（it0）：medium/high 相对 low 的 `ΔPSNR_w` 仅 `+0.023 dB`（逐层误差 100% 层略优但全局可忽略），W-metric 计算窗口（分解+QDQ+fp64 误差核算，非纯 SVD）17.2s → 316.2s → 2113.8s（约 18× / 123×；纯 SVD-only 估算约 731×），全模型 CLI PTQ 245s → 517s → 2352s；`high` 即 CUDA fp64 `driver="gesvd"` 路由（`driver=None` 默认先试 Jacobi `gesvdj`，issue #964），病态合成矩阵上 gesvd 与默认驱动重构误差一致（9.5e-3），生产默认仍 `low`；`_run_full_svd` 对 fp16/bf16 输入直接提升 fp32，不再先发必然抛错的低精度调用（输出与旧重试逐位相同）。数字与 `QUANTIZATION.md` 及 `evidence/{matrix,cli}/` JSON 一致。
- [x] **P-Mixed20：自动混合精度 vs 简单「20% 角色/随机」基线（为 Wave 1 决策）（2026-12-30 完成）**
  - 三臂同预算对比：① 全低精度（如 native `nvfp4` 或 `float8_per_row`）；② 按固定角色/末段 block 规则（参考 ConvRot 附录角色规律，但换成 FP8/BF16 保精度）或固定 seed 选 ~20% 的 role 组保 `float8_per_row`/`exclude`；③ 用现有 `QuantizeObserver` 按 **role 组聚合绝对 `sse`（`Σsse` 或 `sqrt(Σsse/Σsref)`，不要拿单层 `rel_err` 跨层直接比）** 贪心选同样 ~20% 预算。
  - 判据：固定初始噪声多 `t` 的 `||v_q − v_ref||²`。若 Observer 组级方案打不过简单角色/随机 20%，Wave 1 混合精度只做「简单规则 + 预算生成 `precision_plan`/`exclude_layers`」，**不做复杂敏感度搜索**。
  - **探针结论（2026-12-30，FLUX 496 层/11.853B 参数，306 个 role 组，预算 20% = 2.3689B 参数=19.985%，低精度=native NVFP4 RTN、高精度=`float8_per_row`，固定 5-timestep velocity rel-L2 vs BF16）**：全 NVFP4 **0.10519**；② 末段 block role 规则（single37→0/double18→0，块内按 `proj_out/proj_mlp/attn_out_img/attn_out_txt/mlp_img/mlp_txt/attn_qkv_img/attn_qkv_txt/norm...` 顺序，69 组/101 层）**0.08734（−16.97%）**；②b 固定 seed=20 随机 role 组（63 组/103 层）**0.09475（−9.92%）**；③ Observer 按组聚合 `sqrt(Σsse/Σsref)` 贪心（496 层全量 5 步采样，77 组/123 层）**0.08704（−17.25%）**。**Observer 组级贪心只比简单末段-role 规则好 0.28 个百分点（0.08734→0.08704）** → 按 §13.4 结论，**Wave 1 混合精度只做「简单规则 + 预算生成 `precision_plan`/`exclude_layers`」，不做复杂敏感度搜索**；另 20% 预算 mixed 仍 0.087，明显不及全 FP8 per_row 0.042，是否值得做混合精度本身需结合性能/显存权衡。脚本/结果：`.tmp/quant_probes/probe_mixed20.py`、`results/p_mixed20*.json`。
- [x] **P-FP8-Block：复测 native `float8_per_block` 当前性价比（2026-12-30 完成）**
  - 早期慢 1.2 s 结论来自手写 GEMM 时代，11 月已切 CUTLASS collective。在当前代码上测 `backend="cache_dit"` `float8_per_block`（1×128 激活 scale）的 FLUX e2e（eager/compile）与相对 `float8_per_row` 的单步误差下降，作为「FP8 提精度不想上 SVDQ」的零开发推荐档验证。
  - **探针结论（2026-12-30，FLUX.1-dev 1024²×28，`backend="cache_dit"`、`regional_quantize=False`、496/504 层完成量化，GPU 0）**：固定 5 个 timestep 单步 velocity rel-L2：`float8_per_row` **0.04202** → `float8_per_block` **0.03629（相对下降 13.63%）**，各 step 一致下降（0.03318→0.02918 / 0.03173→0.02779 / 0.03158→0.02832 / 0.03404→0.03015 / 0.06960→0.05869）。e2e 时延：eager 第 2 次 **9.21s → 9.69s（+5.3%）**；`compile_repeated_blocks(fullgraph=False, dynamic=False)` 稳态 **7.18s → 7.35s（+2.4%）**；首次编译含编译 **61.4s → 176.1s**（block 编译明显更贵，冷缓存一次性）；峰值显存 31.90 → 31.54 GiB。→ **成立：作为「FP8 提精度不想上 SVDQ」的零开发推荐档**，精度提升 13.6%、稳态时延代价约 2–5%（首次编译时间需告知用户）。脚本/结果：`.tmp/quant_probes/probe_fp8_block.py`、`results/p_fp8_block.json`（PNG 同目录）。

### 13.4 第 1 波候选队列（第 0 波后逐个做；**不含任何 ModelOpt 项**）

按依赖与实测结论挑选，不是一次全做：

- [~] **W1-A ConvRot-NVFP4 融合 producer 落地**（前置 P-ConvRot 已否定：FLUX velocity 降幅仅 2.38–6.08% << 15–20% 红线，2026-12-30 放弃，见 §13.3；不进入实现）
  - 按 §13.2.C 实现；验收：与原型探针（FP32 旋转直接量化版 oracle）数值容差对齐（`qdata`/scale 码偏差在舍入级、输出 rel-L2 < 1e-2）、`torch.compile(fullgraph=True)` 与 CUDA Graph 通过、`fp4_fused_mlp`/`nvfp4_weight_only`/不整除 `G` 的分片显式拒绝、manifest save/load 往返一致，e2e 报 fused producer vs 独立 rotate 的 kernel 时间与 FLUX 多轮中位时延。
- [x] **W1-B NVFP4 权重 scale 搜索 / SVDQ `svd_refine_iters` 固化**（前置 P-NVFP4-Scale 探针：4-over-6 仅 −6.0% velocity/零运行时开销，MSE 搜索 −3.0% 且打包 159s，收益有限；`svd_refine_iters` 1 已 −2.6% velocity/打包 15.6s，是否固化待用户拍板，MSE 搜索不建议）
  - native NVFP4 在 scoped kwargs（如 `fp4_kwargs["weight_scale_search"]`）提供离线打包选项；它只改变量化产物 `wscales`/`wglobal_scales` 字节，加载与推理完全走原 `NVFP4Linear` 路径（manifest 记录 provenance 即可，load 不需重跑搜索），checkpoint 往返必须与 online 结果逐位一致。
  - SVDQ `svd_refine_iters` 若收益确定，在 `QUANTIZATION.md` 给出推荐值与打包耗时说明（默认行为改动需用户明确拍板）。
  - **已落地（2026-12-30）**：新增 `quantization/fp4/packing.py`（`WEIGHT_SCALE_SEARCHES=("rtn","4o6")`、`pack_nvfp4_weight`，离线打包结果与生产 `fp4_quantize` 逐位一致，含全零行与精确中点）；`QuantizeConfig.fp4_kwargs`（默认 `weight_scale_search=rtn`；仅在 `backend=cache_dit` + NVFP4（含 mixed plan / auto_precision high type）时校验）、`NVFP4Linear/NVFP4WeightOnlyLinear.from_linear`、`quantize_fp4`、`native_shard.quantize_fp4_linear`/`requantize_native_shards`、manifest 逐层记录 `weight_scale_search`、`quantize_config` 快照含 `fp4_kwargs`、旧 manifest 默认 `rtn`；CLI `--quantize-config '...,fp4_kwargs=weight_scale_search=4o6'`（含 text encoder NVFP4 继承、YAML/launch_config 往返）。文档 `QUANTIZATION.md` 增「NVFP4 Weight Scale Search」与 `svd_refine_iters` 说明（当时单步 velocity 探针口径：1：−2.6% velocity/约 1.7× 量化时间；3：−5.3%/约 3.15×；默认仍 0；2027-01-02 QN11 全模型确定性标定后更新为不推荐改默认，见上方 QN11 补充标定条）。单测见 `test_fp4_backend.py`/`test_serialization.py`/`test_quantize_params.py`/`tests/api/test_launch_config.py`。
- [x] **W1-C 跨后端统一 `precision_plan` 编排 + 轻量自动混合精度**（前置 P-Mixed20：20% 预算简单末段-role 规则 −16.97% velocity，Observer 组级仅 −17.25%（仅好 0.28 个百分点）→ 按退化结论只做简单规则+预算，不做复杂敏感度搜索/v2 梯度归因）
  - **外层统一 plan resolver（避免 O(N²) 后端内白名单）**：在公共 `quantize` 分派前把 `precision_plan` 解析为 `{quant_type: [matched_layers]}` 与 BF16 `exclude_layers`（`precision_plan` 本身不允许 `bf16` 值），按层名拆成子模块分组调用各后端已有的 `quantize_*` 入口（解决 native FP8 只准 FP8 三档、native NVFP4 只准 NVFP4 两档、SVDQ 全拒 plan 的隔离）。先支持 `nvfp4`/`float8_per_row`/BF16 少数常用组合，明确优先级与冲突报错（例如同一 layer 被两条 pattern 匹配时按最长 pattern 规则，与现有 `shard.py` 语义一致）。不支持 TorchAO `regional_quantize=False` 静默丢 plan 的路径。
  - **自动 plan v1**：新增独立 scoped 配置（如 `auto_precision` dict 配 `_resolve_*`，校准回调字段**不要复用** native 拒绝的 `calibrate_fn`）；按 **role 组**分配（QKV 组、SwiGLU/GEGLU MLP 组、单流合并 QKV-MLP 投影对——不能逐单层拆散 fused MLP 对），v1 用 Observer 组级 `sse` + 参数预算贪心输出 `precision_plan` + `exclude_layers`；报告强制附带「同预算固定角色/随机基线」与「全低精度基线」的 velocity MSE 对比。v1 先只支持单卡（Observer 在 TP 下仍拒绝；后续需要时再做 per-rank local shard 观测）。
  - **自动 plan v2（仅当 v1 打不过基线时做）**：teacher-forced 一阶梯度归因——对 BF16 参考图（block 级 `torch.utils.checkpoint` 控显存）求导 `L=||v_ref − v_q.detach()||²`，在**参考输入 `x_ref`** 上 `no_grad` 算各层 `Δy_l`（现有 Observer 在量化输入上算 `y_ref`，不可直接照搬），分数 `|⟨g_l, Δy_l⟩|`，内置自洽检查 `Σ⟨g_l, Δy_l⟩ ≈ 2L`（偏差过大自动告警回退 v1）。绝不穿过量化 custom op 反传（无 backward 且 self-bias）。
  - **已落地（2026-12-30）**：新增 `quantization/precision_plan.py`（`native_family`/`needs_unified_router`/`resolve_quant_type` 最长匹配+等长冲突预检/`collect_explicit_meta`/`validate_group_supports` 原子预检/`run_group`（`quantize_fp8`/`quantize_fp4` 新增 kw-only `only_layers`）/跨族 metadata 汇总/fused pass 合并/`quantize_mixed_native` 双重量化门禁）与 `quantization/auto_precision.py`（role 组：QKV 兄弟、SwiGLU/GEGLU/FeedForward 及 FLUX `proj_mlp`+`proj_out`、FLUX.2 `to_qkv_mlp_proj`+`to_out`/`linear_in`+`linear_out`；`group_scores=sqrt(Σsse/Σsref)`；first-fit 预算贪心；`policy="observer"`（私有 Observer 会话 + `calibration_fn` + BF16 shell 重建，默认）与 `policy="fixed_role"`（无校准，末段 block/role 顺序）；单卡限制；输出 JSON-safe `_auto_precision_result` 与 resolved plan/exclude 存入 `_quantize_config`）。`dispatch.quantize` 在 CACHE_DIT 且跨族/声明 auto 时走统一路由；manifest 按层类型恢复 per-family metadata；`auto_precision` 为 transient（快照不持久化）。FLUX.1-dev 固定 5-timestep 验证（249 组/11.853B 参数/预算 20%）：all-low NVFP4 **0.105190**、fixed_role → **0.087342（−16.97%，52 组/101 层）**、observer → **0.087279（−17.03%，21 组/119 层，量化 18.6s 含校准 vs fixed_role 0.11s）**，与 P-Mixed20 探针（0.08734/0.08704）一致；v2 未做（v1 已打平固定角色基线）。
  - **AP-1～AP-4 接续修订（当前实现口径，修正上一条早期草稿）**：配置已产品化到 CLI/YAML/launch/Ray/serve（CLI/YAML 只开放 `fixed_role`/`replay`，`observer`/`gradient` 为 Python-only）；callback 预检与事务回滚覆盖 low/calibration/high/fused 失败；报告区分 `total_params`/`eligible_params`/`budget_scope`/`budget_base` 与资格原因。最重要的是 **exact plan 取代自动 substring 路由**：`_auto_precision_result` 只保留用户原始 excludes 与 exact high/low maps，`_auto_precision_plan` 记录候选逐层 `weight_shape`/`shard_mode`/`low_reason`/`high_reason`、`topology.world_size` 与 `fp4_kwargs.weight_scale_search` 等 recipe 指纹；`replay` 经主 `quantize` 入口免校准执行并在事务内回滚，plan 载入后重放前强校验 recipe 与 topology 匹配（`dump_auto_precision_plan`/`load_auto_precision_plan` 独立 JSON 持久化）。component manifest 的可选 `auto_precision` 块会在保存/加载时与实际 native layer map 交叉校验（`_validate_auto_precision_native_layers`），不再沿用上述「auto transient / resolved substring plan 写入 `_quantize_config`」的早期口径；分布式（AP-5）、梯度归因（AP-6）与 cache-v2 挂起（AP-8）的支持边界见下方对应条目。
  - **已落地（2026-12-31，AP-8 校准期挂起 pending cache v2）**：`caching/v2/installer.py::BlockDispatchInstaller.suspend_calibration()`（per-installer `threading.local()` 同时存 depth 与逐 forward marker 栈；最外层进入记栈高、退出只删本次残留；正常退出有残留报 `RuntimeError` 含 `unclosed suspended forward`，传播中的 `BaseException` 保留原异常；空栈 post 用 `depth>0` 兜底；`install()` 显式 `RuntimeError` 拒绝挂起中安装；`_pre_forward` 仅 `depth==0` 拒绝已有 `True` marker）。`quantization/auto_precision.py` 新增 `collect_pending_v2_installers()` 与 `assert_calibration_allowed(module, policy, *, allow_pending_v2)`：收集与拒绝分两次全树扫描（按 `named_modules()` 顺序按 identity 去重，不提前 return）；pending 装配期的 `_cache_dit_cache_mode="v2"` + `_is_cached=True` 放行；installed/released installer、`_cache_dit_v2_installed`、`_cache_dit_instrumentation`、无 pending installer 的 v2 mode、cache v1（`_is_cached` 且 mode≠v2 / `_cache_dit_cached_forward` / `_original_forward`）、宽 `_compiled_surface_reason` 与 offload 仍拒；错误文案保留 `policy='fixed_role'`/`policy='replay'`/`enable_cache()` 指引。`_preflight_live_calibration_surface(..., allow_pending_v2=True)` 返回完整 pending list；`_s0_policy_surface` 返回 `(surface, pending_v2_installers)`；S2 `_stage_calibrate` 用单个 `contextlib.ExitStack` **只包** `_invoke_calibration_callback(...)` 一行，AP-7 `step_depth()` 与 `_validate_observer_step_attribution` 留在 with 外；fused preflight 仍走严格 `_live_calibration_surface_reason`（pending v2 + fused MLP 继续拒绝）。`dispatch.quantize` 末尾已有的 `sync_normalization_record(module, reason="quantize")` + `verify_dispatch_wrappers` 是归一化 fixture 首次真实 install 不报 `NormalizationGuardError` 的保证。验收：`tests/api/test_cache_v2.py` 11 例状态机/嵌套/异常/线程隔离 + 1 例 depth 下溢 `RuntimeError`（`_end_suspension` 的显式异常替换原 assert）；`tests/quantization/test_fp4_backend.py` 放行正例 + 收集去重 + 判定表 + compiled 各形式 + calibration 失败回滚 + 真实 `enable_cache(mode="v2", quantize_config=observer)` 入口与 quantize-then-enable 对照 + transaction refs 全 CPU 独立副本 + 私有 observer `keep_refs_on_gpu=False` + 真实 `BlockDispatchInstaller` 跨线程 forward 反例（S2 结束检查每 installer 仍 `not installed and not released`）。**AP-2 复审收尾**：S2 后 `_require_pending_installers_untouched` fail-closed，QUANTIZATION.md 明确校准前向须在调用线程执行；最后一轮 follow-up：该检查在抛错前 `release()` 所有已 installed/released 的 installer（最终 `installed=False/released=True`、block forward 复原，release 异常只 `add_note` 不遮蔽主 `RuntimeError`），S2 回调异常路径走同一 `_release_calibration_installers`；`_plan_finish_view` 增加 `plan.fp4_kwargs == 由 config+plan 量化类型推导的 recipe` 不变量；fixed_role/observer S5 日志的 selected 数改取 `report.groups[].selected` 而非层数。日志与 `memory.json` 见 `.tmp/auto_precision_v11/ap8/`。
  - **已落地（2026-12-31，AP-5 分布式规划）**：新增 `quantization/auto_precision_distributed.py`（`DistributedContext`（含 `global_rank`）/`run_symmetric` 一次 all_gather 状态交换使失败在全体 rank 同错、`gather_fingerprint` 逐字节指纹、`broadcast_plan` rank0 建 plan+报告并传错误信封、`reduce_error_stats` 按 rank 序 `math.fsum` 归约；`is_initialized()` 是唯一分布式门禁，world-size-1 零 collective，NCCL 传当前 CUDA device、Gloo 不传）。`resolve_context` 在 `S0-bootstrap` 阶段（WORLD 上对称 all_gather）解析/校验 native TP group，rank1 独有畸形 `runtime.tp_group` 也在首轮同错而非本地先抛导致挂死；规划组小于 world 组时 `logger.warning` 提示所有 world rank 必须对称调用并建议显式 `init_process_group(timeout=...)`；bootstrap 后再一次 WORLD all_gather 校验 resolved group 划分（允许合法 two_tp_subgroups 分区；部分 rank 用 WORLD 部分用子组、同组成员上报名称不一致、重叠或不覆盖全体均在全体同错，不再挂到 PG timeout）。**AP-2 最后一轮 follow-up**：gathered 每项带 `native_tp`，全 False 才按 WORLD-only 通过，否则所有 rank 必须 `native_tp=True` 再校验成员不重不漏/reporters==members/同名/全覆盖；覆盖整个 WORLD 的 native TP 组不再折叠成 `None`（此前 world=2 时秩0 TP2 + 秩1 WORLD 会被判合法并挂到 communicator timeout），合法世界=2/TP2 与 world=4 双 TP2 subgroup 保持通过。`auto_precision.run_auto_precision` 拆成 S0（replay/preflight/TP-CP surface/metadata/transaction）/S1（低精度+observer 挂载）/S2（校准+root-step 归因）/S3（归约+rank0 选择广播）/S4（BF16 shell）/S5（高精度+metadata+不变量+fused），`transaction.commit()` 只在全体 S5 成功后执行；S0 除候选指纹外还聚合「候选 + run config」指纹（quant_type/high type/policy/budget/budget_scope/score_aggregation/allocator/fp4 recipe/fused-MLP flag/exclude_layers，不含 plan_path 与 calibration_fn 回调），`_accept_selection` 再校验本地 `config.quant_type == plan.low_quant_type`；组内 rank 与全局 rank 不同时错误文案同时给出两者。native TP observer 挂在 `wrapper.linear` 上但保留 wrapper 限定的统计键（列向可加、行向 `row_partial_heuristic` 且 `statistics_notes` 明确非全局误差），SP/预量化 all-gather/overlap/复制 shard 在任何 forward 前拒绝。legacy DTensor 支持 fixed/replay/列向 observer：transaction 快照 local CPU 张量 + mesh/placements/global shape/stride 并用 `DTensor.from_local(run_check=False)` 还原，`_layer_shard_metadata` 输出 native 词表 `colwise/rowwise/replicate` + `mesh.size()`；行向/复制 shard observer fail-closed（`row_shard_unmeasurable`/`replicate_shard_unmeasurable`），**legacy plan 任何 high=bf16 层一律 S0 拒绝**（含 replicate；不再保留「bf16 在前」的选项 (A) 假正例；high=bf16 即使想表达 all-low 也拒绝，legacy all-low 必须用 native high 类型如 `float8_per_row` + 足够小预算；high=FP8/NVFP4 路径照常跑前向）。CP 树内任何 `cp_output---*` gather（含非线性 surface）都使 token 域不可静态证明，报告 `token_domain="unprovable"` 且 live observer fail-closed；无 gather 的 token-disjoint CP 归约照常；无 CP mesh 时不虚报 `cp_size`；`_measurement_semantics` 对 `tp_size<=1` 与 replicate 不再误标 row 启发式。单卡/分布式验收见 `tests/quantization/test_auto_precision_distributed.py`（15 个用例，含 AP-2 收尾新增的 world=2 覆盖全 WORLD 的 native TP 组混合反例 `test_auto_precision_world_spanning_tp_subgroup_is_not_the_world_group` 与 `_group_partition_problems` 单测：world-size-1 零 collective、统计 oracle、阶段失败对称（含 rank1 quant_type/budget 分歧）、原生 TP、原生拒绝面、legacy DTensor（bf16 三层拒绝 + all-low/FP8 前向 + replicate）、CP、持久化重放、world=4 双 TP2 subgroup、rank1 畸形 tp_group 短 timeout、单卡 shard 语义、`_accept_selection` low type 校验，`CACHE_DIT_REQUIRE_2RANK=1` 把 skip 变 fail）与 `tests/quantization/test_auto_precision_distributed_gpu.py`（真实双卡 NCCL：native TP fixed/observer 真实 QW8A8/NVFP4 层 + TP1 对照、legacy DTensor CUDA fixed/observer/replay/rollback、CP token-disjoint 与 gather 拒绝、两 rank `save_quantized_component`/load/replay manifest 逐字节一致与跨 topology 拒绝；默认物理卡 `CUDA_VISIBLE_DEVICES=0,1`，可用 `CACHE_DIT_AP5_GPUS` 覆盖）。
  - **已落地（2026-12-31，AP-6 `policy="gradient"`）**：新增 `quantization/auto_precision_gradient.py`（`_GradientPhaseRunner` 三相位强制回放 + RNG 保存/恢复 + `_version` 校验 + 单次全局 `torch.autograd.backward`、`_SavedTensorStash` 单一最内层 saved_tensors_hooks、`_LowSurfaceFingerprint` 逐字节低面指纹、`_HostStash`/`_DevicePeakTracker` 记账与 cap、`run_gradient_calibration`/`_build_gradient_payload`）；`auto_precision_transaction.py` 增 `restore_bf16_surface()`（可重复 BF16↔low 还原，不消费快照）与 hook mapping 独立副本（shell/snapshot 不共享 hook dict，HookRegistry 迁移语义不变）；`auto_precision.py` 接入 S0–S5：`_s0_policy_surface` 对 gradient 走最终 `_preflight_live_calibration_surface` + 新 `_preflight_gradient_tp_surface`/`_preflight_gradient_candidates`（world_size≠1、fused、native/legacy TP、CP gather/cp_size>1、预量化 all-gather、TP overlap、候选 HookRegistry、脏 `.grad` 全部 S0 在变更前拒绝），S1 调 `run_gradient_calibration`（外层 `run_symmetric` 保证阶段/异常对称；内部 per-phase 挂起 + 校准结束/异常时 pending 校验与 release），`_publish_plan` 增 gradient factory（复用 `_plan_payload`/`_plan_fp4_recipe` 单一 recipe 规则），`_finish_observer` 通用化为 `_finish_live_calibration`（fixed_role 不变、日志 policy 正确），`_PLAN_POLICIES` 加 gradient 且 `_validate_plan_payload` 增 `_validate_gradient_report` 有界 schema（键集固定、per-layer 映射键须在候选集、`phase_forwards==3*gradient_steps`、no_signal+signaled==steps、consistency_per_step 长度==signaled）；`config.py` 加 gradient 策略与 4 个 gradient-only 键（`_GRADIENT_ONLY_KEYS`，replay 冲突集与 allocator/score_aggregation 规则拆开），`config_specs.py` CLI/YAML 显式拒绝 `policy=gradient` 与全部 gradient-only 键。验收：`tests/quantization/test_fp4_backend.py` 25 个核心 gradient 用例（三相位/数值 oracle/符号与多步/强制回放与 RNG/捕获非 CPU 别名/phase runner 错误/缺 tensor hook/guard/requires_grad 隔离与回滚/最终低面重建前释放图/内存记账/no_signal 与 consistency action/payload 与 plan/未观测不 eligible/density 用幅值/组原子性/observed 零梯度仍 eligible/随机 root 对齐/CPU 端点反证） + 16 个 AP-6b 集成用例（公开 `cache_dit.quantize` 三相位与低面双建、score/density 选择与 report 重算一致、有界 schema 与 6 类篡改拒绝、dump/load→replay 逐位且回调 0 次、13 类 S0 破坏 + fused 配置在变更前拒绝且回调 0 次、7 类注入失败（reference/quantized/reference_grad/backward/selection/S5/final_low_build）完整回滚、跨线程安装 release+保主错、真实 `BlockDispatchInstaller` pending 正例校准后 lazy install）；`tests/quantization/test_auto_precision_distributed.py` 新增 `gradient` Gloo 用例（world=2 在 S0 对称失败且回调 0 次、world=1 生成的 gradient plan 在 world=2 重放按 topology 对称拒绝、兼容拓扑 replay 全 rank 同字节 plan 且 rank1 不读文件）；新增 `tests/quantization/test_auto_precision_gradient_gpu.py`（真实 SM120 单卡，native FP8/NVFP4 × score/density 四例公开入口 + 逐位 replay，实测 consistency 0.61–0.62 触发默认 warn，内存/host stash 记录落 `.tmp/auto_precision_v11/ap6b/sm120/`）。**AP-6b 复审修正（MEDIUM/NIT）**：梯度 report 校验从「只在生成期」扩到全部 replay/load 路径（新增 `auto_precision._validate_plan_report_for_replay` + `_validate_replay_plan_data`，接入 `_replay_plan` 的 broadcast `validate`、`prepare_auto_precision_replay`、`execute_auto_precision_plan`、`auto_precision_plan._validate_plan_binding`）并补顶层键集白名单、`consistency` 均值一致、`groups[].selected` 与 plan 一致；`_DevicePeakTracker` 改按相位 `allocated_delta` 判定 cap（`begin` 记每设备 `memory_allocated` 基线、`end` 逐设备算 `max(0, peak - baseline)` 取最大，`limit` 只比 `allocated_delta`，`reserved` 仅记录；`limit` 非空且无 CUDA 设备直接抛 `GradientCalibrationError`），report `device_peaks` 增 `allocated_delta_bytes`/每相位 `allocated_delta` 并同步 schema；`_build_gradient_payload` 对 score allocator 也输出 `benefit`；`_run_config_payload` 纳入 `gradient_max_host_bytes`/`gradient_max_device_bytes`；修正 `_preflight_calibration_callback` 的残留「reserved for AP-6」文案与按 policy 指名的 `phase` 提示。文档 `docs/user_guide/QUANTIZATION.md` 增「Gradient-Attribution Planning（`policy="gradient"`, experimental）」整节（Python-only、三相位、gradient_steps vs phase_forwards、幅值 score 与仅诊断 signed benefit、consistency 窗口与真实 SM120≈0.57–0.69 会 warn 的事实、unobserved 拒绝、host/device cap 不限制用户回调瞬时分配、host_stash≠RSS、AP-9 前保持 experimental、默认不变）。反证前缀实现日志见 `.tmp/auto_precision_v11/ap6b/`。
  - **AP-9 双模型预注册质量门实测（2026-12-31，overall FAIL，gradient 保持 experimental，默认不变）**：
    冻结集成 commit `b5b7eeac0484b6d7b9c7cd7626e327ee2550cf50`（clean）、SM120 RTX PRO 5000 72GB、
    diffusers `0.44.0.dev0`，FLUX.1-dev 与 Qwen-Image-2.1（Qwen 非 stock `use_kv_cache=False`、
    `max_sequence_length=512` 仅 provenance 不应用 `stock_pipeline_parameter_unavailable`；FLUX 无 KV、
    `max_sequence_length=512` 应用）3 个留一 prompt fold × 2 held-out case = 6 paired case/模型，
    `budget_matched=true`。权威判门只看 combined `results/results.json` `gradient_gate.overall=="FAIL"`
    且 4 个 `cell_verdicts` 全 `FAIL`（`reason=visual_or_structural_blocker`；per-model
    `results_<model>.json` 的 `overall` 是另一模型格 `NOT_RUN` 不可当判门源）；规则为 4 格独立全过、
    视觉/replay blocker 优先判 FAIL（FAIL 优先于 NOT_COMPARABLE）、不池化、无多重性校正、fold 内相关不宣称独立。
    配对数值（仅调查诊断，**不得当门结果或优越性证据引用**）：`flux:score` mean `0.06324`、agg `0.07515`、
    wins/loss/tie `5/1/0`（req 4）、CI95 `[-0.01429, 0.15225]`、sign p `0.21875`（4 项 checks 中 CI-low 为 false）；
    `flux:density` `0.10586`/`0.10996`、`6/0/0`、CI `[0.05917, 0.14991]`、p `0.03125`（数值 4 子检查全 true 仍 FAIL）；
    `qwen:score` `0.15424`/`0.15678`、`6/0/0`、CI `[0.07625, 0.22869]`、p `0.03125`（4 子检查全 true 仍 FAIL）；
    `qwen:density` `0.08423`/`0.08136`、`5/1/0`、CI `[0.01772, 0.15099]`、p `0.21875`（CI-low true，sign p>0.05）。
    **失败根因是确认的视觉/结构缺陷与机器 tolerance blocker**：`visual_review.json` `blocking_items` FLUX 2 条
    （`gradient_score__F0_P0S0` BF16 golden 桌面摊开书整本缺失；`gradient_score__F1_P1S1` 单个 HELLO WORLD
    木牌变成两块叠放木块带台阶缝隙）、Qwen 3 条（`gradient_density__F0_P0S0` 与 `gradient_score__F0_P0S0` 参考
    杯碟缺失；`gradient_score__F1_P1S0` 立柱下新增圆盘底座）。模型级 `blocking_items` 按预注册规则合入每个非次级行
    与每个 gate cell → 所有混用臂 row verdict 均 `FAIL`（`bf16`=`REFERENCE`、nominal=`SECONDARY_REFERENCE`，
    词表扩展了 §5 字面的 PASS/CONDITIONAL_PASS/FAIL；0 个 PASS/CONDITIONAL_PASS 行）；cell `blocking_items`
    总数 11（flux:score=2 visual+9 machine）/8（flux:density=2+6）/10（qwen:score=3+7）/13（qwen:density=3+10）
    的 machine 项来自 `observer_<alloc>`、`gradient_<alloc>`、`fixed_role` 的 `worse than all-low`。
    `within_all_low_tolerance` 通过数（PSNR 与 SSIM 均不差于 `all_low`）：FLUX `fixed_role` 3/6、
    `observer_score` 5/6、`observer_density` 5/6、`gradient_score` 1/6、`gradient_density` 4/6；Qwen 依次
    3/6、4/6、4/6、4/6、1/6（`all_low` 本身 `null`）。E2E PSNR min/median/max 与 SSIM median：FLUX `all_low`
    18.1973/20.4014/25.9687（0.8618）、`fixed_role` 18.3182/20.6122/24.8656（0.8541）、`observer_score`
    19.0195/22.5133/29.2027（0.8916）、`observer_density` 18.1887/22.8105/25.9755（0.8818）、`gradient_score`
    17.3221/19.9855/22.7790（0.8330）、`gradient_density` 18.9472/21.5922/24.4231（0.8558）；Qwen `all_low`
    18.5721/23.3471/28.6415（0.8841）、`fixed_role` 18.5198/23.3967/28.6962（0.8784）、`observer_score`
    18.6551/24.3559/30.4153（0.8881）、`observer_density` 18.4315/25.7641/32.5822（0.9093）、`gradient_score`
    18.6277/25.1974/27.9296（0.9095）、`gradient_density` 18.8136/19.5885/24.0479（0.8947）。
    **local-diff 门禁精确口径**（72 目录、每目录 10 个 pixel+detail top-5 区域全契约合规 `strict_review_errors=[]`、
    `format_completeness_ok=true`；`check_local_diff_gate.py` 只对契约错误或 `overall_verdict=="fail"` 非零退出——
    `conditional_pass` 有/无 `--require-pass` 都通过，`fail` 目录无 flag 退出 2、有 `--require-pass` 退出 1）：
    每臂 6 目录的 `conditional_pass/fail` 数为 FLUX `all_low` 5/1、`fixed_role` 6/0、`observer_score` 5/1、
    `observer_density` 5/1、`gradient_score` 4/2、`gradient_density` 6/0（合计 31 cp/5 fail；`--require-pass`
    12 梯度 rc=1、6 `gradient_score` rc=1、6 `gradient_density` **rc=0**、12 observer rc=1、全 36 无 flag rc=2）；
    Qwen `all_low` 4/2、`fixed_role` 5/1、`observer_score` 3/3、`observer_density` 4/2、`gradient_score` 4/2、
    `gradient_density` 5/1（合计 25 cp/11 fail；所有 `--require-pass` 梯度子集 rc=1、observer 子集 rc=1、全 36 无 flag
    rc=2）。按规则仅确认的 `gradient_*` 结构缺陷进模型 `blocking_items`（独立审查确认 5 个 `gradient_*` fail 目录全部
    在内、0 遗漏）；baseline/observer 的偏差只写 `notes`/`review.json`（如 Qwen `all_low` 空板乱码 `WCH' ERCA`、
    `observer_score` 重复 `WORLD`、架子陶罐换小画框），也据实披露。
    **报告渲染伪影与行语义披露（审查 F1）**：冻结 `report.md` `## Per-model image quality` 把 `bf16` 和 2 个
    nominal observer 行显示成 `inf (bitwise identical)` 且同表 `inf_rows=0`（根因 `campaign.py` 渲染 else 分支），
    但 `results.json` 中这 3 类行 `psnr=null`、`psnr_inf=false`、`candidate_path=null`（nominal 臂按设计不进 `e2e`，
    `e2e` 只有 6 臂）——不要当成实测图像 PSNR=inf；`bf16` 一致性的依据是 `eval` `rel_l2_agg==0.0`（6/6）和 A/A
    `aa_zero=true`（vel/img max diff 均 `0.0`）。§1 的 provenance 记录在每模型 manifest/boot 层而非每条 row 内。
    **A/A 与 exact replay**：`replay` 18 plan × 2 case/模型在全新子进程全 `replay_max_abs_diff=0.0`、
    `replay_psnr_inf=true`、`image_ssim=1.0`、`velocity_zero=true`、`sets_identical_verified=true`
    （`original_sets==replay_sets`）、`calibration_callback_used=false`；cell `identical_plan=false` 只是指
    gradient 与 observer 选的层集合不同，不是 replay 不一致。
    **consistency 精确值**（窗口 `[0.7, 1.3]` 未放宽、全程 warn；同 fold 两 allocator 共享 1 次 S1 故数值相同）：
    FLUX F0 `0.587209`、F1 `0.593821`、F2 `0.542879`（全精度 `0.5872091694018591`/`0.5938213888505143`/
    `0.5428792344990669`）；Qwen F0 `0.495339`、F1 `0.443397`、F2 `0.447590`（`0.49533856569345824`/
    `0.4433974292138637`/`0.4475899577268888`）——引用时用精确值，不引用 RUNBOOK 旧估算 `~0.57–0.69`。
    **跨进程 S1 非逐位复现与方法替换披露**：归档独立 F0 `gradient_score` 与正式 F0 跨进程 S1 不等价
    （`archived_f0_equivalence_proof.json` `ok=false`、`exact_plan_equal=false`、`exact_report_equal=false`、
    `float_max_abs_diff=0.00956`；`layer_scores` Pearson `r=0.99999367`、中位相对差 `0.1387%`、`selected_params`
    不变 `2359296000`、high 层数 `97` vs `96`、交集 `89`）；observer 跨进程 plan/report 则逐位相等（`float_max_abs_diff=0.0`），
    同进程共享 S1 对两个 allocator 输出逐位相同（`shared_internal_s1_outputs_identical=true`）。原跨进程逐位门在
    任何 held-out `eval` 启动前 fail-closed 中止（`ABORT_PROOF_FAILED p1=1`，容差与 plan 未改未放宽），随后在产生
    任何 held-out marker 前完成预注册外部证明（observer 跨进程逐位等 + 用正式保存 F0 `report.json["gradient"]`
    重建梯度校准结果回放进公开 `cache_dit.quantize` 与共享 builder，4 条零剥离等式 `fields_stripped_in_any_comparison=[]`、
    两模型 `ok=true`、正式 plan 完整性审计全过）。战役内 `eval`/`e2e`/`replay` 全部回放固定保存的 exact plan，
    跨进程 S1 方差不进入配对判门。
    **`eval` 后 crash-only `models.py` 修复披露**：`stage_e2e`/`stage_bench` 先令 `pipe.transformer=None` 导致
    `replace_transformer_bf16` 用 `type(old).from_pretrained` 抛 `AttributeError`；首次 `e2e` 在任何出图前失败
    （`all_ok=false` 摘要保留）。只修外部 runner `models.py` 的 `replace_transformer_bf16` 从 `model_index.json`
    解析 transformer 类（sha256 `3750cc80071d710285c053cb237cb7e544b41d80d256cdbfdce0ed906fdef935` →
    `5f8cbb179a9cdaf7a21671a59b7e28faea232da71e07636723e0db774198257b`，RUNBOOK 正式 addendum），
    `campaign.py`/`plans.py`/`harness.py`/`implementation_plan.md` 未动；12 个基线 sha256 文件（`campaign.py`、
    `plans.py`、`harness.py`、`cases.json`、2 个 `eval_results.json`、2 个 `_done_eval.json`、2 个 `plan_manifest.json`、
    2 个 `asset_manifest.json`）全部不变，`eval` 由原生 `stage_digest` 跳过
    （未 `--force`），重启 `all_ok=true`，14/14 stage marker digest 与重算一致。修复后 `replay` velocity digests
    与修复前 `eval` velocity digests **36/36（FLUX）+ 36/36（Qwen）逐位相同**。诚实限制：修复前 `models.py` 完整文件
    未另存副本，无法做逐行 diff，数值不变由上述行为证据支撑。时序：`_done_aggregate.json`（21:59:07）早于 bench
    （FLUX 21:59:43、Qwen 21:59:58），22:00 二次 `aggregate_combined` 无条件重写 combined `results.json`/`report.md`，
    故后者含 `## Benchmark`。
    **零性能证据**：`bench` 在任何 held-out 结果产生前已正式修订范围仅 `eager_replay`（`compile_replay`、
    `cache_v1_replay`、`cache_v2_replay`、`offload_replay`、`distributed_replay` 五项全 `NOT_RUN`）；两模型 `bench`
    `selected=[]`、`selected_arms=[]`、`entries=[]`，12 项全排除（8 `quality_blocker` + 4 `gradient_gate_not_passed`，
    配置 `repetitions=5` 但零计时）。因此**本次对任何臂（包括非梯度臂 `fixed_role`/`observer`/`all_low`）都没有基准
    延迟/吞吐数据，不作任何时延、加速比、compile/cache/offload/分布式性能声称**；`e2e_stats.wall_seconds` 只是非基准
    批量阶段耗时，不作性能结果。内存账本（资源事实非速度结论，GiB 保留两位小数）：`resource_ledger` 每 policy 每 fold
    共享 1 次 S0–S3 校准、派生臂间**不可相加**：FLUX gradient wall `F0/F1/F2` = `2723.21/2559.86/2562.51 s`、alloc
    `31.60 GiB`、reserved `54.31 GiB`、`rss_after` `91.26–114.30 GiB`（含 mmap 页）；FLUX observer wall
    `51.02/51.20/51.81 s`、alloc `37.77 GiB`、reserved `40.17 GiB`、RSS `88.90–113.59 GiB`；FLUX `fixed_role` wall
    `1.26/1.26/1.23 s`、alloc `31.60 GiB`、reserved `31.77 GiB`。Qwen gradient wall `3420.38/3300.60/3220.70 s`、alloc
    `30.29 GiB`、reserved `48.43 GiB`、RSS `2.62–3.19 GiB`；Qwen observer wall `38.59/38.86/39.07 s`、alloc `53.41 GiB`、
    reserved `56.70 GiB`、RSS `2.44–3.11 GiB`；Qwen `fixed_role` wall `4.84/4.64/4.71 s`、alloc `30.29 GiB`、reserved
    `30.65 GiB`。`e2e_stats` 推理 CUDA 占用（非时延证据）：FLUX `max_allocated` `all_low` 17.99 GiB、其余五臂
    `18.95–18.96 GiB`（reserved `35.43–35.58 GiB`）；Qwen `all_low` 27.49 GiB、其余五臂 `28.05–28.06 GiB`（reserved
    `37.77–37.85 GiB`）。源 safetensors 总量 `57,879,650,818` B（FLUX，53.90 GiB）与 `33,115,613,408` B（Qwen，30.84 GiB）。
    **独立证据审查与最终结论**：只读独立 Code-Review 审计判 `PASS / BLOCKERS=0`（MAJOR=1/MEDIUM=2 即上述已在本文档
    补正的 `report.md` 渲染伪影、consistency 区间与叙事披露；NIT 含 §5 词表、§1 provenance 粒度、可选 `figures/` 展示图
    已在独立目录补齐且未触碰 gate 目录、FLUX `gradient_density` F0 书本压平/书签变枫叶纹判 `softening` 属边界尺度——该格
    已 FAIL 不影响结论；审计方独立复算 PSNR/SSIM 各 0/72 不一致、4 格统计量与 blocker 顺序完全一致、720/720 montage 无损、
    抽查 15 sheet+13 montage 证实 3 类 blocker 及所引 13 条 reason 属实）。`policy="gradient"` 保持 experimental，默认策略
    不变（Python `observer`、CLI/YAML `fixed_role`/`replay`），不作任何质量优越性声明；GitHub 跟踪 issue `#1632`
    保持 open（不关闭该外部 issue），原十项 auto_precision 路线图的整体质量优越性目标未达成、不得标记为全部完成。
- [x] **W1-D 量化 `layerwise_offload` 性能与 `state_dict` 语义根治**
  - 根因：量化权重是 `register_buffer`，通用 mirror `_tensor_state_requires_sync_back`（`src/cache_dit/offload/layerwise.py`）只对 eval 下的 `parameter` 跳过 D2H 回写 → 每层每步 H2D 全量 + D2H 全量同步（`non_blocking=False`）拷贝，每层 5–6 个权重 buffer 各搬两次（这是 `--offload-config svdq` 慢到数百秒/step 的主因）。
  - 修法：将推理期不变的量化权重改为 `nn.Parameter(..., requires_grad=False)`（**属性名保持 `qweight` 等不变**；若担心 Parameter 语义影响太广，备选给 mirror 加 frozen state 标记跳过回写），并把 `_materialize_onload_sync` 改为同层 pinned mirror `non_blocking=True` 异步搬入 + 每层一次 stream 同步。
  - 兼容核对：SVDQ 加载/序列化中依赖 `named_buffers` 的位置（`state_dict` 键名不变但遍历类型会变）、offload mirror 的 `_assign_direct_state_tensor`、storage dtype view。验收：toy 层 forward 一次 D2H 回写次数为 0，真实 SVDQ 模型 offload 输出与改前容差内一致并报告 step 时间前后对比。
  - **已落地（2026-12-30，采用备选「frozen state 标记」路线，不改 buffer→Parameter）**：各量化 Linear 声明 `_cache_dit_immutable_state`（QW8A8/QW8A16 `qweight,wscales`；NVFP4* `qweight,wscales,wglobal_scales`；FP6* `qweight,wscales`；MXFP4 `weight_packed,weight_scales`；SVDQ W8A8/W4A8/W6A6/W1-3A4 各自权重/LoRA/smooth 集合，动态合并 buffer 由 `fused_w8a8._set_merged_buffer` 追加）；`_schedule_target_offload` 按 state 区分 sync-back 与 async-only（immutable 只 `record_stream` 不拷回；eval parameter 也不回写；sync-back 才走 offload copy stream）；`_materialize_onload_sync` 改 `non_blocking=True` + 每目标一次 stream 同步（CUDA graph capture 期间跳过）；`_state_is_immutable` 按 buffer 名 + 类属性判定。修复了根本诱因：独立 `cache_dit.quantize` 未传播 eval（子模块 `training=True`）→ `dispatch.quantize` 与 SVDQ `_attach_quantization_metadata` 收尾传播 `eval()`（仅当根模块处于 eval）。`OFFLOAD.md` 增「Quantized layers and offload」。单测 `test_layerwise_offload.py` 44 passed。FLUX.1-dev `svdq_fp8_r32_dq` 5-step 捕获 E2E（656 targets/3144 mirror states）：基线 worktree `2b5644e4` mirror D2H copy calls **14880**、无 offload 1.787s/offload 2.829s；修复后 D2H **0**、无 offload 1.778s/offload 2.818s、输出与无 offload `max_abs_diff=0.0` 且与基线 offload 输出逐位一致（剩余开销为 H2D + 每层 stream 同步，非 D2H）。脚本/结果 `.tmp/quant_wave1/e2e_svdq_offload.py`、`svdq_offload_{fixed,baseline}.json`。
- [x] **W1-E SVDQ-FP8 TP checkpoint 存取 + converter baked TP 扩到 native（不含 ModelOpt）**
  - SVDQ-FP8 TP checkpoint：放宽 `svdquant/wNaN.py`、`ptq.py` 保存/加载对 `precision=="fp8"` 的 TP `NotImplementedError`；**写 W8A8 专用分片规则**（rowwise `Shard(1)`：`qweight` 沿 K 切、`wscales` 是按输出通道 N 的 scale 应 replicate **不能照抄 W4A4 的 `cat(0)`**、`smooth_factor` 与 `proj_down` 沿 K 切、`proj_up` stack；colwise `Shard(0)` 对称切 N 与 `bias`/`wscales`）。验收 TP2 在线量化存盘 → 各 rank 本地加载与单卡全量 `state_dict` shard 后逐位一致，单层前向一致；随后再接 `cache-dit-convert` 的 `_dq` 路径。W4A8 同模式作为后续可选。
  - `cache-dit-convert` `--parallel-config 'tp=N'` baked TP（`converter.py` 目前硬编码仅放行 TorchAO NVFP4）扩展到 native FP8 / NVFP4：在 convert 阶段各 TP rank 直接对本地 shard 量化并落 per-rank 分片与 plan manifest。验收 spy 断言运行时加载**不再二次量化**（`quantize` 调用数为 0）、无需单卡整模型 BF16 物化峰值、生成结果与同设置非烘焙路径精度口径一致。同时把组件级 `save_quantized_component`/`load_quantized_component` 的 Python 入口与 load 入参不对称补齐。
  - **已落地（2026-12-30）**：W8A8 TP 分片规则（`_w8a8_tp_rule`/`_w8a8_single_gpu_shard_rule`/`_w8a8_logical_view`/`_w8a8_pad_local`，去 local padding 再切/拼再补 128）、gather 编解码（fp8/e2m1 dtype 不能走 `all_gather_object`，改 dtype名+shape+uint8 bytes）、`gather_tp_svdq_w8a8_state_dict`/`shard_tp_svdq_w8a8_state_dict`、`load_svdq`/`dispatch.load` 增 `device`/`assign_local`/`tp_plan`/`tp_rank`。SVDQ-FP8 两种保存形态：TP 可收集格式（`tp_size` 记录）与 converter/`_tp_baked_local_shards` 的 per-rank `tp_layout=local_shard`（各 rank 只写自己本地 raw state）。serialization 侧：`native_layers` 改为 wrapper 级条目（含 `tp_mode`）、`_native_state_dict` 按本地分片导出、`_local_native_shell`/`_replace_native_layers` 依 `tp_plan` 建本地 dims shell 并加载（`load_quantized_component(..., assign_local=True, tp_rank=r)`，不触发二次量化）；`sharding.py`/`presharded.py` 允许对 native 量化层按 col/row/replicate 包裹并复制 native 标记；`converter.py` TP 白名单扩到 native FP8/NVFP4、TorchAO NVFP4、SVDQ-FP8 DQ，per-rank 目录 `cache_dit_quant/<component>/tp{N}/rank{R}/`；包根导出 `save_quantized_component`/`load_quantized_component`/`save_quantized_pipeline`/`load_quantized_pipeline_components`。验证：`test_svdquant_fp8_serialization.py` TP2 colwise/rowwise 在线量化→存盘→加载 state 逐位相等（含 300×300 非 128 倍数）且前向一致；`test_convert_tp.py` baked native fp8/nvfp4/svdq_fp8 双 rank roundtrip 输出一致且 `quantize` spy=0；文档 `QUANTIZATION.md` 更新。W4A8/W6A6/FP6 的 TP 存盘仍保持拒绝。
- [x] **W1-F 小切口扩展：`few_shot` 落盘、weight-only `tp_overlap`、text encoder NVFP4-WO**
  - `few_shot` 物化后允许 `serialize_to` / convert 落盘（目前 `converter.py` 硬拒 few_shot；物化完成后 smooth/低秩参数已是固定张量，数学可存，检查 controller 生命周期与清理标记；未物化状态调用必须报错）。
  - `float8_weight_only` / `nvfp4_weight_only` 接入 `tp_overlap`：给 weight-only Linear 加 `tp_overlap_spec`（用全局 shape 判定，不读 `is_cuda`）与 C++ `Plan` 薄 launch 分支调现有 CUTLASS weight-only collective（激活 BF16 无 `ascales` 切行问题，HBM 权重带宽瓶颈与 PCIe AR 正交）。测试放 `tests/kernels/test_tp_overlap.py`（overlap 对非 overlap 数值一致）。
  - `nvfp4_weight_only` 加入 `TEXT_ENCODER_QUANT_TYPES`（`src/cache_dit/quantization/config.py`，评估是否同时放 `fp6_weight_only`）：核 TE Linear 几何对齐/padding、TP/`regional`/`exclude` 行为与 checkpoint 保存加载，跑小模型 TE 量化输出对拍。`fp6_weight_only` 目前仍是 dequant + `F.linear`（无原生 weight-only collective），若放开需在文档写清 eager 显存与性能预期。
  - **已落地（2026-12-30）**：① few_shot 持久化：`svdquant/deferred.py::assert_no_pending_few_shot` 在 `save_quantized_component`（建目录前）/`save_quantized_pipeline` 预检/`_save_svdq_component` 拒绝未物化（`RuntimeError`），物化后运行时 `serialize_to` 可落盘；**离线 `cache-dit-convert` 仍拒 `few_shot`**（无校准前向），报错文案指引用运行时 `QuantizeConfig(serialize_to=...)` + forwards（原条目 convert 措辞已修正）。② weight-only `tp_overlap`：`QW8A16Linear`/`NVFP4WeightOnlyLinear` 新增 `tp_overlap_spec`（`fp8_weight_only`/`nvfp4_weight_only`，仅 AllReduce）与 `forward_overlap_rowwise`；`kernels/gc_tp.py` 模式 6/7（`n_pad=128,k_pad=64,elem=2,row_align=32,target_segs=8`）、`kernels/__init__.py` 懒导出、`csrc/kernels/gc_tp/gc_tp.cpp` `kModeFp8WeightOnly=6`/`kModeNvfp4WeightOnly=7` 接 `launch_fp8_gemm_weight_only`/`launch_fp4_gemm_weight_only`（TP8 不在白名单，TP2/TP4 AR 支持；扩展已重编）；`test_tp_overlap.py` spec 断言 + TP2 suite 第 11 子检查（overlap vs all_reduce 参考 `rtol=atol=1e-2`，空 batch shape）全场 1 passed 37s。③ TE `nvfp4_weight_only` 加入 `TEXT_ENCODER_QUANT_TYPES`，`_text_encoder_fp4_kwargs` 把 `fp4_kwargs` 传给 NVFP4 TE（quantize/optimize/CLI）；`fp6_weight_only` 仍不放开（dequant+F.linear 慢路径，文档注明）。GPU 测 `test_fp4_backend.py::test_native_fp4_weight_only_text_encoder_quantize_and_roundtrip`（embed/modulation 排除、proj/proj_out 为 `NVFP4Linear`、rel_l2<0.2、save/load 逐位一致）passed。

### 13.5 明确不做 / 已证伪清单（防重复立项）

| 方向 | 不做的依据 |
|---|---|
| ConvRot INT8 / ConvRot-FP8 / ConvRot W4A4（SM120） | INT8 与 FP8 同为 `m16n8k32` 无 SM120 算力优势且无 CUTLASS 3.x INT8 collective；FP8 浮点指数吸收峰值摊平收益；SM120 上 Comfy/外部 INT4 路径退到 INT8 tensor core（无原生 INT4 MMA），外部 H3 实测 W4A4 PSNR ~12 dB 且每步 unpack 权重开销大。W4A4 继续走 SVDQuant |
| 只离线旋转权重、在线零开销的「权重版 ConvRot」 | 数学不成立：非对角 `H` 下 `(XH)(WH)^T = XW^T` 必须两侧同时旋转；想要离线零运行时开销请走 §13.3 的权重 scale 搜索 |
| `first_last_n` 步级混合精度（`step_precision`）通用化 | 原出处为 Cosmos3 专属 vendor policy（蒸馏模型不带），SGLang/vLLM-Omni/diffusers 当前只在 Cosmos3 接入且 A16 是实时反量化的慢路径（外部自述无加速）；TASQ 实测 attention 敏感峰在中期，STORK（arXiv:2612.02199）预注册实验显示 schedule/精度重排相对固定 schedule 收益≈0 |
| ModelOpt checkpoint 导入桥、`diffusion_step_policy` 元数据、`nvidia-modelopt` 依赖、GGUF / AutoRound(GPTQ) 导入 | 2026-12-30 用户明确排除（cache-dit 定位自有原生 / PyTorch 原生量化） |
| QAT / LoRA 拟合量化误差 | 2026-11-20 用户拍板暂缓：TorchAO convert 与 PTQ 完全等价，量化误差谱平坦（rank16 仍剩 ~96.5% 能量），FP8 无 `range_learning` |
| SVDQ CuTe W4A4 主循环调优 / D 归约「寄存器直读」优化 | CDK-8（issue #1336）已完成，融合链与 native 持平（1.012×/0.992×）；A/SFA 全 TMA、8M×1N、S4、persistent 等均已证伪（`cache-dit-custom-kernel` §8.4 的「慢 9–13%」是过时历史描述） |
| FP8 exp codebook（#1518）、SVDQ-FP8 per-block 128×128 | 探针证明 E4M3 权重误差恒 ~2.645%，2 的幂指数码表与 per-row 精度内无差；SVDQ-FP8 B 侧块 scale 无收益，想要 A 侧 1×128 用现成 `float8_per_block` |
| 在 SM120 上优化 `mxfp4_weight_only` 算子 | 纯 PyTorch dequant + `F.linear`，实测 compile 比 BF16 compile 还慢且仅 ~16 dB；只保留作非 NVFP4 平台的跨平台兜底 |
| Nunchaku 式拆分 `proj_out` 重构 block 结构 / 大规模模型专属 `block.forward` 重绑 | `svdquant/passes.py` 已明确为保 checkpoint 格式而拒绝拆块重构；模型级 `block.forward` 重绑既随模型数线性增加维护面，又与 cache v2 懒装 dispatcher 冲突 |

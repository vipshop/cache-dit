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
- **SVDQuant W4A4 / W8A8 / W4A8 / W1A4 / W2A4 / W3A4**（`svdq_{int4,nvfp4,fp8,w4a8,w1a4,w2a4,w3a4}_r{rank}[_dq]`，A8 格式 rank 为 32/64/128，W1/W2A4 为 0/32/64/128/256/512）：有 `_dq` 后缀是 DQ（无校准），无后缀是 PTQ（需要校准）。七者共用 `{quant_type}.safetensors + quant_config.json` 与 `cache_dit.load`；manifest 的 `precision` 决定运行时模块与解包路径，不能混用。W4A8 是 E4M3 激活 + packed E2M1 残差权重；W1/2/3A4 是 E2M1 激活 + 1/2/3-bit packed 残差权重，持久 checkpoint 保持低位宽，forward 用单层瞬时 E2M1 workspace 与 producer 双流并行，再走 W4A4。W1/W2 默认 `packed_a4_stages=3`，在 per-16 FP8 scale 之外增加 2-bit E2M1 exponent（`wmicroscales`）；`packed_a4_inner_group` 默认 4，可显式设 2 让每 2 个 K 元素共享 exponent（W1/W2 三阶段限定，micro 行宽翻倍）。显式 stages=2 回到标准 NVFP4，W3 固定 stages=2/inner_group=4。FLUX 实测 W2 r32+g2 可正常出图（约 5.15GiB/6.78s），但 W1 r32/r64+g2 仍无效。FLUX 实测 rank512 的 LoRA 占 23.2%，W2r512s3 总权重约 9.27GiB 高于 W4A4r32 6.53GiB，只承诺质量救援，不作为省显存配置。唯一公共模块级量化入口是 `wNaN.py::quantize_svdq_wNaN`，加载入口为 `load_svdq`；A4/A8 共用的 PTQ/DQ/checkpoint 家族实现是 `wNaN.py::_quantize_svdq_wNaN`。单层量化器均为私有语义函数：`wNa4.py` 提供 `_quantize_svdq_w1a4/_w2a4/_w3a4/_wNa4`，`wNa8.py` 提供 `_quantize_svdq_w8a8/_w4a8`；A4/A8 注册表统一返回 `(module, config) -> module` 处理器，INT4/NVFP4 由 `wNa4.py::_quantize_svdq_w4a4` 在同一函数内按 config 选择 DQ/PTQ，通用入口不再特判调用约定，也不包含格式量化逻辑；`partial` 仅存在于各格式注册表，用于把私有单层量化器绑定成模块处理器。`wNa4.py` 含 W4A4/W1A4/W2A4/W3A4，`wNa8.py` 含 W8A8/W4A8，`linear.py` 仅为所有 SVDQ Linear 的公共 facade；W8A8 明确拒绝 INT8 源权重。SVDQ-FP8 现支持 `svdq_kwargs["fused_mlp"]=True`（PR #1559，仅 `svdq_fp8_r{32|64|128}_dq`）：W8A8 GEMM epilogue/producer 融合 + FLUX/Qwen block 级融合；full-chain 需 `smooth_strategy="identity"`，`weight`/PTQ `activation` 仅 epilogue 级；不支持 TP-sharded 层；与 W4A4/NVFP4 `fused_mlp` 的差异见 §5.5。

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
| svdq_fp8_* | >=sm120 | cache-dit CUDA 扩展；仅 BF16 源权重，支持在线 default DTensor TP 本地分片（`SVDQW8A8ShardLinear`）与 native `TensorParallelLinear`；TP 下拒绝 checkpoint `serialize_to`/load |
| svdq_w4a8_* / svdq_w6a6_* / svdq_w1a4_* / svdq_w2a4_* / svdq_w3a4_* | >=sm120 | cache-dit CUDA 扩展；仅 BF16 源权重，不支持 TP/DTensor |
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
| `precision_plan` | `{层名片段: quant_type}`，粒度最细，覆盖上面两项 |
| `calibrate_fn` / `serialize_to` | SVDQ PTQ 的校准回调与落盘路径 |
| `svdq_kwargs` | SVDQ 后端专用参数（经 `_resolve_svdq_*` 统一校验，含 `streaming`/`calibrate_precision`/`runtime_kernel`/`quantize_device`/`smooth_strategy` 等） |
| `observer` | `QuantizationObserverConfig`，默认 `None` = 关闭 |
| `verbose` | 打印逐层量化信息 |

CLI：`--quantize-config "k=v,k=v"`（`quant_type`（省略时默认 `float8_per_row`）、`backend torchao|cache_dit`（省略 = AUTO）、`regional_quantize`、`per_tensor_fallback`、`exclude_layers=a+b`、`text_encoder=<type>|true`、`verbose`、`fp8_fused_mlp`、`fp4_fused_mlp`、`mxfp4_quantize_device`；除 `text_encoder` 外的任意键都会开启 transformer 量化，`text_encoder` 单独出现时只量化文本编码器）/ `--svdq-config "k=v,k=v"`（键 = `svdq_kwargs` 字段，仅 `svdq_*` 类型；layerwise 键不写则继承 `--layerwise-*`）。`--quantize` 开关、类型快捷开关、`--quantize-type`、`--quantize-backend` 等逐项 flag 已移除。转换独立模型用 `cache-dit-convert --svdq-config`（§5.4）。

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

1. 用 float 模型 + 校准回调收集统计（回调签名见 `QUANTIZATION.md` 的 PTQ 示例）。
2. `QuantizeConfig(quant_type="svdq_int4_r128", calibrate_fn=..., serialize_to=...)` → `cache_dit.quantize`。
3. 落盘是确定性文件名 + colocated manifest（`quant_config.json`）；`cache_dit.load(module, path)` 支持 config / 文件 / 目录三种输入，**先校验元数据再改模块**。
4. 量化完成后释放校准产物（`remove_quantization_stats`）。

### 5.3 smooth 策略（PTQ 与 DQ 不同）

`smooth_strategy` 总体合法值：`activation`、`identity`、`weight`、`weight_inv`、`few_shot`，但两侧可用集是互斥的：

- **PTQ 只接受 `activation`**（校准派生平滑）；传其他四个值会在 config 校验阶段直接 `ValueError`。
- **DQ 不接受 `activation`**（`quantizer.py` 会拒绝），只能用 `identity`（DQ 的默认）/`weight`/`weight_inv`/`few_shot`。

`few_shot` 是"先跑若干次真实 forward 再量化"，其 `few_shot_steps` 计数是**累积在同一 armed 模块上的**（同一 pipeline 跑两次 50 步 ≈ 100 次 forward），relax 策略见 `_SVDQ_FEW_SHOT_RELAX_STRATEGIES`。`few_shot` 与 `--compile-config 'transformer'` 组合时有专门的延迟 compile 顺序，改动前先看 `QUANTIZATION.md` 对应小节。

### 5.4 converter CLI

`cache-dit-convert`（或 `python3 -m cache_dit.convert`）一步完成"加载 float pipeline → 量化 transformer(s) / 可选主 text encoder → 保存完整 pipeline"。SVDQ 仍只支持 `_dq`，无需校准数据；PTQ 走 Python 校准流程。参数与示例见 `QUANTIZATION.md` 的 "Quantized Pipeline Converter CLI"。重载直接 `cache_dit.generate/serve <save_dir>`，不可再次传 `--quantize-config`。TorchAO checkpoint 支持 `tp=N` 与 `ulysses=N,tp=N`：不带 `--parallel-config` 时，加载会反量化、按 TP 计划切 bf16、再对各 rank 的本地 shard 重新量化（shard 级 scale 可能与单卡略有差异）；native FP8/NVFP4 checkpoint 走同样的本地 shard 重量化路径。加 `--parallel-config 'tp=N'` 则在 convert 阶段完成切分与量化（目前仅 TorchAO NVFP4），按 `cache_dit_quant/<component>/tp{N}/rank{R}/` 存 per-rank 分片并把 layer plan 写进 component manifest，serve 时必须同 `tp=N`（CP 可运行时追加），加载只按 plan 还原分片、不再反量化/重量化/重跑 planner；convert 的 TP worker 自动拉起，不需要手写 torchrun。

- 独立 `--save-dir`：先预检磁盘，再完整复制源目录；逐字节校验后只删除已量化组件的旧模型权重和分片索引。空间不足时复制前退出并提示原地命令。
- 原地 `--save-dir MODEL_DIR`：不复制、不删除、不改写源文件，只新增 `cache_dit_quant/` 与根 `quant_manifest.json`；原浮点权重保留，总磁盘占用增加。
- 两种模式都把量化 config、manifest 和权重写到 `cache_dit_quant/<component>/`。`source_model` 只用于模型选择与溯源；搬迁后不读取原源目录或 Hub 权重。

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
| `max_steps` | `1` | 每 N 次 transformer forward 刷新一次，`<=0` 只在退出时 dump |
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

#### B. 第 0 波原型探针（`[ ]` P-ConvRot，零新 CUDA）

- [ ] **P-ConvRot：ConvRot-NVFP4 纯 Python 原型探针**
  - 做法（直接调生产 CUDA 算子，不写 Python 近似量化器）：
    1. 权重离线旋转：`W_rot = (reshape(W.float(), N, K/G, G) @ H_G).reshape(N, K).to(torch.bfloat16)`，包进临时 `nn.Linear` 调生产 `NVFP4Linear.from_linear(...)` 得到 `qweight/wscales/wglobal_scales`。
    2. 激活在线旋转后走生产 kernel：`x_rot = (reshape(x, ..., G) @ H_G).to(torch.bfloat16)`，调生产 `fp4_quantize` 与现有 Linear/GEMM 路径对拍（探针做了 BF16 中间舍入，属于保守下界；生产 producer 可在 FP32 直接量化只会更好）。
    3. 同步用直接矩阵乘/生产 GEMM 检查数值：对拍 `X W^T` 与 `X_rot W_rot^T` 的未量化 BF16 误差应在浮点容差内（验证 `H` 正交与 Kronecker 索引方向无误）。
  - 对比臂（固定模型、固定初始 latent、固定 timestep 与 prompt）：BF16、现有 native `nvfp4`（无旋转）、`float8_per_row`、Regular `G=64`、Regular `G=256`、Sylvester `G=256`（检验 regular 是否真优于标准矩阵）。
  - 三层判据：
    1. 机制指标：每行 `block_amax`（块 scale）变异系数变化、被量化为 0 的小元素比例；
    2. **主判据**：全模型单步 velocity 相对 L2（固定 `(x_t, t, cond)` 跑完整 transformer 对 BF16，不看单层 MSE 单独下结论，更不看单图 PSNR）；
    3. **Go / No-Go 红线**：相对无旋转 native NVFP4 的单步模型误差相对下降 **<15–20% → 标 `[~]` 放弃**（不值在线旋转开销）；**>30% 且显著缩小与 FP8 差距 → 在至少两个不同结构模型（如 FLUX.1-dev 与 Qwen-Image-2.1-Turbo）复核仍成立后，才进入 Wave 1 写融合 producer**。

#### C. 第 1 波生产融合 producer（仅 P-ConvRot 过线后做）

- **新 CUDA producer（放 `csrc/kernels/fp4/`，接入单一 `_C_ops` registrar，走 `cache-dit-custom-kernel` 完整接入链）**：一个 kernel 完成 BF16 读入 → 组内 radix-4 蝶形旋转（`O(K log G)`，shuffle/smem 实数加减，**不要**用 `x @ H` 稠密小矩阵乘的 `O(KG)`）→ 行 global scale 归约 → per-16 E4M3 scale + E2M1 量化（严格保持 `__fdiv_rn`/`__fmul_rn` IEEE 舍入，不能因全局 `--use_fast_math` 改变舍入）→ 直接写 packed E2M1 与 canonical 128×4 swizzle scales。**中间旋转结果严禁以 BF16 落 HBM 再调旧 `fp4_quantize`**（会多约 50 MB/层的读写往返，吃掉收益）。目标开销增量控制在现有 `fp4_quantize`（~30 µs @4096×3072）之上 5–20 µs 内。
- **配置落点**：新增 scoped kwargs（如 `fp4_kwargs` 配 `_resolve_fp4_kwargs`，遵循 §7 原则不往 `QuantizeConfig` 顶层堆字段；或并入已有合适作用域，Plan 阶段定），含 `rotation_group_size`（`0` 表示关闭，合法 `{64, 256}`）、`rotation_type="regular"`。
  - **只允许 `quant_type="nvfp4"`（W4A4）开启**，**必须拒绝 `nvfp4_weight_only`**（激活不量化，单边旋转权重会破坏 `X W^T` 恒等式）。
  - **`fp4_fused_mlp` 初版与旋转显式互斥报错**：现有 `fp4_quantize_swiglu` 在 producer 内做 `value * silu(gate)`，若旋转必须作用在非线性**之后**的激活上，直接套现有 SwiGLU producer 会旋转错位置；除非后续把 SwiGLU 算进 rotate producer 内再做旋转，初版直接拒绝两者同开（含结构 pass 安装前预检）。
- **模块与序列化**：`NVFP4Linear` 开启 rotation 时激活量化改调 `fp4_rotate_quantize`（custom op 带 `register_fake` 进 `torch.compile` 图，**不要**在 compile 下退回纯 Torch matmul 旋转）；manifest 写 `rotation_group_size`（矩阵本体不存），load 时先校验与 config 一致（老 checkpoint 缺字段视为 `0` 关闭），不一致 fail-closed。
- **TP/DTensor 约束**：旋转是组对角块阵，只要组不跨 rank 就可在本地 K 分片独立旋转。rowwise `Shard(1)` 要求 `local_in_features % G == 0`（即 `(K/tp) % G == 0`），各 rank 本地旋转+本地量化+本地 GEMM+`all_reduce` 与全局旋转 GEMM 数学等价（`gx` 按本地分片 row amax，口径与现有 native rowwise 本地分片量化一致）；colwise `Shard(0)` 只要求 `K % G == 0`。不满足整除时 fail-fast 拒绝，不静默关闭 rotation。`precision_plan` 混合有/无旋转层时 fused pass 与 rank-uniform 规则同第 0 波修复项对齐。

### 13.3 第 0 波：现存 bug 防呆修复 + 零 kernel 探针（后续优先清这批）

测试要求：优先在**已有测试文件**里新增用例（不新建/修改 `.github/workflows/` 或 GPU CI matrix 脚本）；每个 bug 修复附 revert 反证（或旧实现必 FAIL 断言）。测试环境用独立临时 venv（以会话内用户最新指定为准）、跑 GPU 前先 `nvidia-smi` 确认卡空闲。

**防呆 bug 队列**：

- [ ] **B-1 `few_shot` × SVDQ `fused_mlp=True` × cache v2 旁路缓存**
  - 证据链：cache v2 在首个 forward pre-hook 才懒装 `block.forward` dispatcher（`src/cache_dit/caching/v2/installer.py` 的 `install()`），few-shot 在同一 forward 的 post-hook 物化并把 `block.forward` 换成 fused forward（`src/cache_dit/quantization/svdquant/ptq.py` 物化处 + `passes.py` 的 block pass），fused 快路径绕过原 forward（`fused_w8a8.py`）→ dispatcher 被旁路静默 0 命中；`release()` 只在 `block.forward is record.wrapper` 时恢复，会留下悬空 dispatcher 并在回退时触发 `coordinator.py` 的 `block dispatch occurred without an active transformer pass`。
  - 修法：在 `quantization/dispatch.py` 的 `quantize()` 以及 `svdquant/passes.py`、`fp8/passes.py` 写顶层 `block.forward` 前检查 `_cache_dit_v2_installer` / `_cache_dit_instrumentation`，非 sanctioned 路径 fail-fast 给可读错误（或走显式重装 dispatcher 流程并测试）；保证 `disable_cache` 清理幂等。落点测试：`tests/api/test_cache_v2_quant_offload.py`（CPU toy block forward 重写 stub 可复现）。
- [ ] **B-2 native 非持久 `qweight` 在普通 `load_state_dict(strict=True)` 下静默丢权重**
  - 证据：`QW8A8Linear`/`QW8A16Linear`/`NVFP4*`/`FP6*` 的 `qweight` 等为 `persistent=False`，`state_dict()` 只有 `bias`；只有 `_load_native_component` 会补写 `buffers.safetensors`。普通 `load_state_dict(strict=True)` 不报缺键，留下 meta/未初始化 buffer 到 forward 才炸或算垃圾。
  - 修法：在这些 native Linear 基类挂 `_register_load_state_dict_pre_hook`（或 `_load_from_state_dict` 检查）发现量化 buffer 未从量化 manifest 路径恢复时抛 `RuntimeError` 并提示用 `load_quantized_component` / `cache_dit.load`；同时在文档统一说明与 MXFP4（persistent）的差异。测试：`tests/quantization/test_serialization.py`（CPU 可测，验证旧代码静默通过、新代码报错且组件正常 load 不回归）。
- [ ] **B-3 TP overlap 资格 rank-local 判定与普通 TP `few_shot` 门禁**
  - 证据：`QW8A8Linear.tp_overlap_spec`（`src/cache_dit/quantization/fp8/linear.py` 约 312 行）读了 rank 本地的 `self.qweight.is_cuda`（BF16 路径 `src/cache_dit/distributed/tp_overlap.py` 专门注释要避免 rank-local 判定）；TorchAO localize 后按本地 shard shape 判 `%16` / `too small` skip（`quantize_ao.py` `_basic_filter_fn`），非均匀切分或单边未上卡时各 rank overlap spec/量化列表不一致，协商挂死。另 `validate_tp_compatibility`（`src/cache_dit/distributed/config.py`）只在 `tp_overlap`/`tp_sequence_parallel` 时调用，普通 `tp=N` + 非 W8A8 SVDQ `few_shot` 无门禁（已知会触发 DTensor sharding propagation 崩溃）。
  - 修法：`tp_overlap_spec` 改为只依赖全局 shape/类型的纯函数（不看设备状态），`enable_tp_overlap` 对 entry 规范排序后再协商；`precision_plan`/TP 下 shape skip 用全局或 rank-uniform 整除断言保护；把「非 W8A8 SVDQ `few_shot` 在任意 TP 下拒绝」放到不依赖 `tp_overlap` 的公共校验处。
- [ ] **B-4 `save_quantized_component` 加 TP 分片守卫**
  - 位置：`src/cache_dit/quantization/serialization.py` 的 `save_quantized_component` 目前无 `TpShardLinearMixin` / mesh>1 DTensor 检查（`docs/user_guide/QUANTIZATION.md` 自陈会静默写本地分片）。修法：非显式 baked `tp_plan` 路径检测到分片即 `ValueError`（照 `native_shard.dequantize_native_weights` 守卫写法）。测试放 `tests/quantization/test_serialization.py`。
- [ ] **B-5 `precision_plan` 静默丢弃与 fused 混合格式统计补齐**
  - 证据：TorchAO `quantize_ao.py` 的 plan 循环只在 `regional_quantize=True` 分支内执行，而模型无 `_repeated_blocks` 且未指定 `repeated_blocks` 时会被静默改 `regional_quantize=False`（仅 warning）→ plan 静默丢失。native FP8/FP4 的 GELU/SwiGLU pass 对混格式跳过无 `mixed_quant_format` 计数；且 `fp8_fused_mlp=True` 遇零目标 raise 而 `fp4_fused_mlp` 只返回 0，precision_plan 把部分层降成异格式时可能意外触发 raise。
  - 修法：显式 `precision_plan` 遇 `regional_quantize=False` 时 fail-fast（或移出 regional 限制统一生效，二选一在 Plan 定，推荐 plan 独立生效）；native FP8/FP4 pass 补 skip reason 计数（含 `mixed_quant_format`）；明确并测试 `precision_plan` 降档与 `fused_mlp=True` 组合的安装前预检行为。
- [ ] **B-6 CLI/YAML 配置面、文档过严表述与 auto/Ray 小门禁**
  - `src/cache_dit/config_specs.py` `QUANTIZE_PARAM_SPECS` 白名单无 `precision_plan`（也无 `observer`），但 `docs/user_guide/QUANTIZATION.md` 写 launch `quantize` 段可传 plan：给 `precision_plan` 加紧凑 parser（如 `pattern1:type1+pattern2:type2`，注意 value 不能是 `bf16`）并补测试，为 Wave 1 自动 plan 铺 CLI 出口；`observer` 至少 CLI 暴露开关或修正文档。
  - 修正 `QUANTIZATION.md`「所有量化必须先 `enable_cache` 再 `quantize`」的过度概括：只有重写顶层 `block.forward` 的 pass（SVDQ block fused、特定 normalization pass 等）严格需要；native FP8/FP4 `fused_mlp` 只改内层 module，不影响 surface digest。
  - `auto=True` pipeline 延迟 probe 在量化后模型上默认走 FakeTensorMode 且 dtype 取 `next(parameters())`（常是 FP32 bias 撞 `QW8A8Linear` BF16 断言）：量化模块存在时强制 real probe。Ray 传含 `calibrate_fn` 的 `QuantizeConfig` 时每 worker 独立重复校准（`svdquant/wNaN.py` 无 rank 守卫），加文档警告/日志或 rank-0 共享策略评估，不静默多做 N 倍校准。

**第 0 波探针队列（产物落 `.tmp/` 下，脚本不入主库，数字写回 §13）**：

- [ ] **P-NVFP4-Scale：离线权重 scale 精修（0 运行时开销、0 GEMM 改动）**
  - 测两组纯离线打包方法对 native NVFP4 权重的提升（对照默认 RTN）：
    1. **4-over-6（Four Over Six，arXiv:2512.02010）**：每 16 块分别按 `M=6`（`Δ=block_amax/6`）和 `M=4`（`Δ=block_amax/4`）量化取块内 MSE 小者。**关键防 E4M3 溢出**：权重全局 scale 分母改用 **256**（`wglobal = amax/(6*256)`），使 `M=4` 时块 scale 最大码值为 `256*6/4 = 384 ≤ 448`（`M=6` 时约 256）。`wglobal_scales` 按新值常量广播填充即可，激活 `gx` 仍按原 `row_amax/(6*448)` 算——GEMM 乘 `gx[m]*wglobal[n]` 完全不用改。
    2. **连续范围 MSE 搜索**：候选块 scale 倍率（如 `0.8×`–`1.8×` 原始块尺度扫约 100 个候选）逐个模拟 E4M3 舍入与 E2M1 量化后选 QDQ MSE 最小者；检查 `wscales ≤ 448` 过滤溢出候选。`llm-compressor` 的 `nvfp4_expanded_mse` 注释称其在对比 PR #2950 中优于离散 4/6，在本仓 DiT 上自行 A/B 验证，不盲信。
  - 顺带测 SVDQ 已有但默认 `0` 从未实测的 `svd_refine_iters`（`src/cache_dit/quantization/config.py` 与 `svdquant/quantizer.py` `_refine_lowrank_split`）取 `1/2/3` 的收益与打包耗时。
  - 判据：单层权重重构误差只是初筛，**必须看固定噪声多 timestep 的全模型单步 velocity 相对 L2**（SVDQ 涉及原子累加时不拿跨进程 e2e PSNR 当判据）。
- [ ] **P-Mixed20：自动混合精度 vs 简单「20% 角色/随机」基线（为 Wave 1 决策）**
  - 三臂同预算对比：① 全低精度（如 native `nvfp4` 或 `float8_per_row`）；② 按固定角色/末段 block 规则（参考 ConvRot 附录角色规律，但换成 FP8/BF16 保精度）或固定 seed 选 ~20% 的 role 组保 `float8_per_row`/`exclude`；③ 用现有 `QuantizeObserver` 按 **role 组聚合绝对 `sse`（`Σsse` 或 `sqrt(Σsse/Σsref)`，不要拿单层 `rel_err` 跨层直接比）** 贪心选同样 ~20% 预算。
  - 判据：固定初始噪声多 `t` 的 `||v_q − v_ref||²`。若 Observer 组级方案打不过简单角色/随机 20%，Wave 1 混合精度只做「简单规则 + 预算生成 `precision_plan`/`exclude_layers`」，**不做复杂敏感度搜索**。
- [ ] **P-FP8-Block：复测 native `float8_per_block` 当前性价比**
  - 早期慢 1.2 s 结论来自手写 GEMM 时代，11 月已切 CUTLASS collective。在当前代码上测 `backend="cache_dit"` `float8_per_block`（1×128 激活 scale）的 FLUX e2e（eager/compile）与相对 `float8_per_row` 的单步误差下降，作为「FP8 提精度不想上 SVDQ」的零开发推荐档验证。

### 13.4 第 1 波候选队列（第 0 波后逐个做；**不含任何 ModelOpt 项**）

按依赖与实测结论挑选，不是一次全做：

- [ ] **W1-A ConvRot-NVFP4 融合 producer 落地**（前置：`P-ConvRot` 达标）
  - 按 §13.2.C 实现；验收：与原型探针（FP32 旋转直接量化版 oracle）数值容差对齐（`qdata`/scale 码偏差在舍入级、输出 rel-L2 < 1e-2）、`torch.compile(fullgraph=True)` 与 CUDA Graph 通过、`fp4_fused_mlp`/`nvfp4_weight_only`/不整除 `G` 的分片显式拒绝、manifest save/load 往返一致，e2e 报 fused producer vs 独立 rotate 的 kernel 时间与 FLUX 多轮中位时延。
- [ ] **W1-B NVFP4 权重 scale 搜索 / SVDQ `svd_refine_iters` 固化**（前置：`P-NVFP4-Scale` 有显著单步模型收益）
  - native NVFP4 在 scoped kwargs（如 `fp4_kwargs["weight_scale_search"]`）提供离线打包选项；它只改变量化产物 `wscales`/`wglobal_scales` 字节，加载与推理完全走原 `NVFP4Linear` 路径（manifest 记录 provenance 即可，load 不需重跑搜索），checkpoint 往返必须与 online 结果逐位一致。
  - SVDQ `svd_refine_iters` 若收益确定，在 `QUANTIZATION.md` 给出推荐值与打包耗时说明（默认行为改动需用户明确拍板）。
- [ ] **W1-C 跨后端统一 `precision_plan` 编排 + 轻量自动混合精度**（前置：`P-Mixed20` 证明规则/plan 有效）
  - **外层统一 plan resolver（避免 O(N²) 后端内白名单）**：在公共 `quantize` 分派前把 `precision_plan` 解析为 `{quant_type: [matched_layers]}` 与 BF16 `exclude_layers`（`precision_plan` 本身不允许 `bf16` 值），按层名拆成子模块分组调用各后端已有的 `quantize_*` 入口（解决 native FP8 只准 FP8 三档、native NVFP4 只准 NVFP4 两档、SVDQ 全拒 plan 的隔离）。先支持 `nvfp4`/`float8_per_row`/BF16 少数常用组合，明确优先级与冲突报错（例如同一 layer 被两条 pattern 匹配时按最长 pattern 规则，与现有 `shard.py` 语义一致）。不支持 TorchAO `regional_quantize=False` 静默丢 plan 的路径。
  - **自动 plan v1**：新增独立 scoped 配置（如 `auto_precision` dict 配 `_resolve_*`，校准回调字段**不要复用** native 拒绝的 `calibrate_fn`）；按 **role 组**分配（QKV 组、SwiGLU/GEGLU MLP 组、单流合并 QKV-MLP 投影对——不能逐单层拆散 fused MLP 对），v1 用 Observer 组级 `sse` + 参数预算贪心输出 `precision_plan` + `exclude_layers`；报告强制附带「同预算固定角色/随机基线」与「全低精度基线」的 velocity MSE 对比。v1 先只支持单卡（Observer 在 TP 下仍拒绝；后续需要时再做 per-rank local shard 观测）。
  - **自动 plan v2（仅当 v1 打不过基线时做）**：teacher-forced 一阶梯度归因——对 BF16 参考图（block 级 `torch.utils.checkpoint` 控显存）求导 `L=||v_ref − v_q.detach()||²`，在**参考输入 `x_ref`** 上 `no_grad` 算各层 `Δy_l`（现有 Observer 在量化输入上算 `y_ref`，不可直接照搬），分数 `|⟨g_l, Δy_l⟩|`，内置自洽检查 `Σ⟨g_l, Δy_l⟩ ≈ 2L`（偏差过大自动告警回退 v1）。绝不穿过量化 custom op 反传（无 backward 且 self-bias）。
- [ ] **W1-D 量化 `layerwise_offload` 性能与 `state_dict` 语义根治**
  - 根因：量化权重是 `register_buffer`，通用 mirror `_tensor_state_requires_sync_back`（`src/cache_dit/offload/layerwise.py`）只对 eval 下的 `parameter` 跳过 D2H 回写 → 每层每步 H2D 全量 + D2H 全量同步（`non_blocking=False`）拷贝，每层 5–6 个权重 buffer 各搬两次（这是 `--offload-config svdq` 慢到数百秒/step 的主因）。
  - 修法：将推理期不变的量化权重改为 `nn.Parameter(..., requires_grad=False)`（**属性名保持 `qweight` 等不变**；若担心 Parameter 语义影响太广，备选给 mirror 加 frozen state 标记跳过回写），并把 `_materialize_onload_sync` 改为同层 pinned mirror `non_blocking=True` 异步搬入 + 每层一次 stream 同步。
  - 兼容核对：SVDQ 加载/序列化中依赖 `named_buffers` 的位置（`state_dict` 键名不变但遍历类型会变）、offload mirror 的 `_assign_direct_state_tensor`、storage dtype view。验收：toy 层 forward 一次 D2H 回写次数为 0，真实 SVDQ 模型 offload 输出与改前容差内一致并报告 step 时间前后对比。
- [ ] **W1-E SVDQ-FP8 TP checkpoint 存取 + converter baked TP 扩到 native（不含 ModelOpt）**
  - SVDQ-FP8 TP checkpoint：放宽 `svdquant/wNaN.py`、`ptq.py` 保存/加载对 `precision=="fp8"` 的 TP `NotImplementedError`；**写 W8A8 专用分片规则**（rowwise `Shard(1)`：`qweight` 沿 K 切、`wscales` 是按输出通道 N 的 scale 应 replicate **不能照抄 W4A4 的 `cat(0)`**、`smooth_factor` 与 `proj_down` 沿 K 切、`proj_up` stack；colwise `Shard(0)` 对称切 N 与 `bias`/`wscales`）。验收 TP2 在线量化存盘 → 各 rank 本地加载与单卡全量 `state_dict` shard 后逐位一致，单层前向一致；随后再接 `cache-dit-convert` 的 `_dq` 路径。W4A8 同模式作为后续可选。
  - `cache-dit-convert` `--parallel-config 'tp=N'` baked TP（`converter.py` 目前硬编码仅放行 TorchAO NVFP4）扩展到 native FP8 / NVFP4：在 convert 阶段各 TP rank 直接对本地 shard 量化并落 per-rank 分片与 plan manifest。验收 spy 断言运行时加载**不再二次量化**（`quantize` 调用数为 0）、无需单卡整模型 BF16 物化峰值、生成结果与同设置非烘焙路径精度口径一致。同时把组件级 `save_quantized_component`/`load_quantized_component` 的 Python 入口与 load 入参不对称补齐。
- [ ] **W1-F 小切口扩展：`few_shot` 落盘、weight-only `tp_overlap`、text encoder NVFP4-WO**
  - `few_shot` 物化后允许 `serialize_to` / convert 落盘（目前 `converter.py` 硬拒 few_shot；物化完成后 smooth/低秩参数已是固定张量，数学可存，检查 controller 生命周期与清理标记；未物化状态调用必须报错）。
  - `float8_weight_only` / `nvfp4_weight_only` 接入 `tp_overlap`：给 weight-only Linear 加 `tp_overlap_spec`（用全局 shape 判定，不读 `is_cuda`）与 C++ `Plan` 薄 launch 分支调现有 CUTLASS weight-only collective（激活 BF16 无 `ascales` 切行问题，HBM 权重带宽瓶颈与 PCIe AR 正交）。测试放 `tests/kernels/test_tp_overlap.py`（overlap 对非 overlap 数值一致）。
  - `nvfp4_weight_only` 加入 `TEXT_ENCODER_QUANT_TYPES`（`src/cache_dit/quantization/config.py`，评估是否同时放 `fp6_weight_only`）：核 TE Linear 几何对齐/padding、TP/`regional`/`exclude` 行为与 checkpoint 保存加载，跑小模型 TE 量化输出对拍。`fp6_weight_only` 目前仍是 dequant + `F.linear`（无原生 weight-only collective），若放开需在文档写清 eager 显存与性能预期。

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

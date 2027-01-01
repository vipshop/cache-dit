---
name: cache-dit-generate-cli
description: "Use when running, composing or debugging any Cache-DiT CLI: `cache_dit.generate` / `cache-dit-generate`, the OpenAI-compatible `cache_dit.serve` / `cache-dit-serve` server, or `cache-dit-convert` quantized-pipeline conversion. Covers model/example selection, cache and calibrators, TorchAO/native FP8/NVFP4/SVDQuant quantization, attention backends, parallel degrees, CPU/AdaLN offload, torch.compile, sampling, serving endpoints, single-NPU Ascend generation and serving (`--ray-device npu`) and conversion artifacts. 触发词：generate CLI、serve CLI、convert CLI、命令行推理、服务启动、Ascend 单 NPU 文生图与图像编辑、模型转换、--sampling-config、--compile-config、FLUX e2e、多卡推理。"
argument-hint: "说明要用的命令（generate/serve/convert）、模型或 example、GPU 数或单 Ascend NPU、显存预算和目标（速度、显存、精度、多卡、量化、服务、转换）。"
user-invocable: true
---

# Cache-DiT Generate / Serve / Convert CLI

## 0. 适用范围

用于 Cache-DiT 的三个命令行入口：

- `python -m cache_dit.generate` / `cache-dit-generate`：单次生成、性能与精度验收；
- `python -m cache_dit.serve` / `cache-dit-serve`：本地 OpenAI 兼容图像/视频服务；
- `cache-dit-convert` / `python3 -m cache_dit.convert`：把浮点 pipeline 离线转换为可自包含重载的 TorchAO、native FP8/NVFP4 或 SVDQ DQ checkpoint。

三者共享模型 selector、量化、并行和采样概念，但 `serve` 增加 HTTP/传输选项，`convert` 是独立离线工具。完整逐项选项见 [`references/options.md`](./references/options.md) 和仓库文档 `docs/user_guide/CLI.md`。

不覆盖：新模型接入（`cache-dit-model-integration`）、量化算法与后端实现（`cache-dit-quantization`）、并行 planner 与通信原语（`cache-dit-distributed`）、attention 后端实现（`cache-dit-attention`）。

## 1. 通用参数规则（generate / serve）


1. **入口只有两个**：`python3 -m cache_dit.generate` 或 `cache-dit-generate`，参数完全一致。
2. **所有 `--xxx-config` 都是一个逗号分隔的 `k=v` 列表**，整体必须加引号。cache/calibrator/attn 的首个裸项等价于 `type=<值>`，quantize 的首个裸项是 transformer 类型，compile/offload 的首个裸项是对应 component/mode：
   ```bash
   --cache-config 'DBCache,rdt=0.2'
   --compile-config 'transformer,vae,dynamic=false'
   --offload-config 'layerwise,text=true'
   ```
3. **统一使用 `--xxx-config`**；`--xxx-params` 仅作为内部保留的兼容别名，不推荐直接使用（`--quant-comm-config` 是 `--quant-communicate-config` 的短名）。不要混用新旧逐项开关，它们已删除。
4. `--quantize-config` **本身就是量化开关**：第一个裸项是 transformer 类型，`text:<type>` 选择主 text encoder；不传类型时默认 `float8_per_row`。VAE 不可量化。
5. `--calibrator-config` **依赖** `--cache-config`；没有 cache 会直接报错。
6. `--parallel-config` 的轴度数是真实度数：`ulysses × ring × tp` 的乘积必须等于进程数。度数为 1 的轴不建组；只写 `vae=true` / `text=true` / `controlnet=true` / `ulysses_anything=true` 而不带一个 >1 的轴，是 **silent no-op**。
7. `--quant-communicate-config` 需要 `ulysses > 1`，否则报 `requires Ulysses parallelism`。
8. `--svdq-config` 只能配 `svdq_*` 类型的 `quant_type`；`lora_layout=row_major` 必须同时给 `runtime_kernel=cute`。
9. 进度条只在 **stdout/stderr 都是真实终端且 rank 0** 时显示；管道、日志文件和 notebook 输出不会再有逐行 `\r` 刷屏。
10. 多卡默认 `--launcher auto`：CLI 按 `--parallel-config`（或 `--launch-config` 的 `parallel` 段）启动 worker。CUDA 用 `CUDA_VISIBLE_DEVICES` 选卡，优先用 Ray。Ascend 用 `ASCEND_RT_VISIBLE_DEVICES` 选卡，`auto` 和 `local` 都启动本地子进程。详见[昇腾多卡推理](../../../docs/user_guide/ASCEND_NPU.md#distributed-inference)。

## 2. `cache_dit.generate`：最小命令

```bash
# 列出所有已注册例子
python3 -m cache_dit.generate list

# 按注册名跑（FLUX.1-dev）
export FLUX_DIR=/path/to/FLUX.1-dev
python3 -m cache_dit.generate flux --save-path flux.base.png

# 按模型路径跑（自动匹配例子；歧义时加 --task）
python3 -m cache_dit.generate /path/to/FLUX.1-dev --task T2I --save-path flux.base.png
```

常用采样参数统一写成 `--sampling-config 'height=1024,width=1024,steps=28,frames=124,fps=24,seed=0'`；旧的逐项 sampling flag 已删除。输出/重复参数仍是独立的 `--save-path`、`--repeat`、`--warmup`。

### 2.1 模型文件查找顺序（本机开发）

在本工作区开发时，按以下顺序查找模型权重，找到即停止：

1. `/workspace/dev/vipdev/hf_models/`
2. 当前工作区下的 `hf_models/` 目录
3. `$HF_MODELS` 指向的目录
4. `$HF_MODEL` 指向的目录

本地模型目录名通常与 Hugging Face repo 名一致，例如：

```bash
export FLUX_DIR=/workspace/dev/vipdev/hf_models/FLUX.1-dev
python3 -m cache_dit.generate flux --sampling-config 'height=1024,width=1024'
```

不是所有模型都在本地；上述位置都没有目标模型时，先确认是否已下载，或改用 `--model-path` 指向实际目录，不要用不存在的路径硬跑。

### 2.2 Ascend 单 NPU 离线生成与编辑

`--ray-device npu` 启用与 serve 相同的单 NPU Ray worker。依赖和选卡方式见 [Ascend 服务示例](#34-ascend-单-npu-生成与编辑)。使用 BF16 源权重和默认 launcher，至少预热和推理各一次。除文生图外，支持 `flux2_klein_4b_edit`，可用 `--image-path` 指定单张输入图。可选 `--quantize-config w8a8_npu`，由 worker 在预热前在线量化 Transformer。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.generate flux2_klein_4b \
  --model-path /path/to/FLUX.2-klein-4B --ray-device npu \
  --sampling-config 'H=512,W=512,steps=4,seed=1729' --save-path ascend.png
```

## 3. `cache_dit.serve`：本地 OpenAI 兼容服务

```bash
pip install -U "cache-dit[core]"
CUDA_VISIBLE_DEVICES=0 python3 -m cache_dit.serve \
  black-forest-labs/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12' \
  --compile-config 'transformer'

curl -s http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"a cat","size":"512x512","seed":0,"response_format":"b64_json"}'
```

`cache-dit-serve` 是同义 console 入口。selector、模型路径、cache/量化/并行/offload/compile/sampling 全部复用 generate 的参数语法；启动 sampling 是请求默认值，HTTP 请求字段优先。

### 3.1 server 专属选项

| 选项 | 默认 | 含义 |
|---|---|---|
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8000` | 监听端口 |
| `--served-model-name` | 注册模型名 | `/v1/models` 返回的 model id |
| `--output-dir` | `./outputs/serve` | 图像/视频落盘目录 |
| `--api-key` | `$CACHE_DIT_API_KEY` | 可选 Bearer token；`/health` 保持公开 |
| `--max-image-mb` | `20` | 单图上传上限 |
| `--public-url` | 请求 base URL | 反向代理后的外部 URL 前缀 |
| `--max-queue-depth` | None | 活跃（queued 或 in_progress）视频 job 上限，超出时创建请求返回 HTTP 429 |
| `--request-timeout` | None | 等待单推理槽位的最长秒数（排队等待，不含生成耗时）；超时返回 HTTP 504 |
| `--shutdown-grace-timeout` | `5.0` | 关停时等待运行中视频 job 的宽限秒数，超时后取消 |
| `--max-history` | `256` | 内存中保留的已完成/失败视频 job 与生成图像记录上限，超出淘汰最旧项 |
| `--executor {ray}` | `ray` | 执行后端；当前只支持 Ray |
| `--ray-address` | None | 已有 Ray 集群地址 |
| `--ray-runtime-env` | None | 传给 `ray.init` 的 JSON |
| `--ray-transfer-backend` | `auto` | `auto`、`save_pretrained`、`from_pretrained`、`object_store` |

### 3.2 端点与请求

- 图像：`POST /v1/images/generations`、`POST /v1/images/edits`（multipart，单图/多图 + 可选 mask）、`GET /v1/images/{id}/content`。
- 视频：`POST /v1/videos` → `GET /v1/videos/{id}` 轮询 → `GET /v1/videos/{id}/content?variant=video`；另有 list/delete。生命周期为 queued/in_progress/completed/failed，queued 可删除、running 删除 409。
- 公共：`GET /v1/models`、`GET /v1/models/{id}`、`GET /health`、`GET /docs`。
- 图像字段：`prompt`、`size`、`seed`、`num_inference_steps`、`guidance_scale`、`true_cfg_scale`、`negative_prompt`、`response_format=b64_json|url`、`output_format=jpeg|png|webp`、`n`；编辑另加 `image`、`mask`。
- 视频字段：`prompt`、`seconds` 或 `num_frames`（互斥）、`size`、`fps`、`seed`、`num_inference_steps`、`guidance_scale`、`true_cfg_scale`、`negative_prompt`。
- 图像默认 JPEG quality 95；`output_format=png` 无损。URL 响应跳过 base64，编码/落盘在线程执行且不占推理锁。
- 单模型、bs=1、`n>1` 返回 400；固定 `sample_sigmas` 或 `steps_mask` 锁步数；请求级 cache/量化/并行不可变。
- H3 原生 24fps、`17*n+5` 帧、5–15 秒。客户端用 `examples/serve/video_client.py` 的 raw-response API，不能伪造 Sora typed `Video` 元数据。

### 3.3 worker 内能力与限制

- 单卡也走 `src/cache_dit/ray/` 的一个 actor；多卡 actor 数由 `--parallel-config` 度数乘积决定。
- 支持组件并行与组件 compile、generic/diffusers offload、worker 内主 TE 量化、VAE tiling/slicing、SVDQ few-shot、AdaLN host/online。
- 组件 modifier 必须配 >1 的并行轴；VAE tiling/slicing 不可与 VAE-P 组合；AdaLN 不可与 SVDQ few-shot layerwise offload 组合。
- 启动即拒绝：CUDA Graph、full graph、transformer/text/controlnet 的 dynamic compile、max-autotune、关闭 regional compile、device-map、profiler/memory tracking。详细限制见 `docs/user_guide/SERVING.md`。

### 3.4 Ascend 单 NPU 生成与编辑

按 `docs/user_guide/ASCEND_NPU.md` 准备 CANN 和匹配的 PyTorch / `torch_npu`，安装 `cache-dit[serving]`，并使用支持 Ascend NPU 的 Ray。使用 BF16 源权重，至少预热一次。编辑 FLUX.2-klein-4B 时用模型路径加 `--task IE2I` 启动，向 `/v1/images/edits` 上传参考图。启用 `--quantize-config w8a8_npu` 时，worker 环境需要安装 `mindiesd` 并使用默认 `--ray-transfer-backend auto`。完整约束见 `docs/user_guide/SERVING.md`。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m cache_dit.serve /path/to/FLUX.1-dev \
  --ray-device npu --served-model-name flux --warmup 1 \
  --sampling-config 'H=512,W=512,steps=4' --port 8000
```

在 Ray 启动前设置 `ASCEND_RT_VISIBLE_DEVICES`。使用 `--ray-address` 时，在承载 worker 的 Ray 节点上设置，按该节点的 CANN 可见编号选卡。Ray 分配一张 NPU，worker 绑定本地 `npu:0`，默认使用 CPU 随机数生成器。

预热完成、HTTP 开始监听后，检查 `/health` 并发送文生图请求。接口返回 JSON，`data[0].b64_json` 包含 Base64 编码的 PNG：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux","prompt":"a cat","size":"512x512","seed":0,"output_format":"png"}'
```

## 4. `cache-dit-convert`：完整量化 pipeline 转换

```bash
python3 -m cache_dit.convert /path/to/FLUX.1-dev \
  --save-dir ./FLUX.1-dev-fp8 \
  --quantize-config 'float8_per_row,text:float8_weight_only'

# 源目录过大时原地增加量化权重，保留全部原文件
python3 -m cache_dit.convert /path/to/MiniMax-H3 --workflow t2va \
  --save-dir /path/to/MiniMax-H3 \
  --quantize-config 'nvfp4,text:float8_weight_only'
```

| 选项 | 必填 | 默认 | 含义 |
|---|---|---|---|
| `MODEL_DIR` | 是 | — | 浮点 diffusion 模型目录或 Hub id，位置参数 |
| `--save-dir` | 是 | — | 空的完整复制输出目录，或 `MODEL_DIR` 本身进入原地模式；两者不得互相包含 |
| `--quantize-config` | 是 | — | transformer 与可选主 text encoder 配置，语法同 generate |
| `--workflow` | ModularPipeline 必填 | None | 例如 `t2va`；普通 DiffusionPipeline 不可传 |
| `--torch-dtype {float16,bfloat16,float32}` | 否 | `bfloat16` | 加载浮点 pipeline 的 dtype |
| `--device` | 否 | `cuda` | 量化执行设备 |
| `--svdq-config` | 否 | None | SVDQ 算法选项 `k=v,k=v`（streaming PTQ 传 `calibration_spans_path=<dir>`） |
| `--streaming` | 否 | False | 有界内存流式转换（原地、journal 记录；SVDQ PTQ 需配 sidecar） |
| `--resume` | 否 | False | 需配 `--streaming`，校验 journal/摘要后继续中断的流式转换 |
| `--verbose` | 否 | False | 打印详细量化信息 |

- 支持 TorchAO 六种 FP8/NVFP4 类型、native FP8/NVFP4 与 SVDQ `_dq`；另外 `--streaming` 下支持全部 canonical SVDQ PTQ family 配 `--svdq-config 'calibration_spans_path=<dir>'`（由 `build_svdq_calibration_spans` 产出；无 TP 或 `--parallel-config tp=1` 要求 `tp_path="none"`，`tp=N`（N>1）要求匹配 `tp_size`/`tp_group_ranks` 的 `tp_path="native"`，`tp_path="legacy"` 不支持流式）。非流式 SVDQ PTQ、缺 sidecar 的流式 PTQ 以及 TorchAO INT8/INT4、MXFP4、SVDQ `few_shot` 仍拒绝（CLI gate `exit 2`）。`generate`/`serve` 传 SVDQ PTQ quant type 会在加载模型前快速失败并指向 `cache-dit-convert --streaming`；加载转换后的 streaming PTQ checkpoint 推理不再需要 sidecar 目录。
- SVDQ FP8/W4A8/W1A4/W2A4/W3A4 必须配 `--torch-dtype bfloat16`。旧 `--model-path` / `--quant-type` 是弃用别名。
- 这是独立离线工具，不接受 generate 的 cache/parallel/compile/sampling 参数。普通 pipeline 量化所有 transformer partition；ModularPipeline 必须显式给 `--workflow`。
- 独立模式先做磁盘预检，再完整复制 `MODEL_DIR`；复制结果逐字节校验后，仅删除已量化组件的旧模型权重与分片索引。空间不足时在复制前失败并提示原地命令。
- 原地模式不复制、不删除、不改写任何源文件，只新增 `cache_dit_quant/` 与根 `quant_manifest.json`；原浮点权重保留，因此总磁盘占用增加，但运行时只加载量化组件。
- 两种模式的量化 config、manifest 和权重都位于 `cache_dit_quant/<component>/`；非量化权重、配置、资产和自定义代码随完整目录保留。
- 重载直接运行 `python3 -m cache_dit.generate ./FLUX.1-dev-fp8` 或 `python3 -m cache_dit.serve ./FLUX.1-dev-fp8`，不要再传 `--quantize-config`。目录可任意重命名，manifest 的 `source_model` 只用于模型选择与溯源，不提供运行时权重。
- native FP8/NVFP4 checkpoint 的 TP 加载通过 `quantization/presharded.py::apply_tp_plan` 重放转换时录制的 plan；`quantization/native_shard.py` 处理默认 legacy DTensor 分片的 dequantize/requantize，`quantization/shard.py` 处理 native `TensorParallelLinear` 路径（FP8 支持 SM120 `tp_overlap`）；预量化 checkpoint 不可再融合 LoRA 或用 `device_map=balanced`。SVDQ 只允许用 `--svdq-config` 覆盖 `runtime_kernel` 和 `lora_layout`。
- 单组件可用 `cache_dit.load(module, "./FLUX.1-dev-fp8/cache_dit_quant/transformer")`；旧 SVDQ 文件/目录加载保持兼容。

## 5. generate / serve 参数家族速查

| 目标 | flag / 别名 | 主要键 |
|---|---|---|
| 缓存 | `--cache-config` | `type=DBCache|SeaCache|SoftCache`、`mode=v1|stacks|v2|block`、`Fn`、`Bn`、`rdt`、`ws`、`wi`、`mc`、`mcc`、`scm`、`steps_mask`、`seacache_*`、`softcache_*`、`auto` |
| 校准器 | `--calibrator-config` | `type=taylorseer|dmd|foca|svd|hicache|brace|bezicast|residual_motion` + 各自键 |
| 量化 | `--quantize-config` | 首个裸项或 `quant_type` 选 transformer 类型，`text:<type>` 选主 text encoder；`backend`、`exclude_layers`、`regional_quantize`、`per_tensor_fallback`、`precision_plan`（`p1:t1+p2:t2`，不用 `,`）、`observer`（`true` 或 `k=v+...`）、`fp4_kwargs`、`verbose`、`fp8_fused_mlp`、`fp4_fused_mlp`、`auto_precision`（`policy=fixed_role` 或 `policy=replay+plan_path=...`，需同组显式 `quant_type` + `backend=cache_dit` + native FP8/NVFP4；observer/gradient/calibration_fn 仅 Python；与 `precision_plan`/`observer` 互斥）；不支持 VAE |
| SVDQuant | `--svdq-config` | `runtime_kernel`、`lora_layout`、`smooth_strategy`、`few_shot_*`、`fused_mlp`、`packed_a4_*`；offload/placement 走 `--offload-config svdq` |
| 注意力 | `--attn-config` | `type=native|flash|flash_varlen|sage|sage3|ffpa[,bits=16|8|4]|sol_attn|...` + 后端专属键 |
| 并行 | `--parallel-config` | `ulysses`、`ring`、`tp`、`vae`、`text`、`controlnet`、`tp_overlap`、`ulysses_anything`、`ulysses_async`、`ring_rotate_method`、`ring_convert_to_fp32` |
| 通信量化 | `--quant-communicate-config` | `bits=8|6|4`、`quant_type=per_token|per_group_16|per_group_32`、`quantize_k` |
| Offload | `--offload-config` | `layerwise`、`svdq`、`cpu_offload`、`sequential_cpu_offload`、`adaln_host`、`adaln_online`、`device_map`；layerwise 默认 `async_transfer=true,transfer_buckets=4` |

`--offload-config svdq` 不是通用逐层卸载：SVDQ few-shot 在运行时才 materialize 量化权重，必须由量化控制器决定 CPU placement、延迟搬到执行设备、以及当前 forward 期间的临时 layerwise offload。因此它隐含 `layerwise_offload=true`、`offload_quantized_layers_to_cpu=true`，只接受 SVDQ placement/transfer 键；`--svdq-config` 只放算法参数，且必须配 `svdq_*` 的 transformer 类型。它不能与其他 offload mode 同时使用。

```bash
--offload-config 'layerwise,async_transfer=true,transfer_buckets=4'
--quantize-config 'svdq_nvfp4_r32_dq' --svdq-config 'smooth_strategy=few_shot' --offload-config 'svdq'
--offload-config 'cpu_offload'
--offload-config 'sequential_cpu_offload'
--offload-config 'adaln_host'
--offload-config 'adaln_online'
--offload-config 'device_map'
```
| 编译 | `--compile-config` | components: `transformer,text,vae,controlnet`；options: `repeated_blocks,dynamic,cuda_graph,full_graph,max_autotune`。旧逐项 compile 开关已删除 |
| 采样 | `--sampling-config` | `height,width,steps/num_inference_steps,num_frames,seed,saved_fps,negative_prompt,generator_device` + pipeline 专属键 |
| Launch | `--launch-config` | 新 schema sections: `parallel,quant_communicate,cache,calibrator,quantize,svdq,attn,compile,sampling,offload,extra` |
| 输出/诊断 | `--cache-summary`、`--track-memory`、`--profile`、`--profile-activities`、`--profile-dir` | `--profile-activities CPU GPU MEM` |

完整选项、默认值与别名见 [`references/options.md`](./references/options.md)；参数键的权威定义在 `src/cache_dit/cli/params.py` 与 `src/cache_dit/cli/cache.py`。

## 6. generate 已验证 recipe（FLUX.1-dev）

### 4.1 基线 / cache / compile

```bash
export FLUX_DIR=/path/to/FLUX.1-dev

python3 -m cache_dit.generate flux --save-path flux.base.png
python3 -m cache_dit.generate flux --compile-config 'transformer' --save-path flux.compile.png
python3 -m cache_dit.generate flux --cache-config 'DBCache,rdt=0.12' --compile-config 'transformer' \
  --save-path flux.cache.png
```

`rdt` 是 `residual_diff_threshold`，默认 0.12；蒸馏模型通常需要调高。`--compile-config 'transformer'` 默认只编译 repeated blocks。

### 4.2 Cache + 校准器

```bash
python3 -m cache_dit.generate flux \
  --cache-config 'DBCache' \
  --calibrator-config 'taylorseer,order=1' \
  --save-path flux.taylorseer.png
```

`--calibrator-config` 只能和 `--cache-config` 一起用。TaylorSeer 的 `order` 默认 1。

### 4.3 FP8 + compile

```bash
python3 -m cache_dit.generate flux \
  --quantize-config 'float8_per_row' \
  --compile-config 'transformer' \
  --save-path flux.fp8.png
```

`--quantize-config` 省略 `quant_type` 时就是 `float8_per_row`；`backend` 省略时 AUTO。FP8 per-row + compile 是单卡首选加速档。

### 4.4 Cache + 校准器 + FP8 + attention + compile（组合档）

```bash
python3 -m cache_dit.generate flux \
  --cache-config 'DBCache,rdt=0.12' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'native' \
  --compile-config 'transformer' \
  --save-path flux.unified.png
```

ffpa 家族支持 `bits` 简写，替代完整 backend 名：`'ffpa,bits=8'` = `ffpa_fp8`、`'ffpa,bits=4'` = `ffpa_fp4`、`'ffpa,bits=16'` = 纯 fp16/bf16 的 `ffpa`；后面的键按所选精度族校验，例如 `'ffpa,bits=8,fp8_hadamard=true'`。`ffpa_fp8_per_block` 是量化粒度不是位宽，仍用全名；`bits` 只对 `type=ffpa` 有效，与具体 backend 同写会报错。

### 4.5 SVDQuant

```bash
# native GEMM + native layout（默认）
python3 -m cache_dit.generate flux \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'lora_layout=native' \
  --save-path flux.svdq.native.png

# CuTe + native layout
python3 -m cache_dit.generate flux \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'runtime_kernel=cute,lora_layout=native' \
  --save-path flux.svdq.cute.native.png

# CuTe + row_major layout（row_major 必须配 cute）
python3 -m cache_dit.generate flux \
  --quantize-config 'svdq_nvfp4_r32_dq' \
  --svdq-config 'runtime_kernel=cute,lora_layout=row_major' \
  --offload-config 'svdq' \
  --compile-config 'transformer' \
  --save-path flux.svdq.cute.row_major.png
```

三种合法 `runtime × layout` 组合：`native+native`、`cute+native`、`cute+row_major`；`flashinfer*` 固定 `native`。

### 4.6 双卡 Ulysses + FP8 通信量化

```bash
CUDA_VISIBLE_DEVICES=4,5 python3 -m cache_dit.generate flux \
  --parallel-config 'ulysses=2' \
  --quant-communicate-config 'bits=8' \
  --cache-config 'DBCache,rdt=0.12' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'native' \
  --compile-config 'transformer' \
  --save-path flux.ulysses2.png
```

`bits=8` 默认 `quant_type=per_group_16`、`quantize_k=true`。不需要 `torchrun`。

### 4.7 TP / TE-P / VAE-P / ControlNet-P

```bash
# TP2
python3 -m cache_dit.generate flux --parallel-config 'tp=2' --compile-config 'transformer'
# TP2 + 文本编码器并行
python3 -m cache_dit.generate flux --parallel-config 'tp=2,text=true'
# TP2 + VAE 并行
python3 -m cache_dit.generate flux --parallel-config 'tp=2,vae=true'
# 加上 ControlNet 并行（模型带 controlnet 时）
python3 -m cache_dit.generate flux --parallel-config 'tp=2,controlnet=true'
```

`vae/text/controlnet` 是组件修饰键，必须和 `tp`/`ulysses`/`ring` 中的一个 >1 轴写在同一个 `--parallel-config` 里。

MiniMax-H3 冷启动可用 `local_weight_shards=true`；SM120 TP2/TP4（原生 FP8 `backend=cache_dit` / checkpoint、`svdq_fp8_*` 或 BF16 `RowwiseParallel`）可加 `tp_overlap=true`（支持 `--launcher auto/ray/local`、`torchrun` 与 Ray serve，不支持 `bitsandbytes_4bit`）。多卡组合见 [多卡示例](../../../docs/EXAMPLES.md#multi-gpu)。

### 4.8 Offload / CUDA Graph / steps mask

```bash
# 通用逐层 offload（默认 async_transfer=true、transfer_buckets=4）
python3 -m cache_dit.generate flux --offload-config 'layerwise' --compile-config 'transformer'
# diffusers CPU offload
python3 -m cache_dit.generate flux --offload-config 'cpu_offload'
# CUDA Graph：必须关闭 regional compile
python3 -m cache_dit.generate flux --compile-config 'transformer,repeated_blocks=false,cuda_graph=true'
# 跳步 mask：fast 策略 + static 执行
python3 -m cache_dit.generate flux --cache-config 'DBCache,steps_mask=true,scm=fast' \
  --sampling-config 'steps=28'
```

### 4.9 自动适配（未注册模型）

`--cache-config 'auto=True'` 让 cache-dit 自己适配模型：第一次推理时探针扫 transformer，自动发现
block 栈并推断 forward pattern，无需手写 `BlockAdapter`。auto 未指定 `mode` 时默认 v2，显式
`mode=v1` 保留旧的塌缩栈行为。它**绕过注册表**，正是给「cache-dit 没有注册
adapter 的模型」用的。启动时不探针：首次推理会把 pipeline 前半段（text encode、取 latent）跑两遍
（一次是被中止的 capture run，一次是真跑），去噪循环只跑一次，即多付一次 text-encoder 开销；transformer
compile 推迟到探针找到 repeated blocks 之后。

默认 `stacks_policy=all` 缓存全部已发现栈；`stacks_policy=longest` 只缓存最长栈，同长度保留发现顺序的
第一条。多栈 transformer 里 `min_stack_blocks=4` 会跳过短栈（MiniMax-H3 的 2-block `token_refiner`、
Lumina2 的 refiner 栈），同时保留 FLUX.2-klein-4B 的 5-block 双流栈；过滤只对 `all` 生效，
`longest` 保持旧的未过滤行为；只有存在达到阈值的栈时过滤才生效，全小栈模型整体仍可缓存；
`min_stack_blocks=0` 关闭。自动选择会排除零省算的单块栈，显式 v2 配置要求 `Fn + Bn < N`。显式
`include_blocks_names` / `exclude_blocks_names` 优先于该策略与尺寸过滤，CLI 里多个 dotted stack 名用
`+` 分隔。`probe_fake=false` 用真张量探针，适用于 forward 读取张量值（如 `.item()`）的模型；
meta-device 权重、offload hooks、AdaLN plan caching 以及包含量化 linear 层的模型会自动使用真张量。

```bash
# 未注册的单栈模型：默认 all 即可（单栈无选择问题）。
python3 -m cache_dit.generate /path/to/custom-model --task T2I \
  --cache-config 'DBCache,rdt=0.12,auto=True' \
  --sampling-config 'height=1024,width=1024,steps=28,seed=0'

# MiniMax-H3：真张量探针，min_stack_blocks=4 自动排除 2-block token_refiner，只缓存 50-block 主栈。
python3 -m cache_dit.serve /path/to/MiniMax-H3 \
  --cache-config 'DBCache,rdt=0.12,auto=True,probe_fake=false' --port 8000

# FLUX.1-dev：同时缓存 double 与 single 栈。
python3 -m cache_dit.serve /path/to/FLUX.1-dev \
  --cache-config 'DBCache,rdt=0.12,auto=True,stacks_policy=all' --port 8000
```

与并行 / 量化 / compile 组合（FLUX.1-dev 与 FLUX.2-klein-9B 已冒烟跑通）：

```bash
CUDA_VISIBLE_DEVICES=4,5 python3 -m cache_dit.generate /path/to/FLUX.1-dev --task T2I \
  --cache-config 'DBCache,rdt=0.12,auto=True,stacks_policy=all' \
  --parallel-config 'ulysses=2' \
  --quantize-config 'float8_per_row' \
  --compile-config 'transformer' \
  --sampling-config 'height=512,width=512,steps=12,seed=0'
```

实测 `Optimization` 标签：`C1_DBCache_F1B0_W8I1M0MC3_R0.12_CFG0_T0O0_Ulysses2_float8_per_row_S1`
（`Ulysses2`、`float8_per_row`、`S1` = 命中 1 步）。

⚠️ **`C1` 只是 flag 回显**（`cli/utils.py` 的 `f"C{int(args.compile)}"`），**不能证明 compile 真的跑了**。
要证明必须看日志：`Deferring transformer compilation until the auto probe has run.` 之后紧跟
`Compiling repeated blocks in transformer` 之类的行，或用 `torch._dynamo.utils.counters` 核对。

**实验性功能**：第一次推理会打 Experimental 警告，必须自行核对出图质量；有问题就改回手写
`BlockAdapter`。探针**绝不回退到签名推断**——输出顺序不可判定、栈不可描述、有第二个 denoiser、
或 block forward 没有 `hidden_states` 参数，一律 raise。这里要求字面参数名：`forward(x, y, ...)`
即使 `x` 是主流也会在发现栈时被拒绝，需改用手写 `BlockAdapter`。它不是全部注册 adapter 的通用替代：
手写 `PatchFunctor` 承担逐层状态、额外流或 control hints 等模型语义时，以及多 denoiser 场景，仍必须
使用注册/手写 adapter；`stacks_policy` 只能选择已发现的栈、`min_stack_blocks` 只能按尺寸过滤，无法补回这些语义。
`auto=True` 绕过 registry，但 auto 默认的 v2 下 `AutoBlockAdapter` 会在 probe/并行前解析注册 adapter 并应用其
`v2_normalization` recipe，按 normalized surface 的 `hidden_name` / `encoder_name` 观测，eager 与延迟
探针落同一 surface。未指定模式的 deferred adapter 到 `enable_cache` 才解析模式，因此显式 `mode=v1`
仍能覆盖默认 v2；eager probe 也默认 v2，只有目标为 v1 时才需在构造时传 `cache_mode="v1"`。
若模型依赖 legacy PatchFunctor 的 v1 lowering、未注册的自定义并行 planner，或默认 contract 无法表达
模型语义，仍需显式使用注册/手写 adapter（不传 `auto`，或 `BlockAdapterRegister.get_adapter(pipe)`）。
显式 cache v1 下 auto 探针会拒绝循环体内额外操作，默认的 v2 逐 block 调度保留原循环，因此这类模型
可通过 auto 缓存（失败时先核对 probe 日志与 surface 名，再改回手写 adapter）。

## 7. 三个 CLI 的通用交互与常见错误

| 现象 / 组合 | 规则 |
|---|---|
| `--calibrator-config` without `--cache-config` | 报错；先加 cache |
| `--parallel-config 'vae=true'` / `'text=true'` 单独使用 | no-op；补一个 `tp=N` / `ulysses=N` |
| `--parallel-config 'ulysses_anything=true'` 单独使用 | no-op；写成 `'ulysses=2,ulysses_anything=true'` |
| `--parallel-config 'tp=1,ulysses=1,ring=1'` | 只打印 "parallelism is not enabled"，不建组 |
| `--parallel-config` 度数乘积 ≠ 进程数 | 断言失败；度数必须等于 world size |
| `--quant-communicate-config` 无 Ulysses >1 | 报错 `requires Ulysses parallelism` |
| `--svdq-config` 但 `quant_type` 不是 `svdq_*` | 报错；先设 SVDQ 类型 |
| `--svdq-config` 写 `layerwise_offload`/`async_transfer` | 报错；这些键属于 `--offload-config svdq` |
| `lora_layout=row_major` 无 `runtime_kernel=cute` | 报错；补 `cute` |
| 同时写多个 offload mode | 报错；`--offload-config` 一次只选一个 mode |
| `--compile-config '...,full_graph=true'` + cache/offload | 跳过/流式逻辑会引入 graph break，不要组合 |
| `--offload-config adaln_host` + `--compile-config '...,cuda_graph=true'` | 未量化或未 TP 时被拒绝（AdaLN 每块拷贝是 graph break） |
| `--attn-config type=...` 取值非法 | 报 `invalid choice` / 未知 backend；查 `references/options.md` |
| `--attn-config 'ffpa,bits=...'` | `bits` 只配 `type=ffpa`；`bits` 值非法或与 `ffpa_fp8`/`ffpa_fp4`/`ffpa_fp8_per_block` 同写都会报错 |
| 日志里没有进度条 | 非 TTY 环境（管道/日志/notebook）自动关闭；真实终端仍是一行刷新 |

## 8. generate 调试流程

```bash
python3 -m cache_dit.generate --help
python3 -m cache_dit.generate list
python3 -m cache_dit.generate flux --help 2>/dev/null || true   # 例子级参数以全局 help 为准
```

先用少步数做参数冒烟（不验证质量，只验证接线）：

```bash
python3 -m cache_dit.generate flux \
  --cache-config 'DBCache' \
  --calibrator-config 'taylorseer,order=1' \
  --quantize-config 'float8_per_row' \
  --attn-config 'native' \
  --sampling-config 'steps=2,height=1024,width=1024' --warmup 0 \
  --save-path /tmp/generate-smoke.png
```

看输出末尾的 `Optimization:` 标签核对实际生效项，例如：

```text
C1_DBCache_F1B0_W8I1M0MC3_R0.2_CFG0_T1O1_Ulysses2_UF8K_G16_float8_per_row_native
```

标签依次编码 compile、cache、warmup/cached 步数、阈值、calibrator、并行、通信量化、量化类型和 attention；和命令行不一致时优先信标签。

## 9. 源码与维护

| 位置 | 职责 |
|---|---|
| `src/cache_dit/cli/entrypoint.py` | 全部 flag、别名、默认值；`--help` 的唯一来源 |
| `src/cache_dit/cli/params.py` | `--parallel-config` / `--attn-config` / `--cache-config` 的键与取值校验 |
| `src/cache_dit/cli/cache.py` | cache 与 calibrator 参数解析、`DBCacheConfig` 构建 |
| `src/cache_dit/cli/quantize.py` | `--quantize-config` / `--svdq-config` → `QuantizeConfig` |
| `src/cache_dit/cli/parallel.py` | 并行参数 → `ParallelismConfig`、组件并行模块 |
| `src/cache_dit/cli/attention.py` | attention backend 与 `set_attention_backend` |
| `src/cache_dit/cli/optimize.py` | cache/parallel/quantize 的应用顺序与 steps mask |
| `src/cache_dit/cli/compile.py` | compile / CUDA Graph / fullgraph |
| `src/cache_dit/cli/offload.py` | CPU offload 与 AdaLN 相关约束 |
| `src/cache_dit/cli/registers.py` | `ModelAdapter.run`、进度条、计时与 summary |
| `src/cache_dit/cli/serve/` | FastAPI 服务、请求映射、视频任务与 Ray engine |
| `src/cache_dit/convert.py` | `python3 -m cache_dit.convert` 模块入口（与 `cache-dit-convert` 等价） |
| `src/cache_dit/quantization/converter.py` | `cache-dit-convert` 的参数、量化与序列化产物 |
| `docs/user_guide/CLI.md` | generate / serve / convert 的完整用户文档与选项表 |
| `docs/EXAMPLES.md` | 最小单卡/多卡命令；完整选项、默认值与别名的权威来源是三个命令的 `--help` |

修改 CLI 后：

1. 同步更新 `docs/user_guide/CLI.md`、`docs/EXAMPLES.md` 与 `docs/user_guide/SERVING.md`；
2. 同步本 skill 的 recipe 和 `references/options.md`；
3. 重新导出并核对 `cache_dit.generate --help`、`cache_dit.serve --help`、`python3 -m cache_dit.convert --help`；
4. 跑 `mkdocs build --strict` 和对应 pytest 子集。

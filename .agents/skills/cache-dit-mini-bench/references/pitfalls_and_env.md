# 环境细节与跨框架 Runner 避坑代码片段

本文件补充 `SKILL.md` 的环境细节与可直接拷进临时 runner 的代码片段。所有路径均通过参数、`detect_envs.py` 动态解析或相对仓库路径给出，不写死机器路径。

## 1. 硬件需求与三套环境（版本快照供体检对照，非强制 pin）

开始前先确认硬件拓扑：`nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv`。要跑低精度内核（如 FFPA FP4/FP8、部分 FP8 量化与 SageAttention）需确认 compute capability 满足内核要求（例如本次实测为 `sm_120` Blackwell，PCIe 拓扑，跨 NUMA 节点；不同拓扑的 H100/H800/RTX 机器上结果不可直接横比，性能报告必须写明实测 GPU 型号与卡数）。

下面给出 **2026-12 实测跑通 #1615 的一组版本参考快照**。它的用途是**在体检已有 env 时对照参考**，不是强制 pin：换机器时可以装更新/其他兼容版本，但要保证互相兼容（尤其 vllm 与 vllm-omni 版本匹配、sm_120 对应的 PyTorch CUDA wheel 版本足够新、模型需要的 diffusers/transformers 特性已具备）。env 的真实 `python` 一律用 `scripts/detect_envs.py resolve --name <env名>` 返回的 `prefix` 拼 `<prefix>/bin/python` 获取，`torchrun` 在同 prefix 的 `bin/torchrun`。

| 项目 | cache-dit 环境（默认名 `cdit`） | SGLang 环境（默认名 `sglang`） | vLLM-Omni 环境（默认名 `vllm`） |
|---|---|---|---|
| 入口 | `<prefix>/bin/python`、`<prefix>/bin/torchrun`（多卡 `-m cache_dit.generate`） | `<prefix>/bin/python` 跑 `DiffGenerator`（其内部拉起 scheduler/worker） | `<prefix>/bin/python` 跑 `Omni`（其内部拉起并行 worker） |
| PyTorch（参考快照） | `2.15.0+cu132` | `2.15.0+cu132` | `2.14.0+cu132`（外挂 cuDNN `9.25.1`） |
| 主框架（参考快照） | cache-dit `1.5.13.dev8`（editable 源码，测的 `origin/main` commit `f0533ed8e5e495b12a722bb1c1fb9aa61fc9414d`） | sglang 源码 checkout `8998452f67`（包元数据 `1.0.2.dev593+g25411fdb4`） | vllm `0.36.0+precompiled` + vllm-omni `0.36.0rc2.dev35+gc4ae66d61`（commit `c4ae66d61`） |
| 内嵌 cache-dit（DBCache 实际执行方） | 本体 `1.5.13.dev8` | **`1.5.1`**（不打印 Cache Steps 汇总表，只打配置与残差日志） | **`1.5.11`**（打印 Cache Steps 表） |
| attention / 其他（参考快照） | ffpa-attn `0.2.8.dev7`（`ada27c3`）、diffusers `0.42.0.dev0`（editable 源码安装）、transformers `5.22.2` | sageattention `2.2.0`（另装了 sageattn3 `1.0.0`，但 H3 选择器仍拒绝 `sage_attn_3`）、diffusers `0.37.0`、transformers `5.19.0` | sageattention `2.2.0`、diffusers `0.42.1`、transformers `5.22.2` |

### 环境隔离要点

- **各框架在各自环境里跑**：不要在 cache-dit 主环境里跑 SGLang / vLLM-Omni 对标。外部 env 内嵌的 DBCache 版本（如 `1.5.1` / `1.5.11`）与主环境不同，是跨框架 cache 命中步序可能不同的来源之一，必须如实披露，不强求统一。
- **外部框架子进程一定 `env -u PYTHONPATH`**：shell 里残留的 `PYTHONPATH` 一旦指向某个 checkout 的 `cache-dit/src` 或 `diffusers/src`，外部 env 已安装的包就会被顶替，出现版本串味。
- **vLLM-Omni 的 cwd 必须是干净空目录**（如 `<run_dir>/cwd`）：如果工作区根目录下恰好有名为 `vllm/` 的源码子目录，cwd 落在那里时 `import vllm` 会优先加载该目录而非已安装的 vllm 包。
- 每次 `run.log` 开头先打印自证信息（便于事后审计）：
  - cache-dit：`cache_dit.__file__`、`ffpa_attn.__file__`、`torch.__version__`、`_C_ops.__file__`、`git rev-parse HEAD`；
  - SGLang：`sglang.__file__`、`cache_dit.__file__`、`cache_dit.__version__`；正式日志确认出现 `Loaded transformer: ... (sgl-diffusion version)`，且没有 `Falling back to diffusers backend`；
  - vLLM-Omni：`torch.backends.cudnn.version()`（确认与该 torch/vllm 构建匹配，如 `92501`）、`vllm.__file__`、`vllm_omni.__file__`、`cache_dit.__file__`。

### 本地权重定位（动态查找，不绑定目录）

用 `scripts/detect_envs.py find-model --repo-id <HF id> --search-dir <候选根目录>` 查找本地目录（同时支持 `HF_MODELS_DIR` 环境变量和 HF hub cache snapshots），候选根目录完全由用户/环境提供。找到本地目录后记作 `<MODEL_DIR>`：

- cache-dit / SGLang H3：`model` / 位置参数指向 `<MODEL_DIR>`（即 `MiniMax-H3` 根目录，cache-dit 配 `--task T2VA`；SGLang 配 `model_variant="fl2va"` + sampling `task="t2va"`、`target={"short_edge":768,"aspect_ratio":"16:9","duration_seconds":5.1667}`）。
- vLLM-Omni H3：`model` 指向 **`<MODEL_DIR>/FL2VA`**（即 `MiniMax-H3/FL2VA` 子目录），`task_type="fl2va"`，`trust_remote_code=True`。
- 图像三模型：分别找到各自的 `model_index.json` 所在目录传给 `model_path` / `model`（目录名取决于下载时 `--local-dir` 指定值，无需固定名称）。

默认 prompt（与 cache-dit CLI 默认值一致，三框架统一）：

- H3：`A red fox trotting through a snowy pine forest at dawn, soft rim light, shallow depth of field, cinematic.`
- Klein-4B / 9B：`A cute cat sitting on the beach, watching the sunset.`
- Qwen-Image-2.1-Turbo：`A capybara wearing a wizard hat, reading a book by candlelight, oil painting`

## 2. cache-dit CLI 运行与日志解析

单卡直接 `python -m cache_dit.generate`；多卡用 `<env>/bin/torchrun --nproc_per_node=<N> --master-port=<空闲端口> -m cache_dit.generate`。端口用 `socket.bind(("127.0.0.1", 0))` 现取。

- `Inference Time` 取自 Summary 段：正则 `r"- Inference Time:\s*([0-9.]+)s"`，取最后一次（warmup 完后 `repeat` 的均值）。
- `generator` 日志同样在 Summary 段：`r"- generator: device ([^,]+), seed (\d+)"`（`cpu` 时是 `device cpu, seed 42`）。
- DBCache 命中：开启 `--cache-summary` 后匹配 `Cache Steps` 统计表，或从 `- Optimization:` 行里的 `_S(\d+)` 提取单次命中步数（例如 `..._float8_per_row_cache_dit_S20_ffpa_fp4` 里的 `S20` → 20 步命中）。
- `tp_overlap` 生效层数：`Enabled tp_overlap on TP(\d+) group \((\d+) layer\(s\)`（本次 H3 TP2 绑定 `100 layer(s)`）。
- 原生 FP8 量化层数：`\[FP8\] Quantized (\d+/\d+ linear layers[^\n]*)`（本次 H3 `312/362`）。
- `--compile-config transformer` 只编译 DiT，VAE 保持 eager；如果加 `vae` 会连带编译 VAE（跨框架对齐时注意范围一致）。
- 横屏 H3 sampling 串：`height=768,width=1344,num_frames=124,num_inference_steps=50,seed=42,saved_fps=24`（追加 `generator_device=cpu` 即切 CPU generator）。

## 3. SGLang-Diffusion runner 必备片段

### 3.1 跳过 VAE compile 的 monkey-patch（必须放模块顶层）

`multiprocessing.spawn` 派生的 worker 子进程会重新 import 主脚本模块，因此放在**模块顶层**（`main()` 之外）才能保证 driver 和每个 worker 都打上 patch，且不修改 sglang 磁盘源码：

```python
import os


def _apply_vae_compile_policy():
  """Keep VAE decode eager when SG_DISABLE_VAE_COMPILE=1 (DiT compile unaffected)."""
  if os.environ.get("SG_DISABLE_VAE_COMPILE") != "1":
    return
  from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
  if getattr(DecodingStage, "_sg_vae_compile_disabled_by_runner", False):
    return

  def _eager_vae_decode_fn(self, vae, server_args, *, decode_fn=None, compiled_callable=None):
    return decode_fn or vae.decode

  DecodingStage._get_vae_decode_fn = _eager_vae_decode_fn
  DecodingStage._sg_vae_compile_disabled_by_runner = True
  print("[vae-compile-policy] VAE decode kept eager", flush=True)


_apply_vae_compile_policy()
```

对应 `server_kwargs` 关键项（H3 8 卡）：

```python
server_kwargs = {
  "model_path": model_dir,          # MiniMax-H3 根目录
  "backend": "sglang",              # 原生 sgl-diffusion 后端，验证无 diffusers fallback
  "model_variant": "fl2va",
  "num_gpus": 8,
  "tp_size": 2,
  "ulysses_degree": 4,
  "encoder_parallel": "auto",
  "quantization": "fp8",
  "component_attention_backends": {"transformer": "sage_attn"},  # 只作用 DiT，TE/VAE 保持 torch_sdpa
  "enable_torch_compile": True,
  "warmup_mode": "off",
  "dit_cpu_offload": False,
  "text_encoder_cpu_offload": False,
  "vae_cpu_offload": False,
  "image_encoder_cpu_offload": False,
  "dit_layerwise_offload": False,
  "layerwise_offload_components": [],
  "disable_conditioning_cache": True,
}
```

图像模型（Klein / Qwen，单卡）：去掉 TP/Ulysses/VAE offload 项，`num_gpus=1`，`model_variant` 不传，保留 `quantization="fp8"`、`component_attention_backends={"transformer": "sage_attn"}`、`enable_torch_compile=True`、`warmup_mode="off"`、`disable_conditioning_cache=True`（原版连带 VAE compile 在图像模型上实测不崩）。Klein sampling 传 `num_inference_steps=4, guidance_scale=1.0`；Qwen 传 `true_cfg_scale=1.0`、**不传** `num_inference_steps`（用 checkpoint `sample_sigmas`）。

### 3.2 `rpc_mean_s` 计时包装与稳态守卫

```python
import copy
import time

# Inside: with DiffGenerator.from_pretrained(local_mode=True, **server_kwargs) as gen:
rpc_times = []
orig_send = gen._send_to_scheduler_and_wait_for_response


def _timed_send(requests, _orig=orig_send, _acc=rpc_times):
  t0 = time.perf_counter()
  try:
    return _orig(requests)
  finally:
    _acc.append(time.perf_counter() - t0)


gen._send_to_scheduler_and_wait_for_response = _timed_send

# Warmup first (record separately), then repeat loops with a cooling guard:
repeat_times, repeat_rpc = [], []
for attempt in range(6):          # up to 5 extra rounds if repeat[0] is still cooling
  cur_out, cur_rpc = [], []
  for j in range(n_repeat):
    t0 = time.perf_counter()
    r = gen.generate(copy.deepcopy(sampling_kwargs))
    cur_out.append(time.perf_counter() - t0)
    cur_rpc.append(rpc_times[-1])
  if attempt == 5 or n_repeat < 3 or cur_rpc[0] <= 1.2 * min(cur_rpc[1:]):
    repeat_times, repeat_rpc = cur_out, cur_rpc
    break
  gen.generate(copy.deepcopy(sampling_kwargs))   # one extra warmup before re-measuring
```

- 返回对象的 `size` 是 `(H, W)` 或 `(H, W, frames)`，每轮检查几何尺寸防止跑错分辨率/帧数。
- H3 的 `video_adapter` 要求 `save_output=True`（不能关），所以外层 `gen.generate` 墙钟含 driver 文件保存，主表统一用 **`rpc_mean_s`**，并在文档里注明 SGLang 文件落盘在 worker/计时边界内的差异（本次 H3 外层 `mean_s` 与 `rpc_mean_s` 只差几毫秒）。
- H3 sampling kwargs 参考：`{"prompt": H3_PROMPT, "task": "t2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5.1667}, "num_inference_steps": 50, "seed": 42, "save_output": True, "enable_cache_dit": True, "cache_dit_params": {"Fn_compute_blocks": 1, "Bn_compute_blocks": 1, "max_warmup_steps": 8, "residual_diff_threshold": 0.12, "max_continuous_cached_steps": 1}}`。

## 4. vLLM-Omni runner 必备片段

环境变量见 `SKILL.md` 第 2 节的 cuDNN `LD_PRELOAD` 前缀。cuDNN 目录不要写死：先用 `python3 "$SKILL_DIR/scripts/detect_envs.py" cudnn-lib --python <vllm python>` 列出全部 `candidates`（它会同时扫 `site-packages` 和 `<env_prefix>/*/nvidia/cudnn*`，例如某些环境把新版 cuDNN 用 `pip --target` 装在 `<vllm env>/omni-cudnn-runtime` 下），核对各候选的 `version` 与 `note` 后取 `cudnn_lib_dir`；要指定某个外挂目录优先时加 `--search-dir <该根目录>`。

```python
import copy
import time
import torch
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(**omni_kwargs)
repeat_times = []
try:
  for i in range(n_warmup):
    params = OmniDiffusionSamplingParams(**copy.deepcopy(sk))
    torch.cuda.synchronize()
    omni.generate(prompts=[prompt_arg], sampling_params_list=[params])
    torch.cuda.synchronize()
  for j in range(n_repeat):
    params = OmniDiffusionSamplingParams(**copy.deepcopy(sk))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = omni.generate(prompts=[prompt_arg], sampling_params_list=[params])
    torch.cuda.synchronize()
    repeat_times.append(time.perf_counter() - t0)
    last_o = outs[0]
finally:
  omni.close()
```

- `prompt_arg`：纯 prompt 字符串即可；图像多模态参数也可传 `{"prompt": prompt_str, "modalities": ["image"]}`（本次 Klein/Qwen 用 `modalities=["image"]`）。
- **计时结束后**再导出产物：
  - 图像：从 `last_o.images`（或 `last_o.outputs` 内的 `.images`）找 `PIL.Image`，`.convert("RGB").save(out_png)`。
  - H3 视频+音频：从 `last_o.multimodal_output` 字典取 `video`（或 `frames`）、`audio`、`fps`、`audio_sample_rate`（audio 可能是 dict 或 tensor，先 `.detach().float().cpu().numpy()` 并 `np.squeeze`），调用 `vllm_omni.diffusion.utils.media_utils.mux_video_audio_bytes(frames_u8, audio, fps=fps, audio_sample_rate=sr)` 写入 `.mp4`。
- `omni_kwargs` 实测可用配置：
  - H3：`{"model": "<MODEL_DIR>/FL2VA", "task_type": "fl2va", "trust_remote_code": True, "num_gpus": 8, "tensor_parallel_size": 2, "ulysses_degree": 4, "ring_degree": 1, "text_encoder_tp_size": 8, "vae_patch_parallel_size": 8, "vae_parallel_mode": "tile", "vae_use_tiling": True, "enforce_eager": False, "max_num_seqs": 1, "quantization_config": {"transformer": {"method": "fp8"}}, "cache_backend": "cache_dit", "cache_config": {"Fn_compute_blocks": 1, "Bn_compute_blocks": 1, "max_warmup_steps": 8, "residual_diff_threshold": 0.12, "max_continuous_cached_steps": 1}, "enable_cache_dit_summary": True, "init_timeout": 3600, "stage_init_timeout": 3600, "diffusion_attention_config": {"default": {"backend": "SAGE_ATTN"}}}`；sampling 用 `height=768, width=1344, num_frames=124, fps=24, num_inference_steps=50, seed=42, guidance_scale=1.0, extra_args={"task": "t2va", "aspect_ratio": "16:9"}`。
  - Klein-4B/9B：`quantization="fp8"`、`diffusion_attention_config={"default": {"backend": "SAGE_ATTN"}}`、`enforce_eager=False`（默认 regional compile），sampling `num_inference_steps=4, guidance_scale=1.0`。
  - Qwen-Turbo：`quantization_config={"transformer": {"method": "fp8"}}`、`diffusion_attention_config={"default": {"backend": "CUDNN_ATTN"}}`、`cuda_graph_persistent_decode=True`、`enforce_eager=False`，sampling `true_cfg_scale=1.0`、不传 `num_inference_steps`（用 8 步 sigmas）。**Qwen 的 prompt embedding cache 不可关**，务必在对照表说明。

## 5. 已证实的兼容性与报错栈速查（本地报告直接用代码块；用户要求发 issue 时可贴 `<details>`）

| 组合 | 实测结果 | 关键报错 / 证据摘要 |
|---|---|---|
| SGLang H3 `sage_attn_3` | 拒绝 | `ValueError: Attention backend 'sage_attn_3' does not implement packed varlen attention`（`selector.py`） |
| vLLM-Omni H3 `SAGE_ATTN_3` | forward 真跑拒绝 | `RuntimeError: Attention backend 'SAGE_ATTN_3' does not support attn_mask` → 换 `SAGE_ATTN`（Sage2）后正常 |
| vLLM-Omni Qwen `SAGE_ATTN` | 拒绝 | `Attention backend 'SAGE_ATTN' does not support a dense 4D attn_mask (shape=(1, 1, 1034, 1034)...)` → 换默认 `CUDNN_ATTN` 正常 |
| SGLang 全局 `attention_backend="sage_attn"` + Qwen | TE 输出全坏 | `StageVerificationError ... prompt_embeds ... total 106496 NaN values`（`[1,26,4096]`）→ 改 `component_attention_backends` 后消除 |
| SGLang H3 原版 `enable_torch_compile=True` | VAE compile 崩溃 | `InternalTorchDynamoError: NotImplementedError`（`minimax_h3_video_vae/base_module.py` `_is_sm120()` → `getattr_and_trace`）；崩溃后 worker 会挂在 teardown 占 ~35 GiB/卡，需只按该 runner 子进程 PGID 清理 |
| cache-dit H3 `tp_overlap=true` + `float8_per_row`（TorchAO） | 配置阶段 fail-fast | `ValueError: tp_overlap requires TP native FP8, SVDQ W8A8, or BF16 TensorParallelLinear layers, but none were found.`（未进入推理，守门预期失败） |
| cache-dit Klein FP8（非 TP、stock processor）+ `fp8_fused_mlp=true` | 已支持，正常出图 | 4B/9B 分别匹配 `swiglu:10, swiglu_parallel:20`（30 层）/ `swiglu:16, swiglu_parallel:24`（40 层）；eager 约 1.06–1.07× 加速且与不开 fused MLP 逐像素一致（PSNR=inf、SSIM=1.0）；compile / FFPA8+compile 约 1.003–1.005× |
| cache-dit Klein FP8 + `fp8_fused_mlp=true` 的跳过/报错边界 | `flux2_klein_fused` 部分跳过；TP 或无目标时报错；老 `.so` pass 安装时报错 | `flux2_klein_fused`：`swiglu_parallel=0` 并打 `[FP8] FLUX.2 single-stream fused SwiGLU skipped ... {'non-stock attention processor': ...}`（4B `swiglu:10`）；TP（`tp_overlap`/native TP/SP）下两条 FLUX.2 pass 不匹配 TP-sharded Linear，模块无其他可融合目标时抛 `ValueError: fp8_fused_mlp=True found no supported GELU or SwiGLU MLP structures.`；老 `.so` 缺 `fp8_quantize_swiglu_gate_first`/`fp8_quantize_swiglu_concat` 时抛带重编命令的 `RuntimeError` |

## 6. CPU / GPU generator 数值证据与代码坐标

| 项目 | 代码位置与行为 | 本次实测数值 |
|---|---|---|
| cache-dit CLI generator 构建 | `src/cache_dit/cli/sampling.py`（`generator_device` 默认 `None`）→ `src/cache_dit/cli/registers.py`（`self.gen_device = args.generator_device`，构造 `torch.Generator(self.resolved_gen_device()).manual_seed(seed)`） | 默认 `cuda:0`；传 `generator_device=cpu` 后为 `cpu` |
| diffusers H3 初始噪声 | `src/diffusers/modular_pipelines/minimax_h3/before_denoise.py`（约 867 行视频、882 行音频）：视频 `randn_tensor((1,24,T,H,W), generator=g, device=device)` → patchify；音频**同一个 `g` 继续抽** `(audio_rows, 32)` | 音频 414 行（`audio_latent_num_frames(124)=207`、`×2` 声道） |
| SGLang 初始噪声 | `.../model_specific_stages/minimax_h3/stages/latent_preparation.py`：视频 `torch.Generator().manual_seed(seed)` CPU 抽 `[1,24,T,H,W]` 再 patchify；音频 `gen_a = torch.Generator().manual_seed(seed)` **重新播种**后抽 `[414, 32]` | 与 vLLM-Omni 的视频、音频初始噪声各自逐比特一致 |
| vLLM-Omni 初始噪声 | `vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py`（约 3019/3033 行）：`video_generator` 和 `audio_generator` 是**两个分别 `manual_seed(seed)` 的 CPU generator** | 与 SGLang 同源 |
| 噪声一致性实测 | CPU 数值脚本（无需 GPU） | cache-dit CPU 视频噪声 == SGLang 视频噪声（`torch.equal=True`、max diff `0.0`）；cache-dit CUDA 视频噪声 vs CPU 余弦 ≈ `-0.00016`；「连续 generator 抽音频」vs「重设 seed 抽音频」余弦 = **`-0.0052`**（`torch.equal=False`） |

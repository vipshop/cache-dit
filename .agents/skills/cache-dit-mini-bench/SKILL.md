---
name: cache-dit-mini-bench
description: "轻量级 Cache-DiT 小 benchmark 经验手册：在 GPU 机器上跑几组 cache-dit 配置或与 SGLang-Diffusion、vLLM-Omni 的小规模横向对标，算时延/吞吐/月产能/画质指标，画性能柱状图与合并对比图（并排图、关键帧网格、并排 MP4/GIF），默认仅在本地/会话内交付结果；只有用户明确要求时才上传到 pr-assets 并创建或更新 GitHub issue。涵盖通用环境检测复用与创建（不写死路径）、CPU 与 CUDA generator 对齐及音频 RNG 差异、DBCache/tp_overlap/native FP8/FFPA 坑位、Sage2/cuDNN attention 实测兼容、语义标签替代 T1/T2 以及表格与图数值严格一致校验。触发词：小 benchmark、mini bench、性能对比小测、跨框架对标、CPU generator、generator_device=cpu、吞吐月产能、对比图、并排 GIF、按需发布性能 issue。"
argument-hint: "说明要测的模型、分辨率/帧数/步数、GPU 卡号与并行度、对比哪几组配置或哪几家框架、输出目录。默认只在本地出结果和图；如需发布或更新到 issue，请显式说明（给 issue 编号或说明新建）。"
user-invocable: true
---

# Cache-DiT 小 Benchmark（cache-dit-mini-bench）

## 0. 定位与参考

本 skill 面向**小规模、快节奏的性能小 bench**：比如测 2～5 组 cache-dit 配置，或与 SGLang-Diffusion、vLLM-Omni 各跑 1 个对标档，画出时延/吞吐图、合并对比图/视频，**默认直接在本地或会话内交付结果**。保持轻量直接，**不要为几组对比过度设计编排框架，也不要未经要求主动往 GitHub issue 或 `pr-assets` 发布任何东西**。

**直接参考样板 issue（仅供查口径、查配置和参考图表版式；不代表每次都要发 issue）**：

- **#1615（本 skill 经验来源，含语义标签版全套图表与 CPU generator 对齐验证）**：https://github.com/vipshop/cache-dit/issues/1615
  - 版式与图表 URL 清单、各框架实测配置 JSON/Python 模板见 [`references/issue_1615_reference.md`](./references/issue_1615_reference.md)。
- **#1333（吞吐与月产能换算口径来源）**：https://github.com/vipshop/cache-dit/issues/1333

更细的排障代码片段（SGLang `rpc_mean_s` 计时包装、VAE compile 跳过 patch、vLLM cuDNN 与媒体导出）见 [`references/pitfalls_and_env.md`](./references/pitfalls_and_env.md)。

## 1. 硬规则

1. **默认本地交付；发布到 issue 是可选项，必须用户明确要求才做**：
   - 用户只说「测一下 / 重跑一下 / 画个对比图 / 跑个 benchmark」时，**只在本地落盘产物、生成表格与图，并在会话里给出结果和图片展示**，绝不主动推 `pr-assets`、不 `gh issue create`、不 `gh issue edit`。
   - **只有用户明确要求把结果发布或更新到 issue**（如「更新到 issue」「发到 issue」「新建一个 issue 发出来」）时，才执行第 8 节的远端发布流程。给本地文件/会话内展示图片不需要上传远端图床。
2. **不提前判「不支持」**：必须真跑并拿到真实报错栈（必要时跑到模型 forward），报错栈完整保留在本地日志和报告里（若用户要求写 issue，再放进 `<details>` 折叠块贴进去）。Sage3 之类的后端先在 preflight 真测，不要凭版本号想象能跑。
3. **不静默回退、不改外部框架源码**：
   - 不改 sglang、vllm-omni 磁盘源码；兼容性 workaround 放 runner 脚本里（monkey-patch 或 env 开关）。
   - 未经用户明确要求不改 cache-dit 仓库代码。所有临时产物放 `cache-dit/.tmp/<task>/`，**跑完保留**，清理由用户决定。
4. **文案脱敏与语言**：commit message 用英文；若用户要求发 GitHub issue，标题英文、正文中文。凡是公开 issue/PR/commit 里**禁止出现任何内部库名、内部项目代号或未公开的内部业务模型名**；只写公开 HF 模型名（如 `FLUX.2-klein-4B`、`MiniMax-H3`、`Qwen-Image-2.1-Turbo`）和公开框架名（如 SGLang-Diffusion、vLLM-Omni）。会话内给用户的回复和本地报告用中文。
5. **环境调用用显式 python，不用 `conda run`**；子进程用 `env -u PROMPT`（zsh PS1 会污染 `PROMPT`）；外部框架子进程额外 `env -u PYTHONPATH`。
6. **GPU 卡位**：用户指定卡号就严格用指定卡号；未指定先查 `nvidia-smi` 空闲情况并确认，别抢 0/1 常驻服务卡。正式计时行必须**独占 GPU 串行**跑。

## 2. 环境准备与模型定位（通用规则：先查后建、路径动态解析）

**总原则：环境名、conda 安装目录、模型目录都不固定。先查是否已有 → 有则做兼容性体检并优先复用 → 没有才创建；所有路径从 `conda env list` 元数据、env 内 site-packages 或参数/环境变量动态获取，绝不写死绝对路径。**

默认约定环境名（可用环境变量覆盖）：`CDIT_ENV`（默认 `cdit`）、`SGLANG_ENV`（默认 `sglang`）、`VLLM_ENV`（默认 `vllm`）。用本 skill 附带的 `scripts/detect_envs.py`（纯标准库，任意 `python3` 可运行）完成解析与体检：

```bash
CDIT_ENV="${CDIT_ENV:-cdit}"; SGLANG_ENV="${SGLANG_ENV:-sglang}"; VLLM_ENV="${VLLM_ENV:-vllm}"
SKILL_DIR="<本 skill 所在目录>"   # 即 .../cache-dit/.agents/skills/cache-dit-mini-bench

# 1) 按名字解析 conda env 真实 prefix（内部读 `conda env list --json`，支持非默认 envs 目录）
#    输出 JSON：{"name": ..., "exists": bool, "prefix": ..., "python": ..., "bin_dir": ...}
python3 "$SKILL_DIR/scripts/detect_envs.py" resolve --name "$CDIT_ENV"

# 2) 若 exists=true，体检该 python 中的包版本与核心缺失项（只读 importlib.metadata，不 import CUDA、不占 GPU）
#    --preset 可选 cache-dit / sglang / vllm / metrics
python3 "$SKILL_DIR/scripts/detect_envs.py" check --python "<resolve 输出的 python>" --preset cache-dit
```

### 2.1 复用还是新建

- **`exists=true`（已有同名 env）**：看 `check` 结果的 `core_missing`（`torch`、`cache-dit` / `sglang` / `vllm`+`vllm-omni` 等核心包）及包版本是否满足本次模型要求（例如 H3 需要带 MiniMax-H3 管线的较新 `diffusers`/`transformers`）。外部框架 env 内嵌的 `cache-dit` 版本与 `cdit` env 不同是**正常现象**（DBCache 执行版本不同），如实写进报告即可，不必强行统一。
  - **兼容 → 直接复用**，不要对现有 env 乱做 `pip install -U` 升级破坏别人在用的环境。
  - **缺包或版本不兼容 → 优先另建独立 env**（例如 `<name>-bench`），通过上面的环境变量把 env 名指到新名字；若用户明确允许原地补装再原地改。
- **`exists=false`（没有）**：才创建。创建后用该 env 自己的 `<prefix>/bin/python -m pip` 安装（从 `resolve` 结果的 `prefix` 拼出），**不要用裸 `pip`**（容易误装进 base）。

### 2.2 新建环境通用配方（按需裁剪，只装本次要测的组件）

Python 默认 `3.12`（若目标 torch/sglang/vllm wheel 不支持则按官方支持矩阵选 `3.11`/`3.12`）。PyTorch CUDA wheel 按机器驱动与 GPU 架构选：**Blackwell `sm_120` 需 CUDA ≥ 12.8 构建**（`cu128`/`cu130`/`cu132` 均可；示例用本次实测过的 `cu132`，不是强制版本）。

| 目标 | 创建与安装模板（`PY` 为该新 env 的 `<prefix>/bin/python`） |
|---|---|
| **cache-dit** | `conda create -y -n "$CDIT_ENV" python=3.12` → `$PY -m pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cu132`（按机器选对应 CUDA index）；装 cache-dit：`$PY -m pip install cache-dit`（或用源码编译 `_C_ops`：`$PY -m pip install --no-build-isolation -e "<cache-dit 仓库路径>"`，或 `PYTHONPATH=<repo>/src` 直接跑源码）；再装 `$PY -m pip install diffusers transformers torchao scikit-image pillow matplotlib av soundfile`（`diffusers`/`transformers` 版本按模型要求选，如 H3 需新版/开发版 diffusers）；需要 FFPA 时另装 `ffpa-attn`（源码或匹配 GPU 架构的 wheel）。 |
| **SGLang-Diffusion** | `conda create -y -n "$SGLANG_ENV" python=3.12` → 装与 SGLang 兼容的 torch CUDA wheel → 装 `$PY -m pip install "sglang[diffusion]"`（源码安装用 `SGLANG_BUILD_RUST_EXTS=none $PY -m pip install --no-build-isolation -e "<sglang 仓库>/python[diffusion]"`，避免 Rust 扩展构建失败）→ 装 `sageattention`（Sage2）。用 `check` 确认内嵌 `cache-dit` 版本并写进报告。工作区若有 `sglang-conda-install` skill 可参照其源码安装细节。 |
| **vLLM-Omni** | `conda create -y -n "$VLLM_ENV" python=3.12` → **先查目标 `vllm-omni` 版本的 `pyproject.toml` / README 对 `vllm` 的版本 pin**，按 pin 安装互配的 `vllm` 与 `vllm-omni`（两者版本强绑定，不要盲装各自最新 main）→ 需要 DBCache 时装/确认 `cache-dit` → 需要 Sage 时装 `sageattention` → 若遇到 cuDNN 加载冲突，装 `nvidia-cudnn-cu13`（或匹配该 torch CUDA 大版本的 `nvidia-cudnn-cu12`）到该 env 内。 |

### 2.3 运行时环境变量与 cuDNN 动态查找

- 通用：`env -u PROMPT`；SGLang / vLLM-Omni 额外 `env -u PYTHONPATH`（避免误导入工作区 `cache-dit/src` 或 `diffusers/src` 源码）。只有使用已下载本地权重时才设 `HF_HUB_OFFLINE=1`。
- cache-dit 源码运行设 `PYTHONPATH=<cache-dit 仓库>/src`；多卡用同 env 的 `<prefix>/bin/torchrun --nproc_per_node=<N> --master-port=<空闲端口> -m cache_dit.generate`（端口用 socket 现取空闲值）。
- SGLang：H3 设 `SG_DISABLE_VAE_COMPILE=1` 配合顶层 monkey-patch（见 `references/pitfalls_and_env.md`）；cwd 用干净的 `<run_dir>/cwd`。
- vLLM-Omni：设 `VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL=INFO VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600`；**cwd 放在干净的 `<run_dir>/cwd`**（不要放在含有 `vllm/` 子目录的仓库根目录，目录会遮蔽已安装的 vllm 包）。若出现 cuDNN 加载/符号冲突，用 `detect_envs.py` 动态定位 `libcudnn.so` 再预加载（搜索优先级：`--search-dir` 指定根目录 → `<env_prefix>/*/nvidia/cudnn*` 如 env 内 `--target` 外挂目录 → `site-packages`，同层按 cuDNN 版本从高到低）：

```bash
VLLM_PY="<resolve 得到的 vllm env 的 python>"
CUDNN_DIR="$(python3 "$SKILL_DIR/scripts/detect_envs.py" cudnn-lib --python "$VLLM_PY" \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["cudnn_lib_dir"] or "")')"
LD_ENV=()
if [ -n "$CUDNN_DIR" ] && [ -f "$CUDNN_DIR/libcudnn.so.9" ]; then
  LD_ENV=(LD_PRELOAD="$CUDNN_DIR/libcudnn.so.9" LD_LIBRARY_PATH="$CUDNN_DIR:${LD_LIBRARY_PATH:-}")
fi
env -u PROMPT -u PYTHONPATH "${LD_ENV[@]}" \
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL=INFO VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 \
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<用户指定卡号> \
  "$VLLM_PY" -u <你放在干净 cwd 下的 vllm runner 脚本>.py --config config.json
```

（`LD_PRELOAD` 只在需要时设置：优先直接用该 env 的 torch/vllm 自带 cuDNN；报错或版本不匹配时再用上面命令动态找 `libcudnn.so.9`。输出含 `candidates` 列表，存在多个候选时 `note` 会提示冲突版本——先看 `candidates` 的版本号，必要时加 `--search-dir <偏好 cuDNN 根目录>` 显式指定，不要写死机器路径。）

### 2.4 本地模型权重定位（本地有才用离线，没有才下载）

用 `HF_MODELS_DIR` 或用户指定目录作候选根目录，用 `detect_envs.py find-model` 查本地（支持目录布局与 HF hub 缓存 `models--org--name/snapshots/*` 布局）：

```bash
python3 "$SKILL_DIR/scripts/detect_envs.py" find-model \
  --repo-id MiniMaxAI/MiniMax-H3 --search-dir "${HF_MODELS_DIR:-./models}"
```

找到（`found` 非空）就把该路径传给 `model_path`，并设 `HF_HUB_OFFLINE=1`；返回 `found=null` 时看 `download_hint`：允许联网时用 `hf download <repo_id> --local-dir <目标目录>` 下载（`hf` 来自 `huggingface_hub`）；机器无外网时用内网模型源或询问用户共享权重位置。常用 4 个模型的公开 HF repo id（已核对）：

| 模型 | 公开 HF repo id | 本地目录名 | 备注 |
|---|---|---|---|
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3` | `MiniMax-H3` | cache-dit / SGLang 传根目录；vLLM-Omni 传其子目录 `FL2VA` 并设 `task_type="fl2va"` |
| FLUX.2-klein-4B | `black-forest-labs/FLUX.2-klein-4B` | `FLUX.2-klein-4B` | 默认 4 步（Apache-2.0） |
| FLUX.2-klein-9B | `black-forest-labs/FLUX.2-klein-9B` | `FLUX.2-klein-9B` | 默认 4 步（非商业许可，以模型卡为准） |
| Qwen-Image-2.1-Turbo | `Qwen/Qwen-Image-2.1-Turbo` | `Qwen-Image-2.1-Turbo` | checkpoint 自带 8 步 `sample_sigmas` |

## 3. 最小执行流程

1. **确认口径**：H3 默认横屏 **`height=768,width=1344`**（16:9，别照抄写反的 `height=1344,width=768`）、`num_frames=124`（满足 `17n+5`）、`seed=42`、图像 `1024×1024`、步数取模型默认（Klein 4 步；Qwen 用 checkpoint `sample_sigmas` 8 步，不要手传覆盖）。`--warmup 2 --repeat 3`。
2. **小冒烟再正式跑**：先 `warmup=1, repeat=1`（视频可 `steps=16`）验证链路、量化、attention 后端、显存驻留和输出尺寸/音轨，把报错日志留档后再跑正式行。
3. **正式跑落盘**：每行一个独立目录，存 `run.log`、`result.json`、`cmd.sh`、显存采样。若复用旧 runner，注意 `.done` 存在会静默跳过，改配置重跑必须加 `--force`。
   - cache-dit 直接 CLI（单卡 `python -m cache_dit.generate`，多卡 `torchrun`）；SGLang 用 `DiffGenerator`（`local_mode=True`）；vLLM-Omni 用 `Omni`（`omni.generate`）。代码片段见 `references/pitfalls_and_env.md`。
4. **算指标并做视觉验收**：时延、命中步数、`ffprobe` 核验分辨率/帧数/fps/音轨；图像算 PSNR/SSIM、视频逐帧 SSIM（mean/min）+ mel-SSIM。产物图必须 `ViewImage` 看一遍，视频抽一帧看叠加文字。

## 4. 核心坑（本次实测验证）

### 4.1 CPU vs GPU generator（H3 跨框架画面不一样的头号原因）

- **根因**：cache-dit CLI 默认在 CUDA 上建 generator（日志 Summary 段 `- generator: device cuda:0, seed 42`），抽的是 CUDA Philox 随机流；SGLang 与 vLLM-Omni 都用 **CPU** `torch.Generator().manual_seed(seed)` 抽视频噪声，且两家噪声**逐比特相同**。默认 cache-dit 与它们的初始视频噪声余弦相似度约 `-0.00016`（完全独立），所以 seed 都是 42 画面也不同（例如狐狸正面走来 vs 侧面走过）。prompt 编码（`add_special_tokens=False`、取 `hidden_states[50]`）、`flow_shift=12.0`、`audio_shift=3.0`、`guidance_scale=1.0` 三家本就一致。
- **切 CPU generator 的正确写法**：当前 main **没有**顶层 `--generator-device` 参数（直接传报 `unrecognized arguments`），要写进 `--sampling-config`：

  ```bash
  --sampling-config 'height=768,width=1344,num_frames=124,num_inference_steps=50,seed=42,saved_fps=24,generator_device=cpu'
  ```

  `cli/registers.py` 据此构造 `torch.Generator('cpu').manual_seed(seed)`。日志里的 `- generator: device cpu, seed 42` 在**推理结束后的 Summary 段**才打印，开头 grep 不到不代表没生效。
- **实测结论（8 卡 H3）**：CPU generator 下视频初始噪声与 SGLang/vLLM-Omni 逐比特一致（`torch.equal=True`），cache-dit BF16 对 SGLang 的 SSIM 从 `0.3907` 升到 **`0.7471`**（PSNR `9.44→19.75 dB`），画面立刻变成同一个侧面镜头；时延几乎不变（BF16 `162.10→161.91 s`，FP8 主档 `44.53→44.59 s`），加速比和 Cache Steps 命中（`20/49`）不变。
- **为什么音轨 mel-SSIM 还是 ~0.23**：SGLang 和 vLLM-Omni 抽音频噪声时**另建一个 `manual_seed(seed)` 的独立 CPU generator**；diffusers `before_denoise.py` 则是**接着抽完视频后的同一个 generator 继续抽** `audio_rows` 行噪声（音频行数 `audio_latent_num_frames(124)=207`，`207×2=414` 行、`32` 通道）。实测两种音频初始噪声余弦相似度仅 `-0.0052`（互相独立）。因此跨框架音轨本就不同源；**评估 cache-dit 自身音损要看「同 generator 下 FP8 vs BF16」的 mel-SSIM**（本次 CUDA `0.7357`、CPU `0.7740`）。

### 4.2 其他高频坑速查

| 坑 | 正确处理 |
|---|---|
| **SGLang `generation_time` 恒为 0.0** | 上游 `DiffGenerator` 在 `ExitStack` `with` 内提前读了 `timer.duration`。在 runner 里包装 `gen._send_to_scheduler_and_wait_for_response` 用 `perf_counter()` 计时，取 **`rpc_mean_s`**（不含 driver 保存文件）。同时设 `disable_conditioning_cache=True`、`warmup_mode="off"`（否则同 prompt 第二次免算 TE，计时口径就不公平了）。 |
| **SGLang H3 默认开 layerwise offload** | 72GB 卡上 `auto` 内存策略会给 H3 自动开 CPU offload。显式设 `dit_cpu_offload=False, text_encoder_cpu_offload=False, vae_cpu_offload=False, image_encoder_cpu_offload=False, dit_layerwise_offload=False, layerwise_offload_components=[]`（常驻后约 33–35 GiB/卡）。 |
| **SGLang H3 `enable_torch_compile=True` 连 VAE 一起编译** | 在 sm_120 触发 `_is_sm120()` → `current_platform.is_sm120()` Dynamo `NotImplementedError`（`minimax_h3_video_vae/base_module.py`）。用 runner 顶层 `SG_DISABLE_VAE_COMPILE=1` monkey-patch `DecodingStage._get_vae_decode_fn` 返回 eager decode（只跳 VAE compile，DiT 照常 compile，正好对齐 cache-dit `--compile-config transformer`）。patch 代码见 `references/pitfalls_and_env.md`。清理卡死 worker 时**只杀该次运行的子 PGID**，别杀编排器自己所在的进程组。 |
| **SGLang 全局 `attention_backend` 污染 TE/VAE** | 全局 `attention_backend="sage_attn"` 会把 Sage 套到 text encoder 上，实测导致 Qwen `prompt_embeds` 出现 **106,496 个 NaN**。必须只给 DiT 指定：`component_attention_backends={"transformer": "sage_attn"}`（TE/VAE 默认 `torch_sdpa`）。 |
| **Sage3 与 Sage2 / cuDNN 标签** | 本次 sm_120 三家正式行**没一家真正用上 Sage3**：SGLang H3 `sage_attn_3` 报 `does not implement packed varlen attention`；vLLM-Omni H3 `SAGE_ATTN_3` forward 报 `does not support attn_mask` → 都用 **`sage_attn` / `SAGE_ATTN`（即 Sage2）**。vLLM-Omni Qwen 的 `SAGE_ATTN` 被 block-causal dense 4D mask 拒绝 → 用默认 **`CUDNN_ATTN`** + `cuda_graph_persistent_decode=True`（避免每请求重 capture）。图表标签如实写 `Sage2` 或 `cuDNN` / `CUDNN_ATTN`，没跑通的不要标。 |
| **H3 步数 49 vs 50** | diffusers `set_timesteps(50)` 给 50 个 sigma 点（含末端 0）→ **49 次迭代**（命中写 `20/49`）；SGLang `linspace(1,0,51)` 和 vLLM-Omni 是 **50 次迭代**（vLLM 命中 `20/50`）。表注写清分母。 |
| **DBCache 参数与命中证据** | H3 adapter 覆盖 argparse 默认值，实际生效预设是 **`F1/B1/W8/MC1/R0.12`**（以日志 `Collected Context Config: DBCache_F1B1_W8I1M0MC1_R0.12` 为准）。命中只看 **`Cache Steps`** 表和 optimization tag 的 `_S20`，别看 `Executed Steps`（DBCache 下不减）。外部框架对齐 DBCache 显式传 `Fn_compute_blocks=1, Bn_compute_blocks=1, max_warmup_steps=8, residual_diff_threshold=0.12, max_continuous_cached_steps=1`，并在文中披露各自内嵌的 cache-dit 版本（SGLang `1.5.1` 不打印 Cache Steps 汇总表，只核验配置挂载；vLLM-Omni `1.5.11` 每次稳态 Cache Steps=20）。 |
| **`tp_overlap` 与 `float8_per_row`** | 不写 `backend` 时默认走 TorchAO，`tp_overlap` 不支持 TorchAO，启动直接抛 `ValueError: tp_overlap requires TP native FP8, SVDQ W8A8, or BF16 TensorParallelLinear layers...`。主行写 **`float8_per_row,backend=cache_dit`**（本次 H3 绑定 100 层 overlap、`312/362` 层 FP8 量化）。 |
| **`fp8_fused_mlp=true`** | Qwen-Image-2.1 匹配 `swiglu: 32` 层但时延与不开持平（`1.82 s` vs `1.82 s`，第二层前仍需整行动态 amax 写 BF16）；FLUX.2-klein-4B/9B 现已支持（plain 非 TP `QW8A8Linear`）：双流 `Flux2FeedForward` 计入 `swiglu`（4B/9B 各 10/16 层，gate-first 零拷贝 producer），stock processor 的单流 `Flux2ParallelSelfAttention` 计入 `swiglu_parallel`（20/24 层，SwiGLU+concat 单 producer），合计 30/40 层；eager 实测比不开快约 6%（4B 1.067×、9B 1.061×）且出图与不开逐像素一致，compile（含 FFPA8+compile）约 1.003–1.005×。边界：`flux2_klein_fused` 变体 `swiglu_parallel=0`（跳过并打聚合日志，4B `swiglu=10`）；KV/async Ulysses/非 stock processor/源码指纹不符均跳过；TP（`tp_overlap`/native TP/SP）下两条 FLUX.2 pass 不匹配 TP-sharded 层，模块无其他可融合目标时抛 `ValueError: fp8_fused_mlp=True found no supported GELU or SwiGLU MLP structures.`；老 `.so` 缺 `fp8_quantize_swiglu_gate_first`/`fp8_quantize_swiglu_concat` 时在 pass 安装阶段报错并提示重编。主行统一不开 fused MLP，支持的行另作参考行。 |
| **vLLM-Omni 计时与隐性缓存** | 计时只包 `omni.generate`（前后 `torch.cuda.synchronize()`），存 PNG / `mux_video_audio_bytes` 合成 MP4 放计时外，`finally: omni.close()`。Klein `guidance_scale` 必须 `1.0`（>1 会误开 CFG）。Qwen 内置 prompt embedding cache 无法关闭，重复同 prompt 省 TE，必须在对照说明里披露。 |
| **CLI / 进程踩坑** | 改 `--sampling-config` 等参数用显式 `args[idx]` 修改，不要把参数塞在 `--save-path` 后面再改 `args[-1]`（会覆盖最后一个参数）。设 `CUDA_VISIBLE_DEVICES=7` 后进程内设备号是 `cuda:0`。跨 turn 的后台 bash 可能被回收，长任务用**前台分段 `sleep ≤115s` 轮询**到结束标志文件出现，并确认 `nvidia-smi` compute-apps 归零再跑下一组。 |

## 5. 时延、吞吐与月产能公式（口径同 #1333）

记 `L` 为时延（秒），H3 单 clip 视频时长 `c = 124 / 24 = 5.1667 s`，每天有效运行 `h` 小时（常取 `12h/天` 或 `24h/天`），月按 30 天。

| 场景 | 每卡归一吞吐 | 8 卡整机吞吐 | 月产出（每天 h 小时） | 其他常用列 |
|---|---|---|---|---|
| H3（8 卡单实例，G=8） | `60 / (L × 8)` clips/min | `60 / L` clips/min（**8 卡共同跑一个实例，不做副本外推**） | 条数 = `h×3600×30 / L` clips；视频秒数 = 条数 × `5.1667`；视频小时 = 秒数 / `3600` | 单 clip `GPU·s = L×8`；实时率 = `5.1667 / L` |
| 单卡图像（按 8 独立副本折算） | `60 / L` imgs/min | `8 × 60 / L` imgs/min | 条数 = `(60/L) × 8 × (h×60×30)` imgs（常写 `M` 百万张） | 单图 `GPU·s = L` |

- 代码对应：`bench_charts.throughput_fields(lat_s, g, is_h3)` 中 `is_h3=True` 对应上表「多卡单实例」口径，`is_h3=False` 对应上表「`g` 个独立单卡副本并行」口径（`g` 个副本吞吐按 `g` 倍外推，不除以 `g`）。
- cache-dit `Inference Time` 不含模型加载、首次 compile 预热和文件写盘；SGLang 用 `rpc_mean_s`（附外层含保存的 `mean_s` 备查）；vLLM-Omni 用 `mean_s`。
- **表头防歧义**：H3 月产出列写清是「产出的视频量」，格式建议 `150,371 s（29,104 clips / 41.77 h）`（小时数小数位与 `throughput_fields` 的 2 位小数一致，同表内全文统一），别只写小时数让人误会成耗时；列头标明 `(12h/天)` 还是 `(24h/天)`。

## 6. 语义标签与「图↔表」数值一致规范

### 6.1 不用 T1/T2，用明确语义标签

图表内文字、GIF/MP4 叠加文字、表头、表格首列、图注 alt-text、配图标题**禁止出现** `T1`、`T2`、`Test 1/2`、`测试1/2`（含 `vs T1`、`PSNR(T1)`、`原 T2` 等变体）。用下面这类直接描述配置的短标签：

- `BF16`（cache-dit 默认并行基线可注 `(U4+TP2, TE/VAE-P, UAA)`）
- `native FP8 + FFPA FP8 + compile`（图像 cache-dit FP8 主行）
- `FP8+FFPA FP4+DBCache`（H3 FP8 主行，表内注明 `float8_per_row,backend=cache_dit`、`tp_overlap`、FP6 通信、`compile`）
- `FP8+FFPA FP4 no DBCache`（去 cache 对照）
- `TorchAO FP8 + FFPA FP8 + compile`（旧参考行）
- `SGLang FP8 + Sage2 (+ DBCache) + compile`
- `vLLM-Omni FP8 + Sage2 + ...` / Qwen 写 `vLLM-Omni FP8 + cuDNN(CUDNN_ATTN) + ...`
- 指标列名用 `加速比 (vs BF16)`、`PSNR (vs BF16)`、`SSIM mean/min vs BF16`、`mel-SSIM vs BF16`。

**保留不动**：任务类型名 `T2VA`、`T2I`；代码块里的原始复现命令与 traceback（不要批改代码块内容）。两个脚本内置同一套带右边界的禁词正则（`T1`/`T2` 独立 token、`Test 1|2`、`测试1|2`、`【测试1|2】`，后接数字如 `Test 12` 或 `测试 100 张图` 不算），并额外检查 URL 路径段里的 `/t1`、`/t2`；不会误伤 `T2VA`/`T2I`/`【测试环境】`。

### 6.2 图上数字必须与配对表格一致

1. **同精度格式化**：图和表用同一个格式化函数产字符串，别在图上四舍五入到不同位数：
   - H3 时延 `%.2f s`（如 `44.53 s`）；跨框架图像时延用 `%.3f s`（如 `0.525 s`、`0.540 s`，避免图上 `0.53` 对表里 `0.525`）；
   - 加速比 `%.2f×`（统一用 `×`）；吞吐 `%.2f`（或表头统一的三位小数）；PSNR `%.2f`；SSIM / mel-SSIM `%.4f`。
   - 图上若标月产出小时（如 `41.8 h`），配对表格的月产出单元格里也要带 `/ 41.8 h`。
2. **版式防重叠**：4 位小数标签字号 `7.5–8.5`；参考虚线的数值写进 `framealpha=1.0` 的不透明 legend，不直接 `ax.text` 压在柱子上；x 轴长标签拆 2～3 行短行（如 `FP8+FFPA FP4\n+DBCache (CPU)`）避免相邻刻度粘连；图内文字全用英文（DejaVuSans 不含 CJK）。
3. **用 manifest 自动校验**：`scripts/bench_charts.py` 出图时会把图上所有数值标签写入 `labels_manifest.json`（含 `pair_key`），随后用 `scripts/verify_bench_report.py` 检查每个数值字符串都能在 `pair_key` 对应的表格块里**逐字找到**。

## 7. 合并对比图与对比视频做法

- **图像 BF16 vs FP8 双图**：左右各一张 768 宽正方形图，上方留 `~108px` 写三行标题（配置名 / 时延与每卡吞吐 / 相对 BF16 的 PSNR 与 SSIM）。例：`klein4b_bf16_vs_fp8_ffpa8.png`。
- **跨框架图像 4 列拼图**：`cache-dit BF16` | `cache-dit FP8+FFPA FP8` | `SGLang FP8+Sage2` | `vLLM-Omni FP8+Sage2`（Qwen 换 `cuDNN`）。每列上方留 `~130px` 写列名、时延+吞吐、PSNR/SSIM，避免压图。
- **视频关键帧网格**：选帧 `0, 31, 62, 93, 123`（5 列），每行**上方**写配置名 + 时延 + SSIM/mel-SSIM（别用「上/下」指代，直接写行标签）。CPU generator 验证用 6 行（cache-dit 4 行 + SGLang + vLLM-Omni）。
- **并排 MP4 / GIF**（先用 ffmpeg 生成，再用抽帧图检查标签）：
  - **MP4 顶部白边 `pad` 陷阱**：`scale=640:-2` 后高度是 `366`，若写 `pad=640:390:0:36:white`（`36+366=402 > 390`），ffmpeg 会把视频顶上移导致文字压在画面上！必须 `out_h = y_offset + in_h`，例如 `scale=640:366,pad=640:402:0:36:white` 再 `drawtext=...:y=8`。
  - MP4 完整滤镜示例（两路 640 宽，总宽 1280）：

    ```bash
    ffmpeg -y -v error -i bf16.mp4 -i fp8.mp4 -filter_complex \
      "[0:v]scale=640:366,setsar=1,pad=640:402:0:36:white,drawtext=fontfile=$FONT:text='cache-dit BF16 (162.10 s)':x=12:y=8:fontsize=20:fontcolor=black[a];\
       [1:v]scale=640:366,setsar=1,pad=640:402:0:36:white,drawtext=fontfile=$FONT:text='cache-dit FP8+FFPA FP4+DBCache (44.53 s, 3.64×)':x=12:y=8:fontsize=17:fontcolor=black[b];\
       [a][b]hstack=inputs=2,format=yuv420p[v]" \
      -map "[v]" -map "0:a?" -c:v libx264 -crf 22 -preset fast -c:a aac -shortest out.mp4
    ```

    （`$FONT` 指向 matplotlib 自带 `DejaVuSans.ttf`，支持 `×`。多路并排同理：每路 `scale=440:250,pad=440:280:0:30:white`，`hstack=inputs=3`。）
  - **GIF**：在拼接后先用 `drawbox=x=0:y=0:w=<总宽>:h=36:color=white@1:t=fill` 盖白底再写文字，最后 `split[s0][s1];[s0]palettegen=max_colors=200:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4` 两遍调色板。GIF 无音轨，正文注明「音轨取哪一路 / GIF 静音」。

## 8. 可选：上传 `pr-assets` 与发布/更新 GitHub issue（仅用户明确要求时执行）

> **强制前置条件**：本节是**按需可选步骤**，不属于小 benchmark 的默认流程。用户没说要发 issue 时**整节跳过**——不要推 `pr-assets`、不要新建或修改任何 GitHub issue，直接在本地/会话里交付表格与图片（本地报告用 `verify_bench_report.py` 跑零 T1/T2、表格列数、manifest 一致性校验即可，无需 `--check-urls` / `--check-live-issue`）。

1. **只推 `pr-assets` 分支**：在 detached worktree（或基于 `origin/pr-assets` 的临时 detached worktree）里放 `pr/<topic-slug>/...`，`git add -f`（PNG/GIF 常被 gitignore；**`git add -f` 只针对 `pr/<topic-slug>/` 下的资产文件，绝不 force-add `.tmp/` 或临时测试脚本**），英文 commit message，推到 `HEAD:pr-assets`。**绝不新建 assets 分支、不用 gist、不推主干分支**。若 non-FF，`git pull --rebase origin pr-assets` 后重推。
2. **用全新 URL 防 CDN 缓存**：raw.githubusercontent 有缓存，重画的图**换新子目录或新文件名**（例如放到新的主题子目录 `pr/<topic>/v2/` 或带语义的文件名，文件名本身避免 `t1`/`t2` 字样）。
3. **先 200 再写 issue**：并发对所有新资产 raw URL 发 `HEAD` 请求确认全部 **HTTP 200**，再执行 `gh issue edit` 或 `gh issue create`。
   - 更新已有 issue：用 `gh issue edit <N> --repo <owner/repo> --body-file ...`。
   - 用户明确要求新建 issue：`gh issue create --repo <owner/repo> --title "<English title>" --body-file ...`（标题英文、正文中文），记下新 issue 编号告诉用户。
4. **防覆盖并发编辑 + 线上回读**：
   - 更新已有 issue 前，先 `gh issue view <N> --repo <owner/repo> --json body -q .body` 存快照，提交前再拉一次比对无变化才 `--body-file` 提交。
   - 提交后重新拉取线上 body，跑 `scripts/verify_bench_report.py` 做线上终验（零 T1/T2、表格列数一致、manifest 一致、`--check-urls --require-urls` 确认有资产 URL 且全部 200、`--check-live-issue` 逐字一致）。

## 9. 附带脚本用法

脚本都在本 skill 目录 `scripts/` 下，路径全部通过参数、环境变量或 JSON 传入，不含任何写死的机器路径：

```bash
SKILL_DIR="<本 skill 所在目录>"   # .../cache-dit/.agents/skills/cache-dit-mini-bench
# 任意 python3 可跑环境解析与体检（纯标准库，不 import torch）：
python3 "$SKILL_DIR/scripts/detect_envs.py" resolve --name "${CDIT_ENV:-cdit}"

# 出图脚本用带 numpy/PIL/matplotlib/skimage/av/soundfile 的环境 python（如体检通过并已配齐 metrics 依赖的 env）：
PY="<用于跑指标的 python>"   # 例如从 resolve 得到的 cdit env python，或在当前环境已装齐绘图依赖时用 python3

# 1) 渲染图表 / 合并对比图 / 并排视频 GIF（spec.json 字段见 bench_charts.py 模块 docstring）
#    输出 PNG/MP4/GIF 及 labels_manifest.json（记录每张图的数值标签与 pair_key）
$PY "$SKILL_DIR/scripts/bench_charts.py" --spec spec.json --out-dir out_charts

# 2) 默认本地交付时的报告检查（纯标准库，任意 python3 可跑，不访问 GitHub）：
#    零 T1/T2、表格列数一致、manifest 数值与配对表格逐字一致
python3 "$SKILL_DIR/scripts/verify_bench_report.py" \
  --body report.md \
  --manifest out_charts/labels_manifest.json --pairs pair_map.json

# 3) 仅当用户明确要求发布/更新到 GitHub issue 时，才额外跑远端 URL 与线上回读校验（需 gh 已登录）
python3 "$SKILL_DIR/scripts/verify_bench_report.py" \
  --body issue_body.md --check-urls --require-urls --check-live-issue <issue号> --repo <owner/repo>
```

`pair_map.json` 格式：`{"<pair_key>": {"headers": ["表格首行前缀..."], "line_contains": ["可选：需一并纳入比对的说明行包含的子串"]}}`。`bench_charts.py --help` 与各函数 docstring 内有完整 spec 字段说明。

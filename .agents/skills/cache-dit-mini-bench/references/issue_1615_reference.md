# Issue #1615 复现配方与标准图表参考

Issue 地址：https://github.com/vipshop/cache-dit/issues/1615

标题：`bench: 4-model perf and throughput refresh on latest main (f0533ed8) — cache-dit vs SGLang-Diffusion vs vLLM-Omni on RTX PRO 5000`

- 测试基准：cache-dit `origin/main` commit `f0533ed8e5e495b12a722bb1c1fb9aa61fc9414d`，`cdit` 环境 torch `2.15.0+cu132`、ffpa-attn `0.2.8.dev7`。
- 前序参考：#1333（https://github.com/vipshop/cache-dit/issues/1333 ，吞吐换算与上一轮基线）。
- 图片资产分支与目录：`pr-assets` 分支下的 `pr/perf-4models-2026-12/semantic/`（语义标签版 + 表格精度一致版）。
- 原始本地运行档案（本机保留，未清理）：`cache-dit/.tmp/perf_4_models/`（含 `runs/<case_id>/{run.log,result.json,cmd.sh,mem_samples.csv,out.mp4|out.png}`、`scripts/`、`preflight/`）。在别的会话里若要复用 runner 代码，可以直接参考该目录下的 `run_cases.py`、`run_sglang_case.py`、`run_vllm_omni_case.py`（但不要把它们硬编码路径当通用库直接拷走）。

## 1. cache-dit 各组实测配置（CLI 参数模板）

统一参数：`--warmup 2 --repeat 3`、`seed=42` 写在 `--sampling-config`、本地权重路径（示例用 `<MODELS_DIR>` 代替权重根目录）。

### MiniMax-H3（8 卡，`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，`torchrun --nproc_per_node=8`）

| 语义标签 | 配置要点（在模型路径 `<MODELS_DIR>/MiniMax-H3` 与 `--task T2VA` 之后追加） | 时延 | 加速比 (vs BF16) | 单次命中步数 | 峰值显存 (最高卡) |
|---|---|---|---|---|---|
| cache-dit BF16 | `--parallel-config 'ulysses=4,tp=2,ulysses_anything=true,text=true,vae=true'` | 162.10 s | 1.00× | –（无 cache） | 61.1 GiB |
| cache-dit 原生 FP8 + FFPA FP4 + DBCache（主行） | `--parallel-config 'ulysses=4,tp=2,tp_overlap=true,ulysses_anything=true,text=true,vae=true' --quant-communicate-config 'bits=6' --cache-config 'DBCache,rdt=0.12' --cache-summary --quantize-config 'float8_per_row,backend=cache_dit' --attn-config 'FFPA,bits=4' --compile-config 'transformer'` | 44.53 s | 3.64× | 20/49 | 52.8 GiB |
| cache-dit FP8 无 DBCache 对照 | 主行去掉 `--cache-config 'DBCache,rdt=0.12'`（其余完全不变） | 68.14 s | 2.38× | –（无 cache） | 52.0 GiB |
| TorchAO `float8_per_row` + `tp_overlap` 对照 | 主行把 `float8_per_row,backend=cache_dit` 改为 `float8_per_row` | 启动报错 | – | – | – |

共同 sampling 参数：`--sampling-config 'height=768,width=1344,num_frames=124,num_inference_steps=50,seed=42,saved_fps=24'`（若加 CPU generator，则在末尾追加 `,generator_device=cpu`，并建议保留 `--cache-summary`）。

主行日志核验证据：`Quantized 312/362 linear layers with float8_per_row (cache_dit backend)`、`Enabled tp_overlap on TP2 group (100 layer(s), 2 dynamic plan(s))`、`Collected Context Config: DBCache_F1B1_W8I1M0MC1_R0.12`、tag `..._S20_ffpa_fp4`。

H3 月产出（12h/天 / 24h/天，小时数与下表一致保留 2 位小数）：BF16 为 `41,308 s（7,995 clips / 11.47 h）` / `82,616 s（15,990 clips / 22.95 h）`；FP8 主行为 `150,371 s（29,104 clips / 41.77 h）` / `300,741 s（58,208 clips / 83.54 h）`；无 DBCache 为 `98,268 s（19,020 clips / 27.30 h）` / `196,537 s（38,039 clips / 54.59 h）`。

### 三个图像模型（单卡 `CUDA_VISIBLE_DEVICES=0`，`python -m cache_dit.generate`）

统一参数：`--task T2I --sampling-config 'height=1024,width=1024,seed=42' --warmup 2 --repeat 3`（不传 `num_inference_steps`：Klein 走默认 4 步，Qwen 走 checkpoint `sample_sigmas` 8 步）。

| 模型 | BF16 时延（加速比 / 峰值显存） | native FP8 + FFPA FP8 + compile 主行 | TorchAO FP8 + FFPA FP8 + compile 旧参考 | native FP8 + fused MLP（基准 commit `f0533ed8` 时实测） |
|---|---|---|---|---|
| FLUX.2-klein-4B | 1.02 s（1.00× / 20.08 GiB） | **0.54 s（1.89×，PSNR 30.59 / SSIM 0.9674 / 16.40 GiB）** | 0.56 s（1.82×，PSNR 27.91 / SSIM 0.9531） | 基准 commit `f0533ed8` 时启动报 `ValueError`（当前已支持，见下方时效说明） |
| FLUX.2-klein-9B | 1.98 s（1.00× / 37.54 GiB） | **1.01 s（1.96×，PSNR 30.98 / SSIM 0.9588 / 29.10 GiB）** | 1.03 s（1.92×，PSNR 28.97 / SSIM 0.9504） | 基准 commit `f0533ed8` 时启动报 `ValueError`（当前已支持，见下方时效说明） |
| Qwen-Image-2.1-Turbo | 3.46 s（1.00× / 38.77 GiB） | **1.82 s（1.90×，PSNR 36.24 / SSIM 0.9770 / 34.22 GiB）** | 1.88 s（1.84×，PSNR 35.67 / SSIM 0.9742） | 1.82 s（1.90×，PSNR 37.26 / SSIM 0.9777，`swiglu: 32`） |

- 主行追加参数：`--quantize-config 'float8_per_row,backend=cache_dit' --attn-config 'FFPA,bits=8' --compile-config 'transformer'`。
- TorchAO 旧参考行：`--quantize-config 'float8_per_row'`（不写 backend，落到 TorchAO）+ 同样的 `attn-config` 与 `compile-config`。
- fused MLP 行：在主行 `--quantize-config` 末尾加 `,fp8_fused_mlp=true`。
- **时效说明**：上表 `native FP8 + fused MLP` 列是基准 commit `f0533ed8` 的历史实测结果（当时 FLUX.2-klein 的 gate-first `Flux2FeedForward` 与合并 `to_qkv_mlp_proj` 不在 pass 匹配范围内，故抛 `ValueError`）。**当前代码已支持非 TP FLUX.2-klein 的 `fp8_fused_mlp=true`**：4B 匹配 `swiglu:10, swiglu_parallel:20`、9B 匹配 `swiglu:16, swiglu_parallel:24`，eager 比不开快约 6% 且逐像素一致（PSNR=inf），compile 约 1.003–1.005×；最新用法与边界以 `../SKILL.md` 的 `fp8_fused_mlp=true` 行和 `docs/user_guide/QUANTIZATION.md` 的 `Native FP8 Fused MLP` 一节为准。

月产量（8 卡独立副本折算，12h/天）：BF16 → FP8 主行：
- Klein-4B：`10.16 M → 19.20 M` imgs/月（每卡吞吐 `58.82 → 111.11` imgs/min）；
- Klein-9B：`5.24 M → 10.27 M` imgs/月（`30.30 → 59.41`）；
- Qwen-Turbo：`3.00 M → 5.70 M` imgs/月（`17.34 → 32.97`）。

## 2. SGLang-Diffusion 与 vLLM-Omni 对标配置与实测结果

详细 server/sampling/omni kwargs 见 [`pitfalls_and_env.md`](./pitfalls_and_env.md) 第 3～4 节（可直接拷贝）。外部两家只测了与 cache-dit FP8 主行对标的配置（未重复跑 BF16 基线）。

跨框架共同口径：
- 所有行 DiT FP8 量化、DiT compile（SGLang H3 用 runner patch 让 VAE eager；SGLang 图像 `enable_torch_compile=True` 含 VAE compile；vLLM-Omni `enforce_eager=False` 即 regional compile），SGLang `disable_conditioning_cache=True`。
- Attention 实测落地：
  - cache-dit：H3 `FFPA FP4`、图像 `FFPA FP8`（只作用 DiT）；
  - SGLang：全部 **Sage2**（`sage_attn` 只作用 DiT，TE/VAE `torch_sdpa`）；
  - vLLM-Omni：H3 与 Klein `SAGE_ATTN`（Sage2），Qwen `CUDNN_ATTN`（配 `cuda_graph_persistent_decode=True`）。

### 跨框架核心实测数字

| 模型（工作负载） | cache-dit FP8 主行 | SGLang FP8 + Sage2（H3 含 DBCache） | vLLM-Omni FP8 + Sage2/cuDNN（H3 含 DBCache） | 外部时延 / cache-dit 时延 |
|---|---|---|---|---|
| MiniMax-H3（8 卡 1344×768×124，含 DBCache） | 44.53 s | 50.03 s（`rpc_mean_s=50.033`，外层 50.04 s） | 58.47 s | SGLang 1.124×（慢 12.4%）；vLLM 1.313×（慢 31.3%） |
| FLUX.2-klein-4B（单卡 1024²，4 步） | 0.540 s | 0.525 s | 0.594 s | SGLang 0.973×（快 2.7%）；vLLM 1.099×（慢 9.9%） |
| FLUX.2-klein-9B（单卡 1024²，4 步） | 1.010 s | 1.008 s | 1.066 s | SGLang 0.998×（快 0.2%）；vLLM 1.055×（慢 5.5%） |
| Qwen-Image-2.1-Turbo（单卡 1024²，8 步） | 1.820 s | 1.798 s | 1.799 s | SGLang 0.988×（快 1.2%）；vLLM 0.988×（快 1.2%） |

- 每卡吞吐（imgs/min，按每行实测时延换算）：Klein-4B 为 `111.11 / 114.23 / 101.07`；Klein-9B 为 `59.41 / 59.54 / 56.31`；Qwen 为 `32.97 / 33.38 / 33.36`。
- H3 跨框架 SSIM/mel-SSIM 相对 **cache-dit BF16（CUDA generator）**：cache-dit FP8 主行 `0.5856 / 0.5065`、mel `0.7357`；SGLang `0.3907 / 0.3730`、mel `0.3075`；vLLM-Omni `0.3952 / 0.3732`、mel `0.3232`；cache-dit 无 DBCache 行 `0.5798 / 0.5058`、mel `0.4424`。外部两家互比 SSIM `0.6383`、mel-SSIM `0.7654`（SSIM 低主要是默认 generator 不同导致的镜头构图差异）。
- H3 缓存命中：cache-dit 20/49、vLLM-Omni 20/50、SGLang 未打印 Cache Steps summary（配置已确认挂载）。
- 峰值显存（`nvidia-smi` 每 2s 采样最大值）：H3 SGLang ~35.36 GiB（日志组件常驻 ~33 GiB 起，峰值 35.36）、vLLM-Omni ~33.79 GiB；图像 Klein-4B 分别约 `16.40 / 15.90 / 16.26 GiB`，Klein-9B `29.10 / 26.04 / 29.33 GiB`，Qwen `34.22 / 30.74 / 31.30 GiB`。
- 图像跨框架 PSNR / SSIM vs cache-dit BF16：
  - Klein-4B：cache-dit FP8 `30.59 / 0.9674`、SGLang `25.89 / 0.9348`、vLLM-Omni `28.02 / 0.9644`；
  - Klein-9B：`30.98 / 0.9588`、`31.06 / 0.9610`、`30.38 / 0.9582`；
  - Qwen：`36.24 / 0.9770`、SGLang `16.96 / 0.5203`、vLLM-Omni `25.97 / 0.8905`。**注意 SGLang 的 Qwen 图 `16.96 dB` 不代表坏图**：目检画面完全正常精美（巫师帽水豚烛光油画），只是初始噪声/布局不同导致构图偏移；跨框架比较务必结合出图目检。

## 3. CPU generator 补充实测结果（写入 issue 2.4 节）

命令差异仅在 `--sampling-config` 末尾加 `generator_device=cpu`。

性能与吞吐（全用语义标签）：

| 配置 | generator 设备 | 时延 (Inference Time) | 加速比 (vs 同生成器 BF16) | Cache Steps 命中 | 8 卡吞吐 (clips/min) | 月产出 (12h/天) | 峰值显存 (最高卡) |
|---|---|---|---|---|---|---|---|
| cache-dit BF16 | CUDA（`cuda:0`，CLI 默认） | 162.10 s | 1.00× | –（无 cache） | 0.370 | 41,308 s（7,995 clips / 11.47 h） | 61.08 GiB |
| cache-dit BF16 | CPU | 161.91 s | 1.00× | –（无 cache） | 0.371 | 41,356 s（8,004 clips / 11.49 h） | 61.08 GiB |
| cache-dit FP8+FFPA FP4+DBCache | CUDA（`cuda:0`，CLI 默认） | 44.53 s | 3.64× | 20/49 | 1.347 | 150,371 s（29,104 clips / 41.77 h） | 52.79 GiB |
| cache-dit FP8+FFPA FP4+DBCache | CPU | 44.59 s | 3.63× | 20/49 | 1.346 | 150,168 s（29,065 clips / 41.71 h） | 52.66 GiB |

跨框架 SSIM mean / min、PSNR mean (dB)（对 SGLang / 对 vLLM-Omni）：

| cache-dit 配置 | generator | vs SGLang（SSIM mean/min，PSNR dB，mel） | vs vLLM-Omni（SSIM mean/min，PSNR dB，mel） |
|---|---|---|---|
| BF16 | CUDA（默认） | 0.3907 / 0.3730，9.44 dB，0.3075 | 0.3952 / 0.3732，9.92 dB，0.3232 |
| BF16 | CPU | **0.7471 / 0.6474，19.75 dB**，0.2273 | **0.6601 / 0.5942，17.72 dB**，0.2368 |
| FP8+FFPA FP4+DBCache | CUDA（默认） | 0.4089 / 0.3863，9.44 dB，0.3015 | 0.4107 / 0.3825，9.90 dB，0.3126 |
| FP8+FFPA FP4+DBCache | CPU | **0.6541 / 0.5404，17.87 dB**，0.2290 | **0.5811 / 0.5124，15.58 dB**，0.2388 |

同生成器内部 FP8 主档 vs BF16：CUDA 时 `SSIM mean/min = 0.5856 / 0.5065`、`PSNR mean = 12.56 dB`、`mel-SSIM = 0.7357`；CPU 时 `0.6260 / 0.5230`、`17.16 dB`、`0.7740`。

## 4. Gold-standard 图表 URL（可直接下载看版式）

前缀 `RAW = https://raw.githubusercontent.com/vipshop/cache-dit/pr-assets/pr/perf-4models-2026-12/semantic`

| 用途 | URL 相对文件名 |
|---|---|
| H3 cache-dit 时延 + 月产出（12h/24h 双柱） | `h3_bf16_vs_fp8_perf_throughput.png` |
| H3 cache-dit BF16 vs FP8 并排视频 / GIF / 关键帧 | `h3_bf16_vs_fp8_sidebyside.mp4`、`h3_bf16_vs_fp8_sidebyside.gif`、`h3_bf16_vs_fp8_keyframes.png` |
| 图像 cache-dit BF16 vs native FP8 / TorchAO 3 柱图 | `image_models_bf16_vs_fp8_perf_throughput.png` |
| 三图像模型 BF16 vs native FP8 并排图 | `klein4b_bf16_vs_fp8_ffpa8.png`、`klein9b_bf16_vs_fp8_ffpa8.png`、`qwen_bf16_vs_fp8_ffpa8.png` |
| native FP8 fused MLP 补充柱状图 | `native_fp8_fused_mlp_perf_semantic.png` |
| H3 跨框架 3 面板图 / 4 行关键帧 / 三方并排视频 | `cross_framework_h3_fp8_perf.png`、`cross_framework_h3_fp8_keyframes.png`、`cross_framework_h3_fp8_sidebyside.mp4`、`cross_framework_h3_fp8_sidebyside.gif` |
| 图像跨框架 3×2 柱图与三模型 4 列并排图 | `cross_framework_image_fp8_perf.png`、`cross_framework_klein4b_fp8_compare.png`、`cross_framework_klein9b_fp8_compare.png`、`cross_framework_qwen_fp8_compare.png` |
| CPU generator 2×2 图、6 行关键帧、三方并排视频 | `h3_cpu_generator_perf_quality.png`、`h3_cpu_generator_keyframes.png`、`h3_cpu_generator_fp8_sidebyside.mp4`、`h3_cpu_generator_fp8_sidebyside.gif` |

## 5. 可选：发布/更新 GitHub issue 的 checklist（仅用户明确要求时执行）

> **注意**：本节是**可选流程**，不是跑 benchmark 的默认收尾动作。用户只说「测一下 / 重跑 / 画图」时**不要执行下面的 `git push` 或 `gh issue` 命令**，把结果、表格和图片留在本地并在会话里交付即可。**只有用户明确要求「发到 issue / 更新到 issue / 新建 issue 发布」时**，才按下面顺序操作（若用户要求新建 issue，把第 2 步的 `gh issue edit <N>` 换成英文标题、`--body-file` 的 `gh issue create --title "<English title>" --body-file body.md` 并记录返回的 issue 号）。

```bash
# 1) 在 pr-assets detached worktree 中拷入新子目录资产（绝不新建分支）
cd <pr_assets_worktree>
mkdir -p pr/<topic>/
cp <staging_dir>/*.png <staging_dir>/*.gif <staging_dir>/*.mp4 pr/<topic>/   # 没有的类型跳过
git add -f pr/<topic>/
git -c core.hooksPath=/dev/null commit -m "chore: add semantic-labeled benchmark charts"
git fetch origin pr-assets && git push origin HEAD:pr-assets
# 若 non-FF：git pull --rebase origin pr-assets && git push origin HEAD:pr-assets

# 2) 全部资产 URL HEAD 200 后再更新 issue（用 verify_bench_report.py --check-urls 自动做）
gh issue view 1615 --repo vipshop/cache-dit --json body -q .body > before.md
gh issue view 1615 --repo vipshop/cache-dit --json body -q .body | cmp - before.md   # 确认并发无改动
gh issue edit 1615 --repo vipshop/cache-dit --body-file body.md
python <skill>/scripts/verify_bench_report.py --body body.md --check-urls --check-live-issue 1615 --repo vipshop/cache-dit
```

说明：在 `pr-assets` orphan 分支上提交纯二进制资产时加 `-c core.hooksPath=/dev/null` 是为了绕过仓库 Python pre-commit 钩子（该分支不含 Python 源码）；**不要把这个做法带到 `main`/`dev` 源码提交里**。

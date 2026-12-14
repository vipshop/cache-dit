# 分层验证与默认路径防回归

## 1. 先按 PR 类型确定最低验证，不做无差别全量矩阵

| PR 类型 | 最低验证 | 不必默认执行 |
|---|---|---|
| docs-only / 文档配图 | 文档与代码语义核对、链接/命令/参数检查、在 PR 树根运行 `mkdocs build --strict`；必要时检查渲染 | 不跑 GPU、不加载真实模型 |
| CI-only | 审查触发条件和实际 run，按 `cache-dit-ci-workflows` 做最小本地复刻 | 无 GPU workflow 时不跑 GPU |
| 纯 Python API / caching / 配置 | 相关 CPU/Gloo/API 测试、默认配置和生命周期 | 无数值语义变化时不强求真实模型 |
| distributed / attention / quantization / kernel / offload / compile | 静态审查 + CPU/Gloo + 对应 2/4 卡 tiny 数值 + 至少一个真实模型 A/B | 与改动无关的大而全模型矩阵 |
| 性能 PR | 上述正确性验证 + 项目 `bench/` 验收入口的同机同配置 steady-state A/B | 直接把作者不同硬件的性能数字当本机门槛 |

docs-only PR 若修改了命令示例，只需做文档正确性和最小静态/CLI help 核对，不要因为命令涉及 GPU 就默认跑完整生成；只有命令本身正是变更对象且需要实证时再按风险补跑。

MkDocs 最小验证使用 PR 自己的树和依赖：

```bash
cd "$WORK/head"
"$ENV_PY" -m mkdocs build --strict
```

clone env 通常已有 docs 依赖；新建 env 若缺插件，先安装 `"$WORK/head"[docs]` 对应 extras（如 `pip install -e "$WORK/head[docs]"`），并把缺依赖归类为环境问题，而不是文档回归。

## 2. A/A → A/B：先测噪声地板，再谈回归

1. 在 base 上以完全相同的 prompt、seed、尺寸、步数、dtype、attention、offload、compile 和卡位跑两次，记录 A/A 差异。
2. 在 PR head 以相同配置运行，比较 base vs head。每次运行重新读取环境指纹，不能用 main 的 editable 或 `.so` 冒充。
3. A/A 已非逐位确定的路径，不得仅凭一次 PSNR 降低就 request changes；增加重复次数并报告区间。SVDQ、compile、autotune 等路径尤其如此。
4. 只有契约明确要求时才要求 bit-exact。跨 DTensor/原生 TP、不同归约顺序、量化或不同编译粒度可以存在合理数值差；必须分开“正确性回归”和“数值口径需说明”。

推荐记录表：

| run | SHA / backend / flags | seed | latency | PSNR/SSIM vs base A1 | notes |
|---|---|---|---|---|---|
| base A1 | | | | — | |
| base A2 | | | | A/A 噪声地板 | |
| head B1 | | | | 是否超过 A/A 地板 | |

## 3. 默认路径防回归清单

先区分验收对象：**契约/类型级改动**必须检查类型、dtype、placement、实际 kernel 和状态；**端到端生成改动**再结合 PSNR/SSIM、视觉与极端 case，二者不可互相替代。

### 3.1 配置与运行时类型

- 跑无新增 flag 的默认 CLI、Python API 和 YAML；同时覆盖受影响的单卡与多卡路径。
- 从 base 推导预期运行时对象，检查实际类型、dtype/device/placement、hook 和 backend，而非只比较图像。
- **原生 DTensor TP 示例**：若 base 和需求要求 `tp=2,tp_overlap=false` 保留 DTensor，则 PR 也应有 DTensor 权重和正确 placements，且不能静默换成新的 native wrapper。`tp_overlap=true` 才允许进入显式新路径。
- **量化 per-rank shard 示例**：某些旧路径本来就是 local tensor + `_cache_dit_tp_spec`，不能一概要求 DTensor；应核对该路径原有的 spec、state_dict 和 collective 语义。
- 对 `tp_overlap`、量化通信、fused kernel 等，额外记录 workspace/session、实际 kernel 或 spy 计数，证明不是 silent fallback。

### 3.2 行为与状态

- 默认 cache/offload/compile/quantize 组合不受影响；非法组合应给出明确、可读的 expected rejection。
- `enable → disable → enable`、多 denoiser、多组件和异常回滚后无残留 hook/runtime/session。
- 量化层数、skip/fallback 数和 cache `Cache Steps` 与语义一致；进度日志或 `Optimization` 标签只能当辅助证据。
- 公共 import、函数签名、旧 checkpoint/manifest 不得无说明失效。修改 manifest 时验证 **base 写出 → head 加载并 forward**，必要时也验证 **head 写出 → base 加载**；只验证 load 不报错不够。
- 多 transformer / 多 collector 场景检查全局 listener 去重、`ExitStack` 还原、每个 `(module, attr)` 只记录一次、回放只应用一次。
- 默认路径改动至少复跑相关 cache-stability / 既有回归子集；无法运行时必须列入语义相关的 `Not covered`。

### 3.3 数值与编译对照

- 同步与 overlap 若契约要求等价，使用 bitwise 或明确容差；跨后端比较不要一律要求 bit-exact。
- CUDA Graph 必须与**同一编译粒度**的 full-module compile 对照。不要拿 full-module + CUDA Graph 对比 regional repeated-block compile 后直接归因于 graph capture。
- 已知 `full_graph × cache`、`fp8 × compile` 等特殊语义要单独隔离，不能把既有交互问题直接算成当前 PR 回归。
- 使用 skimage 或 float64 的安全 PSNR/SSIM；禁止 uint8 直接相减造成回绕虚高。可统一 `"$ENV_PY" -m cache_dit.metrics ... --psnr-type skimage`，并保留原图/视频做视觉检查。

## 4. 测试层次与证据要求

### L0：静态与配置

- 完整 diff、调用链、注册/序列化顺序、merge-tree、公开 API 和旧默认分支。
- `pytest -q -rs` 的配置/计划/导入测试；expected rejection 单独列出。
- 用 `statusCheckRollup` 或 `gh pr checks` 记录 head 的 checks 数量与结果；没有 run 不能写“CI 已通过”。

### L1：CPU / Gloo / tiny

- 按变更区域选择现有测试，base 与 head 各跑自己树里的测试文件。
- 奇偶/尾部/空 shard、batch>1、bias/no-bias、dtype、CP×TP、量化布局和重复 enable/disable。
- 目标用例 skip 记为 `Not covered`，不得算 pass；环境失败必须复跑或标注，不得直接当代码缺陷。

### L2：真实模型

优先使用 PR 提到且本地存在的模型。模型不存在时，通用 feature 可从下表选择 1 个或多个替代，但必须在 review 的 `Not covered` 中写明“PR 指定模型未验证”；替代模型不能证明模型专项兼容。

| 模型目录（位于 `$HF_MODELS`） | 适用审查 | 建议起点 |
|---|---|---|
| `FLUX.1-dev` | 通用图像、cache、量化、compile、CP/TP | 1024²、28 步，1/2 卡 |
| `FLUX.2-klein-4B` | 通用轻量图像、融合/量化/并行 | 遵循注册默认采样，1/2 卡 |
| `FLUX.2-klein-9B`、`FLUX.2-klein-base-9B` | 较大模型显存、量化、并行 | 按 PR 配置选卡与 offload |
| `MiniMax-H3-Image` | H3-Image planner、TP-SP、PDD、AdaLN、overlap | 1024²、固定 6 步，TP2/CP×TP |
| `MiniMax-H3` | 视频/音频、大权重、H3 planner、TE-P | 448×768、124 帧，可降低去噪步数，TP2/TP4 |
| `Qwen-Image-2.1` | Qwen-Image-2.1 planner、文本编码器、量化/compile | 1024²、默认 40 步 |
| `Qwen-Image-2.1-Turbo` | 快速真实模型 A/B、普通 TP 与 overlap | 1024²、固定 8 步 |
| `Wan2.2-T2V-A14B-Diffusers` | 多 denoiser、视频、CP/cache | 按显存选 CP/TP 和安全帧数 |
| `flux-3-image-klein` | 该模型专项或同族回归 | 只在 PR 相关时选，不作为通用替代的首选 |

通用命令形态（模型与参数按上表替换）：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$WORK/head/src" \
  "$ENV_PY" -m cache_dit.generate "$HF_MODELS/FLUX.1-dev" --task T2I \
  --sampling-config 'height=1024,width=1024,steps=28,seed=123,generator_device=cpu' \
  --warmup 0 --repeat 1 --save-path "$WORK/outputs/head.png"
```

固定 prompt 和 seed；含 overlap 的多卡 CLI 优先 `--launcher local`，除非 PR 审查目标就是 Ray。输出只落 `$WORK/outputs/` 与 `$WORK/logs/`。

### L3：视觉、视频和性能

- 图像检查黑块、NaN、条带、拼接缝、色偏、结构漂移和幻影物体；不能只看 PSNR。
- 视频核对编码、分辨率、fps、帧数，抽查首/中/末帧与连续性；音频比较相对 L2/max abs，并检查音画同步。
- 性能只比较同机同配置稳态，区分加载、预热、denoise 和 E2E；记录卡位、对齐、cache 状态和 repeat/warmup。优先使用 `bench/` 官方入口，profile 配置与 bench 默认配置显式对齐；需要 kernel 归因时先 nsys，再用带 `regex:` 前缀的 ncu kernel filter。

## 5. 发布前的覆盖表

| 类别 | 必须明确记录 |
|---|---|
| Pass | 实际运行且通过的项目、数量和关键数值 |
| Fail / regression | 复现命令、日志、expected/actual、对应 finding |
| Expected rejection | 配置、错误类型和可读性 |
| Skip / Not covered | 用例、原因、是否接受风险；不得计入 pass |
| Environment failure | 与代码问题分开，复跑结果或阻塞原因 |

docs-only 不要求的 GPU、与 PR 语义无关的模型和路径属于“预期不覆盖”，不要写入会阻塞 `APPROVE` 的语义相关 `Not covered`。

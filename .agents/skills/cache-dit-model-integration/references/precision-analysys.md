# Diffusion 精度分析与跨进程确定性（precision-analysys）

本文件整合本地 `model-precision-analysis` skill 的内容，并作为 cache-dit 精度分析与验收的权威口径。
若本地存在 `/model-precision-analysis` skill（例如 `<workspace>/.agents/skills/model-precision-analysis/`），在做精度分析、
质量验收或跨进程确定性排查时**可以加载该 skill**；但加载后分析口径、流程与判定标准按**本文件**执行（它的
`scripts/diff_regions.py` 也可直接使用）。

适用范围：diffusion / DiT 模型的优化与验收——量化（fp8/int8/fp4/W4A4）、`torch.compile`、cache/步数缓存、CP/TP/并行、
融合算子、蒸馏/剪枝、模型移植/升级/新模型接入，以及试衣/换头/局部编辑等局部生成场景。与 `testing.md`（矩阵门禁、
阶段指标）和 `perf_matrix.md`（性能矩阵执行）配合使用：本文件负责**精确性判定、根因排查、确定性锁与精度视觉验收**。

## 1. 判定口径与三层验收

### 1.1 两种口径不要混用

- **逐位一致（bit-exact parity）**：比较原始像素 `mode + size + pixels` 的 SHA256，逐阶段同输入同 seed 比较；
  一致时 PSNR 记为 `inf`（`psnr_inf=true`）。不能把有损参考图或不同分辨率/裁剪框的图当逐位基准。
- **数值/视觉对齐（PSNR/SSIM/检测）**：用于和外部 golden、旧实现或跨机器参考做容差对比；PSNR 高不代表结构正确，
  也不代表逐位一致。

### 1.2 三层验收，缺一不可

只测 PSNR/SSIM 会误判，diffusion 验收必须同时覆盖三层：

1. **数值指标层**：PSNR/SSIM（可加 LPIPS、任务检测指标）；看分布与 A/A 波动，不只看单次均值。
2. **整体视觉语义层**：主体数量/身份/姿态/头身比例/肢体与手部/人脸五官/服装图案文字/背景/伪影/色调，
   自动检测器 + 人工目视复核。
3. **局部差异语义层**（固定工作流）：
   `diff 热力图 → 找到差异最大的区域 → crop golden 与 candidate 对应区域 → 视觉语义判读`。

先写死判定规则，再开始验收：

- **FAIL（阻断项，不看数值阈值）**：出现任一结构/语义级缺陷即 fail——多出/缺失主体、多出人形、头身或肢体错位、
  身份改变、五官崩坏、手部结构性错误、文字/logo 乱码、服装图案结构错乱、轮廓/拓扑错误、幻影物体、
  局部融合/抠图边界穿帮。
- **数值回归门槛**：不设跨任务通用绝对 PSNR/SSIM 阈值。
  - 若同配置 A/A 波动 > 0（重复运行不完全一致）：A/B 的指标退化必须**显著大于 A/A 噪声底**。
  - 若 A/A 为 0（同配置重复运行逐位一致）：不默认要求 A/B 也逐位相同，改用**任务声明的容差/回归基准**；
    未声明时，需满足「无阻断项 + 整体/局部视觉无可见缺陷 + 最差 case 差不高于不可辨高频损失且有界可归因」
    才可 PASS，并在报告中写明采用的容差口径。若任务要求逐位/容差一致，按 §14 执行。
- **CONDITIONAL PASS（条件接受）**：无阻断项，仅存在**可见但有界**的高频细节软化/纹理损失，且归因明确、
  影响范围可量化、任务方接受并写入报告；不能把局部结构错误降级为条件接受。
- **PASS**：无阻断项；整体与局部视觉无可见缺陷（或仅不可辨差异）；数值满足上述相对 A/A 或任务容差门槛。

## 2. Diffusion 比较有效性前置条件

比较前先排除随机性与口径差异，否则局部 diff 定位到的只是随机噪声或错误对照：

| 来源 | 典型症状 | 固定 / 检查方法 |
|---|---|---|
| generator 复用/共享 | 第二次起结果变化；同进程重复不一致 | 每次 pipeline 调用新建 generator；固定 seed；不要跨调用推进同一 generator |
| generator 设备 | 跨 GPU 架构/驱动输出不同 | 同型号卡比较；跨架构对比用 CPU generator（如 `generator_device="cpu"`）并重验 |
| 全局 RNG / 默认 seed | 并发请求互相污染；denoise 漂移 | 请求级 seed + 独立 generator；避免隐式默认 seed |
| 条件 latent / VAE 随机性 | VAE encode 条件 latent 或 decode 随机；默认 run-to-run 非确定 | 打开管线提供的请求级 generator 开关；确认 VAE decode 是否含采样；先单进程 repeat 2–3 次 |
| VAE dtype / `compile_vae` / tiling | VAE 段数值差；tiled decode 与整图 decode 不同 | 固定 VAE dtype、编译覆盖范围、tiling 配置；阶段 hash 定位 `cond`/`final` |
| 调度器 / sigmas / steps / shift | 同为「4 步」但 sigma 表不同 → 轨迹不同 | 固定并记录 sampler、steps、sigmas、shift、guidance；不同版本逐项核对 |
| LoRA/adapter | 数学等价但数值不同；融合顺序/载入 dtype 影响 | 固定 fuse 策略与顺序、adapter dtype；确认走 fuse 还是独立分支 |
| cache（步数缓存/prefix cache） | 命中/miss/残差阈值不同导致语义崩坏或漂移 | 固定 cache 配置、warmup/请求顺序；按 §16 G 节隔离状态 |
| 量化 × compile | 非线性语义崩坏（幻影物体/局部崩坏）与数值微漂不同类 | bf16 eager / fp8 eager / bf16+compile / fp8+compile 四象限分开归因 |
| attention 后端 / 跨 torch 版本 | 后端选择或 `bf16` uniform 位宽不同 | 固定后端与版本；跨版本比较固定初始噪声 |
| 预处理 / 编码 / 后处理 | RGBA 合成、resize/crop、JPEG 往返改变像素 | 固定实现与参数；RGBA 透明图约定白底合成；中间图用无损 PNG；裁剪框纳入指纹 |
| 环境与版本 | GPU 型号/架构、CUDA/cuDNN/cuBLAS/Triton/torch/driver、启动显存、CPU BLAS/线程、环境变量 | 固定版本、卡型与卡号；跨型号比较先剥离编码器；见 §9、§16 I 节 |

**比较阶段**：默认对 `final` 做局部 diff；若 `final` 经过贴回/换头/合成/后处理，必须同时对比贴回前的 `head`
（或对应中间阶段），避免合成过程掩盖或放大局部差异；需要阶段级定位时按 `raw / head / final / cond` 全阶段对照。

## 3. 为什么只测 PSNR/SSIM 会误判

- **局部坏区像素占比小**：领口、手指、五官、服装图案、文字/logo、拉链/纽扣/纹理只占少量像素，
  大面积平坦背景、肤色和低频区域主导 MSE 与 SSIM 窗口均值。典型如试衣场景：PSNR/SSIM 数值高，
  但局部细节（袖口/领口纹理、手指、图案文字、边缘）已经崩坏。
- **PSNR 对语义/结构缺陷不敏感**：多出人形、头身错位、物体拓扑崩坏不会显著拉低 PSNR；`status == 800`
  只代表流程跑通，不代表结果正确。模板案例中跨实例 PSNR 分布可到 20.6–36.6 dB，同时存在多出人形/头身错位等
  结构瑕疵；自动人物计数（YOLO `n_person == 1`）未检出，说明**自动项不覆盖头身错位，不能替代人工目视**。
- **SSIM 仍可能被大面积低频区拉高**：SSIM 局部窗口对轻微整体亮度/对比度变化敏感，但对细小高频纹理崩坏、
  局部语义替换不保证低分；高 SSIM 不能证明局部正确。
- **diffusion 是随机生成**：不同 seed/噪声/轨迹的两次输出本就不逐像素相等；不固定噪声就把 A/B 像素差
  当成优化损失或收益是误判。不同采样轨迹（蒸馏、跳步、换 sampler）不能用逐像素 golden 口径，只能用
  分布指标 + 整体/局部视觉语义评估。
- **量化/缓存类损失分型**：「保结构、损高频」与「结构/几何漂移」是两类问题；量化 × compile 还可能出现
  非线性语义崩坏。只报一个全局 PSNR 无法区分。
- **通用指标计算坑**：uint8 回绕假高 PSNR、相同图 `inf`、JPEG 金图不能做逐位基准、不同分辨率/crop 不可比，
  见 §16 K 节与 §14。

## 4. 标准验收流程

```
固定配置/输入/seed/噪声/步数/调度/分辨率/量化/compile/并行/后处理/编码
  → 可复现性自检（单进程 repeat 2–3 次；跨进程按 §9–§14）
  → 生成 golden 与 candidate 并落盘无损 PNG（记录配置、seed、阶段指纹）
  → 数值指标层（float PSNR/SSIM 分布；A/A 噪声基线；按需结构辅助指标）
  → 整体视觉语义层（contact sheet + 自动检测 + 人工检查清单）
  → 局部差异语义层（diff 热力图 → top-K 最大差异区域 → crop 对应区域 → 语义判读）
  → 判定（PASS / CONDITIONAL PASS / FAIL）+ 归因 + 性能对照（§15）+ 回写 skill
```

**最低覆盖要求**：每个待验收 case 至少跑一次 `pixel` mode diff 并对 top-1 区域做目视判读；
`topk` 默认 5，严重缺陷或需统计坏区时看全部区域。高频类任务（纹理/图案/文字/logo）或「整体看不出
明显差异但指标异常」时，必须启用 `detail` mode。多 case 任务逐 case 执行并汇总，不能只挑一个样本。

## 5. 数值指标层

- PSNR 必须在浮点中算 MSE（`peak=255` 或 `[0,1]` 等价），相同图显式记 `inf`/`psnr_inf`，禁止 uint8 相减溢出。
- 报告多 case/多 seed 的分布（`min/median/max`），不要只报单次或均值；PSNR/SSIM 的计算实现与口径保持一致。
- **A/A 基线（噪声底）**：用同一配置、同一输入、同一 seed 在同一环境重复运行 2–3 次，对两次输出两两跑
  本文件的指标/脚本，汇总差异分布；A/B 退化必须显著大于该噪声底，否则不能归因为优化损失/收益。
  若重复运行逐位一致（A/A=0，常见于确定性锁齐备）：按 §1.2 判定规则改用任务容差，不自动把「A/B 非逐位」
  判为失败。跨进程/跨实例波动需另按 §9–§14 验证。
- 优化属于「数学等价」类（量化、compile、kernel/融合算子、cache）时，优先固定 seed/噪声并保持同轨迹；
  若优化改变采样轨迹（蒸馏/跳步/换 sampler），改用多 seed 分布 + 整体/局部语义验收，不做逐像素 golden。
- 需要区分「保结构、损高频」时，可补三项同一口径的辅助分析（同一图像库与同一指标实现，切勿混用
  RGB 与灰度口径；脚本不内置，按任务实现）：
  1. **降采样恢复量**：对同一对图在 `1/2`、`1/4` 分辨率重算 SSIM，比较相对全分辨率的回升；回升很小说明
     不只是高频纹理损失，还有轮廓/结构软化。
  2. **梯度分区 SSIM**：在 golden 灰度图算 Sobel 梯度幅值，取 top 30%（经验值，可按任务分布调整并在
     报告中记录实际阈值）像素为纹理区、其余为平坦区，分别求 SSIM 均值；纹理区显著低于平坦区才支撑
     「损失集中在高频」。
  3. **边缘幅值相关**：golden 与 candidate 的 Sobel 梯度幅值图做 Pearson 相关；位置/姿态漂移会让相关性
     明显下降，用于区分「高频损失」与「几何漂移」。

## 6. 整体视觉语义层

- **人工目检**：同尺度并排 contact sheet（golden/candidate 成对，标注场景与 seed）；先远看整体构图与
  主体，再近看关键局部，禁止只看缩略图或只看单个指标。对全部 bad case 与抽样样本复核，记录坏样率。
- **检查清单**：
  - 主体：数量（人物数是否一致）、身份/人脸一致性、姿态与位置、头身比例、肢体/手指完整性；
  - 服装/物体：款式、颜色、材质、褶皱、图案/纹理、文字/logo、拉链/纽扣/边缘；
  - 场景：背景物体、遮挡关系、拓扑、透视、地面/接触阴影、重复/融合伪影；
  - 画面：全局色调/亮度/对比度、清晰度、噪声、网格/条带伪影、局部模糊。
- **自动化辅助**：人物/人脸检测计数、人脸/身体框几何关系、分割/边缘检查（例：YOLO `n_person==1`、
  缺脸、头/身体框错位）。自动项只做筛查，不覆盖头身错位、局部纹理与语义错误，结论必须结合人工目视。

## 7. 局部差异语义层（固定四步）

### 第 1 步：diff 热力图

- 逐像素差异：`d_pixel(x,y) = mean_c |G_c(x,y) - C_c(x,y)|`（浮点 `[0,1]`）；细节差异：灰度图轻度平滑后
  取梯度幅值绝对差 `d_detail = |grad(G) - grad(C)|`，用于补抓高频细节崩坏。
- 热力图按 `p99` 归一化并加下限保护（防止极小的差异被放大成满屏高亮），同时记录原始统计
  `mean/p50/p95/p99/max` 与 `norm_scale_floor_applied`；保存原始热力图、叠加 golden 的 overlay 与 raw 数值依据。
- 热力图只负责**定位**，不能单独判定缺陷严重度；颜色深浅不等于语义崩坏。

### 第 2 步：找到差异最大的区域

- 用 block（默认 64px）聚合差异能量，避免单像素孤立噪声；`pixel` mode 用 block 均值，`detail` mode 用
  block 内 top 5% 最大值的均值（top-mean）：既避免均值被非边缘像素稀释，也不会因为稀疏高频坏区
  覆盖不足块内 5% 像素而被 p95 归零漏检。
- 按得分排序并做 NMS（`--min-dist-blocks` 默认 2），取 top-K 个分离区域；bbox 按 `--pad` 扩展并保证
  `--min-size`，裁剪到图内；扩展后 bbox 相同的候选去重并继续向后补足（候选不足时区域数可少于 `--topk`）。
- 默认 `--block 64 --pad 16 --min-size 96` 适合约 512²–1024²；4K 等大图按比例放大，小图相应缩小。
- 每个区域报告：`bbox`、`block_score`、`energy_share = bbox 内 diff 和 / 有效区域 diff 总和`。
  **注意 bbox 经 pad/min-size 扩展后可能互相重叠，能量占比不可相加为 100%。**
- ROI/mask：试衣/换头等只有局部区域应变化时，用 `--roi x,y,w,h` 或 `--mask` 限制 diff 与区域搜索，
  避免背景/合成边界主导 top-K。可同时对比贴回前的 `head` 阶段补查合成前差异。

### 第 3 步：crop golden 与 candidate 对应区域

- 严格使用同一 bbox 裁剪两张图（不重采样、不分别自动裁剪）；边缘自动 clip；分别保存无损 PNG。
- ROI/mask 只限制差异统计与区域搜索；证据 crop 仍按图像边界裁剪，会保留 ROI 外上下文，判读时以 ROI 为参考。
- **RGBA 说明**：输入为 RGBA 时，差异计算与所有证据图（golden/candidate crop、montage、overlay、heatmap）
  均基于按 `--alpha-bg` 合成后的不透明 RGB（默认白底），不保留原始 alpha 像素；需比对 alpha 通道时另行导出。
- 同时保存热力图 crop 与**同尺度并排 montage**（左 golden / 右 candidate，带 ASCII 标签，保持原始像素）；
  另存 `regions_overlay_<mode>.png` 显示区域在原图上的位置。小区域在查看器中放大看，不改动证据像素。
- 证据命名：`r{rank}_{mode}_x{x0}_y{y0}_w{w}_h{h}_{golden|candidate|heatmap|montage}.png`，
  记录在 `summary.json`，报告附路径。

### 第 4 步：视觉语义分析

对每个 crop 做 golden vs candidate 并排判读，并归类：

| 分级 | 判据（示例） | 处理 |
|---|---|---|
| 无可见差异 / 不可辨高频损失 | 并排看不出结构、文字、纹理变化，仅数值噪声 | 可 PASS（按数值门槛） |
| 可见高频软化/纹理损失 | 纹理/锐度变软、细节略糊，但结构、文字、图案位置正确、范围有界 | 可 CONDITIONAL PASS（记录范围与归因） |
| 局部结构错误 | 领口/边缘轮廓变形、手指结构错误、图案/文字乱码、局部颜色/材质漂移、局部伪影 | FAIL（阻断项） |
| 语义级崩坏 | 幻影物体、主体缺失/重复、多出人形、头身错位、身份改变、背景拓扑错误 | FAIL（阻断项） |

- 判读维度：身份/五官、手部/手指、轮廓与边缘、服装纹理/图案/文字/logo、材质与光影、背景物体、
  局部融合/遮挡关系；动作/姿态是否与 golden 语义一致。
- 试衣/换头专项：人物数 = 1、头身对齐、身份保持、服装款式/图案/文字/领口袖口、肤色/光影、背景与
  合成边界；任一项结构性错误直接 FAIL，即使全局 PSNR/SSIM 很高。
- 记录：每个区域的分级、理由、crop 路径与 bbox；若热力图高但 crop 看不出问题，标为「疑似噪声/仅数值差」，
  不升级为阻断项；若 crop 明显坏但热力图不突出，记录为「指标漏检」，反馈到验收标准。

### 常见误判与反例

- 对错 seed/噪声/不同轨迹做逐像素 diff → 定位到随机噪声，不是优化缺陷；先固定噪声或改用分布评估。
- 只看 `diff` 热力图不看 crop → 把正常重新采样/细微色差当结构崩坏，或把贴图处微小变化当无问题。
- 对比不同分辨率/不同 crop 框/不同后处理的图 → 整图偏移；先固定输入、裁剪框、分辨率与后处理。
- 在 diff 前先 resize/压缩（JPEG）→ 平滑掉真实高频差异或引入压缩伪影；证据图用无损 PNG。
- RGBA 透明图直接 `convert("RGB")` 丢掉 alpha → 透明区域颜色不可比；按 `--alpha-bg`（默认白底）合成，
  与管线预处理口径保持一致（见 §16 第 5 条）。
- 只报单次/单 seed 或只报均值 → 被随机性/离群样本骗；报告分布、最差 case 与 A/A 基线。
- 只对 `final` 做 diff 而 `final` 含贴回/合成/后处理 → 合成后局部差异被掩盖或放大；补对比贴回前阶段。
- 把 `detail` 热力图高直接判 fail → detail 仅用于定位高频可疑区，必须回到 crop 做语义判读。
- 自动检测器全绿就通过 → 人物计数不覆盖头身错位/局部纹理；必须人工目视 + 局部 diff。
- 量化 × compile 的语义崩坏与数值微漂混在一起归因 → 四象限分开验收，避免误判根因。

## 8. 辅助脚本 `diff_regions.py` 契约

本地 `/model-precision-analysis` skill 自带 `scripts/diff_regions.py`（仅依赖 `numpy` + `Pillow`；只计算 PSNR 与差异统计，
**不计算 SSIM**，SSIM 需自行用同一图像库/口径计算并在报告中注明）。在工作区根目录（cache-dit 的上一级目录）运行（仅在本地存在 `/model-precision-analysis` skill 时）：

```bash
conda activate cdit  # 本工作区环境；也可用项目约定的 Python 环境
MODEL_PRECISION_SKILL_DIR=<workspace>/.agents/skills/model-precision-analysis
python "$MODEL_PRECISION_SKILL_DIR/scripts/diff_regions.py" \
  --golden .tmp/<task>/golden.png \
  --candidate .tmp/<task>/candidate.png \
  --out .tmp/<task>/diff \
  --modes pixel,detail --topk 5 --block 64 --pad 16 --min-size 96
```

选项：`--topk`、`--block`、`--pad`、`--min-size`、`--min-dist-blocks`、`--norm-percentile`、
`--modes pixel,detail`、`--alpha-bg white|black|drop`（默认 white）、`--roi x,y,w,h`、
`--mask <png>`（RGBA 用 alpha>127，L 用 >127，RGB 用任一通道 >127；建议白/黑 L 图或 alpha，彩色块可用）、
`--detail-blur`（默认 1，detail 计算前 3×3 二项平滑遍数，0 关闭）。仅接受 8-bit `L/RGB/RGBA`，
遇到 16-bit/调色板直接报错退出；尺寸不一致、ROI/mask 无交集也报错退出。

输出（相对 `--out`）：

- `summary.json`：`schema_version`、`args`、`image_size`、`valid_pixels`、`roi_effective`、
  `psnr_db`/`psnr_inf`（全图）、`roi_psnr_db`/`roi_psnr_inf`（ROI/mask 内，无 ROI/mask 时等于全图）、
  各 mode 的 `stats`（`mean/p50/p95/p99/max`）、`norm_percentile_value`/`norm_scale`/`norm_scale_floor_applied`、
  `regions[]`（`rank`、`bbox`、`block_score`、`energy_share`、`files`）、以及 `heatmap`/`overlay`/
  `regions_overlay` 相对路径。`norm_scale_floor_applied=true` 表示 p99 低于 `1e-3`（约 0.26 灰阶 /255），
  热力图整体偏暗属预期，请以原始 `stats` 为准。
- `heatmap_<mode>.png`、`overlay_<mode>.png`（golden 与热力图叠加）、`regions_overlay_<mode>.png`
  （原图 + 区域框与编号）。
- `regions/r{k}_{mode}_x..._y..._w..._h..._{golden,candidate,heatmap,montage}.png`；
  相同图（`psnr_inf=true`、diff 全 0）时不输出区域 crop，不因归一化除零崩溃。

若本地没有该 skill，可按 §7 的四步与本节契约自行实现同等脚本/检查，结果口径不变。

## 9. 跨进程确定性锁定（A/B 分类）

### 先分清两类来源（关键）

排查和选锁前，先确认一个漂移是**不依赖 `torch.compile` 也会发生**，还是**只在 compile/inductor 路径出现**。
两者会叠加，但责任归属和排查手段不同：compile 选项不能替你锁 eager/运行时来源，cuBLAS/cuDNN 锁也不会自动
关闭 inductor 的调优选择。

- **A 类：不依赖 compile（eager / runtime / 模型与数据）**——关闭 `torch.compile` 也会影响跨进程一致性，
  通常是算子库/框架的运行时选择、随机状态、并行通信、预处理或硬件环境造成。
- **B 类：torch.compile / inductor 专属**——只有图被编译时才会出现的代码生成、kernel/后端调优与编译状态问题。
- **开启 compile 时，A 类仍然存在**：编译图内部依然会调用 cuBLAS GEMM、cuDNN conv、自定义 Triton/CUDA kernel，
  也仍依赖 RNG/通信/预处理/硬件环境；B 类是在 A 之上额外增加的确定性闸门。

### A 类：不依赖 compile 也会影响的跨进程确定性

| 来源 | 何时生效/影响对象 | 固定方法 | 注意与证据 |
|---|---|---|---|
| cuBLAS workspace | 所有 cuBLAS GEMM（eager 的 bf16/fp8 线性层、`torch.matmul`、`torch._scaled_mm`；编译图内同样调用） | 环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8` | **不是 compile 专属**。必须在 cuBLAS handle 创建前（首个 matmul 前）设置；cuBLAS 依据启动时可见显存决定 workspace/算法。eager 同样可能漂，只是模板案例的那次配置里 bf16/fp8 eager 恰好逐位一致，不能据此认为 eager 永远安全 |
| cuDNN conv | VAE encoder/decoder 卷积、其它 conv 层（`compile_vae=False` 时完全是 eager 路径） | `torch.backends.cudnn.deterministic = True` 且 `benchmark=False` | **不是 compile 专属**。模板案例中只锁 cudnn 就使 `condition_latents`（VAE encode 输出）跨进程一致，说明 VAE 段属于 eager 运行时来源；编译 VAE 只是把这段搬进 inductor 覆盖范围，不改变 conv 算法仍需 cuDNN deterministic |
| 自定义 Triton autotune（不经 inductor） | `@triton.autotune` 的 `num_warps`（含 RMSNorm 等自定义 kernel）、opaque CUDA/Triton 算子 | import 模块前固定候选（如固定 `num_warps` 的 env 开关）；或改用固定 config 的自定义 CUDA 算子 | **不是 compile 专属**；`torch.use_deterministic_algorithms` 与 compile options 都看不到它，进程各自落在固定但彼此不同的状态 |
| 运行时非确定性 op | eager 执行的 atomic/无序归约、scatter/index 等非确定性实现 | `torch.use_deterministic_algorithms(True, warn_only=True)`（仅必要时局部收窄；注意性能代价） | 这是运行时开关；若只用 compile options 则**不覆盖** eager 段；不要把它当作纯编译选项 |
| 并行/分布式/通信 | CP/Ulysses、TP、ring/P2P、NCCL 归约顺序、通信量化 all-to-all 的 scale/归约、分片边界/顺序 | 固定并行配置、rank↔卡映射、拓扑与通信量化配置；通信 kernel 内部避免非确定/原子归约 | 与是否 compile 无关；不同并行度/设备拓扑本就不保证逐位一致 |
| 随机数/请求状态/缓存历史 | generator 复用、全局 RNG、条件 VAE latent 采样、seed 默认值、step/prefix/prompt cache 状态、请求顺序、动态 shape 历史 | 每次请求新建 generator、固定 seed、显式关闭/固定缓存与请求历史；对照实验用全新进程 | 与 compile 无关；同进程重复一致不代表跨进程一致；这些 diffusion 特有随机源的前置校验见 §2 |
| 预处理/编解码/前后处理 | PIL/cv2/EXIF/RGBA→RGB、resize/crop/取整、阈值附近检测框抖动、PNG/JPEG/中间图编码、CPU/GPU 后处理实现 | 固定实现、参数、输入与 stage 间编码（默认 PNG 无损）；裁剪框本身纳入指纹 | 与 compile 无关；上游 crop bbox 变化会放大到整图 |
| 硬件/版本/环境 | GPU 型号/架构、CUDA/cuDNN/cuBLAS/Triton/torch/driver/镜像、启动显存占用、CPU BLAS/线程数、环境变量泄漏、温度/频率 | 固定版本、卡型与卡号、线程/环境；跨型号比较先剥离编码器 | 与 compile 无关；例如 sm80 vs sm120、bf16 uniform 位宽跨 torch 版本差异 |

### B 类：torch.compile / inductor 专属的跨进程确定性

| 来源 | 何时出现 | 固定方法 | 注意 |
|---|---|---|---|
| inductor 自动调优/reduction config 选择 | 仅编译图；Triton config 搜索、reduction 的 coordesc/RBLOCK/num_warps 调优、`max_autotune` 等 | `torch.compile(..., options={"deterministic": True})`；或排查时用 `torch.use_deterministic_algorithms(True)`（会连带影响 codegen） | compile 关闭时不存在；`deterministic=True` 让 inductor 跳过计时选核、改用确定性选择/过滤 |
| GEMM 后端/模板选择（`select_algorithm`） | 仅编译图；按计时挑 backend/模板 | 同上，`deterministic=True` 触发 `pick_deterministic_choice` | opaque `torch._scaled_mm` 包装器等组合可能临时打开 `max_autotune_gemm`；单独关它不等于锁 inductor |
| compile mode / inductor 配置 / fusion / graph 结构 | 仅编译图；`mode`、`coordinate_descent_tuning`、`max_fusion_size`、epilogue/prologue fusion、graph breaks、dynamic shape guard、请求历史触发重编译/部分 eager fallback | 固定 `mode`/配置与请求 shape 历史；必要时用 `compile options deterministic=True` + 固定 `dynamic` | 配置与 shape 历史变化会改变生成代码/数值；compile 关闭时这些配置项根本不参与 |
| compile cache（FX graph / autotune cache） | 仅 compile 路径；共享/不共享 `TORCHINDUCTOR_CACHE_DIR`、`autotune_local_cache`、`fx_graph_cache`、best_config 新旧 | 确定性不依赖 cache；若要复用以编译耗时为目标，需处理冷启并发/无单一写者（见 §12） | 只开 cache 不开确定性锁仍会 DIFF；不同确定性配置的 cache key 也不同 |
| CUDA graphs / 动态捕获状态（若开启） | 仅编译图捕获/重放路径；capture/replay 与动态 shape 交互 | 固定 shape/请求历史；必要时关闭 cudagraphs 或固定 guard | capture/replay 状态是编译路径特有；缺同步/竞态仍属于运行时问题 |
| 编译覆盖边界 | 只有被 `torch.compile` 覆盖的模块/子图受 compile options 控制 | 明确 DiT、VAE（`compile_vae`）、text encoder/VLM 各自是否编译；未编译部分继续按 A 类处理 | 例：`compile_vae=False` 时 VAE conv 必须靠 cuDNN deterministic；不要以为设了 compile options 就覆盖 VAE/预处理 |

### 如何判断漂移属于哪一类（决策树）

1. **先固定输入与 seed，分别在关闭 compile 的两个独立进程中对比**（至少覆盖 raw/cond/DiT/VAE 各阶段）：
   - **关闭 compile 仍 DIFF** → 问题在 A 类。逐项排查 `CUBLAS_WORKSPACE_CONFIG`、cuDNN deterministic/benchmark、
     自定义 Triton/CUDA autotune、RNG/generator/cache 状态、并行/NCCL、预处理/编解码、硬件环境；不要先怪 inductor。
   - **关闭 compile 逐位一致，开启 compile 才 DIFF** → 首要嫌疑在 B 类（inductor 调优/后端选择/图与缓存/compile
     覆盖范围内 kernel 选择）；先加 `torch.compile(..., options={"deterministic": True})` 并核对 worker 真实生效值。
2. **开启 compile 加 `deterministic=True` 后仍 DIFF** → 检查 A 类锁是否也在 worker 内生效（编译图仍走 cuBLAS/cuDNN/
   自定义 kernel），并检查是否仍有未编译的 eager 段或 compile 配置/请求历史变化。
3. **不要互相替代**：`options={"deterministic": True}` 只锁 inductor 生成代码的确定性，不会设置
   `CUBLAS_WORKSPACE_CONFIG`/cuDNN deterministic，也不覆盖 eager 预处理或自定义 Triton autotune。
   cuBLAS/cuDNN 锁也不会让 inductor 在候选 kernel 中做出确定选择。
4. **用四象限隔离**：bf16 eager / fp8 eager / bf16+compile / fp8+compile，每次只加一道锁；记录每个象限的
   worker 内真实 flags 与最早分歧阶段，不要用单一总 PSNR 判断。

## 10. 推荐生产组合、代码与模板案例

### 10.1 推荐组合（实测参考，不是跨硬件通用默认）

`CUBLAS_WORKSPACE_CONFIG=:4096:8` + `cudnn.deterministic=True`（`benchmark=False`）+
`torch.compile(..., options={"deterministic": True})`，同时保持
`torch.use_deterministic_algorithms(False)` 与 `torch.utils.deterministic.fill_uninitialized_memory=False`。
后两项关掉的是全局 eager 确定性开关带来的回退开销，不是取消确定性来源：A 类的 cuBLAS/cuDNN 锁仍然保留，
B 类的 inductor 确定性由编译选项单独钉住。
若同时传 `mode` 与 `options`，需先用 `torch._inductor.list_mode_options(mode)` 展开 mode 再合并 options
（`torch.compile` 禁止二者并存），并强制 `options["deterministic"] = True`。

以上组合与模板案例数字来自 **NVIDIA RTX PRO 5000（sm120）× Qwen-Image-2.1 两阶段链**（2 卡 CP2 + fp8 per-row +
compile + FP6 通信）的实测结论。**不同 GPU 架构/型号、模型结构、并行与量化配置、torch/CUDA/cuDNN/inductor 版本下，
确定性闸门和性能收益可能不同；该组合仅作参考，不是跨硬件/跨模型的通用默认。** 换环境时应按 A/B 分类重新做
单变量对照与独立进程验证，只需把上述组合当作排查起点。

### 10.2 `torch.compile(..., options={"deterministic": True})` 用法

```python
import os
import torch

# 1) A 类：必须在第一个 CUDA/matmul 之前设置；worker 进程内也要设（driver 设了到不了 actor）
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# 2) A 类：锁住 cuDNN conv；显式关闭全局 eager 确定性回退（否则有 +6% 级性能代价）
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(False)
torch.utils.deterministic.fill_uninitialized_memory = False

# 3a) B 类：只传 options（最简），只对编译图生效
compiled = torch.compile(model, dynamic=dynamic, options={"deterministic": True})

# 3b) 若还想保留某个 mode：torch.compile 不允许 mode 与 options 并存，
#     必须先把 mode 展开为 options，再把 deterministic 钉成 True
mode = "default"  # default 展开为 {}；其它 mode 用 list_mode_options 取默认项
options = {**torch._inductor.list_mode_options(mode), **extra_options}
options["deterministic"] = True
compiled = torch.compile(model, dynamic=dynamic, options=options)
```

使用约束：
- 必须在**首次 forward / 首次 codegen 之前**应用；生成代码后再改不会回溯生效，应显式报错而不是静默忽略。
- `options={"deterministic": True}` 只保证 inductor 编译图内的确定性；若某个未编译的 eager 段仍漂，
  只对该段收窄 `torch.use_deterministic_algorithms` 或替换纯函数实现，不要全局打开（会带回 eager 回退性能损失）。
- 验收要两个独立进程、各自全新 `TORCHINDUCTOR_CACHE_DIR`、无外部锁 env，比较 `raw/head/final/cond` 的
  像素 SHA256（不能只看 DiT 或 PSNR），并做稳态性能对照（见 §15）。模板案例最终为
  **逐位一致且稳态 2.689s / 2.678s（基线 ~2.70s）**；全局 `use_deterministic_algorithms(True)` 为
  2.897s / 2.863s（+6%），因此不采用。

### 10.3 模板案例（脱敏，附 A/B 归类）

- 配置：两阶段扩散链（试衣 4 步 + 换头 2 步；2 卡 Ulysses CP2 + fp8 per-row 量化 + torch.compile + 通信量化
  bits=6；`compile_vae=False`）。
- 现象：同一实例内重复调用像素 SHA256 一致，但**两个独立实例同 seed 输出不同**（跨实例 PSNR 26–34 dB），
  个别实例出现多出人形 / 头身错位等结构级瑕疵。
- 排除法结论：
  - 预处理/条件图（检测器 + 分割/解析器）跨进程**逐位相同** → 预处理不是源（A 类排除）。
  - **该配置下** bf16 eager、fp8 eager 跨进程**逐位一致** → fp8 不是源；该次观测中 A 类没有显现，但不能推广为
    eager 永远无漂移（cuBLAS workspace/cuDNN/custom Triton/RNG/并行在其它负载/模型仍可能成为 A 类源）。
  - 把 `max_autotune_gemm` 设 `False` **无用**：它本来就是 `False`，且某些编译包装器只在
    `compile + cuda_graph + torchao fp8_per_row` 同时启用时才临时打开它。
  - 只开 compile cache（共享 `TORCHINDUCTOR_CACHE_DIR` + `autotune_local_cache=True`）或只开
    `CUBLAS_WORKSPACE_CONFIG`：**全 DIFF**（前者是 B 类缓存，后者只补了 A 类 workspace 一道）。
- 最终定位（同一 case，两独立进程）：
  - 只加 `cudnn.deterministic=True`：`condition_latents` SAME，但 `step0_noise_pred` 起 DIFF。
    → `condition_latents` 属于 **A 类（未编译 VAE encode 的 cuDNN conv）**；`step0_noise_pred` 仍受 **B 类 compile** 影响。
  - 只加 `use_deterministic_algorithms(True)`：`condition_latents` 已 DIFF（VAE encode conv 没锁），DiT 部分则被锁。
    → 全局运行时开关不替代 cuDNN deterministic（A 类未补齐），同时它也会影响 inductor codegen（与 B 类交叠）。
  - 两者都加（+ `CUBLAS_WORKSPACE_CONFIG=:4096:8`）：`raw / head / final / cond` **全部 SAME（逐位一致，PSNR inf）**，
    但这是性能有回退的版本（全局 `use_deterministic_algorithms(True)` 的 eager 回退）。
  - **最终生产方案（逐位一致且性能持平）**：A 类用 `CUBLAS_WORKSPACE_CONFIG=:4096:8` +
    `cudnn.deterministic=True`（`benchmark=False`）；B 类用 `torch.compile(..., options={"deterministic": True})`；
    同时 `use_deterministic_algorithms(False)` + `fill_uninitialized_memory=False`（关闭全局 eager 回退）。
    三个 bad case 在两个独立进程、各自全新 `TORCHINDUCTOR_CACHE_DIR`、无外部锁 env 下：
    `raw / head / final / cond` SHA256 全部跨进程一致，status 800。
  - **性能结果（repeat≥5，同机同会话）**：稳态中位数 case1 **2.689s**、case2 **2.678s**
    （denoise ~0.99–1.01s、headswap ~0.345s），与无锁基线（~2.70s）持平；全局
    `use_deterministic_algorithms(True)` 版本为 2.897/2.863s（+6%）。
    回退来自 eager 回退而非 reduction 本身：profiler 看到大量未初始化内存填充 kernel 与
    `F.interpolate(mode="bilinear")` 的慢速分解（segformer 类小模型 ~25ms→34ms）；
    仅用 inductor 确定性选项没有这些 eager 代价。
  - 另试过融合算子库自带的融合算子（全 block 替换）：稳态仍 ~2.86s，**不能**追回上述回退。
  - **compile cache 不是必需**：不开 compile cache（进程独立临时 `TORCHINDUCTOR_CACHE_DIR`、`autotune_local_cache=False`）时，
    确定性锁开齐就已经逐位一致；反之只开 cache 不开锁仍 DIFF。compile cache 属 B 类，eager-only 场景不涉及。
  - **20 实例有/无确定性锁对照（2026-12-17，同配置；两组各 20 个独立进程 + 各自全新 `TORCHINDUCTOR_CACHE_DIR`，
    2 实例并发）**：
    - 有锁组：20/20 跨实例 `raw/head/final/cond` SHA256 全部一致（各自 distinct=1）、crop bbox 一致、status 800；
      单进程 277–289s。
    - 无锁组：`raw/head/final` 均 20/20 个互不相同（distinct=20），`cond` 仍一致（distinct=1），crop bbox distinct
      分别为 12/18/20；相对有锁参考的 final PSNR（min/median/max，dB）：
      case0 **29.10 / 30.30 / 36.64**、case1 **30.38 / 31.39 / 34.09**、case2 **20.62 / 21.35 / 24.02**；
      单进程 624–865s（无确定性选项时编译更慢）。
    - 自动人物计数检查（COCO YOLO `n_person == 1`）两组 20/20 均未检出多/少人形；自动项不覆盖头身错位，
      不能替代人工目视与几何检查。
- 落地模式（供参考）：
  - 在 worker 基类新增**构造期默认执行**的确定性锁定方法（设置 env、cudnn 开关、显式关闭 eager 确定性回退，
    并用 `list_mode_options(mode)` 把 `mode` 展开为 `options` 后强制 `deterministic=True`，把 worker 内生效值写日志）；
  - 在 engine 初始化参数提供开关（默认开启）并透传给 worker；需要关闭时必须显式配置，不要用隐藏环境变量静默旁路；
  - 提供 worker 侧 RPC（如 `set_determinism(reduced_precision, deterministic_algorithms, cudnn_deterministic)`）
    用于排查/对照，返回**该进程内真实生效值**；
  - 提供按阶段 hash 插桩的 worker 侧 RPC（在 Python 外层函数包裹，如 rollout；见 §14）；
  - 跨进程编译缓存做成 engine 级可选接口（`set_compile_cache_dir(dir)`），默认不开也能保证确定性；
  - 不保留诊断用的环境变量旁路（如跳过锁的 bench 开关）在生产代码里，验证完即清理；否则容易忘删成静默分支。

## 11. 为什么锁必须写在 worker 进程里（Ray）

- **Ray actor 是独立进程**。在 driver 里设 `torch.backends.cudnn.deterministic`、
  `torch.use_deterministic_algorithms(...)`、`torch.backends.cuda.matmul.*` **只改 driver 自己的进程，没有任何效果**；
  曾因此得出「关 bf16 归约 / 确定性开关无效」的错误结论。A/B 两类锁都必须在 worker 内生效。
- **env 会被继承**：`CUBLAS_WORKSPACE_CONFIG` 若在 `ray.init` 前导出，worker 能继承；但为了不依赖部署方，
  最好在 worker 构造路径里设置（在第一个 matmul 之前即可）。
- 因此排查必须：
  1. 用 RPC 在 worker 内设置（或构造期默认设置）；
  2. 让 worker **返回进程内实际生效值**并落日志（别用 driver 读到的 `torch._inductor.config` 当证据）；
  3. 确认它**早于首次 forward / 首次 codegen**：`use_deterministic_algorithms` 和编译选项
     `options={"deterministic": True}` 都会影响 inductor codegen（`codegen/triton.py` 的
     `are_deterministic_algorithms_enabled`、`triton_heuristics.py` 的 reduction config 过滤、
     禁用 reduction coordesc/RBLOCK/num_warps 调优、`select_algorithm.py` 用 `pick_deterministic_choice`），
     生成代码之后改开关**不可回溯**，必须显式报错而不是静默忽略。
- 不要用「首次调用成功」标记当「已编译/已前向」的判据（它可能只在 `status==800` 才置位）；应在 `generate()` 入口
  置 `_compiled_once`，或结合 `torch._dynamo.utils.counters` 判断。
- **不要把只服务单一变体的辅助方法放进共享 worker 基类**：例如只对某个特定 pipeline 有效的 hook/trace 方法，
  应放在对应 worker 子类；共享基类只保留真正通用的确定性锁与通用生命周期方法。
- 控制组/实验组若通过跳过 worker 锁来实现，注意 `torch._inductor` 的 `numeric_utils` 导入会把
  `CUBLAS_WORKSPACE_CONFIG` 自动写成 `:4096:8`；对照实验需在 generate / 首帧前显式清理 env 才能真正得到
  「无 workspace 锁」组，并回读 worker 真实 flags 确认。这是 compile/inductor 导入带来的“隐式 A 类 env”，
  不能当作无锁。

## 12. compile cache 的作用与局限（B 类）

- **它解决什么**：一些编译加速库默认把 `autotune_local_cache=False`（torch 默认是 `True`）。于是每个进程都会
  重新计时 Triton config 搜索、各自选赢家。打开 `autotune_local_cache=True` + 共享 `TORCHINDUCTOR_CACHE_DIR`
  （连同 `fx_graph_cache`）可让后一个进程复用已编译 kernel 与 autotune 结果（实测编译耗时 ~629s → ~238s）。
- **它不能保证什么**：
  - 不是确定性开关：只共享 cache 而确定性锁没开，跨进程仍 DIFF（除非所有潜在分歧源都被缓存覆盖）。
  - **冷启并发没有单一写者**：N 个实例同时启动、各自 miss、各自计时选核、各自写回，这一波仍两两不同；
    真要用共享缓存做跨实例确定性，必须离线预热成镜像只读层，或明确接受「warm 之后才收敛」。
  - 不覆盖 cuDNN conv、cuBLAS workspace 选择、`select_algorithm` 的 GEMM 后端计时、脱离 inductor 的自定义 Triton autotune。
  - 不同配置（确定性开关不同）的 FX graph cache key 不同，不能互相复用；按配置 hash 分子目录只提供隔离，不提供正确性。
- 只要确定性锁开齐，compile cache **可以不开**；打开它是为了编译耗时与跨实例复用。关闭 compile 的 eager 运行
  不会使用该缓存，也不能靠它修复 A 类 drift。

## 13. `use_deterministic_algorithms` 与 reduction 机制 / 性能代价

- **B 类机制**：`torch.use_deterministic_algorithms(True)` 除了运行时 op，还做两件事——把 `inductor_config.deterministic`
  置 True，并在 codegen 时把 `torch.are_deterministic_algorithms_enabled()` 写进 `inductor_meta`。之后 inductor 的
  Triton 启发式对 **reduction 类 kernel**（LayerNorm/RMSNorm、softmax、amax/sum 归约等编译成的 triton_red 内核）
  做三件保守化的事：
  - `triton_heuristics.py` 的 reduction config 过滤（`deterministic` / `force_filter_reduction_configs` /
    `are_deterministic_algorithms_enabled` 任一为真就启用）；
  - `_should_coordesc_tune` 对 `REDUCTION` / `PERSISTENT_REDUCTION` / `SPLIT_SCAN` 直接返回 False，即**禁用 reduction
    的 coordinate-descent、RBLOCK、num_warps 计时调优**；
  - `select_algorithm.py` 用 `pick_deterministic_choice` 代替按计时挑候选。
- **推论**：在 compile 路径上，这个开关与 reduction 强相关。它用「不按计时挑 reduction config」换跨进程确定性，所以常见形态是
  **首次编译明显变快、Triton 缓存变小，但稳态 DiT 前向略变慢**（挑到的 reduction config 不是调优过的最优解）。
  看到「编译快很多 + 稳态慢几个百分点」不要先怀疑硬件/显卡温度，先看是不是这个机制。
- **本次实测（模板案例，2 卡 CP2 + fp8 + compile；同会话、同 seed、repeat≥5）**：
  - 首次编译：基线 ~695s → 锁定后 ~240s；Triton 缓存体积从 559MB 降到 60MB（少了 tuning 产物）。
  - 稳态 e2e：case1 2.700s → 2.868s（+6.2%），case2 2.694s → 2.857s（+6.0%）。
  - 分段：denoise（4 步 DiT）1.008s → 1.112s（+10.3%），headswap（2 步）0.354s → 0.393s（+11%）；
    tryon 阶段扣除 denoise 后的部分（VAE/预处理）没有回退（略快）。回退集中在**编译后的 DiT 前向**，
    与「reduction 调优被禁用」一致。
  - 在全局开关组合下，只加 `cudnn.deterministic` 或只加 `use_deterministic_algorithms` 都不能逐位一致，两者都加才收敛；
    最终改用 compile options deterministic=True 后同样收敛且无性能回退。
- **如果性能必须追平**：最终验证过的做法不是全局开 `use_deterministic_algorithms(True)`，而是：
  1. B 类用 `torch.compile(..., options={"deterministic": True})` 单独钉住 inductor 的确定性
     （同时显式 `use_deterministic_algorithms(False)`、`fill_uninitialized_memory=False`）；
  2. A 类保留 `cudnn.deterministic=True` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`；
  3. 两个独立进程、独立编译缓存验证所有阶段 SHA256 逐位一致（不能只验 DiT，也要带上 VAE/条件段）；
  4. 用 repeat≥5 稳态 e2e + 分段耗时对比无锁基线。
  模板案例按此方案从 +6% 回退恢复到与无锁基线持平（2.689/2.678s vs ~2.70s），且保持逐位一致。
  注意：`use_deterministic_algorithms(True)` 的 reduction 保守化也会拖慢编译后 DiT，但本案实测更大头
  来自 eager 回退（fill 未初始化内存 + 慢速 bilinear 分解）；不要只按「reduction 被禁用」解释全部回退。
  如果某些未编译的 eager 段仍然漂，再仅对该段收窄 `use_deterministic_algorithms`/纯函数替换，并重新做跨进程逐位验证。
- 注意区分：`torch.are_deterministic_algorithms_enabled()`（运行时 + codegen metadata）与
  `torch._inductor.config.deterministic` 都参与过滤，但**不等价**；调用 `use_deterministic_algorithms(False)` 会把
  `inductor_config.deterministic` 一并置 False（可能顺带改了别的优化，做 A/B 时别把它当纯运行时开关）。

## 14. 精度对齐排查流程与独立进程验收协议

### 14.1 标准排查流程（照这个顺序做）

1. **先单进程重复**：同一进程同 seed 连跑 2–3 次，输出 SHA256 是否一致？不一致先查 pipeline 自身
   （RNG / generator / VAE 随机 / JPEG 往返），不要先怪编译。
2. **固定输入与 seed，开两个独立进程**：本机一进程一/两卡。保存每阶段中间图与像素 SHA256（raw/head/final/cond），
   比较时先看**最早分歧阶段**：预处理条件图 → VAE encode 的 condition_latents → DiT 各 step 输出 → VAE decode → 贴回/保存。
3. **逐阶段插桩**：必须包在 Python 外层（如 rollout 函数）；**别指望 compiled 模块内部 forward hook**
   （compile 下可能只 fire 一次或不触发）。插桩必须通过 RPC 在 worker 内安装（driver 的 monkeypatch 到不了 actor 进程）。
   插桩只读记录，避免改变 RNG/时序/显存布局。
4. **逐项开关单变量 A/B**（每项两次独立进程）：锁开关清单、推荐组合与 `torch.compile` 用法见 §9–§10。
   每加一项记录是否收敛；若单项都不收敛，可能是多个源叠加——模板案例在全局开关组合下
   `cudnn.deterministic` 与 `use_deterministic_algorithms` 两源叠加，缺一个都 DIFF；最终用 inductor
   编译选项 `deterministic=True` 替代全局 eager 开关仍逐位一致。同时记录 worker 内真实生效 flags。
5. **确认「逐位一致」口径**：比较 `mode + size + 像素 bytes` 的 SHA256（一致时 PSNR 为 inf，不要用 uint8 回绕的 PSNR 伪指标）；
   同 seed 跨进程是 A/A，再看相对基线/源实现的 A/B 是否显著大于 A/A。逐位一致校验时要覆盖全部阶段
   （raw / head / final / cond），不能只看 DiT 或只看最终图。
6. **性能验证**：确认稳态 e2e 与各阶段耗时无回退（方法见 §15）。

### 14.2 独立进程验收协议

- **至少两个全新进程**，最好落在不同 GPU 集合；每个进程使用**各自全新**的 `TORCHINDUCTOR_CACHE_DIR`
  （代表独立部署实例），且**不设置**外部确定性 env，把锁全部留给 worker 自己安装。
- 每个进程跑同一组固定 case 与 seed，保存每阶段图片与像素 SHA256；核对 `status`、裁剪框参数
  （crop bbox 本身也是指纹）与全部阶段 hash。
- 若做多实例分布对照（例如 N=20 个独立实例 × 有/无确定性锁两组），每个实例必须是**全新进程 + 独立编译缓存**，
  并与对照组使用相同并行配置、量化配置、seed 与请求顺序；统计每组 distinct raw/head/final/cond 数量、
  相对参考实例的 PSNR 分布、裁剪框离散度与结构坏样率。
- 对照组若通过关闭锁实现，要确认开关**真的在该计算进程内生效**（返回 worker 内 flags / env），而不是只在 driver 设置；
  注意 inductor 的 `numeric_utils` 导入会自动设置 `CUBLAS_WORKSPACE_CONFIG`，控制组需在首帧前清理并回读确认。

### 14.3 视觉与结构验收（不能只看 PSNR）

- diffusion 模型优化/量化/加速后的完整三层验收、`diff 热力图 → 最大差异区域 → golden/candidate crop → 视觉语义判读`
  工作流与 `diff_regions.py` 见 §1.2、§7、§8；本节保留与逐位/对齐验收相关的原则。
- **PSNR 不反映结构级瑕疵**（多出人形、头身错位、物体拓扑崩坏等）；`status == 800` 只代表流程跑通，不代表结果正确。
- 自动结构检查：用人物/人脸等检测器统计人数、人脸数与头身几何（如 `person > 1`、缺脸、头/身体框错位即判坏），
  再对坏样和抽样样本做人工目视复核。
- PSNR 计算注意：必须在浮点中算 MSE；uint8 相减溢出回绕会虚高；相同图返回 `inf` 需显式处理；
  单次 PSNR 波动大不能替代逐位一致；JPEG 重存的金图不能做逐位 parity 基准。
- 不同分辨率/不同 crop 的输出不能逐位比较；先固定输入、裁剪框与后处理参数。
- 量化 × compile 的非线性语义崩坏（幻影物体/语义级崩坏）与「小幅数值微漂」不同类：
  排查时按 bf16 eager / fp8 eager / bf16+compile / fp8+compile 四象限分开看，不要混合归因。
- 阶段插桩引入额外拷贝/同步（`.cpu()`/`synchronize`）可能改变时序或显存布局；插桩组与对照组都要同样插桩，
  或使用只读 hash/日志，并先验证插桩版与默认输出一致。

## 15. 性能验收与回退归因

确定性修复不能以性能回退收场。验证「精度已对齐且稳态性能无回退」，并给出回退时的归因顺序。

### 15.1 稳态基准方法

- **排除首帧编译/autotune**：先 warmup，或跑 `repeat >= 5` 后取稳态中位数；不要把首次编译数分钟算进稳态；
  也不要只测一次——单次值会被噪声或冷缓存骗。
- **同机同会话、同资源条件**：基线（无锁/旧配置）与候选（新锁/新配置）在同一机器、同一 GPU 型号与卡号、
  相近背景负载下测量；固定并行/量化/compile/通信配置。
- **缓存状态必须写明并保持一致**：`TORCHINDUCTOR_CACHE_DIR` 共享或独立、FX/autotune cache 命中与否、
  `TRITON_CACHE_DIR`、cold/warm；一方 cold 一方 warm 会同时污染精度与耗时结论。
- **计时口径**：用同步口径或 CUDA event 记录 e2e；默认异步 launch 计时会把 GPU 尾部算进下一阶段。
  若开启同步/事件插桩，组间必须使用同一口径。
- **记录分段耗时**：预处理、text encode、denoise（DiT 步数）、VAE、换头/后处理分别记录；同时记录
  worker 真实 flags、GPU 利用率、显存峰值与温度（若频率/功耗受限）。
- **多实例/多组对照**：每个实例独立进程、独立缓存，统计中位数与范围；不要把不同 case 的数字互相借用。
  并发跑多个实例时注意显存与 CPU 争抢、端口错开启动；同机端口竞态失败应重跑。

### 15.2 回退归因顺序（确定性锁场景）

看到稳态变慢时，不要先怀疑硬件温度或泛泛地归因「reduction 被禁用」：

1. **先看 eager 回退开销**：全局 `torch.use_deterministic_algorithms(True)` 可能让未初始化分配触发大量
   fill kernel（`fill_uninitialized_memory`），并把某些 eager 算子（如 bilinear `F.interpolate`）换成慢速分解。
   用 worker 侧 profiler 按 kernel 名/算子归因；对照 `fill_uninitialized_memory=False`、
   `use_deterministic_algorithms(False)` + compile options `deterministic=True`。
2. **再看 inductor reduction 保守化**：`use_deterministic_algorithms` / inductor `deterministic`
   会过滤 reduction config、禁用 coordinate-descent/RBLOCK/num_warps 计时调优、改用
   `pick_deterministic_choice`；典型形态是首次编译变快、Triton 缓存变小，但稳态 DiT 前向略慢。
3. **区分编译耗时与稳态耗时**：确定性选项可能显著缩短首次编译（例如 ~695s → ~240s），
   这是编译期收益，不等于稳态吞吐；两项分别报告（见 §13 的机制与实测）。
4. **尝试优化不得破坏逐位一致**：例如试过全 block 融合算子替换未追回回退（稳态仍约 2.86s），
   不能为了追性能而回退确定性锁或引入静默回退；若改锁集合必须重新做双进程/多实例逐位验证。
5. **最终验证**：同一配置下报告稳态 e2e 中位与范围、分段耗时、与无锁基线差值；同时复验全阶段 SHA256 一致。
   模板案例最终方案：稳态 case1 `2.689s`、case2 `2.678s`（基线 ~`2.70s`），全局
   `use_deterministic_algorithms(True)` 版本为 `2.897/2.863s`（+6%）；最终方案保持逐位一致且无回退。

### 15.3 性能验收表模板

| 项 | 基线（无锁/旧配置） | 候选（最终方案） | 备注 |
|---|---:|---:|---|
| 首次编译耗时（s） | | | 单独报告，不算稳态 |
| 稳态 e2e 中位（s） | | | `repeat>=5`，排除首帧 |
| 稳态范围 min–max（s） | | | 多实例/多轮 |
| denoise（s） | | | DiT 步数固定 |
| VAE / preprocess / post（s） | | | 分段归因 |
| GPU 峰值显存（GiB） | | | 同卡同配置 |
| 逐位一致（raw/head/final/cond） | — | 是/否 | 需附 SHA256 对照 |

### 15.4 常用测量陷阱

- 把首帧编译/autotune 算入稳态 → 误报回归；只测一次也被噪声误导。
- cache 状态不一致（一 warm 一 cold 或共享 cache 只有一方命中）。
- 没有同步就按阶段计时，GPU 异步尾部漂到下一阶段。
- 并发实例争抢同一 GPU/显存带宽、或邻居进程占用启动显存影响 autotune/cuBLAS 选择。
- 只比较总耗时，不记录 stage 耗时与 worker flags，无法判断是编译、eager 回退还是 reduction 调优差异。
- 改了确定性配置后只测性能不重验逐位一致（或只验性能不验、只验 DiT 不验 VAE/条件段）。

## 16. 常见坑与排查分类

### 16.1 其它常见坑（排查前先逐条排掉）

1. **跨 GPU 型号/架构**（如 A800 与 PRO 5000，sm80 vs sm120）：卷积/矩阵 kernel、中间精度路径不同，连
   **Qwen-VL / text encoder 的 embeds 都可能差很多**（很可能是 conv 或架构相关 kernel 造成，不是随机性）。
   跨型号对比前先固定 torch/cuda/driver 版本；编码器输出不同就先把它们剥离，比较下游。
2. **generator 不能复用**：扩散噪声 generator 必须**每次 pipeline 调用新建**，不能跨调用共享/复用（有状态 generator
   会让第二次起结果变化）。跨 GPU 架构比较建议用 **CPU generator**（例如 `generator_device="cpu"` / 对应的环境变量），
   避免 GPU 架构/驱动相关的随机数实现；但 CPU generator 只统一噪声，不统一 kernel 数值。
3. **VAE 条件 latent 的随机性**：部分 pipeline 从**全局 RNG** 采样条件 latent（默认 run-to-run 非确定）；有对应 env
   开关把它钉到请求级 generator 时必须打开。先确认「pipeline 自己是否已经可复现」。
4. **Triton 自定义 autotune**：`@triton.autotune` 装饰的 kernel（如 RMSNorm 的 `num_warps`）不受 torch deterministic
   管理，也不进 inductor autotune cache；同代码多次运行落在「各自可复现但彼此不同」的状态上。
   固定候选（如固定 `num_warps`）或走自定义 CUDA 算子。常规三把锁（workspace/cudnn/deterministic）对其无效。
5. **图片编解码/格式**：PNG 无损、JPEG 有损；阶段间内存图像编码（如 `mem_image_format`）默认 png，换个格式就会引入
   精度差。对比精度按**原始像素 SHA256**；PIL `convert("RGB")` 对 RGBA 是保留 RGB 丢 alpha（不是变黑），透明商品图需
   白底合成；resize/裁剪必须固定同一实现与参数（裁剪框位置本身也是结果指纹）。
6. **单进程一致 ≠ 跨进程一致**：autotune（Triton/cuBLAS/select_algorithm）在一个进程内选完就定型，重复调用自然一致；
   必须**新建进程**才能暴露分歧。
7. **同机并行多进程的端口竞态**：常见 `_find_free_port()` 用 bind-0 后关闭再传给 worker，两个实例同时启动可能拿到同一端口，
   worker 报 `EADDRINUSE` / `DistNetworkError`。基准或验证时串行或错开启动、失败重跑；不要误当精度问题。
8. **driver 与 worker 的配置是两份**：在 driver 读 `torch._inductor.config` 只是默认值；验证要拿到 worker 内
   `are_deterministic_algorithms_enabled / cudnn.deterministic / inductor flags` 的真实值（RPC 返回值/日志）。
9. **只看 PSNR/状态会漏掉视觉崩坏**：PSNR 不反映结构级瑕疵（多出人形、头身错位等），也不反映局部细节崩坏（试衣等局部场景常见 PSNR/SSIM 高但领口/手指/图案/文字崩坏）；用人数/人脸检测器等自动判坏
   （例如 YOLO 检出 `person > 1` 即坏）再加人工目视复核（自动项不覆盖头身错位与局部纹理）；`status == 800` 只代表流程跑通，不代表结果正确。
   完整 diffusion 三层验收与局部 diff 见 §1.2、§7。
10. **量化 × compile 的非线性语义崩坏**：fp8 + compile 同时在场可能出现幻影物体/语义级崩坏（与「数值微漂」不同类）；
    排查时按 bf16 eager / fp8 eager / bf16+compile / fp8+compile 四象限分开看，不要混合归因。
11. **确定性锁的适用范围**：`torch.use_deterministic_algorithms(True)` 或 compile options `deterministic=True` 只覆盖 ATen 可见的算子和 inductor 编译产物；
    对 opaque 自定义 CUDA/Triton 算子无效；`warn_only=True` 会掩盖没有确定性实现的算子（看 warning 日志，短时用 strict 定位）。
12. **编译/缓存用的 flag 会固化进 codegen**：跑了首帧之后改 `inductor_config`/torch flag 不会影响已生成代码；
    确定性开关必须在首次前向/编译前设置，之后修改应报错而非静默无效。
13. **性能测量方法**：稳态测 e2e 排除首帧编译（`repeat >= 5` 取后几轮中位或先 warmup）；用 CUDA event 或同步口径；
    同时记录 stage 耗时（预处理/denoise/换头/vae）便于归因；同会话要有 baseline（老配置/关锁 env）对照，
    并保持 cache warm/cold、GPU 占用、后台任务一致；别把噪声或不同缓存态当回归。详见 §15。
14. **跨 torch/cuda 版本的随机数差异**：例如 bf16 uniform 在旧版本只有 8 bit 精度，跨版本对比必须固定初始噪声、
    同 seed 同 generator。
15. **多 worker 构造并发/显存**：同机多个 engine 构造期（含 layerwise offload / `pin_memory`）可能报 `CUDA invalid argument`；
    不同实例镜像里的 SDK/加速库/torch 版本不同也会引入口径差，对比时固定版本。
16. **用旧实现/旧镜像做基线要确认依赖版本**：加速库改名、旧 tag 缺新模块等问题会让「修复」本身不成立；
    先验证两个版本各自都能 import 并跑通。
17. **端口/进程清理**：用 `pkill -f` 清理残留 Ray/torch 进程时，模式串会匹配到执行命令的 shell 自身；
    用 `[x]yz` 写法或 `pkill -9 -f "[p]attern"`，否则会出现「清理很久」的假象。
18. **不要过早下结论**：单项实验结果是 DIFF 不等于「无效」，先检查该开关是否真的在**计算进程**里生效（见第 8 条）。

### 16.2 更多精度排查方向（扩大搜索面用，按类别逐项排除）

> 不要求一次全查；把它当 checklist，按「症状像哪类」挑相关条目做单变量对照。

**A. 数值/精度开关（同一代码不同进程可能走不同数值路径）**
- `torch.backends.cuda.matmul.allow_tf32`、`torch.backends.cudnn.allow_tf32`、`torch.set_float32_matmul_precision("highest"/"high"/"medium")`、`NVIDIA_TF32_OVERRIDE=0`；默认值随 torch 版本变化。
- cuBLAS 归约精度：`allow_bf16_reduced_precision_reduction` / `allow_fp16_reduced_precision_reduction`（默认 True）；fp8 的 `use_fast_accum`；fp8 GEMM 累加 dtype。
- `torch.autocast` 是否包住某段 forward（autocast 与不包时 LayerNorm 等输出 dtype 不同，bf16 输入时数值可能等效、fp32 输入时不等效）；两阶段各自是否 autocast 不一致很常见。
- 掩码/softmax 的 dtype：`-inf` vs `dtype.min`、fp32 softmax vs bf16 softmax、`nan_to_num`、`eps` 常量差异。
- 归一化/缩放链：`/255`、`(x-mean)/std`、`rescale_output_factor`、latent `scale/shift`、scheduler/sigmas 用 float32 还是 float64、`/1000`、`.item()` 回读造成 bf16 量化（例如把 `999` 变成 `1000` 这类舍入）。
- `torch.backends.cuda.preferred_blas_library`（cublas vs cublasLt）与 `torch.backends.cuda.matmul.fp32_precision`。
- CPU 侧数值库差异：`OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS`、numpy 多线程 GEMM 归约分块不同、不同 CPU 核数/型号导致 CPU 端 embedding/预处理数值有差。

**B. 编译 / 图 / 内核选择（与数据无关的运行时选择）**
- `torch.compile` 的 mode（default/reduce-overhead/max-autotune）、`fullgraph`、`dynamic` 形状专化；同一模型在不同请求历史下可能触发不同重编译/guard fallback。
- inductor 配置项差异：`coordinate_descent_tuning`、`coordinate_descent_check_all_directions`、`max_autotune`、`max_autotune_gemm`、`max_autotune_gemm_backends`、`max_autotune_pointwise`、`triton.autotune_pointwise`、`epilogue_fusion`、`prologue_fusion`、`max_fusion_size`、`use_fast_math`、`triton.cudagraphs`、`triton.codegen_upcast_to_fp32`、`reorder_for_compute_comm_overlap`；这些既影响性能也常改变数值。
- 编译缓存状态：`TORCHINDUCTOR_CACHE_DIR` 共享/独立、`fx_graph_cache`、`autotune_local_cache`、`best_config` 陈旧/跨配置复用、`TRITON_CACHE_DIR`（独立目录、按 device 子目录）、缓存 key 是否包含全部开关；旧缓存与新代码/新权重共用会“看起来像随机”。
- `torch._inductor.config.deterministic` 与 `torch.are_deterministic_algorithms_enabled()` 的差异：前者在 codegen 时过滤 config/禁用 reduction 调优，后者控制运行时 op + 也要写进 codegen metadata；二者可能不一致。
- `select_algorithm` 的模板/后端候选：按计时选 vs `pick_deterministic_choice`；`max_autotune_gemm` 或 opaque `torch._scaled_mm` 包装器可能临时把它打开。
- Triton kernel 的 `@triton.autotune`/`@triton.heuristics`（自定义算子、RMSNorm、fused ops）绕过 inductor autotune cache；`@triton.autotune` 的 `configs` 顺序/数量/是否发布 cache；不同 `num_warps/num_stages` 改变归约树。
- 编译范围不同：只编“repeated blocks”、compile VAE、compile text encoder、compile VLM 视觉塔；同一模型两个阶段编译覆盖不同，结果漂移可能只出现在未覆盖的那段。
- 图结构差异：graph breaks 数、trace 时输入 dtype/device/contiguous 状态不同、`torch.export` vs dynamo、`torch.compile` 包了 wrapper vs 内层。
- 运行时看到的 kernel 是否一致：`torch.profiler`/nsys 抓两次进程的 kernel 名与 grid/block 对比；`TORCH_LOGS=+inductor,output_code` 对比生成代码；`torch.fx` 图 diff。

**C. 并行 / 分布式 / 通信（改变归约顺序或分片）**
- 并行度不同（1 卡 vs CP2 vs CP4、TP、VAE 并行、P2P/ring）本就不逐位；验证「跨进程一致」必须固定并行配置。
- CP/Ulysses 的 head 分组（`head_chunk_groups` / G）、split 边界、chunk 顺序；若自动选择依赖显存或形状，跨实例可能换切法 → 数值差。
- NCCL 算法/协议/拓扑：`NCCL_ALGO`（ring/tree）、`NCCL_PROTO`、`NCCL_MIN_NCHANNELS`、rank↔GPU 映射、NVLink vs PCIe、GPU 数不同 → 归约顺序不同。
- 通信量化（如 FP6/FP8 all-to-all 的自定义 kernel）自身若有 atomic/非确定归约或不同的 scale 计算，会引入跨实例差异。
- overlap / async（compute-comm overlap、async all_to_all、TP overlap、多 stream）改变算子执行顺序或延迟等待；竞态/缺同步会在边界 shape/小 batch 上偶发。
- 分片后的 seq length 不整除/边界 padding、ring attention 首尾块、序列 gather 顺序。
- 显存相关策略：自动 offload/分块/VAE tiling 开关随空闲显存变化 → 走不同代码路径（tiled decode 与整图 decode 数值不同）。

**D. 随机数与状态（pipeline 自身不确定）**
- 生成器：**每次 pipeline 调用新建**（不能共享/复用/原地推进同一个 generator）；seed 默认值（42 vs 0 vs None）；全局 `torch.manual_seed` vs 局部 generator；GPU generator（Philox 与 GPU 架构/驱动相关）建议跨架构对比改用 CPU generator。
- 条件 latent / VAE / dropout / stochastic sampler / ancestral noise / DMD 等是否再用 RNG；某些 pipeline 的条件 latent 从全局 RNG 采样（默认随机会盖过 seed）。
- `randn` 的 dtype：`torch.randn(..., dtype=bf16)` 的随机位宽/生成算法在不同 torch 版本可能不同（老版本 bf16 uniform 只有 8 bit 精度）；跨版本比较必须固定初始噪声。
- 模型是否处于 `.eval()`（dropout/BatchNorm 行为）、`inference_mode()/no_grad()` 使用是否一致。
- 多请求并发共享同一 engine/pipeline 时全局 RNG 或可写状态被并发修改；应按请求隔离 generator/状态。
- 时间相关/未显式固定的 seed（默认种子含时间、随机 hash 顺序）。

**E. 输入 / 预处理 / 编解码 / 前后处理**
- 图像解码链路：PIL vs cv2、libjpeg 版本、EXIF orientation 是否应用、RGBA 透明通道合成（`convert("RGB")` 对 RGBA 是保留 RGB 丢 alpha）、JPEG 有损 vs PNG 无损、保存质量。
- 缩放/裁剪：PIL LANCZOS vs torch `interpolate`(bilinear/antialias/align_corners)、裁剪取整（floor/round/ceil）、padding 方式、downscale 阈值边界（刚好超过/未超过 `max_side`）、动态分辨率档位（256/512 的选择由裁剪尺寸决定，阈值两侧走不同模型路径）。
- 检测/分割上游：检测框置信度阈值/NMS 的 tie-break、检测模型在不同 GPU 架构下的 conv 差异（Qwen-VL 类编码器 embeds 在不同 GPU 上差异可能很大）、阈值附近框的抖动 → crop bbox 变化 → 下游整图偏移。
- 文本侧：tokenizer 版本/chat template/截断长度/padding 方向；VLM 处理器配置；文本截断后 tokens 不同；prompt 字符串里隐藏空白/换行差异。
- 图像保存/回读：中间阶段用 PNG 还是 JPEG 往返、压缩质量、uint8 截断/四舍五入、色彩空间（RGB/BGR、gamma/sRGB 转换）。
- 输入路径差异：文件、URL、base64、PIL、ndarray、tensor 的读取路径（resize/EXIF/dtype）不一致导致同图进入模型前数值不同。
- 预处理在 CPU 还是 GPU 上执行（GPU 浮点运算/插值实现不同）。

**F. 模型 / 量化 / 权重 / 调度**
- 量化设置：fp8 per-row/per-tensor、scale/amax 计算 dtype、observer/calibration 状态是否跨请求、动态量化 vs 静态量化、量化发生在 LoRA 融合前/后、不同量化后端（torchao vs 自研 native kernel）、FP8 通信量化 bits（FP6/FP8）。
- LoRA/adapter：强制 fuse 还是走 LoRA 分支（数学等价但数值不同）；fuse 顺序（teacher→student vs 单次）；adapter 载入 dtype（fp32→bf16 舍入）；权重加载时 `low_cpu_mem_usage`/meta 初始化路径。
- 权重与配置版本：不同权重 revision/LoRA 缺失、config 默认值（eps、rope scaling、axes_lens、scale_factor、`rescale_output_factor`）随上游库版本变化。
- 采样器/调度常量：steps/sigmas 表、DMD schedule、guidance scale、shift；相同「4 步」在两版代码里可能不是同一组 sigma。
- LoRA 强度/adapter 合并顺序、模型 dtype（bf16 vs fp16，numerics 不同）、`torch.nn.functional` 实现差异。
- Attention 后端：flash/flex/math/SDPA 后端选择（设备/头数/形状依赖）、`ulp` 对齐要求、head dim 非 64 倍数的 fallback、mask 变体；不同后端数值不同，必须固定并确认每实例一致。
- 缓存机制（step cache / prefix KV cache / prompt embed cache）：cache 命中与 miss、残差阈值、cache steps、calibrator 状态、首次请求是否预热；不同实例的 cache 状态不同会直接导致输出不同。
- 预分配/持久 KV cache 未清零或复用上一请求的残留 + mask 覆盖不全 → 结果依赖内存历史（进程间不同）。

**G. 缓存与请求历史（实例间“历史不同”）**
- 请求顺序/并发不同会留下不同残留状态：编译产物按 shape 历史（同分辨率首次 vs 后续）、CUDA graph 捕获状态、prompt/embed 缓存、autotune 表、显存分配地址（未初始化内存/越界读时尤为致命）。
- 应保证两实例在**相同预热/相同请求历史**下比较；或每次用全新进程做冷对比。
- 动态 shape 与 guard：同分辨率不同批大小/不同 token 数会重编译；一个实例先跑过另一种分辨率可能改了 guard 状态/kernel 选择。
- 缓存键不全（只按图片哈希不按 prompt/模型版本/参数量化配置）→ 命中陈旧结果，表现为「有的实例好有的坏」。

**H. 自定义算子 / 内存 / 异步（非确定性内核与竞态）**
- 自定义 CUDA/Triton 算子里的 `atomicAdd`、无顺序保证的归约、split-K 求和顺序；`scatter_add_`/`index_put_`(accumulate)/`bincount`/`embedding_bag` 等的 CUDA 原子路径。
- 排序/选择类操作的 tie 不稳定：`torch.sort(stable=False)`、`topk`、`argsort`、`unique`、`nonzero` 的顺序；NMS/阈值筛选/框排序的并列项。
- 未初始化内存：`torch.empty`/预分配 buffer/cudaMalloc 未清零、padding 区未 mask、越界/竞态写；`compute-sanitizer --tool memcheck/racecheck`、`CUDA_LAUNCH_BLOCKING=1` 复现。
- 异步/多流：kernel 间缺同步、`non_blocking` 拷贝、回调/事件时序、CUDA Graph capture/replay 与动态 shape 交互；`torch.cuda.synchronize()` 前后结果是否变化可作线索。
- 自定义 CUDA 扩展版本不匹配（编译时 arch 列表不含当前 GPU / 加载了旧 `.so` / 不同 build flags）。
- fp16/bf16 溢出/下溢/NaN 传播（除零 scale、全零行）；检查中间 tensor 是否有 NaN/Inf/异常 max 值，而不是只看终图。

**I. 硬件 / 驱动 / 环境 / 容器**
- GPU 型号与架构（A800 sm80 vs PRO 5000 sm120 等）：cuBLAS/cuDNN/flash/自定义 kernel 选择不同、fp8/bf16 指令支持不同；连编码器的 conv/embedding 输出都可能显著不同。
- CUDA / cuDNN / cuBLAS / Triton / torch / transformers / diffusers / torchao / PIL / numpy 版本；driver 版本；容器镜像 sha（同名 tag 重建）。
- 启动时显存占用（邻居进程/残留 worker）→ cuBLAS workspace 与 cuDNN 算法选择、autotune 计时都受影响；`CUBLAS_WORKSPACE_CONFIG` 必须早于 handle。
- GPU 温度/频率/功耗限制/ECC/MIG 模式 → autotune 计时结果不稳定 → 选中不同 config。
- 环境变量泄漏/差异：`TORCH_*`、`CUDA_*`、`CUBLAS_*`、`CUDNN_*`、`NCCL_*`、`TRITON_*`、`INDUCTOR_*`、`OMP_*`、`MKL_*`、`PYTHONHASHSEED`（hash 随机化影响 set/dict 迭代顺序，若用它决定条件顺序/采样顺序会造成跨进程差异）。
- CPU 核数/亲和性/内存带宽差异 → CPU 侧预处理、numpy/BLAS 多线程归约不同。
- 文件系统/模型文件：符号链接挂载到不同版本权重、tokenizer 词表、缓存目录权限/只读导致冷/热不同。
- 进程/线程数：Ray worker 数量、Ray 对象传输是否走共享内存/object store、同机多实例资源争抢。

**J. 观测工具与定位手段（加速定因）**
- 进程间二进制 diff 前先 `sha256(mode+size+raw bytes)`，别用压缩文件 hash（PNG 元数据/压缩级别不同）。
- `torch.profiler`/nsys 抓两次的 kernel 名；`TORCH_LOGS=output_code,+inductor,graph_breaks,dynamo`；`torch._dynamo.utils.counters`（图数/重编译数）。
- `torch._C._get_deterministic_algorithms_enabled()`/`torch.are_deterministic_algorithms_enabled()`、`torch.backends.cudnn.flags(enabled=...)`、`torch.__config__.show()`、`torch.version.cuda`。
- 编译产物对比：分别保留两个进程的 `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR`，比 `*.best_config` 数量与内容、FX graph hash、生成的 `.py`/kernel 源；看是否有 cache miss 新增。
- 先用**极小可复现用例**（单 stage、单 step、batch=1、固定 shape）拆分；二分阶段（预处理→编码→单 step DiT→VAE decode→后处理）而不是整条链猜。
- 多进程实验并发时：固定卡号（只用允许的卡）、错开启动或串行避端口竞态、确保无其他任务占用同一张卡；用 `nvidia-smi` 确认显存/利用率归属。
- 结果记录：每组的 worker 真实 flags、applied env、每个阶段的 timings、输出 SHA256、kernel/编译耗时；不要只记 PSNR。

**K. 常见「假怪」与测量陷阱（避免误判）**
- PSNR 计算：uint8 相减溢出回绕会给出 >40dB 假高；应在 float 中算 MSE；相同图返回 inf 需显式处理；单次 PSNR 波动大不能替代「逐位一致」。
- golden 参考图若是 JPEG 重存或有损压缩，不能当逐位 parity 的标准（只能是视觉/PSNR 参考）；对比原始 PNG/像素。
- 不同分辨率/不同 crop 的输出本来就不该逐位比；先固定输入与裁剪框（crop bbox 本身也要纳入指纹）。
- 计时把首帧编译/autotune 算入稳态 → 误报性能回归；反之只测一次也被噪声骗。用 `repeat>=5` 排除首帧，同时记录 stage 耗时、GPU 利用率与温度。
- 对比实验的 cache 状态不一致（一个 warm 一个 cold，或共享 cache 只有一方命中）会混淆精度与耗时结论。
- 不同进程但实际共用同一 worker/同进程复测 → 看不到跨进程分歧；必须确认是两个独立进程。
- 阶段插桩引入额外拷贝/同步（`.cpu()`/`synchronize`）改变时序或显存布局 → 插桩组与对照组都要同样插桩；或用无侵入的 hash/日志。
- 插桩把随机/pipeline 行为改变了（如 `torch.cuda.empty_cache()`、gc、同步导致 autotune 计时变化）→ 插桩只做只读记录；必要时先验证插桩版与原版默认输出一致。
- 把「状态 800 / 跑完不报错」当作正确；需要视觉/结构检查（YOLO 人数、检测框、关键点等）和人眼复核。
- `pkill -f <pattern>` 可能匹配到执行命令的 shell 自身（命令行里含 pattern），造成「清理卡住」的假象；用 `[x]yz` 或 `pkill -9 -f`。
- 单次实验的 DIFF/SAME 不能下结论（可能概率性竞态/多重源）；至少重复 2 次或记录多次；单项无效要先确认该开关在计算进程里真的生效。

## 17. 报告模板与快速自检清单

### 17.1 精度分析报告模板

| 项目 | 必填内容 |
|---|---|
| 配置与输入 | 模型/权重版本、优化项（量化/compile/cache/并行/蒸馏）、case 列表、seed/噪声、步数/调度、分辨率与后处理、GPU 型号与编号；试衣/换头注明阶段 |
| 环境与真实 flags | 实际生效 torch/cuda/driver 版本、worker 内 `CUBLAS_WORKSPACE_CONFIG`、cudnn deterministic/benchmark、compile options、eager deterministic / fill_uninitialized |
| 可复现性与 A/A | 单进程 repeat 2–3 次是否一致；跨进程/跨卡按需；A/A 差异分布（噪声底） |
| 逐位结果 | 每 case、每进程/每组的 raw/head/final/cond 像素 SHA256 与 `status`；crop bbox 是否一致 |
| 数值指标层 | PSNR/SSIM 的参考来源、计算口径、每 case 与汇总 min/median/max；任务检测指标；是否满足相对 A/A 门槛 |
| 整体视觉语义层 | 检查方式（自动检测器 + 人工目视）、坏样率、结构/身份/头身/背景问题列表 |
| 局部差异语义层 | 作用阶段（final / 贴回前）、ROI/mask、每 case 的 top-K 区域（mode、bbox、score/energy、crop 路径）、分级（无差异/高频软化/结构错误/语义崩坏）与理由 |
| 判定与归因 | PASS / CONDITIONAL PASS / FAIL；阻断项；归因（哪个模块/量化/compile/cache/随机性）；最早分歧点与根因 |
| 结论与锁组合 | 是否逐位一致、最小锁组合、是否有性能回退 |
| 性能 | 稳态 e2e 中位/范围、分段耗时、首次编译耗时、基线对照与缓存状态（见 §15） |

补充：逐位一致需覆盖全部阶段（raw / head / final / cond），不能只看 DiT 或只看最终图；局部差异验收需列出每个区域的语义分级；性能表参考 §15.3 的模板字段（首次编译、稳态中位/范围、denoise/VAE/preprocess/post、GPU 峰值显存、逐位一致）。

### 17.2 快速自检清单（可打印进报告）

- [ ] 固定了输入、seed、噪声/generator、步数/调度、分辨率、后处理与编码；RGBA/无损 PNG 口径一致
- [ ] 单进程 repeat 2–3 次一致；跨进程/跨卡按需按 §9–§14 验证；A/A 噪声底已记录
- [ ] 逐 case 记录 PSNR/SSIM 分布与计算口径，未用单次值/uint8 回绕/JPEG 金图下结论
- [ ] 每个 case 做过整体视觉语义检查（含自动检测器不替代人工的说明）
- [ ] 每个 case 跑过 `pixel` diff 热力图并检查 top-1 区域；高频/可疑 case 补 `detail` mode
- [ ] 对最大差异区域做了同 bbox 的 golden/candidate crop 与并排 montage，并完成语义分级判读
- [ ] 试衣/换头等场景检查了局部 ROI、人物数、头身对齐、图案文字/领口袖口与贴回前阶段
- [ ] 确定性排查：单进程 → 独立进程 → 最早分歧阶段；每道锁单独开/组合开结果与 worker 真实生效 flags 已记录
- [ ] `CUBLAS_WORKSPACE_CONFIG` 在首个 matmul 前生效（无外部 env 时由 worker 日志确认）；Ray worker 内设置（不是只在 driver）；`warn_only` 告警是否为空
- [ ] compile cache 是否开启、冷启是否并发、是否需要预热播种；独立实例验收使用全新进程 + 独立缓存，对照组 flags 已回读确认
- [ ] 性能：稳态 e2e（`repeat>=5`）与 stage 分解，同会话 baseline 对照；无回退或已量化并解释（若回退：同时查 eager 回退 fill/bilinear 与 inductor reduction 保守化，优先用 compile options deterministic=True 替代全局 `use_deterministic_algorithms`）
- [ ] 判定写明 PASS/CONDITIONAL PASS/FAIL、阻断项、归因与性能对照；无阻断项遗漏
- [ ] 新发现（指标误判、局部坏样案例、随机性源、确定性机制、阈值口径）已评估回写本文或对应 skill reference

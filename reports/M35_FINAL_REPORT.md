# M3.5 最终报告：MDN-Diffusion 三种融合架构的统一对比与结论

> 阶段：M3.5（新增研究阶段，不修改 M0–M3 冻结结果/数学定义/核心协议）。
> 数据：19 方法 × 3 DGP × 10 paired seeds，共 **570/570 runs 完成、0 失败**；Test 仅用于最终评价。
> 协议：`docs/M35_PROTOCOL_ADDENDUM.md` v1.2（v1.1 独立复核 PASS-WITH-MINOR 后冻结；
> v1.2 为结果完整性复核后的文本澄清，不重跑任何 run）。
> 代码：`e7e069d`（v1.1，正式主矩阵）→ `c34fd3d`（v1.1.1）→ 最终证据提交见 git log。
> 结果：`reports/results/m35/`（`per_run.csv`、`aggregated.json`、`paired_tests.json`、`analysis.json`、
> `report_tables.md`）；配套 `M35_RESULTS.md`、`M35_ABLATION_REPORT.md`、`M35_FAILURE_ANALYSIS.md`。

---

## 1. 结论摘要（先给答案）

**MDN 的显式条件分布结构与解析敏感性信息确实能改善 Diffusion 的条件 Score/Jacobian 学习，
但三种融合机制都没有超过 Jacobian-aware MDN；在复杂条件分布（Mixture DGP）上，MDN 仍是最有效的
敏感性学习模型。** 具体地：

| 结论项 | 答案 | 关键证据（Test，10 seeds） |
|---|---|---|
| 1. MDN 是否仍是最有效的敏感性学习模型？ | **是**（在 M3.5 冻结预算与机制下） | Q5：E/F/G/H 分别 vs D1，Holm 校正后 **无一显著超过**；D1 macro crossP 0.812、NRMSE 0.554、AUROC 1.000，均为最佳 |
| 2. Diffusion 能否通过 MDN 获得额外收益？ | **能，但幅度有限且机制有别** | E vs A：macro crossP **+0.152**、mixture **+0.398**（Holm p=0.014）；F/G 在各自预注册 block 内显著优于 A（+0.047/+0.097，Holm p=0.016/0.012）；H vs A 仅点估计 +0.021（aggregation-level Holm p=0.334，**不显著**），H 的显著证据是 H vs H_random（Q4） |
| 3. 三种融合机制中哪种最有效？ | **E（MDN Score Anchor + Residual）** | E：mixture crossP 0.524（≈D1 0.526，ns）；F 0.224、G 0.377、H 0.150；E 的 CRPS（macro +0.0295 [0.0189,0.0436]，raw p=0.002、aggregation-level Holm p=0.105）与 score RMSE（+0.0055，raw p=0.057、Holm p=0.51，**不显著**）均不如 D1（CRPS 差异未通过聚合级 Holm） |
| 4. 融合模型是否真正超过 D1？ | **没有** | E vs D1 macro crossP −0.0094 [−0.0145,−0.0037]（Holm p=0.047，显著更差）；mixture ns；Q5 winners = ∅ |
| 5. 是否值得把融合架构发展为论文最终模型？ | **当前证据下不建议**（no-go） | 见 §6；建议 MDN 作为主方法，Diffusion 的边界作为重要实验发现 |

**最佳融合机制（E）的定位**：它把 MDN 的 Jacobian 结构"继承"给 Diffusion，使 mixture cross-Pearson
从 0.127 提升到 0.524（与 D1 无显著差异），代价是训练成本约 2.19×A 且分布拟合（CRPS 0.505 vs 0.476）
仍不如 MDN。因此 E 是"改善 Diffusion 敏感性"的成功案例，但不是"超过 MDN"的案例。

---

## 2. 研究问题与实验设计（简版）

- 三种融合方向：E（MDN Score Anchor + Residual Diffusion）、F（MDN-conditioned Diffusion）、
  G（MDN Score Distillation，C1）、H（MDN Initialization，C2）。
- 统一对照：A Standard Diffusion、B Oracle-JA、C Non-Oracle-JA、D0 NLL-only MDN、D1 Jacobian-aware MDN；
  消融：A0（anchor-only）、A2（joint fine-tune）、B2（end-to-end）、B3（去原始条件）、
  G_β∈{0.1,10}、H_random、H_init_only、H_frozen、A_wide（参数量匹配控制）。
- 统一评价：M3 冻结的 Score/Jacobian 口径（固定 eval 输入、informative mask、active targets、
  per-level/band/overall）；分布指标用**所有臂相同的 PF-ODE 采样估计器**（CRPS/PICP，m=64、100 步），
  解析 MDN 臂另报闭式诊断；效率报告参数/FLOPs/训练与推理耗时/显存/checkpoint 大小，并计入 Teacher 成本。
- 统计：同 seed 配对、bootstrap 95% CI、精确 sign-flip、Holm 校正、n≥8；逐 seed 原始结果全部保存，
  失败 run 保留（本阶段 0 失败）。
- 数据隔离：Train/Val/Test 独立；Teacher 只用 Train、Val 选 checkpoint；Test Guard；Oracle 只用于 B 臂与评价；
  A2/B2 在 D0 Teacher 的**深拷贝**上训练（D0 checkpoint 逐位不变）。

---

## 3. Q1–Q6 逐项回答

### Q1：MDN 提供的解析 Score/Jacobian 能否改善 Diffusion 的敏感性学习？

**答：能，且是本阶段最强的融合效果；但未达到预注册的"有效 Anchor"完整门槛，也未超过 MDN。**

| 证据 | 数值 |
|---|---|
| E vs A（macro crossP） | **+0.1524 [+0.1453,+0.1589]**，Holm p=0.014 |
| E vs A（mixture crossP） | **+0.3977 [+0.3734,+0.4228]**，Holm p=0.014 |
| E vs A（macro cross-NRMSE） | **−0.1294 [−0.1525,−0.1032]**，Holm p=0.014 |
| E vs C（macro crossP） | **+0.1481**，Holm p=0.014 |
| mixture cross-NRMSE 相对 A 改善 | **12.2%**（门槛 ≥20% → 不满足） |
| CRPS 相对 A 的退化上界 | −0.0336 < +5%（满足"不退化"） |
| 成本相对 A | **2.19×**（≤3×，含 Teacher 训练） |
| E vs D1（macro crossP） | −0.0094（Holm p=0.047，显著更差）；mixture +0.001（ns） |

**判定：`improves_diffusion_only`（Q1 预注册）。**
解释：anchor 保留了 MDN 的 Jacobian 结构（mixture crossP 恢复、AUROC 1.0、Peak 区 Jacobian 相关由负转正），
但残差网络在 3000 步内没有把分布拟合补到 MDN 水平（CRPS 0.505 vs D1 0.476），且 mixture NRMSE 改善
未达预注册 20% 门槛。因此"改善 Diffusion"成立，"可作为 MDN 替代/有效完整 Anchor"不成立。

### Q2：MDN 的条件分布特征能否作为 Diffusion 的有效条件信息？

**答：能提供真实信息（不是参数量），但不足以解决高阶依赖，且原始条件的边际贡献不显著。**

| 证据 | 数值 |
|---|---|
| F vs A（macro crossP） | **+0.0468** [0.0379,0.0559]，Holm p=0.016 |
| F vs A（mixture crossP） | **+0.0971**，Holm p=0.016 |
| B3（去原始 c，仅 MDN 特征）vs A | **+0.0314** [0.0164,0.0484]，Holm p=0.016 |
| F vs B3 | +0.0154 [−0.0025,0.0303]，Holm p=0.246（ns） |
| A_wide（容量匹配 width=136，trainable 23,297 vs F 23,737）vs A | +0.0017（ns）；F vs A_wide +0.0451（Holm p=0.016） |
| F mixture crossP | 0.224 vs E 0.524 / D1 0.526 |

**判定：`improves_diffusion_only`（Q2 预注册）。**
解释：特征分支确实携带信息（B3 单独即可显著超过 A），且容量控制排除"参数量"解释；
但 F 与 B3 无显著差异（原始 c 在 MDN 特征之外边际贡献不显著），mixture 仍远未达到 E/D1 水平。
这说明"特征注入"是有效的、但不足够的敏感性学习路径。

### Q3：MDN 学到的 Score/Jacobian 知识能否通过蒸馏迁移到 Diffusion？

**答：能迁移（学生趋近 Teacher），但只带来效率/拟合收益，不能声称表达能力提升。**

| 证据 | 数值 |
|---|---|
| G vs A（macro crossP） | **+0.0972**，Holm p=0.012 |
| G vs D1（macro crossP） | **−0.0646**（Holm 显著更差） |
| G_β 消融（β=0.1/1/10，macro crossP） | 0.6805 / 0.7471 / 0.7621 |
| Student–Teacher score gap（β=0.1/1/10） | 0.1475 / 0.0993 / 0.0828（单调拉近） |
| mixture crossP（β=10） | 0.429 vs D1 0.526 |
| 收敛速度（steps_to_90pct，G vs A） | median −33，p=0.16（ns，无显著加速） |

**判定：`efficiency_or_fit_gain_only`（Q3 预注册）。**
解释：β 增大单调地让 Student 更像 Teacher（gap 下降）并改善指标，但饱和在 Teacher 水平以下；
学生没有形成超越 Teacher 的复杂分布表达能力，也没有显著收敛加速。若要把蒸馏作为主创新，
需要证明"学生超过 Teacher"，本阶段未观察到。

### Q4：MDN 初始化是否有效？

**答：有小而显著的最终 cross-Pearson 收益（弱支持），但没有收敛加速；冻结迁移编码器更好。**

| 证据 | 数值 |
|---|---|
| H vs H_random（macro crossP） | **+0.0213** [0.0079,0.0374]，Holm **p=0.049** |
| H vs H_random（score RMSE / NRMSE / CRPS） | −0.0067 / −0.0164 / −0.0063，Holm p≥0.20（ns） |
| H vs H_random（mixture crossP） | +0.0532，Holm p=0.070（ns） |
| H_frozen vs H（mixture crossP） | **+0.1293**，Holm **p=0.043**（冻结编码器更好） |
| 收敛（H vs H_random，steps_to_90pct） | median +83（更慢），p=0.75 |
| 迁移参数 | 17,920（MDN trunk 前两层），占比 0.328；H_init_only 初始 Val DSM 0.993 |

**判定：`supported_initialization`（Q4 预注册：最终指标显著提升）。**
但证据强度有限：只有 macro cross-Pearson 在 Holm 后显著，Score/分布指标不显著，且未加速收敛；
按任务书"如果只改善早期收敛，应定位为训练效率优化"——本结果是**最终性能的小幅提升**，
但仍应作为"弱支持/辅助技巧"而非核心创新。H_frozen > H 说明迁移表示应保持（微调会破坏它）。

### Q5：融合模型能否在保持条件分布拟合质量的同时超过 Jacobian-aware MDN？

**答：不能。**

- 对 E/F/G/H 分别与 D1 做 Holm 校正比较（macro crossP、macro NRMSE、mixture crossP 共 12 项）：
  **没有任何融合模型显著超过 D1**（`winners_vs_D1 = []`，`Q5 = MDN_remains_best`）。
- E 是唯一在 mixture 上与 D1 无显著差异的融合模型（−0.0015，ns），但：
  - macro crossP 显著更差（−0.0094，Holm p=0.047）；
  - CRPS 点估计更差：macro +0.0295 [0.0189,0.0436]（raw p=0.002；aggregation-level Holm p=0.105）、
    mixture +0.0323 [0.0201,0.0442]（raw p=0.002）；
  - score RMSE 点估计更高（macro +0.0055；raw p=0.057，Holm p=0.51，**不显著**）；
  - 训练成本 2.19×A。
- 因此"融合模型改善了 Diffusion"成立，"融合模型超过 MDN"不成立；不能把前者包装成后者。

### Q6：融合收益来自哪里？

| 因素 | 证据（macro crossP 配对差，Holm 校正） | 结论 |
|---|---|---|
| MDN 显式 Score / anchor | E vs A **+0.152**；E vs A0 **−0.009**（ns）；E 的 mixture crossP 与 A0 几乎相同（+0.0004） | **E 的收益几乎全部来自 anchor**；残差无显著结构增量 |
| MDN 分布特征 | F vs A **+0.047**；B3 vs A **+0.031**；A_wide vs A +0.002（ns）；F vs A_wide +0.045 | 真实信息，非容量；原始 c 边际贡献不显著 |
| Teacher 蒸馏 | G vs A **+0.097**；β↑ → gap↓、指标↑；G vs D1 −0.065 | 效率/拟合收益；上限是 Teacher |
| 初始化 | H vs H_random **+0.021**（p=0.049）；H_frozen vs H +0.039（p=0.055）/mixture +0.129（p=0.043） | 小幅最终收益；无收敛加速；冻结更优 |
| 额外参数量 | A_wide vs A +0.002（ns） | 排除 |
| 额外训练预算 | A2 vs E +0.005（ns）；B2 vs F +0.006（p=0.094，ns） | 不解释融合收益 |

---

## 4. 情形判定（任务书 §14）

- **情形 E（主判定）**：三种融合方法都没有超过 MDN。证据：Q5 winners 为空；E 在 mixture 上接近 D1
  但 macro 显著更差且分布拟合更差；F/G/H 均显著低于 D1。
- **情形 F（同时成立）**：融合模型超过 Standard Diffusion，但没有超过 MDN。E/F/G/H 相对 A 均显著改善
  （+0.152/+0.047/+0.097/+0.021）；这必须与"未超过 MDN"明确区分。
- **情形 C 的子情形（C'）**：Score Distillation 未显示"表达能力提升"，只显示效率/拟合收益
  （Q3 = `efficiency_or_fit_gain_only`）。
- **情形 D 的弱支持**：MDN 初始化有小的最终 cross-Pearson 收益（Q4 = `supported_initialization`），
  但无收敛加速，冻结编码器更好；不应作为核心创新。
- **情形 A/B 不成立**：E 未达 Q1 完整门槛；F 的容量控制通过但未解决 mixture 且原始 c 无边际贡献，
  按预注册只到 `improves_diffusion_only`。

---

## 5. 计算效率与代价（宏平均，含 Teacher 成本）

| 方法 | params total | trainable | FLOPs/sample | total train s | vs A | Test CRPS |
|---|---:|---:|---:|---:|---:|---:|
| A | 20,921 | 20,921 | 41,216 | 5.6 | 1.00 | 0.5598 |
| C | 20,921 | 20,921 | 41,216 | 18.6 | 3.29 | 0.5584 |
| D1 | 19,468 | 19,468 | 38,400 | 21.2 | 3.75 | 0.4759 |
| E | 40,389 | 20,921 | 79,616 | 12.3 | **2.19** | 0.5054 |
| F | 43,205 | 23,737 | 85,248 | 12.4 | 2.20 | 0.5279 |
| G | 20,921 | 20,921 | 41,216 | 12.7 | 2.25 | 0.5389 |
| H | 54,585 | 54,585 | 108,032 | 11.2 | 1.99 | 0.5345 |
| A_wide（控制） | 23,297 | 23,297 | 45,936 | 5.5 | 0.98 | 0.5593 |

**E 的性价比分析**：E 用 2.19×A 的训练成本获得 mixture crossP 0.127→0.524，但仍显著差于 D1
（D1 3.75×A、CRPS 0.476、macro crossP 0.812）。若目标是"敏感性"且必须使用扩散框架，
E 是当前最合理的选择；若目标是"最强敏感性模型"，D1 更优且分布拟合更好。

---

## 6. 最终研究目标：回答与 go/no-go

> **Can explicit distributional knowledge and analytical sensitivity information from MDNs improve the
> learning of conditional score fields in diffusion models, and which integration mechanism provides the
> most effective trade-off between distribution modeling, sensitivity recovery, and computational efficiency?**

**回答**：
1. **能改善**：E/F/G 在各自预注册 block 内显著优于 Standard Diffusion（E +0.152、F +0.047、G +0.097）；
   H 相对 A 的宏平均 cross-Pearson 点估计 +0.021，但 H vs A 不属于预注册 block、
   且 aggregation-level Holm p=0.334（**不显著**）——H 的显著证据是相对 H_random 的初始化对比（Q4）。
   其中 E 对 mixture 的 Jacobian 敏感性恢复最强（crossP 0.127→0.524，AUROC 0.686→1.000），
   F 以更小的结构代价提供信息（+0.047 macro / +0.097 mixture），G 提供拟合/效率方向收益但受 Teacher 上限限制，
   H 提供小幅（单一指标显著的）最终性能收益。
2. **三种机制中 E（MDN Score Anchor + Residual Diffusion）最佳**：在敏感性恢复（mixture）上唯一接近 MDN，
   代价 2.19×A；但 E 的分布拟合仍不如 MDN（CRPS 点估计更差，raw p=0.002；aggregation-level Holm p=0.105），
   残差网络没有补足分布细节。
3. **没有任何融合机制超过 Jacobian-aware MDN**：Q5 在 12 项 Holm 校正比较下 winners 为空；
   E 在 macro crossP 上还显著更差。当前实验范围内，**MDN 仍是最有效的敏感性学习模型**；
   Diffusion 的价值主要体现在"可继承 MDN 结构、复杂度/机制不同"，而不是精度上界。

**Go/No-Go：No-Go（不将融合架构作为论文最终模型，不进入因果图阶段）。**
- 建议以 **D1（Jacobian-aware MDN）** 作为论文敏感性主方法；将 M3.5 的融合实验作为重要边界的
  实验发现：MDN 结构可以注入扩散（E 最佳），但注入的上限是 MDN 本身，且分布拟合无法通过简单
  残差/diffusion 补足。
- 若未来继续融合方向，优先问题不是"再换一种拼接"，而是：
  (i) 高阶矩阵依赖的可学性（Mixture/尾部 DGP）；
  (ii) 残差 Score 目标的低方差化（例如分布级/多噪声尺度加权、归一化 L_J）；
  (iii) MDN 容量与多分量/多变量扩展（本框架为逐节点标量条件）；
  (iv) 在更大数据/更高维条件下重新评估 MDN 的容量限制（本阶段未触及容量瓶颈）。
- 本阶段**不进入因果图构建、方向识别、异常检测端到端实验**。

---

## 7. 限制与未解决问题（详见 `M35_FAILURE_ANALYSIS.md`）

1. 初始化不完全配对（同 seed 数据/评价输入配对；跨架构初始化不配对）。
2. A2/B2 为不同预算消融，不进入主对比；E/A2 的残差目标隐含 1/σ² 加权（相对 A 的 ε-空间 DSM）。
3. 分布指标统一 PF 采样估计器（m=64、100 步）：CRPS 向上偏差约 +3.4%、PICP 期望覆盖率约 0.875；
   绝对水平需注明估计器，配对比较中偏差基本抵消；不报告 PF-NLL。
4. 区域 NRMSE 在 Peak 区因 Oracle Jacobian RMS 接近 0 而不稳定，只作定性参考。
5. λ_J=0.03 为 M3 冻结值（未归一化）；B/C 的失败限定在该实现下。
6. β=1.0 预注册（G_β 仅敏感性消融，不做选择）。
7. 效率测量为单样本前向 FLOPs 与固定 batch 墙钟时间；PF 评价成本未计入推理成本。
8. 本阶段为逐节点标量条件、N=5、order-1 的 DGP 框架，结论不外推到高维/图结构/真实数据。

---

## 8. 交付物与可复现性

- 代码：三架构 + C1/C2 + 基线 + 统一评价 + 调度/重聚合/分析 + 8 类数学/隔离测试
  （`pytest`: **148 passed**）；模块映射见 `docs/M35_IMPLEMENTATION.md`。
- M0–M3 冻结证据/报告/协议/数学文档未被 M3.5 提交修改；M0–M3 源码仅有两处**向后兼容的设备/dtype 修复**
  （`models/mdn.py::_col`、`data/oracle.py::conditional_*`），不改变计算语义，M0–M3 证据与测试仍通过。
- 实验：570/570 run 记录（240 主矩阵 in-loop 完成 + 30 D0 跨方法复用 + 300 消融），逐 seed 原始结果
  （`per_run.csv`）、分族/宏平均、配对统计、区域、效率、消融、失败分析；所有 run 保存
  config/config-SHA/git commit/seed/参数量/更新时间/checkpoint/训练曲线/Val/Test 指标/耗时/错误日志/状态。
- 独立复核：`reviews/M35_math_review.md`、`reviews/M35_protocol_review.md`（均含 v1.1 re-review，
  PASS-WITH-MINOR，无阻断项）+ `reviews/M35_results_review.md`（结果完整性复核；证据/统计 PASS，
  报告文本问题已按 v1.2 修正）；正式结果生成于复核修复之后，未根据 Test 结果修改规则。
- 复现：
  ```powershell
  cd D:\第三篇论文\phase2
  $env:PYTHONPATH = "src"
  python -m pytest tests -q -p no:cacheprovider
  python scripts/run_m35.py --stage main
  python scripts/run_m35.py --stage ablations
  python scripts/reaggregate_m35.py
  python scripts/analyze_m35.py
  ```
- Git：M0–M3 历史保留；M3.5 独立提交；证据与报告可追溯；工作区最终状态见提交记录。

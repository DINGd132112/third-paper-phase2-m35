# M3.5 失败分析（失败实验、负结果可信性与限制）

> 配套：`M35_PROTOCOL_ADDENDUM.md` v1.2、`M35_RESULTS.md`、`M35_ABLATION_REPORT.md`。
> 原则：**保留全部结果，允许负结果，不允许根据预期研究结论修改实验解释**。
> 本文档区分三类内容：(i) 运行失败（技术失败）；(ii) 预注册判定未通过（科学负结果）；
> (iii) 方法失败模式与解释边界。

## 1. 运行失败清单

### 1.1 主矩阵（9 方法 × 3 DGP × 10 seeds = 270 runs）

- **失败 run：0**；全部 run `status=completed`，每 run 记录 config/seed/git/config-SHA/checkpoint/
  `train_log.jsonl`/`val_metrics.json`/`test_metrics.json`/`efficiency.json`。
- 无 seed 被删除、无 checkpoint 被挑选、无 Test 参与训练或选择。
- 复现实验过程中的技术失败（非正式证据）：M3.5 v1.1 之前 smoke 阶段发现并修复
  （Oracle 设备不匹配、region 指标跨设备、A_wide 参数匹配退化、A2/B2 共享 Teacher 污染、
  聚合器在未完成矩阵上崩溃等；见 `reviews/` 与 `M35_IMPLEMENTATION.md` §9）。这些修复发生在
  正式 Test 证据生成**之前**；v1.1 之后的正式矩阵全量重跑。

### 1.2 消融/控制矩阵（10 方法 × 3 DGP × 10 seeds = 300 runs）

- **失败 run：0**（570/570 全部 `status=completed`；`reports/results/m35/failures.json` 为空数组）。
- 失败 run 一律保留在聚合的 `failures.json` 中，不删除；配对统计自动使用可用 n 并在结果表报告 n。
- 已知可能失败模式（本阶段未触发，但已实现为显式失败而非静默跳过）：A2 需要 E 的 checkpoint
  （E 缺失时显式失败）；A_wide 参数匹配超过 ±5% 时显式报错（不允许退化为 A）。

## 2. 预注册判定与负结果（科学结论）

完整判定见 `M35_FINAL_REPORT.md`；此处列出"未通过"的预注册门槛及其证据边界：

| 判定 | 预注册门槛 | 实际结果（Test，10 seeds） | 结论 |
|---|---|---|---|
| Q1 E 作为有效 Anchor | E>A 且 E>C（Holm p<0.05、n≥8、CI 方向）；mixture cross-NRMSE 改善 ≥20%；CRPS 相对 A 的 95% CI 上界 < +5%；成本 ≤3× | E>A/+0.152、E>C/+0.148 显著；mixture NRMSE 改善 **12.2% < 20%**；CRPS 显著优于 A（上界 −0.034 < +5%）；成本 2.19× ≤3× | **不满足**（`improves_diffusion_only`） |
| Q2 F 特征融合 | F>A 显著；mixture 成立；B3 相对 F 显著退化且 B3 相对 A 不再提升；A_wide 相对 A 无显著提升 | F>A 显著（+0.047；mixture +0.097）；B3 vs A **+0.031 显著**（B3 未退化到 A 水平）、F vs B3 ns；A_wide vs A +0.002 ns | **仅 `improves_diffusion_only`**（容量控制通过、特征信息真实，但预注册的"B3 退化"门槛不满足） |
| Q3 G 蒸馏 | G 需同时显著优于 A 与 D1，才可声称表达能力提升；否则限定为效率/拟合收益 | G>A 显著（+0.097）；G vs D1：−0.065（Holm 显著更差）；β↑ 使 gap 0.148→0.099→0.083 但 β=10 仍低于 D1 | **仅效率/拟合收益** |
| Q4 H 初始化 | H vs H_random 最终指标显著提升；否则限定为训练效率优化 | H vs H_random macro crossP **+0.021（Holm p=0.049 显著）**；Score/CRPS/NRMSE ns；收敛未加快（p=0.75）；H_frozen 优于 H（mixture +0.129，p=0.043） | **弱支持 `supported_initialization`**（仅单一指标显著） |
| Q5 融合超过 MDN | 任一融合模型 vs D1 在 Holm 校正下显著正向 | E/F/G/H 均未显著超过 D1；E macro −0.009（Holm p=0.047 显著更差）、mixture ns | **MDN 仍最佳**（情形 E） |

**负结果可信性证据**（不是实现 bug 的论证）：

1. **数学实现经独立数值验证**（`reviews/M35_math_review.md`，含 re-review）：noisy MDN 密度/Score/Jacobian
   与直接卷积、数值微分一致（1e-10~1e-16）；E 的残差无偏性与 Jacobian 分解精确；F 的链式 Jacobian
   与有限差分一致且 φ 路径真实贡献；G 的 teacher/student 严格同噪声尺度、stop-grad 生效；
   H 只迁移兼容参数；CRPS 闭式与数值积分一致；PF-ODE 采样器与解析条件分布一致。
2. **实验隔离经独立审计**（`reviews/M35_protocol_review.md`，含 re-review）：Train/Val/Test 隔离、
   Test Guard、Oracle 只用于 B 臂与评价、A2/B2 在 D0 深拷贝上训练（D0 checkpoint 逐位不变）、
   A_wide 与 F 参数匹配（width 136，−1.85%，≠A 的 128）。
3. **判定规则预注册且实现一致**：Q1–Q5 门槛、Holm/min_n/CI 方向在正式 Test 结果生成前写入协议 v1.1；
   结果复核发现的文本歧义（Q1 CRPS CI 方向、Q5 全融合臂 Holm、H vs A 不属于预注册 block）已在
   协议 v1.2 澄清并登记（不改变任何判定）
   并由独立复核确认；本阶段没有根据 Test 结果修改规则或删除方法。
4. **统计口径**：同 seed 配对、Holm 校正、n≥8；失败/缺失不删除；不把同 seed 多 checkpoint 当独立样本。
5. **主矩阵失败为 0**，且每 run 的 config SHA-256/git commit 可追溯到同一代码版本。

## 3. 方法失败模式分析

### 3.1 E（MDN Anchor + Residual）：结构恢复成功、分布拟合不足

- **成功**：mixture cross-Pearson 0.127→0.524，dependency AUROC 0.686→1.000，Peak 区 Jacobian
  相关由负（−0.14）转正（+0.21）；说明冻结 MDN anchor 的解析 Jacobian 被保留，残差未破坏结构。
- **不足**：(i) CRPS 0.550 vs D1 0.518（显著差），即残差网络没有把条件**分布**补到 MDN 水平；
  (ii) student_t 的 NRMSE 0.420 vs D1 0.357，尾部型条件依赖的残差建模更困难；
  (iii) 相对 A 的 mixture NRMSE 改善 12.2% 未达 20% 预注册门槛 → 只能称"改善 Diffusion"。
- **解释**：Anchor 提供了正确的**方向结构**，但残差目标 `r*=-ε/σ-s_MDN,σ` 是高方差单样本目标，
  在 3000 步/固定预算下残差只能学到有限精度；这是**融合机制在当前预算下的效率问题**，
  不是"MDN 结构无信息"的反证（anchor 本身把 mixture cross-Pearson 从 0.13 提升到 0.52）。

### 3.2 F（MDN-conditioned Diffusion）：特征有用但未转化为完整敏感性

- F 相对 A 显著改善（macro crossP +0.047、mixture +0.097、CRPS −0.032），但在 mixture 上仍只有
  0.224 vs E 0.524 / D1 0.526。
- 说明：**把 MDN 分布特征喂给 score 网络**能改善学习，但网络没有像 E 那样直接继承 anchor 的
  Jacobian 结构；特征信息需要重新被网络"学进"score 函数，效率低于直接相加。
- B3（去掉原始条件）仍显著优于 A（+0.031，Holm p=0.016），且 F vs B3 不显著 → **MDN 特征自身携带信息，
  原始 c 的边际贡献不显著**；A_wide（容量匹配）vs A 无显著差异（+0.002，ns）→ 排除纯容量解释。
  预注册的"B3 应退化到 A 水平"门槛未满足，故 Q2 只能判为 `improves_diffusion_only`。

### 3.3 G（Score Distillation）：学生趋近 Teacher，但未超越 MDN

- G>A 显著（macro +0.097、mixture +0.250），且 Student–Teacher score gap 0.099（RMSE）/0.080（相对）；
  mixture crossP 0.377 vs D1 0.526。
- 结论：蒸馏把 Student 拉向 Teacher，但 Student 的 mixture 敏感性只恢复到 Teacher 的约 72%，
  没有形成超越 Teacher 的表达能力；按协议只能定位为**训练/拟合收益**，不能声称敏感性学习创新。
- β 消融（0.1/1/10）：macro crossP 0.681/0.747/0.762，Student–Teacher gap 0.148/0.099/0.083；
  β 越大越像 Teacher 且指标单调改善，但 β=10 仍低于 D1 → 进一步支持"复制而非提升"。

### 3.4 H（MDN Initialization）：初始化收益有限

- Q4 判定为 `supported_initialization`，但证据弱：H vs H_random 只有 macro cross-Pearson 显著
  （+0.021，Holm p=0.049），Score/CRPS/NRMSE 均 ns，且收敛未加快（median +83 steps）；
  H_frozen 反而优于 H（mixture +0.129，Holm p=0.043）→ 迁移表示应保持、不宜微调。
  因此初始化只能作为辅助技巧，不能作为核心创新。

### 3.5 A/B/C（扩散基线）：高阶依赖仍是根本瓶颈

- Mixture 上 A/B/C 的 cross-Pearson ≈0.13、AUROC≈0.69；Oracle-JA（B）与 Teacher-JA（C）
  相对 A 的改善很小（NRMSE −0.01~−0.02），且 C≈A。这与 M3 的结论一致：
  在冻结的未归一化 L_J、λ_J=0.03、3000 步预算下，Jacobian 监督对扩散的梯度贡献远小于 DSM。
- 因此本阶段"融合"的真正价值来自 **MDN 的解析结构（E）**，而不是扩散本身的敏感性学习。

## 4. 限制与未解决问题

1. **初始化不配对**：同 seed 数据/评价输入完全配对；相同架构（A/B/C、D0/D1）初始化可配对，
   跨架构（F vs A、H vs A）不完全配对 → 差异含架构/初始化方差（报告披露，未声称完全配对）。
2. **A2/B2 预算不同**：A2=500 步联合微调、B2=3000 步端到端；只用于消融，不进入主对比。
3. **E/A2 的 Score 空间加权**：E 的残差损失隐含 1/σ² 加权（相对 A 的 ε-空间 DSM），
   已在协议/MATH 披露；E vs A 的比较需在"结构 vs 加权"两因素下解释（A2/B2 用于部分归因）。
4. **分布指标估计器**：CRPS/PICP 统一 PF 采样（m=64、100 步），CRPS 向上偏差约 +3.4%、
   PICP 期望覆盖率约 0.875（均对同估计器所有臂一致，配对比较中基本抵消）；绝对水平需注明估计器。
5. **NLL 只覆盖解析 MDN 臂**：Score 类模型不报告 PF-NLL（沿用 M0–M3 排除）；E 只报告 anchor NLL 诊断。
6. **区域 NRMSE 不稳定**：Peak 区部分 target 的 Oracle Jacobian RMS 接近 0，NRMSE 数值放大（>40），
   只用于定性比较；报告以 score RMSE 与 Jacobian Pearson 为主。
7. **固定 β=1.0**：未做 Val/Test 选择（避免选择自由度）；G_β 消融仅敏感性分析，所以不能排除
   其他 β 下蒸馏表现不同（但按协议不据此改变主结论）。
8. **λ_J 未归一化（M3 冻结）**：B/C 的失败限定在冻结实现下；不能外推为"Jacobian 监督对扩散无效"。
9. **效率测量的近似性**：FLOPs 为单样本前向估计（不含反向/优化器状态）；训练/推理耗时受设备负载影响；
   PF-ODE 分布评价的额外计算量未计入推理成本（只影响评价成本，不影响模型推理）。
10. **provenance**：run 记录保存 commit/config SHA/dirty 标记；未逐文件保存 dirty paths 列表
    （仓库有与本任务无关的既有未提交文件，提交时只包含 `phase2/`）。
11. **mask 的 seed 依赖**：informative mask 按 (family, seed) 从 Val+Oracle 计算；本阶段 10 seeds
    的 mask 一致性未逐对断言（不同 seed 的 mask 可能略有差异，属 M3 冻结口径）。
12. **不进入因果图/异常检测**：本阶段只验证敏感性学习；因果图构建、方向识别与异常检测端到端实验
    明确留待后续，不在本阶段结论范围内。

## 5. 对研究问题的影响（不修改结论的说明）

- 失败模式不改变"MDN 仍是当前最有效敏感性学习模型"的主结论（Q5）。
- E 在 mixture 上恢复 Jacobian 结构是本阶段最接近成功的融合结果，但其**分布拟合**仍不如 MDN；
  这为后续工作指出明确方向：改进残差目标的方差/加权（而不是简单加大 λ_J），或让扩散只学习
  anchor 的残差**分布**而非高方差单样本 Score。
- 融合没有超过 MDN 属于**有效负结果**：不能为保留原始技术路线而强行宣称融合成功；
  是否值得继续发展融合架构，见 `M35_FINAL_REPORT.md` 的 go/no-go。

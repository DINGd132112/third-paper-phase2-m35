# M3.5 协议附录（冻结 v1.2）：MDN-Diffusion 三种融合架构

> 本附录是 **M3.5 新阶段**的冻结协议。它**不修改** M0–M3 已冻结的协议（`PROTOCOL.md` v1.3）、数学定义、
> 数据划分与评价口径；只规定本阶段新增的模型、实验矩阵、基线与判定规则。
> 任何后续改动必须升版本并记录（见 §12）。

## 0. 范围

研究：MDN 的显式条件分布结构与解析 Score/Jacobian 信息，能否改善 Diffusion 的条件 Score 学习；
三种融合机制（E/F/G/H）中哪一种在分布建模、敏感性恢复与计算效率之间最佳。
**不做**：因果图构建、方向识别、异常检测端到端实验。

## 1. 与 M0–M3 的关系（优先复用，不重新定义）

- 数据：沿用 M0–M3 的三个 DGP 族（gaussian / mixture / student_t）、冻结 DGP 参数、四路独立轨迹、
  仅 Train 拟合标准化、Val/Test 隔离与 Test Guard。
- 条件与目标：条件 $c=x_{t-1}\in\mathbb R^5$（标准化），目标 $y=x_{t,i}$（标准化标量，逐节点）。
- 前向：**冻结沿用 M3 的 VP 形式** $u=y_\sigma=\alpha(\sigma)y+\sigma\varepsilon$，
  $\alpha(\sigma)=\sqrt{1-\sigma^2}$，$\alpha^2+\sigma^2=1$；噪声尺度 $K=20$，
  $\theta_k=(k+1)\pi/(2(K+1))$，$\sigma_k=\sin\theta_k$。
- Score 参数化（唯一）：$s=-\varepsilon/\sigma$；Jacobian：$J=\partial_c s\in\mathbb R^5$。
- 评价：完全复用 M3 `evaluate_jacobians`（固定 eval 输入、informative mask、active-target 聚合、
  per-level/band 口径、dependency AUROC 为次要）；Test 只在最终评价读一次。
- 训练超参（除本附录明确覆盖外）：MDN 2000 步 / diffusion 3000 步 / batch 512 /
  AdamW lr $2\times10^{-3}$ / wd $10^{-4}$ / grad clip 5.0 / 架构 `[128,128]` SiLU；
  λ_J 冻结为 M3 的 **0.03**。
- 推理/采样：仅用于分布指标（CRPS/PICP）的 PF-ODE 采样（不是 Probability-Flow NLL）；
  M3 阶段排除的 "Probability Flow NLL" 在本阶段仍**不**实现、不报告。

### 1.1 与任务书字面的偏差（必须披露）

1. 任务书 §2.1/§3.2 写作 $y_\sigma=y+\sigma\varepsilon$ 与 $\mathcal N(y_\sigma;\mu_k,\Sigma_k+\sigma^2I)$。
   本实现使用 **M3 冻结的 VP 形式** $\alpha(\sigma)y+\sigma\varepsilon$，因此带噪 MDN 密度为
   $\sum_k\pi_k\mathcal N(u;\alpha\mu_k,\alpha^2\sigma_k^2+\sigma^2)$。理由：任务书同时要求
   "统一使用现有 M3 的 Score、Jacobian 和 Oracle 定义"；若改用 $\alpha=1$ 会与 Oracle/评价不一致。
   下文一律用 $u$ 表示带噪目标。
2. 任务书混合协方差 $\Sigma_k$ 为一般矩阵；本框架沿用 M3 的**逐节点标量条件**（$\Sigma_k=\sigma_k^2$）。
3. 任务书 §七要求 10 个配对 seeds；主实验与消融实验均用 **seed 0–9**（与 M3 的 0–4 数据种子一致，
   因此同 seed 数据完全相同，可跨阶段对齐）。

## 2. 基线与方法（统一实验矩阵）

| ID | 模型 | 说明 |
|---|---|---|
| A | Standard Diffusion | DSM only（M3 A 臂重训，10 seeds） |
| B | Oracle-JA Diffusion | DSM + λ_J L_J，Oracle 目标（上界） |
| C | Non-Oracle-JA Diffusion | DSM + λ_J L_J，冻结 MDN Teacher 目标 |
| D0 | NLL-only MDN | MDN NLL（分布拟合基线；同时作为本阶段所有需要 Teacher 的方法的唯一 Teacher 来源） |
| D1 | Jacobian-aware MDN | MDN NLL + λ_J L_J，目标 = D0 的 Jacobian（当前最强基线） |
| E | MDN Anchor + Residual Diffusion | $s=s_{\mathrm{MDN},\sigma}+r_\theta$，MDN 冻结 |
| F | MDN-conditioned Diffusion | $s=-\varepsilon_\theta(u,\sigma,c,\phi_{\mathrm{MDN}}(c))/\sigma$，MDN 冻结 |
| G | MDN Score Distillation | $\mathcal L=\mathcal L_{\mathrm{DSM}}+\beta\|\!s_S-s_T\|^2$，Teacher=D0（stop-grad） |
| H | MDN Initialization Diffusion | 兼容条件编码器从 D0 迁移初始化后训练 DSM |
| A0 | MDN Anchor only | = D0 的模型，作为 E 的消融记录（独立 run 记录，不重复训练） |
| A_wide | Parameter-matched Diffusion | 标准扩散加宽 hidden，使**可训练参数量匹配 F 的可训练扩散参数**（±5% 硬性要求）；E 的残差网络与 A 同构（无额外可训练容量），故 A 即 E 的容量对照，冻结 anchor 的成本单独计入 |
| A2 | E + Joint Fine-tuning | 从 E（即 A1）checkpoint 出发联合微调 MDN+残差 500 步（消融；anchor 用 D0 的**深拷贝**，不污染 D0 Teacher） |
| B2 | F + End-to-end | MDN 解冻联合训练（lr $1\times10^{-4}$，消融；MDN 用 D0 的**深拷贝**初始化，不污染 D0 Teacher） |
| B3 | F w/o original condition | 移除原始 $c$ 输入、仅用 MDN 特征（消融） |
| G_β∈{0.1,10} | Distillation β 消融 | 与主 G 相同流程，仅 β 不同（敏感性分析，不用于主实验选择） |
| H_frozen | H with frozen encoder | 迁移编码器冻结，仅训练其余部分（消融） |

- 每个方法**独立训练、独立记录**；A0 复用 D0 权重但独立记录与评价。
- 所有需要 Teacher 的方法（C、D1、E、F、G、H、A2、B2、B3、G_β、H_frozen）使用**同一个** D0 Teacher
  （每 (family, seed) 一个，只使用 Train 拟合、Val 选择 checkpoint、从不接触 Test）。
  **A2/B2 在各自的私有深拷贝上解冻训练**，D0 Teacher 在所有方法运行期间保持冻结且权重不变。
- Oracle 只用于 B 臂与评价真值；不得用于任何 Non-Oracle 方法的目标、选择或初始化。

## 3. 方法数学（摘要；推导见 M35_MATH.md）

### 3.1 E：MDN Score Anchor + Residual Diffusion

- $s_{\mathrm{hybrid}}(u,c,\sigma)=s_{\mathrm{MDN},\sigma}(u,c)+r_\theta(u,c,\sigma)$，MDN 参数冻结。
- 残差目标（与 M3 DSM 符号一致）：$r^\ast=-\varepsilon/\sigma-s_{\mathrm{MDN},\sigma}(u,c)$；
  $\mathcal L_{\mathrm{res}}=\mathbb E\|r_\theta-r^\ast\|^2$。
- $J_{\mathrm{hybrid}}=\partial_c s_{\mathrm{MDN},\sigma}+\partial_c r_\theta$（自动微分，含对 MDN 输入的链式传播）。
- A2 消融：从 E（A1）checkpoint 出发，联合目标 $\mathcal L=\mathbb E\|s_{\mathrm{MDN},\sigma}+r_\theta+\varepsilon/\sigma\|^2$
  再训练 500 步（MDN lr $1\times10^{-4}$，残差 lr $2\times10^{-3}$）。anchor 使用 D0 权重的深拷贝，
  因此 A2 的更新不改变 D0 Teacher。

### 3.2 F：MDN-conditioned Diffusion

- 特征 $\phi_{\mathrm{MDN}}(c)\in\mathbb R^{F}$：$\{\pi_k\}_{k=1}^{4}$、$\{\mu_k\}$、$\{\log\sigma_k\}$、
  混合熵 $-\sum\pi\log\pi$、条件均值 $\sum\pi_k\mu_k$、条件标准差 $\sqrt{\sum\pi_k(\sigma_k^2+\mu_k^2)-(\sum\pi_k\mu_k)^2}$、
  分量均值两两距离 $\binom{4}{2}=6$、log 尺度极差，共 $4+4+4+1+1+1+6+1=22$ 维。
- 网络：$\varepsilon_\theta=\mathrm{MLP}\big([u,\ c,\ \phi_{\mathrm{MDN}}(c),\ \mathrm{Fourier}_8(\sigma),\ \mathrm{emb}(\text{target})]\big)$；
  $s=-\varepsilon_\theta/\sigma$。
- MDN 参数冻结，但 $\phi_{\mathrm{MDN}}(c)$ 的计算图保留到 $c$（**冻结参数 ≠ detach 输入**），
  满足 $J=\partial_c s$ 的链式传播要求。
- B2：MDN 解冻（lr $1\times10^{-4}$），端到端训练 3000 步（MDN 从 D0 权重深拷贝初始化，D0 本身不变）；
  B3：移除网络输入中的原始 $c$（保留 $\phi(c)$）。

### 3.3 G：MDN Score Distillation（C1）

- Teacher $s_T=s_{\mathrm{MDN},\sigma}(u,c)$（D0，冻结，stop-grad）；Student $s_S=s_\theta(u,c,\sigma)$。
- $\mathcal L=\mathcal L_{\mathrm{DSM}}+\beta\mathbb E\|s_S-s_T\|^2$。
- β **预注册**：主实验固定 $\beta=1.0$（不做任何基于 Val/Test 的 β 选择）。
  G_β∈{0.1,10} 是敏感性消融，仅报告 β 对结果的影响；C1-3（不同噪声尺度）通过逐 band 指标报告，
  不额外训练。这样避免了"用 Val 选择 β"引入的额外选择自由度。

### 3.4 H：MDN-based Initialization（C2）

- 兼容条件编码器：`Linear(2N,128)-SiLU-Linear(128,128)`（与 MDN trunk 前两层形状完全一致）。
- 只迁移**形状兼容**的 MDN trunk 参数（`trunk[0].weight/bias`、`trunk[2].weight/bias`）；
  混合输出头（π/μ/logσ 头）**不迁移**（不兼容）。记录迁移参数名/形状/张量占比。
- C2 消融：C2-0 随机初始化（= H_random，独立记录）；C2-1 仅迁移不训练（评估初始化效果）；
  C2-2 = H 主实验（迁移+DSM 训练）；C2-3 迁移编码器冻结 vs 主实验（可微调）对照。
- 评价同时报告初期收敛（Val DSM@每 100 步的曲线）与最终 Score/Jacobian 指标。

## 4. 数据、seeds 与隔离

- seeds：**0–9**（10 个），每个 seed 的 DGP 参数、Train/Val/Test 轨迹、标准化、Oracle、评价输入、
  噪声采样协议对所有方法完全共享（同 seed 配对）。
- Train：训练 MDN/Teacher/Diffusion/所有融合模型；Val：checkpoint 选择、β 选择、配置冻结；
  Test：最终评价，仅由独立评价阶段读取（Test Guard）。
- 禁止：Test 选择 λ/β/结构/checkpoint/Teacher 训练；Oracle 用于 Non-Oracle 目标或选择。

## 5. 训练预算与公平性

- 统一：MDN 2000 更新；diffusion 类 3000 更新；batch 512；lr/wd/clip 同上；固定训练步数（所有对照臂同规则）。
- A2/B2 为消融：A2 = 500 步联合微调（起点 E checkpoint）；B2 = 3000 步端到端（随机初始化、
  MDN 从 D0 权重**深拷贝**初始化）；两者预算与主方法不同，只用于消融，不进入主对比。
- 记录：参数总量/可训练量、训练观测数、更新次数、batch、lr、噪声调度、训练/推理耗时、
  GPU 峰值显存、checkpoint 大小、相对 A 的计算成本；**Teacher 训练成本**（D0 的 2000 更新）
  单独计入所有需要 Teacher 的方法（`teacher_train_time_sec` / `total_train_time_sec`）；
  FLOPs 用 `torch.utils.flop_counter` 对单次 forward（score + MDN 特征）测量并报告。
- **参数匹配控制**：A_wide 的 hidden 宽度按 **F 的可训练扩散参数**（不含冻结 MDN）匹配，
  硬性要求偏差 ≤5%（配置 `m35.wide.tolerance=0.05`，不满足则实验报错而非静默退回）；
  宽度的搜索网格固定、预先写入配置，不基于结果调整。E 的残差网络与 A 同构（无额外可训练参数），
  因此 A 本身是 E 的可训练容量对照；E 的额外成本是冻结 D0 anchor，按 Teacher 成本计入效率对比。

## 6. 统一模型接口

所有 Score 模型（扩散/混合/蒸馏 Student/H）必须实现：

```python
def score(self, u, c, target, sigma) -> Tensor:      # s(u;c,σ)，B 维
def score_and_jacobian(self, u, c, target, sigma) -> (Tensor, Tensor)  # (s, J[..., N])
```

内部由 $\alpha=\sqrt{1-\sigma^2}$ 计算；MDN 类模型提供同语义接口（noisy MDN score）。评价代码只依赖该接口，
不因模型类型改变 Jacobian 定义。

## 7. 评价指标（四层，统一口径）

1. **条件分布拟合**：Test NLL（仅解析 MDN 类：D0/D1/A0；E/A2 报告 Anchor NLL 作诊断）；
   **CRPS/PICP 的跨臂比较统一使用同一个 PF-ODE 采样估计器**（所有模型，m=64 样本、100 步，
   `n_dist_samples=128` 条件/目标）；解析 MDN 臂额外报告闭式 CRPS/PICP/PIT KS 作为诊断
   （`crps_closed`/`picp90_closed`/`pit_ks`），但**跨臂主对比使用采样估计器**以避免"解析 vs 采样"
   估计器差异被误读为模型差异。采样估计的有限样本偏差在报告中量化并披露；不报告 PF-NLL
   （沿用 M0–M3 对该量的排除）。
2. **Score 准确性**：Score RMSE、Score Pearson（逐层/逐 band，复用 M3 口径）。
3. **Jacobian 敏感性**：cross-Pearson、cross-NRMSE、energy、full-Pearson、dependency AUROC/AUPRC、
   逐层/逐 band；**必须使用 M3 定义**。
4. **计算效率**：参数量、FLOPs/样本、训练/推理耗时、显存、checkpoint 大小、相对 A 成本，含 MDN 训练成本。
5. **分区域（mixture DGP）**：基于 Oracle 混合责任度定义
   Peak（$|\pi-0.5|>0.35$）、Interpeak/责任度重叠（$|\pi-0.5|\le0.1$）、Low-density（Oracle 条件密度低于
   Test 10% 分位）；报告区域内的 Score/Jacobian 误差。Interpeak 解释为**责任度重叠区**，不称几何峰谷。

## 8. 统计与报告

- 每族、每方法：10 个 seed 的 mean±SD；三族宏平均（先族内均值再等权）。
- 逐 seed 原始结果全部入 CSV/JSON；不删失败 seed；失败 run 记录原因与日志。
- 配对比较：同 seed 配对差、bootstrap 95% CI（10,000 次）、精确 sign-flip 置换 p 值；
  多方法比较用 Holm 校正；**显著性判定要求：Holm 校正后 p<0.05、配对 n≥8、CI 方向与假设一致**。
  报告效应量（Cohen's dz 或差值/σ）与逐 seed 值；不只凭均值判断显著；失败/缺失 seed 不删除，
  但会减少配对 n 并如实报告。
- 不得把同 seed 多 checkpoint 当独立样本；不得只报最好 seed。

## 9. 预注册判定规则

- **Q1/E（Anchor）**：E 同时显著优于 A 与 C（Holm p<0.05、n≥8、配对差 CI 不跨 0），
  且 mixture 上 cross-NRMSE 至少改善 **20%**（`q1_mixture_nrmse_improvement=0.20`），
  且 CRPS 相对 A 不退化（配对差 (E−A) 的 95% CI **上界** < **+5%** 的 A 臂 CRPS；
  配置键 `q1_crps_ci_lower_rel=-0.05` 表示"退化上限 5%"方向；v1.2 澄清了 v1.1 文本把该方向误写为
  "下界 > −5%"的问题，实现自 v1.1 起即按上界检查），
  且成本相对 A ≤ **3×**（`q1_cost_ratio_max=3.0`，成本=训练时间+Teacher 训练时间）→ 支持
  "MDN 解析敏感性可作为有效 Anchor"。若仅优于 A 而未优于 C → 结论限定为"改善 Diffusion，不证明优于 MDN"。
- **Q2/F（Feature）**：F 相对 A 的改善必须同时满足 (i) 显著（同上统计门），(ii) 在 mixture 上成立，
  (iii) B3（去掉原始条件）相对 F 显著退化且 B3 相对 A 无显著提升（证明信息来自 MDN 特征且需要原始条件），
  (iv) A_wide 参数匹配对照相对 A 无显著提升（排除容量效应；A_wide 匹配偏差必须 ≤5%）。
- **Q3/G（Distill）**：G 相对 A 显著改善 DSM/Score；若 G 相对 D1 无显著优势（≈D1 或更差），
  只能定位为**效率/拟合收益**，不得声称表达能力提升；需报告 Student–Teacher Score gap
  （`score_gap_rmse`；若 Student 输出≈Teacher 则说明仅复制）。
- **Q4/H（Init）**：H 与 H_random（C2-0，随机初始化同架构）比较；若仅早期收敛更快而最终指标无显著差异 →
  定位为训练效率优化，不是敏感性方法创新；报告 H_init_only 的初始 Val DSM 诊断。
- **Q5（融合 vs D1）**：对 E/F/G/H **分别**与 D1 做配对比较（macro cross-Pearson 为主、macro NRMSE
  与 mixture cross-Pearson 为辅），在 Q5 block 内 Holm 校正（12 项）；未显著超过则如实报告
  "MDN 仍是最佳敏感性学习模型"。**注意**：H vs A 不属于任何预注册 Q block，不得用未校正 p 值声称
  "H 显著优于 A"；H 的预注册证据是 H vs H_random 的初始化对比（Q4）。
  多重比较从"仅 BestHybrid vs D1"改为"全部融合臂 vs D1"是在 v1.1.1 实现中收紧的（避免按 Test 挑选
  最佳融合臂后再做未校正检验），v1.2 记录该澄清。
- **Q6（收益来源）**：由 A0/E/A2、A/F/B2/B3、A/G/G_β、H_random/H_init_only/H/H_frozen、
  A_wide 与统一预算共同归因（使用 M3.5 实际方法 ID）；不得把容量或预算差异归因于融合机制。
- 情形 A–F（任务书 §14）按上述规则自动归入；最终报告必须明确情形标签与证据。

## 10. 运行与复现

- 统一入口：`python scripts/run_m35.py`；支持 `--method`、`--dgp`、`--seeds`、`--smoke`、
  `--resume/--force`、`--stage {main,ablations,all}`。
- 每 run 目录 `artifacts/m35_runs/<method>/<dgp>/s<seed>/`：
  `config.json`、`config_sha256.txt`、`git_commit.txt`、`seed.json`、`run_status.json`、
  `checkpoint.pt`、`train_log.jsonl`、`val_metrics.json`、`test_metrics.json`、`efficiency.json`、`error.log`。
- 结果重聚合：`python scripts/reaggregate_m35.py`；独立分析：`python scripts/analyze_m35.py`。
- smoke 运行（`--smoke`）不计入正式结果，单独标记。

## 11. 交付物

代码（三架构 + C1/C2 + 基线 + 统一评价 + 调度/重聚合 + 8 类数学/隔离测试）、
实验（10-seed 全矩阵、分族/逐 seed/宏平均、Score/Jacobian/分布/效率/区域、消融、失败分析、配对统计）、
文档（本附录、`M35_MATH.md`、`M35_IMPLEMENTATION.md`、`M35_RESULTS.md`、`M35_ABLATION_REPORT.md`、
`M35_FAILURE_ANALYSIS.md`、`M35_FINAL_REPORT.md`）、Git 独立提交（保留 M0–M3 历史）。

## 12. 变更控制

本附录冻结后，任何方法/评价/预算/阈值改动必须：(1) 升版本并在此记录；(2) 说明受影响的 run；
(3) 重新生成受影响结果。禁止根据 Test 结果修改解释或删除方法。

### 版本记录

- **v1.0（初版冻结）**：M3.5 方法矩阵、预算、评价与 Q1–Q6 规则。
- **v1.1（独立复核后的修订；2026-11-30，正式结果生成前）**：
  1. A_wide 的匹配目标明确为 **F 的可训练扩散参数**，加入细网格与 ±5% 硬性校验；
     E 无额外可训练容量（残差网络与 A 同构），A 即其容量对照。
  2. A2/B2 改用 D0 Teacher 的深拷贝，杜绝消融训练污染共享 Teacher。
  3. β 固定为 1.0、不做 Val 选择；G_β 仅为敏感性消融。
  4. CRPS/PICP 的跨臂主对比统一为 PF-ODE 采样估计器；闭式值仅作解析臂诊断；不报告 PF-NLL。
  5. 统计显著性一律使用 Holm 校正 p、配对 n≥8 与 CI 方向；判定阈值写入配置
     `m35.stats.criteria`。
  6. Q2/Q3/Q4/Q6 的门槛显式接入（B3 退化、A_wide 容量对照、G vs D1、实际方法 ID）。
  7. informative mask 改为每 (family, seed) 从 Val+Oracle 计算（不再跨 seed 缓存）。
  8. run 记录增加 config SHA-256/git commit 溯源与 Teacher 训练成本；resume 校验 config hash；
     smoke 与正式运行目录隔离。
  受影响 run：v1.1 之前没有正式 Test 结果（只有 smoke），因此正式矩阵整体重跑；M0–M3 冻结结果不受影响。

- **v1.1.1（实现修订，正式结果已生成后、独立结果复核时登记；不改变任何判定）**：
  1. Q5 从"仅 BestHybrid vs D1"收紧为"E/F/G/H 分别 vs D1 + block 内 Holm"，避免按 Test 挑选最佳
     融合臂；H vs A 不属于预注册 block。
  2. resume 增加与**当前** per-family config hash 的比对（此前只比对 run 自身 status/checkpoint）。
  3. 聚合器修复 detection AUROC/AUPRC 字段映射、额外诊断字段进入宏平均、未完成矩阵兼容。
  4. 分析修复 macro 配对（按 seed 先族内平均；此前宏比较 n=0）、Q1 CRPS 方向、Q2 容量 pending 判据、
     Q5 多重比较、completion guard。
  5. 分布评价默认值改为 non-Test（`split="val"`, `allow_test=False`）；MDN 臂 trainable 参数元数据修正。
  6. run manifest 改为分阶段保存并合并，避免后一阶段覆盖前一阶段摘要。

- **v1.2（结果复核后的文本澄清；不重跑任何 run）**：
  1. 澄清 Q1 的 CRPS"不退化"条件为 **配对差 CI 上界 < +5%**（v1.1 文本误写下界；实现自 v1.1 起即按
     上界检查），并记录实测：`ci_low/A_CRPS=−12.8%`、`ci_high/A_CRPS=−6.0%`，即 E 的 CRPS 显著
     **优于** A；Q1 结论仍为 `improves_diffusion_only`（mixture NRMSE 12.2%<20% 独立否决）。
  2. 澄清 H vs A 不属于任何预注册 block（aggregation-level Holm p=0.334），报告不得以未校正 p
     声称"H 显著优于 A"；H 的显著证据仅为 H vs H_random（Q4）。
  3. 澄清闭式 PICP@90（解析 MDN 臂 ≈0.899）与 PF 采样 PICP（≈0.862）的差异来自 m=64 采样分位数的
     有限样本偏差，不解释为模型校准差异；跨臂只比较同一（采样）估计器。
  4. 正式证据生成代码版本：主矩阵 v1.1（`e7e069d`）、消融阶段 v1.1.1（`c34fd3d`）；v1.1.1/v1.2
     的修改不改变任何已生成 Test 指标，重聚合/分析结果与复核前逐字节一致（manifest 除外）。
  5. 记录 M0–M3 源码仅有两处向后兼容的设备/dtype 修复（`models/mdn.py::_col`、
     `data/oracle.py::conditional_*`），不改变计算语义；M0–M3 的证据/报告/协议/数学文档未被 M3.5 提交修改。

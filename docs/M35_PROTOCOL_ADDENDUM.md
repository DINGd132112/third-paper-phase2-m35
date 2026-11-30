# M3.5 协议附录（冻结 v1.0）：MDN-Diffusion 三种融合架构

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
| A_wide | Parameter-matched Diffusion | 加宽 hidden 使参数量匹配 F/E 的 Diffusion 控制实验 |
| A2 | E + Joint Fine-tuning | 从 A1(E) 出发联合微调 MDN+残差 500 步（消融） |
| B2 | F + End-to-end | MDN 解冻联合训练（lr $1\times10^{-4}$，消融） |
| B3 | F w/o original condition | 移除原始 $c$ 输入、仅用 MDN 特征（消融） |
| G_β∈{0.1,10} | Distillation β 消融 | 与主 G 相同流程，仅 β 不同 |
| H_frozen | H with frozen encoder | 迁移编码器冻结，仅训练其余部分（消融） |

- 每个方法**独立训练、独立记录**；A0 复用 D0 权重但独立记录与评价。
- 所有需要 Teacher 的方法（C、D1、E、F、G、H、A2、B2、B3、G_β、H_frozen）使用**同一个** D0 Teacher
  （每 (family, seed) 一个，只使用 Train 拟合、Val 选择 checkpoint、从不接触 Test）。
- Oracle 只用于 B 臂与评价真值；不得用于任何 Non-Oracle 方法的目标、选择或初始化。

## 3. 方法数学（摘要；推导见 M35_MATH.md）

### 3.1 E：MDN Score Anchor + Residual Diffusion

- $s_{\mathrm{hybrid}}(u,c,\sigma)=s_{\mathrm{MDN},\sigma}(u,c)+r_\theta(u,c,\sigma)$，MDN 参数冻结。
- 残差目标（与 M3 DSM 符号一致）：$r^\ast=-\varepsilon/\sigma-s_{\mathrm{MDN},\sigma}(u,c)$；
  $\mathcal L_{\mathrm{res}}=\mathbb E\|r_\theta-r^\ast\|^2$。
- $J_{\mathrm{hybrid}}=\partial_c s_{\mathrm{MDN},\sigma}+\partial_c r_\theta$（自动微分，含对 MDN 输入的链式传播）。
- A2 消融：从 A1 checkpoint 出发，联合目标 $\mathcal L=\mathbb E\|s_{\mathrm{MDN},\sigma}+r_\theta+\varepsilon/\sigma\|^2$
  再训练 500 步（MDN lr $1\times10^{-4}$，残差 lr $2\times10^{-3}$）。

### 3.2 F：MDN-conditioned Diffusion

- 特征 $\phi_{\mathrm{MDN}}(c)\in\mathbb R^{F}$：$\{\pi_k\}_{k=1}^{4}$、$\{\mu_k\}$、$\{\log\sigma_k\}$、
  混合熵 $-\sum\pi\log\pi$、条件均值 $\sum\pi_k\mu_k$、条件标准差 $\sqrt{\sum\pi_k(\sigma_k^2+\mu_k^2)-(\sum\pi_k\mu_k)^2}$、
  分量均值两两距离 $\binom{4}{2}=6$、log 尺度极差，共 $4+4+4+1+1+1+6+1=22$ 维。
- 网络：$\varepsilon_\theta=\mathrm{MLP}\big([u,\ c,\ \phi_{\mathrm{MDN}}(c),\ \mathrm{Fourier}_8(\sigma),\ \mathrm{emb}(\text{target})]\big)$；
  $s=-\varepsilon_\theta/\sigma$。
- MDN 参数冻结，但 $\phi_{\mathrm{MDN}}(c)$ 的计算图保留到 $c$（**冻结参数 ≠ detach 输入**），
  满足 $J=\partial_c s$ 的链式传播要求。
- B2：MDN 解冻（lr $1\times10^{-4}$），端到端训练 3000 步；B3：移除网络输入中的原始 $c$（保留 $\phi(c)$）。

### 3.3 G：MDN Score Distillation（C1）

- Teacher $s_T=s_{\mathrm{MDN},\sigma}(u,c)$（D0，冻结，stop-grad）；Student $s_S=s_\theta(u,c,\sigma)$。
- $\mathcal L=\mathcal L_{\mathrm{DSM}}+\beta\mathbb E\|s_S-s_T\|^2$。
- β 预注册：主实验 β=1.0；β∈{0.1,1.0,10.0} 的消融只用于 **Val** 上的选择（准则：Val 上
  Student 的 Jacobian 与 **数据驱动 Teacher Jacobian** 的 cross-NRMSE 最小——Teacher 为 data-driven，
  不使用 Oracle），并在 G_β 消融中报告。C1-3（不同噪声尺度）通过逐 band 指标报告，不额外训练。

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
- A2/B2 为消融：A2 = 500 步联合微调（起点 A1）；B2 = 3000 步端到端（起点随机初始化、MDN 用 D0 权重初始化）。
- 记录：参数总量/可训练量、训练观测数、更新次数、batch、lr、噪声调度、训练/推理耗时、
  GPU 峰值显存、checkpoint 大小、相对 A 的计算成本；FLOPs 用 `torch.utils.flop_counter` 对单次
  forward（score + MDN 特征）测量并报告。
- **参数匹配控制**：A_wide 的 hidden 宽度按参数量匹配 E（±5%）选择（预先计算，不基于结果）。

## 6. 统一模型接口

所有 Score 模型（扩散/混合/蒸馏 Student/H）必须实现：

```python
def score(self, u, c, target, sigma) -> Tensor:      # s(u;c,σ)，B 维
def score_and_jacobian(self, u, c, target, sigma) -> (Tensor, Tensor)  # (s, J[..., N])
```

内部由 $\alpha=\sqrt{1-\sigma^2}$ 计算；MDN 类模型提供同语义接口（noisy MDN score）。评价代码只依赖该接口，
不因模型类型改变 Jacobian 定义。

## 7. 评价指标（四层，统一口径）

1. **条件分布拟合**：Test NLL（仅解析 MDN 类：D0/D1/A0；混合 E 仅报告 Anchor NLL 作诊断）；
   CRPS（所有模型：MDN 用闭式混合 CRPS，Score 模型用 PF-ODE 采样估计）；
   PICP@90（所有模型）；PIT KS 统计量（解析 MDN 类）。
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
- 配对比较：同 seed 配对差、bootstrap 95% CI（10,000 次）；多方法比较用 Holm 校正；
  报告效应量（Cohen's d 或差值/σ）与逐 seed 值；不只凭均值判断显著。
- 不得把同 seed 多 checkpoint 当独立样本；不得只报最好 seed。

## 9. 预注册判定规则

- **Q1/E（Anchor）**：E 同时显著优于 A 与 C（配对差 CI 不跨 0），且 mixture 上 cross-NRMSE 至少改善 20%，
  且 CRPS 相对 A 不退化（CI 下界 > -5%），且成本相对 A ≤3× → 支持"MDN 解析敏感性可作为有效 Anchor"。
  若仅优于 A 而未优于 C → 结论限定为"改善 Diffusion，不证明优于 MDN"。
- **Q2/F（Feature）**：F 相对 A 的改善必须同时满足 (i) 显著（配对 CI 不跨 0），(ii) 在 mixture 上成立，
  (iii) B3（去掉原始条件）显著退化到 B0 水平附近（证明信息来自特征且需要原始条件），
  (iv) A_wide 参数量匹配对照无同样增益（排除容量效应）。
- **Q3/G（Distill）**：G 相对 A 显著改善 DSM/Score；最终 Jacobian 若 ≈D1 或更差，只能定位为效率/拟合收益，
  不得声称表达能力提升；需报告蒸馏后 Student 与 Teacher 的差异（若 Student 输出≈Teacher 则说明仅复制）。
- **Q4/H（Init）**：H 与 C2-0（随机初始化同架构）比较；若仅早期收敛更快而最终指标无显著差异 →
  定位为训练效率优化，不是敏感性方法创新。
- **Q5（融合 vs D1）**：BestHybrid vs D1 的配对差与 CI（重点 mixture）；未超过则如实报告。
- **Q6（收益来源）**：由 A0/A1/A2、B0/B1/B2/B3、C1-0/C1-1/C1-2、C2-0/C2-1/C2-2/C2-3、
  A_wide 与统一预算共同归因；不得把容量或预算差异归因于融合机制。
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

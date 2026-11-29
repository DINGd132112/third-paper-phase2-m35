# Phase II 冻结协议：Sensitivity-Aware Conditional Diffusion（M0–M3）

> 状态：**冻结（v1.3，2026-11-30 M0/M1/M2 评审后修订）**。本文件是本阶段唯一实验协议来源。
> 任何参数、定义或评价口径的改动都必须：(1) 修改本文件并升版本；(2) 在 `reports/` 留下 amendment 记录；
> (3) 重新生成受影响的结果。禁止静默修改。
>
> 依据：项目任务书（M0–M3 范围、数学约束、A/B/C/D 实验臂、Non-Oracle 限制）。
> 数学推导见 `docs/MATH.md`。
>
> **v1.3 变更记录（M1/M2/M3 评审闭环；M3 结论不受影响）**：
> 1. §6.2 informative-mask 的 cross-RMS 明确为**元素均方根**（对样本与 $j\ne i$ 维度取均值），
>    与 M0 起所有代码/证据一致；若按 v1.2 字面（先对 $j$ 求和）mixture 的 mask 会多 1 个尺度，
>    但代码与已冻结 mask 未变（gaussian 20 / mixture 0–14 / student_t 0–18）。
> 2. §6.3(7) 明确：band 指标必须先与 informative mask 求交（实现已修正）。
> 3. §6.4 明确总体结论的"三族一致"操作化：三族全 yes→yes，全 no→no，否则 `mixed`（实现已修正）。
> 4. §4 补记 λ_J pilot 的时序：pilot（Val-only）→ λ 写入配置并提交（9a876ae）→ 才开始 M3 Test 评价；
>    Q2/Q3 数值口径的文本澄清在 Test 评价已开始后补记，但代码语义在 Test 前已冻结（见 §4/§6.4）。
> 5. §5 补记：Q3 的 Teacher 质量门槛使用 **Val** 指标（teacher 不接触 Test；实现 `teacher_gate.split=val`）。
>
> **v1.2 变更记录（M0 评审闭环）**：
> 1. DGP 依赖机制 v1.1：三种族共享真值图，但分别为条件均值 / 高阶矩 / 条件尺度依赖。
> 2. §2 依赖统计量改为 $\mathbb E[J^2]$（v1.0 误写为 $(\mathbb E J)^2$）。
> 3. §6 冻结 headline 聚合口径（informative 尺度 / active target / per-level 宏平均 / seed 统计）、
>    Q1–Q3 阈值外置到 `configs/m3_jacobian.yaml::m3.criteria`、AUROC 降为次要观察指标、
>    informative mask 的 RNG/样本量/阈值冻结。
> 4. §4 λ_J 在 pilot 前不写具体值（配置中为 0.0 占位）。
> 5. §5 明确 split 采样器默认拒绝 Test（`allow_test=True` 仅 M3 最终评价使用）。
> 6. 测试范围与 MATH 的声明对齐（新增 schedule/loss/metrics/guard 单测）。

## 0. 范围

- 本阶段只做 M0–M3：条件扩散学习条件分布与 Score Jacobian，回答三个问题（§7.4）。
- **不做**：多变量因果图、PCMCI+/LiNGAM、CAL、Graph-conditioned Diffusion、Probability Flow NLL、
  完整异常检测系统、真实数据实验。
- 所有实验使用合成 DGP；Oracle 只用于合成数据上的上界诊断。

## 1. 数据生成过程（DGP，本阶段冻结）

> **设计原则（v1.1）**：三种 DGP 共享**同一个真值图**与同一阶数，但父变量影响子变量的**机制**不同：
> gaussian = 条件均值依赖；mixture = 高阶矩依赖；student_t = 条件尺度（方差）依赖。
> 这样可以直接检验"Score Jacobian 敏感性"能否发现矩统计量看不见的分布依赖。

### 1.1 结构

模型阶数 1 的平稳 Markov 过程，5 个节点（`N=5`）：2 个源节点 + 3 个目标节点。

$$
X_{t,k}=\phi_k X_{t-1,k}+\underbrace{\mathbf 1[\text{family}=\text{gaussian}]
\sum_{(j,k,b)\in E} b\,X_{t-1,j}}_{\text{仅 gaussian 族进入条件均值}}+\ \eta_{t,k}
$$

冻结参数：

| 节点 | 类型 | $\phi_k$ | 父节点  | 均值系数 $b$（仅 gaussian 族） | 尺度 $\varsigma_k$ |
|---:|---|---:|---|---:|---:|
| 0 | source | 0.6 | — | — | 0.5 |
| 1 | source | 0.5 | — | — | 0.5 |
| 2 | target | 0.5 | 0 | 0.8 | 1.0 |
| 3 | target | 0.4 | 1 | 0.9 | 1.0 |
| 4 | target | 0.5 | 0, 1 | 0.6, 0.6 | 1.0 |

真实依赖（滞后 1，源 → 目标）：$(0\to2)$、$(1\to3)$、$(0\to4)$、$(1\to4)$。跨节点真值矩阵
$A^\ast_{j,i}=\mathbf 1[j\to i]$（自滞后不计入，$A^\ast_{i,i}=0$）。
三种族的 $A^\ast$ **完全相同**。

父变量加权和：$w_k=\frac{1}{\sqrt{|\mathrm{Pa}(k)|}}\sum_{j\in\mathrm{Pa}(k)}X_{t-1,j}$；
单父节点即 $w_k=X_{t-1,j}$；无父节点（source）取 $w_k=0$。
$w_k$ 是 mixture / student_t 族中父变量影响高阶矩或尺度的入口；gaussian 族不使用 $w_k$。

### 1.2 创新分布族（三种 DGP，结构/真值图相同，依赖机制不同）

记 $\varsigma_k$ 为表中尺度，$w_k$ 为父加权和。

- **Gaussian（均值依赖）**：
  $\eta_{t,k}=\varsigma_k\,\xi,\quad \xi\sim\mathcal N(0,1)$。
  父变量只通过条件均值（$b$ 系数）影响目标；条件方差恒定。
- **Mixture（高阶矩依赖）**：矩匹配二分量混合，$\eta$ 的均值 0、方差 1 均与 $w$ 无关，
  但偏度/峰度随 $w$ 变化：
  $$
  \pi_k=\sigma\!\left(c_m\tanh w_k\right),\quad
  \mu_{k,1}=M(1-\pi_k),\quad \mu_{k,2}=-M\pi_k,\quad
  v_k=1-M^2\pi_k(1-\pi_k),
  $$
  $$
  \eta_{t,k}=\varsigma_k\left[\mu_{k,c}+\sqrt{v_k}\,\xi\right],\quad c\sim\mathrm{Bernoulli}(\pi_k),
  \quad \xi\sim\mathcal N(0,1).
  $$
  冻结：$c_m=2.0$，$M=1.5$。
  **注意**：条件均值、条件方差都与父变量无关；均值/方差/相关系数等低阶统计量**无法**检出该依赖。
- **Student-t（尺度依赖）**：
  $\eta_{t,k}=\varsigma_k\exp(a\tanh w_k)\,T_\nu,\quad T_\nu\sim t_\nu$，
  $a=1.0$，$\nu=5.0$。条件均值与父变量无关，但条件方差
  $\varsigma_k^2e^{2a\tanh w_k}\nu/(\nu-2)$ 随 $w$ 变化（异方差依赖）。

三种族中仅 gaussian 族条件均值包含父项；mixture / student_t 族的目标条件均值只含自滞后项，
父依赖分别只存在于高阶矩与条件尺度。标准化后三种族的仿真数据分布形态不同，但真值图一致。

### 1.3 轨迹与划分（独立轨迹）

| 划分 | 用途 | 步数 $T$ | 种子基数 `seed_base` |
|---|---|---:|---:|
| Train | Teacher / Diffusion / JA 训练 | 12000 | 10001 |
| Calibration | 预留给后续 Null 校准（本阶段只生成，不参与选择） | 4000 | 20001 |
| Validation | checkpoint 与超参数选择 | 4000 | 30001 |
| Test | M3 最终评价（只使用一次） | 4000 | 40001 |

- 每次生成先跑 burn-in 200 步后丢弃前 200 步。
- 实验 seed $s\in\{0,\dots,4\}$ 时，四个划分的随机种子分别为 `seed_base + s`，
  因此不同 seed、不同划分都是**相互独立的轨迹**（起始状态相同为全零不影响平稳性；burn-in 已丢弃）。
- 生成后断言：四个划分的种子互不相同；轨迹逐元素不相同（同 seed 可复现）。
- 标准化统计量（逐节点均值/标准差，`ddof=0`）**只在 Train 上拟合**，应用到全部划分。
- 条件与目标按第 $t$ 个时间步对齐：$c_t = \mathbf x_{t-1}$（标准化空间，$\mathbb R^5$），
  $y_{t,i}=x_{t,i}$（标准化空间，标量），$t\in[1,T-1]$。
- **Test 只在 M3 最终评价阶段被读取**；M0/M1/M2 的报告只使用 Val。

## 2. 噪声过程（VP）

前向过程（对标准化目标 $y$）：

$$
y_\sigma=\alpha(\sigma)y_0+\sigma\varepsilon,\qquad
\alpha(\sigma)=\sqrt{1-\sigma^2},\qquad \varepsilon\sim\mathcal N(0,1),
$$

即 VP 参数化 $\alpha^2+\sigma^2=1$。噪声尺度网格 $K=20$：

$$
\sigma_k=\sin\theta_k,\quad \alpha_k=\cos\theta_k,\quad
\theta_k=\frac{(k+1)\pi}{2(K+1)},\quad k=0,\dots,K-1.
$$

- 训练时 $k$ 连续采样：$k\sim\mathcal U[0,K-1]$，$\theta(k)=\frac{(k+1)\pi}{2(K+1)}$，$\alpha=\cos\theta,\sigma=\sin\theta$。
- 评价时使用全部 20 个离散网格点；headline 尺度索引 $\{2,9,16\}$（低/中/高噪声）。
- Score 参数化（**唯一约定**）：
  $$
  s_\theta(y;\sigma,c)=-\frac{\varepsilon_\theta(y,\sigma,c)}{\sigma}.
  $$
- Jacobian（条件敏感性）：
  $$
  J_\theta(y;\sigma,c)=\frac{\partial s_\theta(y;\sigma,c)}{\partial c}\in\mathbb R^{N}.
  $$
- 依赖统计量：$\displaystyle D_{j\to i}=\frac{1}{|\mathcal K_{\text{info}}|}\sum_{k\in\mathcal K_{\text{info}}}
  \frac1{|\mathcal S|}\sum_{s\in\mathcal S}\left(J_\theta(y_s;\sigma_k,c_s)^{(i)}_{j}\right)^2$
  （对样本与 informative 噪声尺度的 $J^2$ 取均值；$j$ 为条件维度，即源节点；
  $\mathcal K_{\text{info}}$ 见 §6；**注意是 $J^2$ 的均值，不是均值的平方**）。

## 3. 模型

### 3.1 MDN Teacher（M1）

- 输入：标准化条件 $c\in\mathbb R^5$ + 目标节点 one-hot（$\mathbb R^5$）。
- 输出：$K_{\text{mix}}=4$ 个分量的 $\log\pi_k,\mu_k,\log\varsigma_k$（$\log\varsigma$ 截断于 $[-8,3]$）。
- 条件密度：$p_T(y\mid c)=\sum_{k=1}^{K_{\text{mix}}}\pi_k(c)\,\mathcal N\!\left(y;\mu_k(c),\varsigma_k(c)^2\right)$。
- 训练损失：$-\frac1B\sum\log p_T(y_b\mid c_b)$（Train）。
- 加噪条件密度（Mixture 与高斯卷积，闭式）：
  $$
  p_{T,\sigma}(u\mid c)=\sum_k\pi_k\,\mathcal N\!\left(u;\alpha\mu_k,\ \alpha^2\varsigma_k^2+\sigma^2\right),
  $$
  加噪 Score：$s_{T,\sigma}(u\mid c)=\partial_u\log p_{T,\sigma}(u\mid c)$（闭式，见 MATH.md）；
  Teacher Score Jacobian $J_{T,\sigma}=\partial_c s_{T,\sigma}$ 用自动微分。
- 架构：`[128,128]` SiLU MLP；AdamW lr $2\times10^{-3}$，weight decay $10^{-4}$，batch 512，
  2000 步，梯度裁剪 5.0，每 100 步在 Val 固定 batch 上计算 NLL。
- **checkpoint 选择**：Val NLL 最小（只接触 Train/Val）。
- Teacher 只使用 Train 拟合；**不使用真实依赖矩阵、真实因果边标签、Test 数据**。

### 3.2 ε-Score Network（M2）

- 输入：$u\in\mathbb R$，$\sigma$ 的 Fourier 特征（8 个频率），标准化条件 $c\in\mathbb R^5$，目标节点 embedding（8 维）。
- 输出：$\varepsilon_\theta\in\mathbb R$（标量），加噪 Score 由 §2 的转换得到。
- 架构：`[128,128]` SiLU MLP；AdamW lr $2\times10^{-3}$，weight decay $10^{-4}$，batch 512，
  3000 步，梯度裁剪 5.0，每 100 步在 Val 固定 batch 上评估。
- **DSM Loss**：$\displaystyle L_{\mathrm{DSM}}=\mathbb E_{k,\varepsilon,y,c}\left[w(\sigma_k)\,\|\varepsilon-\varepsilon_\theta(u,\sigma_k,c)\|^2\right]$，
  本阶段冻结 $w(\sigma)\equiv1$。
- **checkpoint 选择**：Val DSM（A 臂）或 Val 总目标（B/C/D 臂各自的目标，见 §4）最小。
- 三种 DGP、5 个目标节点共享同一个网络（目标节点通过 one-hot/embedding 区分）。

## 4. 实验臂（独立实现）

| 臂 | 名称 | 训练目标 |
|---|---|---|
| **A** | Standard Diffusion | $L_{\mathrm{DSM}}$ |
| **B** | Oracle-Jacobian Diffusion | $L_{\mathrm{DSM}}+\lambda_J L_J$，$J$-target = **Oracle**（仅合成上界诊断） |
| **C** | Non-Oracle-Jacobian Diffusion | $L_{\mathrm{DSM}}+\lambda_J L_J$，$J$-target = **冻结的 MDN Teacher**（只在 Train 上拟合、无真实边标签、不接触 Test） |
| **D** | Jacobian-aware MDN baseline | MDN NLL $+\lambda_J L_J$，$J$-target = **冻结的 MDN Teacher**（与 C 完全相同的非 Oracle 监督信号；用于隔离"扩散 vs MDN"架构差异） |

- **Jacobian Loss（冻结形式）**：
  $$
  L_J=\mathbb E_{k,\varepsilon,y,c}\left[w_J(\sigma_k)\left\|W\odot\left(J_\theta(u;\sigma_k,c)-J_{\text{target}}(u;\sigma_k,c)\right)\right\|_2^2\right],
  $$
  本阶段冻结 $w_J\equiv1$，$W=I$（逐元素权重矩阵为恒等，不引入任何归一化）。
- **可比较性约束（必须满足）**：同一 batch 内，Oracle、Teacher、Diffusion 的 $J$ 都在
  **同一目标节点、同一条件 $c$、同一噪声尺度 $\sigma_k$、同一前向噪声样本 $\varepsilon$（因此同一 $u$）、
  同一 Score 参数化 $s=-\varepsilon/\sigma$** 下计算。实现上 $J_\theta=\partial_c s_\theta$、
  $J_{\text{target}}$ 是对应模型的 $\partial_c s_{\text{target}}$，均用 `torch.autograd.grad`。
- **$\lambda_J$ 冻结规则（预注册）**：在 M3 代码完成、正式运行前，用 **Val** 上的 pilot
  （候选 $\lambda_J\in\{10^{-3},3\times10^{-3},10^{-2},3\times10^{-2},10^{-1}\}$，
  DGP=gaussian，seed=0）选择：使 Val 上"cross-Jacobian 归一化 RMSE（对 Oracle）"最小的值，
  同时要求 Val DSM 相对 $\lambda_J=0$ 的退化不超过 5%。选定后写入 `configs/m3_jacobian.yaml`
  并在报告中记录；**Test 不参与该选择**。pilot 只用于冻结超参，不作为最终结果。
  pilot 之前配置文件中的 $\lambda_J$ 以 `0.0` 占位，禁止预填任何候选值。
  冻结后的值同时写入 `reports/results/m3/lambda_pilot.json`（含候选表、Val 指标与选择依据）。
- **D 臂细节**：MDN 结构同 §3.1；训练目标 = NLL $+\lambda_J L_J$；$J$-target 为冻结 Teacher 的
  $J_{T,\sigma}$。D 臂从随机初始化训练（不继承 Teacher 权重）。

## 5. 训练/选择/评价隔离

| 阶段 | 允许接触的数据 | 不允许 |
|---|---|---|
| 训练 M1 Teacher / M2-M3 各臂 | Train | Val/Cal/Test 用于梯度更新 |
| checkpoint 选择、$\lambda_J$ pilot | Val | Test；真实依赖矩阵用于 Non-Oracle 选择 |
| M0/M1/M2 报告指标 | Val（+ Train 诊断） | Test |
| M3 最终评价 | Test（一次性） | 用 Test 回改任何选择 |

- 每次运行记录：完整解析配置（YAML 快照）、配置 SHA-256、Git commit（含 dirty 标记与 dirty 路径列表）、
  实验 seed、随机数状态约定、checkpoint、JSONL 训练日志、Val 指标。checkpoint 内含 config hash 与 git commit。
- 所有实验可通过命令行复现（见 README）。
- **Test 守卫**：`SplitData.sample_batch/sample_conditions` 默认拒绝 Test 划分（抛 `PermissionError`）；
  只有 M3 最终评价显式传 `allow_test=True`。M0/M1/M2 的任何代码路径都不可能静默读取 Test。
- **Q3 Teacher 质量门槛**：使用 **Val** 指标（teacher 在 Train 上拟合、从不接触 Test）；
  M3 从冻结的 teacher checkpoint 在 Val 上重评并记录（`reports/results/m3/teacher_val/*.json`，`teacher_gate.split="val"`）。

## 6. 评价指标与聚合口径（M3 最终，Test）

### 6.1 固定抽样

对每个模型与每个 DGP 族，在 Test 上按**固定抽样**（每目标节点 $n_{\text{eval}}=2048$ 个时间点）评价：
- 条件采样：`rng = default_rng(eval.seed + 101*target)`，$c=x_{t-1}$，$y=x_t$（Test 轨迹）；
- 噪声采样：`torch.Generator.manual_seed(eval.seed + 100003*level + 7*target + 1)`，$\varepsilon\sim\mathcal N(0,1)$；
- $u=\alpha_k y+\sigma_k\varepsilon$。
因此同一 (目标节点 $i$, 条件 $c$, 噪声尺度 $\sigma_k$, 前向噪声 $\varepsilon$, $u$) 被所有模型/Oracle 共享，
满足任务书"相同目标、相同条件、相同噪声尺度、相同 Score 参数化"的可比较性约束。
`eval.seed=777`、`eval.n_samples=2048` 冻结在 `configs/base.yaml`。

### 6.2 informative 噪声尺度（预注册）

$\alpha(\sigma)\to0$ 时条件敏感性按 $\alpha$ 的幂次衰减。在 **Val** 上用 Oracle 计算每个尺度的 cross-RMS
（**元素均方根**：对样本与 $j\ne i$ 维度取均值，即 `sqrt(mean_{sample,j≠i} J*^2)`；v1.3 起明确）：
$$
\mathrm{RMS}_k=\sqrt{\mathbb E_{\text{样本}}\,\mathbb E_{j\ne i}\left[J^\ast_{j}\right]^2},
$$
若 $\mathrm{RMS}_k<10^{-3}$（`eval.informative_rms_threshold`）定义该尺度为"无信息尺度"，不纳入 headline 聚合
（仍逐尺度报告）。mask 计算冻结参数：**Val 划分、Oracle、`eval.n_probe=512`、`eval.seed=777`**；
按 DGP 族分别计算（M0 实测：gaussian 20 个、mixture 0–14、student_t 0–18）。
mask **只由 Oracle + Val 决定**，在任何模型 Test 结果产生之前固定；M0 报告保存逐族 mask，
M3 用相同代码与配置重新计算（确定性，结果一致）。

### 6.3 指标定义与聚合（唯一口径）

对目标节点 $i$、informative 尺度 $k\in\mathcal K_{\text{info}}$，在固定抽样上计算：

1. **active target 判定**：该 $(i,k)$ 上 Oracle cross-RMS（元素均方根，与 §6.2 同口径）
   $\sqrt{\mathbb E_{s,j\ne i}J^{\ast 2}_{j}}>10^{-10}$ 时称 active
   （本 DGP 下目标 0、1 恒为 inactive，仅目标 2–4 active）。cross 指标只在 active target 上聚合。
2. **cross-Jacobian Pearson**（逐 target/level）：$\mathrm{corr}\left(\{J_{\theta,j}\},\{J^\ast_{j}\}\right)$，
   在样本×$j\ne i$ 上展平；层内对 active targets 宏平均。
3. **cross-NRMSE**：$\|J_\theta-J^\ast\|_F/\|J^\ast\|_F$（$j\ne i$，逐 target/level；层内对 active targets 宏平均）。
4. **cross-energy ratio**：$\mathbb E[J_\theta^2]/\mathbb E[J^{\ast2}]$（同上）。
5. **score 精度**：$\sqrt{\mathbb E(s_\theta-s^\ast)^2}$ 与 Pearson（层内对所有 targets 宏平均；次要指标）。
6. **依赖矩阵**：$D_{j,i}=\frac1{|\mathcal S||\mathcal K_{\text{info}}|}\sum_{s,k}J_\theta^2$（样本与 informative 尺度），
   $j\ne i$；以 $A^\ast$ 为标签计算 AUROC/AUPRC（20 个跨节点对，4 条真边）——**次要观察指标，不作为 Q1–Q3 的判定条件**。
7. **聚合**：`overall` = informative 尺度上逐层宏平均后再对层等权平均；`band` = 该噪声带内（与
   informative 尺度取交集）逐层宏平均；seed 统计 = 5 个 seed 的 mean ± 样本标准差；
   总体（跨族）= 先按族求 seed 均值，再对族等权宏平均。

### 6.4 预注册判定规则

阈值冻结在 `configs/m3_jacobian.yaml::m3.criteria`（在 M3 首次读取 Test 之前写入并 commit）：

- **Q1：Standard Diffusion 能否学习条件敏感性？**
  - "是"：overall cross-Pearson $\ge$ `q1.cross_pearson_min` **且** cross-NRMSE $\le$ `q1.cross_nrmse_max`；
  - "部分"：cross-Pearson $\ge$ `q1.partial_pearson_min`；
  - 否则"否"。
- **Q2：Oracle-JA Diffusion 是否能够恢复真实 Jacobian？**
  - "是"：overall cross-Pearson $\ge$ `q2.cross_pearson_min` **且** cross-NRMSE $\le$ `q2.cross_nrmse_max`
    **且** overlap energy ratio $\in[$`q2.energy_min`$, $`q2.energy_max`$]$ **且** 相对 A 臂的 Pearson
    提升单元比例 $\ge$ `q2.improve_fraction_min`。**单元定义**：对每个 (seed, active target, noise band)
    计算该带内 informative 尺度上的平均 cross-Pearson，B 的单元值 > A 的单元值记为该单元提升；
    比例 = 提升单元数 / 可比单元总数。
  - "部分"：cross-Pearson $\ge$ `q2.partial_pearson_min`；
  - 否则"否"。
- **Q3：Non-Oracle-JA Diffusion 能否通过 Data-driven Teacher 学习敏感性？**
  - "是"：overall cross-Pearson $\ge$ `q3.cross_pearson_min` **且** cross-NRMSE $\le$ `q3.cross_nrmse_max`
    **且** 增益比例 $\rho\ge$ `q3.gain_fraction_min` **且** Teacher 自身 overall cross-Pearson
    （**Val** 指标，来自冻结 teacher checkpoint 的 Val 重评）$\ge$ `q3.teacher_pearson_min`。**增益比例定义**：先对每族取各臂 seed 平均的 overall cross-Pearson，
    $\rho_{\text{family}}=(C-A)/(B-A)$；总体 $\rho$ = 各族 $\rho_{\text{family}}$ 的等权平均
    （若 $B-A\le0$ 则该族无定义，报告 NaN 并注明）。
  - "部分"：cross-Pearson $\ge$ `q3.partial_pearson_min` 或 $\rho\ge$ `q3.partial_gain_fraction_min`；
  - 否则"否"。
- 判定以 3 个 DGP 族分别报告；**总体结论仅在三种族 verdict 完全一致时成立**
  （全 yes → yes；全 no → no；否则记为 `mixed` 并如实报告分族差异），不得只报总体。

## 7. 结果解释约定

- Oracle-JA 只作为合成数据上界诊断；**不得**把 Oracle 臂当作可用方法。
- Non-Oracle 臂的 Teacher 质量是先验上界：Non-Oracle 的 $J$ 精度不应期望超过 Teacher 自身
  （报告 Teacher 指标作为头雁）。
- "敏感性学习"与"依赖发现"分开：本阶段主要终点是 cross-Jacobian Pearson / NRMSE / energy ratio；
  依赖矩阵 AUROC/AUPRC 仅作**次要观察**（20 对、4 正样本，统计功效有限），不得用于 Q1–Q3 判定。
- 所有结果数字必须可由 `reports/` 下的 JSON/CSV 追溯；未跑过的写"未验证"。

## 8. 复现与产物

- 运行目录：`artifacts/runs/<run_id>/{config.yaml, config_hash.txt, git_commit.txt, manifest.json, checkpoint.pt, train_log.jsonl, val_metrics.json}`。
- 汇总：`reports/results/*.csv`、`reports/results/*.json`。
- 代码：`src/sadiff/`；测试：`tests/`；命令行：`scripts/`。
- 环境：Python 3.9、PyTorch 2.7.0.dev+cu128、RTX 5080（CUDA）；固定 Python/NumPy/Torch seed。
  GPU 训练在相同 seed 下允许极小的浮点非确定性，报告 mean±std。

## 9. 冻结参数速查

| 参数 | 值 |
|---|---|
| 节点数 / 阶数 | 5 / 1 |
| DGP 族 | gaussian, mixture ($c_m=2.0,M=1.5$), student_t ($\nu=5,a=1$) |
| 轨迹步数 | train 12000, cal/val/test 4000（burn-in 200） |
| 划分种子基数 | 10001 / 20001 / 30001 / 40001（+ seed） |
| 噪声尺度 | $K=20$，$\theta_k=(k+1)\pi/42$，$\sigma_k=\sin\theta_k$ |
| DSM 权重 | $w(\sigma)\equiv1$ |
| 条件维度 | $c=\mathbf x_{t-1}\in\mathbb R^5$ |
| Teacher | 4 分量 MDN，`[128,128]` SiLU，2000 步，batch 512，lr 2e-3 |
| Diffusion | `[128,128]` SiLU，σ-Fourier 8 维，node embedding 8 维，3000 步，batch 512，lr 2e-3 |
| 评价样本 | 每目标节点 2048，固定 RNG |
| 实验 seed | 0–4（5 seeds） |
| $\lambda_J$ | 由 §4 的 Val-only pilot 冻结 |

# Phase II 冻结协议：Sensitivity-Aware Conditional Diffusion（M0–M3）

> 状态：**冻结（v1.0）**。本文件是本阶段唯一实验协议来源。
> 任何参数、定义或评价口径的改动都必须：(1) 修改本文件并升版本；(2) 在 `reports/` 留下 amendment 记录；
> (3) 重新生成受影响的结果。禁止静默修改。
>
> 依据：项目任务书（M0–M3 范围、数学约束、A/B/C/D 实验臂、Non-Oracle 限制）。
> 数学推导见 `docs/MATH.md`。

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
- 依赖统计量：$\displaystyle D_{j\to i}=\mathbb E_{y,\sigma\in\mathcal K_{\text{info}}}\left[J_\theta(y;\sigma,c)_{j}\right]^2$
  （对样本与 informative 噪声尺度取均值；$j$ 为条件维度，即源节点；$\mathcal K_{\text{info}}$ 见 §6）。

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
- **D 臂细节**：MDN 结构同 §3.1；训练目标 = NLL $+\lambda_J L_J$；$J$-target 为冻结 Teacher 的
  $J_{T,\sigma}$。D 臂从随机初始化训练（不继承 Teacher 权重）。

## 5. 训练/选择/评价隔离

| 阶段 | 允许接触的数据 | 不允许 |
|---|---|---|
| 训练 M1 Teacher / M2-M3 各臂 | Train | Val/Cal/Test 用于梯度更新 |
| checkpoint 选择、$\lambda_J$ pilot | Val | Test；真实依赖矩阵用于 Non-Oracle 选择 |
| M0/M1/M2 报告指标 | Val（+ Train 诊断） | Test |
| M3 最终评价 | Test（一次性） | 用 Test 回改任何选择 |

- 每次运行记录：完整解析配置（YAML 快照）、配置 SHA-256、Git commit（含 dirty 标记）、实验 seed、
  随机数状态约定、checkpoint、JSONL 训练日志、Val 指标。checkpoint 内含 config hash 与 git commit。
- 所有实验可通过命令行复现（见 README）。

## 6. 评价指标（M3 最终，Test）

对每个模型与每个 DGP 族，在 Test 上按**固定抽样**（每目标节点 $n_{\text{eval}}=2048$ 个时间点，
固定 RNG seed）评价全部 20 个噪声尺度：

> **无信息尺度排除（预注册）**：噪声尺度是 VP 过程的一部分，$\alpha(\sigma)\to0$ 时条件敏感性
> 在理论上按 $\alpha$ 的幂次衰减。在 **Val** 上用 Oracle 计算每个尺度的 cross-RMS
> $$
> \mathrm{RMS}_k=\sqrt{\mathbb E_{\text{样本},i}\sum_{j\ne i}\left[J^\ast_{j}\right]^2},
> $$
> 若 $\mathrm{RMS}_k<10^{-3}$，定义该尺度为"无信息尺度"，不纳入 headline 聚合（仍逐尺度报告）。
> 该 mask **只由 Oracle 与 Val 决定**，在任何模型 Test 结果产生之前固定；排除的尺度列表写入 M3 报告。

1. **cross-Jacobian Pearson**：对每个目标节点 $i$ 与尺度 $k$，取样本×源维度（$j\ne i$）展平后的
   Pearson 相关；再对目标节点取平均。同时报告按噪声带（低 $k\in[0,7)$、中 $k\in[7,14)$、
   高 $k\in[14,20)$）的平均。
2. **normalized RMSE（cross）**：$\ \mathrm{NRMSE}=\|J_\theta-J^\ast\|_F/\|J^\ast\|_F$（$j\ne i$，逐目标/尺度），
   再对目标平均。
3. **energy ratio（cross）**：$\ \mathbb E[J_\theta^2]/\mathbb E[J^{\ast 2}]$（同上聚合）。
4. **依赖矩阵与检测**：$D_{j,i}=\mathbb E_{\text{样本},\sigma}[J_\theta^2]$，$j\ne i$；
   以 $A^\ast$ 为标签计算 AUROC / AUPRC（20 个跨节点对，4 条真边）。
5. **Score 精度（M2 辅助）**：$\mathrm{RMSE}(s_\theta,s^\ast)$ 与 Pearson，逐尺度。
6. **Teacher 质量（M1）**：Val 上 NLL（对 Oracle 的 NLL 差）、加噪 Score RMSE、$J$ 的 Pearson/NRMSE。

所有指标在 5 个 seed 上报告 mean ± std（样本标准差）；同时逐 DGP 族与总体平均。
**预注册判定规则**（在 M3 首次读取 Test 之前冻结；headline 指标只在 informative 尺度上聚合）：

- **Q1：Standard Diffusion 能否学习条件敏感性？**
  - 答"是"：overall cross-Pearson $\ge0.80$ **且** cross-NRMSE $\le0.60$ **且** 依赖 AUROC $\ge0.90$；
  - 答"部分"：cross-Pearson $\ge0.50$ 或 AUROC $\ge0.75$，但不满足"是"；
  - 否则答"否"。
- **Q2：Oracle-JA Diffusion 是否能够恢复真实 Jacobian？**
  - 答"是"：overall cross-Pearson $\ge0.95$ **且** cross-NRMSE $\le0.25$ **且** energy ratio $\in[0.8,1.25]$，
    且相对 A 臂在 $\ge90\%$ 的 (seed, 目标, 噪声带) 单元上 Pearson 提升；
  - 答"部分"：cross-Pearson $\ge0.85$ 或 cross-NRMSE $\le0.40$；
  - 否则答"否"。
- **Q3：Non-Oracle-JA Diffusion 能否通过 Data-driven Teacher 学习敏感性？**
  - 答"是"：overall cross-Pearson $\ge0.90$ **且** cross-NRMSE $\le0.40$ **且**
    相对 A 的 Pearson 增益 $\ge90\%$ 的（B 相对 A 的增益）**且** Teacher 自身 cross-Pearson $\ge0.90$；
  - 答"部分"：cross-Pearson $\ge0.80$ 或增益比例 $\ge50\%$；
  - 否则答"否"。
- 若任一 DGP 族上结论相反，必须报告分族结论与总体结论的差异，不得只报总体。

## 7. 结果解释约定

- Oracle-JA 只作为合成数据上界诊断；**不得**把 Oracle 臂当作可用方法。
- Non-Oracle 臂的 Teacher 质量是先验上界：Non-Oracle 的 $J$ 精度不应期望超过 Teacher 自身
  （报告 Teacher 指标作为头雁）。
- "敏感性学习"与"依赖发现"分开：本阶段只回答 Jacobian 学习/恢复；依赖发现的 AUROC 作为
  观察指标（小图，20 对），不作为本阶段主要终点。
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

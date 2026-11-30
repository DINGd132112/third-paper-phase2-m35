# M3.5 数学定义与推导（MDN-Diffusion 融合）

> 与 `M35_PROTOCOL_ADDENDUM.md` 配套。所有公式是本阶段实现与单元测试的判定依据；
> M0–M3 的冻结定义（`docs/MATH.md`）继续有效，本文件只补充新阶段内容。

## 1. 记号与冻结前向

- 条件 $c\in\mathbb R^N$（$N=5$，标准化），目标 $y\in\mathbb R$（标准化标量），噪声尺度
  $\sigma\in(0,1)$，$\alpha=\alpha(\sigma)=\sqrt{1-\sigma^2}$，$\alpha^2+\sigma^2=1$。
- 前向：$u=y_\sigma=\alpha y+\sigma\varepsilon$，$\varepsilon\sim\mathcal N(0,1)$。
- Score：$s(u;\sigma,c)=\partial_u\log p_\sigma(u\mid c)$，参数化 $s_\theta=-\varepsilon_\theta/\sigma$。
- Jacobian：$J=\partial_c s\in\mathbb R^N$（对标准化条件求导，与 M3 完全一致）。
- 记 $\partial_u$ 为对标量 $u$ 的导数；$\nabla_c$ 为对 $c$ 的梯度（行向量约定按 PyTorch 输出）。

## 2. MDN 的条件分布与带噪 Score

### 2.1 条件混合密度

$$
p_{\mathrm{MDN}}(y\mid c)=\sum_{k=1}^{K}\pi_k(c)\,\mathcal N\!\left(y;\mu_k(c),\varsigma_k(c)^2\right),
\quad \sum_k\pi_k=1,\ \varsigma_k>0 .
$$

### 2.2 带噪密度（与高斯卷积的闭式）

由 $u=\alpha y+\sigma\varepsilon$：
$$
p_{\mathrm{MDN},\sigma}(u\mid c)=\int p_{\mathrm{MDN}}(y\mid c)\,\mathcal N(u;\alpha y,\sigma^2)\,dy
=\sum_{k=1}^{K}\pi_k\,\mathcal N\!\left(u;\alpha\mu_k,\ \alpha^2\varsigma_k^2+\sigma^2\right).
$$
（若取 $\alpha=1$ 即任务书字面的 $\Sigma_k+\sigma^2I$；本实现按冻结 VP 取 $\alpha(\sigma)$，见协议 §1.1。）
记 $V_k=\alpha^2\varsigma_k^2+\sigma^2$，$m_k=\alpha\mu_k$。

### 2.3 带噪 Score（闭式）

$$
s_{\mathrm{MDN},\sigma}(u\mid c)
=\sum_{k=1}^{K}\omega_k\left(-\frac{u-m_k}{V_k}\right),\qquad
\omega_k=\frac{\pi_k\mathcal N(u;m_k,V_k)}{\sum_l\pi_l\mathcal N(u;m_l,V_l)}
=\mathrm{softmax}_k\left(\log\pi_k-\frac{(u-m_k)^2}{2V_k}-\frac12\log V_k\right).
$$
实现：`models/mdn.py::teacher_noised_score`（log-domain softmax）。

### 2.4 Score Jacobian

$$
J_{\mathrm{MDN},\sigma}=\partial_c s_{\mathrm{MDN},\sigma}
=\sum_k\left[\omega_k\left(\frac{m_k-u}{V_k}\right)\partial_c\omega_k
+\omega_k\,\partial_c\!\left(\frac{m_k-u}{V_k}\right)\right],
$$
其中 $m_k,V_k,\omega_k$ 均依赖 $c$。实现用自动微分（对 $c$ 建图、Teacher 参数冻结），
单元测试与中心差分对照。注意：**冻结参数 ≠ detach 输入**。

## 3. 方法 E：MDN Score Anchor + Residual Diffusion

### 3.1 混合 Score 与残差目标

$$
s_{\mathrm{hybrid}}(u;c,\sigma)=s_{\mathrm{MDN},\sigma}(u;c)+r_\theta(u,c,\sigma).
$$
真实 Score 的 DSM 最优解为 $s^\ast=-\varepsilon/\sigma$（条件期望意义）。故残差的最优解为
$r^\ast=s^\ast-s_{\mathrm{MDN},\sigma}$，即
$$
r^\ast=-\frac{\varepsilon}{\sigma}-s_{\mathrm{MDN},\sigma}(u;c).
$$
损失：$\mathcal L_{\mathrm{res}}=\mathbb E\|r_\theta-r^\ast\|^2$。

**无偏性**：$\mathbb E[r^\ast\mid u,c]=\mathbb E[-\varepsilon/\sigma\mid u,c]-s_{\mathrm{MDN},\sigma}
=s^\ast(u;c)-s_{\mathrm{MDN},\sigma}$，故回归的单样本目标无偏（方差较大，训练时按 batch 平均）。

**与 A 臂的可比性披露**：在 VP 参数化下 $\varepsilon=-s\sigma$，因此 $r^\ast=-\varepsilon/\sigma-s_{\mathrm{MDN},\sigma}$
等价于在 **Score 空间**做残差 DSM；相对于 A 臂的 ε-空间未加权 DSM，这对应 $1/\sigma^2$ 加权的 Score 目标。
E/A2 与 A 的对比必须在这一口径差异下解释（报告 §7 效率与逐 band 指标），不得把权重差异误读为结构收益。

### 3.2 Jacobian 分解

$$
J_{\mathrm{hybrid}}=\partial_c s_{\mathrm{MDN},\sigma}+\partial_c r_\theta
=J_{\mathrm{MDN},\sigma}+J_{r}.
$$
单元测试：`score_and_jacobian` 返回的 $J$ 与"两分支分别求导再相加"一致（$<10^{-10}$ float64），
且残差网络输出恒零时 $s_{\mathrm{hybrid}}=s_{\mathrm{MDN},\sigma}$、$J_{\mathrm{hybrid}}=J_{\mathrm{MDN},\sigma}$。

### 3.3 A2 联合微调

从 A1 的 (MDN, r) 参数出发，最小化混合 Score 的 DSM：
$$
\mathcal L_{\mathrm{joint}}=\mathbb E\left\|s_{\mathrm{MDN},\sigma}(u;c)+r_\theta(u,c,\sigma)+\frac{\varepsilon}{\sigma}\right\|^2
$$
训练 500 步（MDN lr $1\times10^{-4}$，残差 lr $2\times10^{-3}$）。该目标等价于对完整混合 Score 做 DSM，
因此最优解为真实 Score（若模型容量足够）。

## 4. 方法 F：MDN-conditioned Diffusion

### 4.1 特征

$$
\phi_{\mathrm{MDN}}(c)=\Big[\{\pi_k\}_{k},\{\mu_k\}_{k},\{\log\varsigma_k\}_{k},
\mathcal H(\pi),\ \bar\mu,\ \bar\varsigma,\ \{|\mu_k-\mu_l|\}_{k<l},\ \max_k\log\varsigma_k-\min_k\log\varsigma_k\Big],
$$
其中 $\mathcal H(\pi)=-\sum_k\pi_k\log\pi_k$，$\bar\mu=\sum_k\pi_k\mu_k$，
$\bar\varsigma=\sqrt{\sum_k\pi_k(\varsigma_k^2+\mu_k^2)-\bar\mu^2}$（混合总标准差）。
$K=4$ 时维度 $4+4+4+1+1+1+6+1=22$。

### 4.2 条件 Score 与链式 Jacobian

$$
\varepsilon_\theta=\varepsilon_\theta\big(u,\ \sigma,\ c,\ \phi_{\mathrm{MDN}}(c)\big),\qquad
s_\theta=-\varepsilon_\theta/\sigma .
$$
$$
J_\theta=\partial_c s_\theta
=-\frac1\sigma\left[
\frac{\partial\varepsilon_\theta}{\partial c}
+\frac{\partial\varepsilon_\theta}{\partial\phi}\,\partial_c\phi_{\mathrm{MDN}}(c)
\right].
$$
实现要点：MDN 参数 `requires_grad_(False)`（冻结），但 `phi` 由 `mdn(c)` 前向计算、对 `c` 建图；
`c` 需 `requires_grad_(True)` 才能得到梯度。B3（移除原始 $c$）时网络输入只含 $\phi(c)$ 与 $u,\sigma$，
此时 Jacobian 仅由第二项贡献；若 B3 显著退化→原始 $c$ 仍提供独立信息。

## 5. 方法 G：MDN Score Distillation

Teacher $s_T=s_{\mathrm{MDN},\sigma}(u;c)$（stop-grad），Student $s_S=-\varepsilon_\theta/\sigma$。
$$
\mathcal L=\mathcal L_{\mathrm{DSM}}+\beta\,\mathbb E\left\|s_S-s_T\right\|^2 .
$$
- 两项在同一 $(u,c,\sigma)$ 上计算（噪声尺度严格对齐），Teacher 参数冻结、目标 detach。
- 最优 Student（两项都满足时）是 Teacher；若 Student 容量足够且 DSM 项权重足够，最终 Student 的
  Score 分布可以接近 Teacher，但**不会超过** Teacher 的敏感性信息量（Teacher 是数据驱动上界）。
  因此若 G 只达到 D1 水平，只能解释为效率/拟合收益，不能声称表达能力提升。

## 6. 方法 H：MDN 初始化

- MDN trunk：`Linear(2N,128) → SiLU → Linear(128,128) → SiLU → heads`（$2N=10$）。
- 兼容条件编码器（diffusion）：`Linear(2N,128) → SiLU → Linear(128,128)`，输入同为 $[c,\text{onehot}(i)]$。
- 只迁移 `trunk[0]`（10×128, 128）与 `trunk[2]`（128×128, 128）两对参数；混合输出头
  （$\pi/\mu/\log\varsigma$ 三组 $128\times4$ 权重）**不迁移**。
- 迁移比例：$\rho=\frac{\#\,\text{transferred params}}{\#\,\text{all diffusion params}}$（记录到 run 记录）。
- 其余部分（score 分支、Fourier σ 编码、输出层）使用与 A 相同的默认初始化。

## 7. 分布指标

### 7.1 混合高斯闭式 CRPS

$$
\mathrm{CRPS}(F,y)=\mathbb E|X-y|-\frac12\mathbb E|X-X'|,
$$
对 $X\sim\sum_k\pi_k\mathcal N(\mu_k,\varsigma_k^2)$：
$$
\mathbb E|X-y|=\sum_k\pi_k\Big[(\mu_k-y)\big(2\Phi(z_k)-1\big)+2\varsigma_k\varphi(z_k)\Big],\quad z_k=\frac{y-\mu_k}{\varsigma_k},
$$
$$
\mathbb E|X-X'|=\sum_{k,l}\pi_k\pi_l\,\mathbb E|N(\mu_k-\mu_l,\ \varsigma_k^2+\varsigma_l^2)|
=\sum_{k,l}\pi_k\pi_l\Big[s_{kl}\sqrt{\tfrac{2}{\pi}}e^{-m_{kl}^2/(2s_{kl}^2)}
+m_{kl}\big(2\Phi(m_{kl}/s_{kl})-1\big)\Big],
$$
$m_{kl}=\mu_k-\mu_l$，$s_{kl}=\sqrt{\varsigma_k^2+\varsigma_l^2}$。

### 7.2 PF-ODE 采样（Score 模型，用于 CRPS/PICP）

对冻结 VP 参数化 $\alpha^2+\sigma^2=1$，概率流 ODE 在 $\sigma$ 时间下为
$$
\frac{dy}{d\sigma}=-\frac{\sigma}{\alpha(\sigma)^2}\Big(y+s(y;\sigma,c)\Big).
$$
（校验：目标 $\mathcal N(0,1)$ 时 $s=-y$，$dy/d\sigma=0$，采样恒等；目标 $\delta_0$ 时 $s=-y/\sigma^2$，
$dy/d\sigma=y/\sigma\Rightarrow y\propto\sigma$，正确。）
采样：从 $\sigma_0=0.995$ 取 $y\sim\mathcal N(0,1)$（此时 $\alpha\approx0$，边际近似先验），
按 $\sigma$ **对数网格**递减（生产配置 $M=100$ 步；smoke 配置 20 步）Euler 积分到 $\sigma_{\min}=10^{-3}$；
$y$ 即近似 $p(y\mid c)$ 的样本。**该采样只用于分布指标，不用于任何 NLL 或选择。**
所有模型（含解析 MDN 臂）都用同一采样器、同样的 $m$ 与步数计算 CRPS/PICP，保证跨臂可比。

### 7.3 CRPS 的采样估计与校准

- 采样版：$\widehat{\mathrm{CRPS}}=\frac1m\sum_i|x_i-y|-\frac{1}{2m^2}\sum_{i,j}|x_i-x_j|$（生产配置 $m=64$）。
  对 MDN 闭式实现，做单元测试：采样估计在 $m\to\infty$ 时收敛到闭式（$m=4096$ 时误差 <0.02）；
  有限 $m$ 的采样偏差在报告中量化（同一估计器用于所有臂，配对比较中偏差基本抵消）。
  **偏差方向与量级（独立复核实测，N(0,1) 目标、$m=64$、$M=100$ 步）**：$\widehat{\mathrm{CRPS}}$
  向上偏约 **+0.008（+3.4%）**；该偏差对所有臂同号同量级，故只影响分布指标的绝对值，不影响配对比较。
  报告分布指标的绝对水平时须注明"PF 采样估计（$m=64$）"并引用此偏差量级。
- 校准：PICP@90 = $\Pr\{y\in[\hat q_{0.05},\hat q_{0.95}]\}$。跨臂主报告使用 PF 采样分位数（同一估计器）；
  该估计器在 $m=64$ 下的期望覆盖率约 **0.8745（低于名义 0.90）**，解析 MDN 臂额外报告精确分位数的
  PICP 与 PIT KS 作为诊断（`picp90_closed`/`pit_ks`）；报告披露该有限样本偏差，不能把它解释为
  模型不确定性校准差异。

### 7.4 Score/Jacobian 指标

完全沿用 M3 `docs/MATH.md` §7 与 `PROTOCOL.md` §6：固定 eval 输入、informative mask、
active targets、per-level/band/overall、dependency AUROC（次要）。

### 7.5 分区域（mixture）

用 Oracle 的混合责任度 $\pi(c)$（2 分量；$\pi$ 为第一个分量的权重）定义：
- Peak：$|\pi-0.5|>0.35$；
- Interpeak / responsibility-overlap：$|\pi-0.5|\le0.1$（两个分量责任度接近，解释为**责任度重叠区**）；
- Low-density：Oracle 条件密度 $p(y\mid c)<$ Test 上的 10% 分位。
每区域内报告 Score RMSE 与 Jacobian cross-Pearson/NRMSE（固定 eval 输入，同一 seed）。

## 8. 统计

- 配对 seed 差 $d_s=M^{(1)}_s-M^{(2)}_s$（$s=0..9$），报告 $\bar d$、bootstrap 95% CI（10,000 次）、
  效应量 $d/\sigma_d$（Cohen's $d_z$）。
- 多方法比较：对 (方法, 指标) 族做 Holm 校正（family-wise 0.05）。
- 不删失败 seed；失败 run 在聚合中保留（若指标缺失，配对样本数 n 减少并注明）。

## 9. 单元测试的独立预期值（摘要）

| 测试 | 独立预期 |
|---|---|
| noisy MDN score vs 数值差分 | $\|\hat s-\partial_u\log p_\sigma\|<10^{-6}$（float64） |
| noisy MDN score vs 直接卷积 quad | 密度相对误差 $<10^{-8}$；score 误差 $<10^{-6}$ |
| MDN 解析 score vs 自动微分 | 二者在 float64 下 $<10^{-12}$ |
| MDN score Jacobian vs 有限差分 | $<10^{-7}$ |
| 残差为零 → hybrid = anchor | 逐元素 $<10^{-12}$ |
| hybrid Jacobian = 两分支 Jacobian 之和 | $<10^{-10}$ |
| 蒸馏 Teacher/Student 噪声尺度对齐 | 同一 $u,\sigma,c$ 下 teacher 目标为 $s_T(u)$；换 $\sigma$ 时二者同步变化 |
| 初始化只迁移兼容参数 | 迁移集合 = {trunk[0], trunk[2]}；输出头 weights 不变；形状断言 |
| F 的梯度回传 | $J$ 与有限差分 $<10^{-7}$；MDN 参数 `.grad is None`（冻结） |
| Test Guard | 默认拒绝 Test 采样；`allow_test=False` 时抛 `PermissionError` |

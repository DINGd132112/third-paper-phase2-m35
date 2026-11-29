# MATH：数学定义、推导与实现约定（M0–M3）

> 与 `docs/PROTOCOL.md` 配套。所有实现必须与本文件一致；本文件中的公式是单元测试的判定依据。

## 1. 记号

- 数据：$\mathbf x_t\in\mathbb R^N$（$N=5$），条件 $c_t=\mathbf x_{t-1}$，目标 $y_t=x_{t,i}$（标量）。
- 标准化（只用 Train 拟合）：逐节点均值 $\mu_k$、标准差 $\varsigma^{\text{std}}_k$，
  $\tilde y=(y-\mu_i)/\varsigma^{\text{std}}_i$，$\tilde c_k=(c_k-\mu_k)/\varsigma^{\text{std}}_k$。
  下文所有 $y,c$ 默认指**标准化空间**的量（省略波浪号）。
- VP 前向：$u=y_\sigma=\alpha y_0+\sigma\varepsilon$，$\alpha=\alpha(\sigma)=\sqrt{1-\sigma^2}$，$\varepsilon\sim\mathcal N(0,1)$。
- 条件密度 $p(y\mid c)$；加噪条件密度 $p_\sigma(u\mid c)=\int p(y\mid c)\,\mathcal N(u;\alpha y,\sigma^2)\,dy$。
- Score：$s(y;\sigma,c)=\partial_u\log p_\sigma(u\mid c)$（在 $u$ 处），Score Jacobian：
  $J(y;\sigma,c)=\partial_c s(y;\sigma,c)\in\mathbb R^{N}$。
- ε 参数化：$s_\theta=-\varepsilon_\theta/\sigma$ ⇔ $\varepsilon_\theta=-\sigma s_\theta$。

## 2. 条件分布族

### 2.1 原始空间

记条件定位 $m(c)$：**gaussian 族** $m_G(c)=\phi y_{\text{own}}+\sum_{(j,i,b)\in E}b\,c_j$（含父项）；
**mixture / student_t 族** $m_0(c)=\phi y_{\text{own}}$（不含父项，父变量只通过 $w$ 进入创新分布）。
（$y_{\text{own}}$ 为同节点滞后 1 的取值。）

**Gaussian（均值依赖）**：$y\mid c\sim\mathcal N(m_G(c),\ \varsigma^2)$，条件方差恒定。

**Mixture（高阶矩依赖）**：
$$
p(y\mid c)=\pi\,\mathcal N(m_0+\mu_1,v)+(1-\pi)\,\mathcal N(m_0+\mu_2,v),
$$
其中 $\pi=\sigma(c_m\tanh w)$，$\mu_1=M(1-\pi)$，$\mu_2=-M\pi$，$v=1-M^2\pi(1-\pi)$。
因此条件均值 $m_0(c)$、条件方差 $\varsigma^2$ 均与 $w$ 无关，$w$ 只改变高阶形态（偏度/峰度）。

**Student-t（尺度依赖）**：$y\mid c=m_0(c)+\varsigma\exp(a\tanh w)\,T_\nu$，$T_\nu\sim t_\nu$；
条件均值 $m_0(c)$ 与 $w$ 无关，条件方差 $\varsigma^2e^{2a\tanh w}\,\nu/(\nu-2)$ 随 $w$ 变化。

三种族共享同一真值图 $A^\ast$（source→target 四条边），但依赖机制不同（均值 / 高阶矩 / 尺度）。

### 2.2 标准化空间的参数（Oracle 的精确变换）

由 $\tilde y=(y-\mu_i)/\varsigma^{\text{std}}_i$、$\tilde c_k=(c_k-\mu_k)/\varsigma^{\text{std}}_k$：

- Gaussian：$\tilde y\mid\tilde c\sim\mathcal N\!\left(\frac{m_G(\mu+\varsigma^{\text{std}}\odot\tilde c)-\mu_i}{\varsigma^{\text{std}}_i},\ \left(\frac{\varsigma}{\varsigma^{\text{std}}_i}\right)^2\right)$。
- Mixture：分量均值/方差做同一仿射变换（$\pi$ 不变）：
  $\tilde\mu_{k}=\frac{m_0+\varsigma_k\mu_k-\mu_i}{\varsigma^{\text{std}}_i}$，
  $\tilde v_k=\frac{\varsigma_k^2 v_k}{\varsigma^{\text{std},2}_i}$（$v_k$ 为矩匹配后的分量方差）。
- Student-t：$\tilde m=\frac{m_0-\mu_i}{\varsigma^{\text{std}}_i}$，$\tilde\varsigma=\frac{\varsigma}{\varsigma^{\text{std}}_i}$，
  $\tilde y\mid\tilde c=\tilde m+\tilde\varsigma e^{a\tanh w}T_\nu$。

实现：`StandardizedConditional` 在标准化空间直接给出 $(loc,scale)$ 或 $(loc,\pi,\mu,\mathrm{var})$，
因此**后续所有 Score/Jacobian 均在标准化空间定义**，与 Trainer/Teacher/Diffusion 的输入空间一致；
$J$ 的真值按标准化空间解释（非零性不受逐维仿射变换影响）。

## 3. 加噪条件密度（前向卷积）

由 $u=\alpha y+\sigma\varepsilon$：
$$
p_\sigma(u\mid c)=\int p(y\mid c)\,\frac1{\sqrt{2\pi}\sigma}\exp\!\left[-\frac{(u-\alpha y)^2}{2\sigma^2}\right]dy
=\frac1\alpha\,\mathbb E_{z\sim\mathcal N(0,1)}\left[p\!\left(\frac{u-\sigma z}{\alpha}\,\middle|\,c\right)\right].
$$

### 3.1 Gaussian（闭式）

$p_\sigma(u\mid c)=\mathcal N\!\left(u;\alpha loc,\ \alpha^2\varsigma^2+\sigma^2\right)$，
$$
s(u;\sigma,c)=-\frac{u-\alpha loc}{\alpha^2\varsigma^2+\sigma^2}.
$$

### 3.2 Mixture（闭式）

令 $V_k=\alpha^2\varsigma_k^2+\sigma^2$：
$$
p_\sigma(u\mid c)=\sum_k\pi_k\,\mathcal N(u;\alpha\mu_k,V_k),\qquad
s=\sum_k \omega_k\left(-\frac{u-\alpha\mu_k}{V_k}\right),
\quad
\omega_k=\frac{\pi_k\mathcal N(u;\alpha\mu_k,V_k)}{\sum_{l}\pi_l\mathcal N(u;\alpha\mu_l,V_l)}.
$$

### 3.3 Student-t（Gaussian scale mixture + Gauss–Laguerre 积分）

$T_\nu=Z\sqrt{W}$，$W=\nu/\chi^2_\nu=\nu/(2G)$，$G\sim\mathrm{Gamma}(\nu/2,1)$，$Z\sim\mathcal N(0,1)$。
给定 $G$，
$$
u-\alpha loc=\sqrt{\alpha^2\varsigma^2W+\sigma^2}\;Z',
$$
因此
$$
p_\sigma(u\mid c)=\int_0^\infty \mathcal N\!\left(u;\alpha loc,\ \alpha^2\varsigma^2\frac{\nu}{2g}+\sigma^2\right)\frac{g^{\nu/2-1}e^{-g}}{\Gamma(\nu/2)}\,dg .
$$
令 $a=\nu/2$，Gauss–Laguerre 节点/权重 $\{(x_i,w_i)\}_{i=1}^{128}$（$\int_0^\infty e^{-g}h(g)dg\approx\sum_iw_ih(x_i)$）：
$$
p_\sigma(u\mid c)\approx\sum_{i=1}^{128}\underbrace{\frac{w_ix_i^{a-1}}{\Gamma(a)}}_{\textstyle W_i}
\,\mathcal N\!\left(u;\alpha loc,\ V_i\right),\qquad
V_i=\alpha^2\varsigma^2\frac{\nu}{2x_i}+\sigma^2,
$$
$$
s=\sum_i\tilde\omega_i\left(-\frac{u-\alpha loc}{V_i}\right),\quad
\tilde\omega_i=\mathrm{softmax}_i\left(\log W_i+\log\mathcal N(u;\alpha loc,V_i)\right).
$$
实现用 `logsumexp` 防下溢；$\log W_i=\log w_i+(a-1)\log x_i-\mathrm{lgamma}(a)$，
$\sum_i W_i=1-3.4\times10^{-7}$（128 节点，实测；相对密度误差 $<10^{-6}$ 量级）。
**数值验证（M0 实测，见 `tests/test_conditionals.py` 与 `reports/M0_report.md`）**：
- 与独立参考（直接对 $t$ 或 $\Gamma$-scale-mixture 的 `scipy.integrate.quad`）比较：
  在全部 20 个噪声尺度、条件尺度 $0.4$–$1.3$、密度 $\ge10^{-6}$ 的区域，
  密度相对误差 $\le10^{-4}$（实测典型 $\le2\times10^{-6}$），Score 绝对误差 $\le10^{-6}$ 量级；
- **尾部限制**：在极端尾部（密度 $\lesssim10^{-10}$，例如 $|u-\alpha loc|\gtrsim8\alpha\varsigma$），
  有限节点 Gauss–Laguerre 的相对误差会增大（可到 $10^{-2}$ 量级）；
  M0 报告记录逐族实测的 `student_t_tail_max_rel_err`（诊断项，不是 gate）。
  对 M1–M3 的影响：这些尾部样本在训练/评价中的权重可忽略（Score 本身量级大，误差相对小）；
- numpy `laggauss` 在节点数 $\ge256$ 时数值失效，故本实现固定 128 节点。

## 4. Score Jacobian 与链式法则

### 4.1 定义

$J(y;\sigma,c)=\partial_c s(y;\sigma,c)\in\mathbb R^N$。Oracle 的 $J$ 通过自动微分
`torch.autograd.grad(s.sum(), c)` 得到（$s$ 的公式见 §3，$\partial_c$ 精确到浮点）；
Teacher/Diffusion 的 $J$ 同样通过自动微分。

### 4.2 标准化与逐维仿射

标准化是逐维仿射。若在原始空间有 $s^{\text{raw}}(y^{\text{raw}};c^{\text{raw}})$，则
$$
\tilde s=\varsigma^{\text{std}}_i\,s^{\text{raw}},\qquad
\tilde J_j=\varsigma^{\text{std}}_i\,\varsigma^{\text{std}}_j\,J^{\text{raw}}_j .
$$
实现上不做双向变换，而是在标准化空间**直接构造**条件分布参数（§2.2），因此上式自动满足；
单元测试用标准化空间的最大似然参数手工核对（`tests/test_oracle.py::test_gaussian_params_std_matches_manual`）
与有限差分验证（`test_noised_score_jacobian_matches_finite_difference`）。

### 4.3 可比较性（任务书核心约束）

同一 batch、同一 $(i,c,\sigma,\varepsilon)$ 下：

- Teacher 的加噪 Score：$s_{T,\sigma}=-\varepsilon_T/\sigma$，其中
  $\varepsilon_T=-\sigma s_{T,\sigma}$（由 §3.2 的闭式 $s_{T,\sigma}$ 定义）；
- Diffusion 的加噪 Score：$s_{\theta,\sigma}=-\varepsilon_\theta/\sigma$；
- Oracle：$s^\ast$ 由 §3 闭式/积分给出。

三者在同一 (目标, 条件, 噪声尺度) 下，且都以 $-\varepsilon/\sigma$ 参数化，因此目标、条件、尺度、
参数化完全一致；$J$ 的差只来自模型对条件分布的近似误差。DSM 最优点满足
$\varepsilon^\ast(u)=-\sigma s^\ast(u)$（§5），所以 L_DSM 的最优解正好是 Oracle Score，
这与 §3 的 Oracle 定义一致（单元测试验证）。

## 5. DSM 最优性与 Score 转换

DSM：$L_{\mathrm{DSM}}(\theta)=\mathbb E_{y,c,\sigma,\varepsilon}\|\varepsilon-\varepsilon_\theta(\alpha y+\sigma\varepsilon,\sigma,c)\|^2$。
对固定 $u$，最优 $\varepsilon_\theta$ 是 $\mathbb E[\varepsilon\mid u,c,\sigma]$：
$$
\varepsilon^\ast(u,c,\sigma)=\frac{u-\alpha\,\mathbb E[y\mid u,c,\sigma]}{\sigma}
=-\sigma\,\partial_u\log p_\sigma(u\mid c)=-\sigma s^\ast(u;\sigma,c).
$$
对 Gaussian 条件：$\mathbb E[y\mid u]=\Big(\frac{\alpha\varsigma^2}{\alpha^2\varsigma^2+\sigma^2}\Big)(u-\alpha loc)+loc$，
代入得 $\varepsilon^\ast=\dfrac{\sigma(u-\alpha loc)}{\alpha^2\varsigma^2+\sigma^2}$，即
$-\sigma s^\ast$（§3.1）。测试用该式验证 Score 转换与 DSM 的一致性。

## 6. Jacobian-aware Loss

$$
L=L_{\mathrm{DSM}}+\lambda_J L_J,\qquad
L_J=\mathbb E\left[w_J(\sigma)\left\|W\odot(J_\theta-J_{\text{target}})\right\|_2^2\right],
\quad W=I,\ w_J\equiv1 .
$$

$J$-target 由冻结的 Oracle（B 臂）或冻结的 Teacher（C/D 臂）给出，target 计算时对模型参数/条件
取 `detach`，只作为回归目标。

### 6.1 二阶自动微分

$J_\theta=\partial_c s_\theta$，$s_\theta=-\varepsilon_\theta/\sigma$，因此
$J_\theta=-\frac1\sigma\partial_c\varepsilon_\theta$。
$J_\theta$ 对网络参数 $\theta$ 的梯度需要二阶自动微分：
`grad(s.sum(), c, create_graph=True)` 后对 $L_J$ 调用 `backward()`（PyTorch 支持）。
单元测试：`tests/test_jacobian_loss.py` 用 float64 有限差分验证
$\varepsilon_\theta$ 对 $c$ 的自动微分 Jacobian（误差 $<10^{-8}$）。

### 6.2 梯度结构性质（写入梯度诊断）

$\partial J_\theta/\partial b=0$（$b$ 为 $\varepsilon_\theta$ 输出层偏置），因此 $L_J$ 对输出层偏置
**没有梯度**；该偏置只由 $L_{\mathrm{DSM}}$ 训练。梯度诊断必须记录：
$\|g_{\mathrm{DSM}}\|$、$\|g_J\|$、二者余弦相似度、每个参数是否从 $L_J$ 得到非零梯度
（`diag/loss_split_grads.jsonl`）。若 $\lambda_J$ 过大导致 $\cos(g_{\mathrm{DSM}},g_J)<0$ 且
$\|g_J\|\gg\|g_{\mathrm{DSM}}\|$，说明 $J$ 项主导训练，需要报告。

## 7. 依赖统计量

$$
D_{j,i}=\frac1{|\mathcal S|\,|\mathcal K_{\text{info}}|}\sum_{s\in\mathcal S}\sum_{k\in\mathcal K_{\text{info}}}
\left(J_{\theta}(y_s;\sigma_k,c_s)_j\right)^2,\qquad j\ne i .
$$

- $\mathcal S$：Test 上固定抽样的 2048 个时间点（每目标节点独立固定 RNG）；
- $\mathcal K_{\text{info}}$：informative 噪声尺度（由 **Val** 上的 Oracle cross-RMS $\ge10^{-3}$ 固定，
  见 PROTOCOL §6；$\sigma\to1$ 端 $\alpha\to0$，条件敏感性按 $\alpha$ 幂次衰减，属无信息尺度）；
- 真值矩阵 $A^\ast_{j,i}$ 见 PROTOCOL §1.1（4 条边 / 20 个跨节点对）；
- 以 $D_{j,i}$ 为分数、$A^\ast$ 为标签计算 AUROC/AUPRC。
- 该统计量对幅度敏感（因此同时报告 energy ratio）；Pearson/NRMSE 才是 Jacobian 恢复的主指标。

## 8. 噪声尺度网格

$$
\theta_k=\frac{(k+1)\pi}{2(K+1)},\quad \sigma_k=\sin\theta_k,\quad \alpha_k=\cos\theta_k,\quad K=20.
$$

$\sigma$ 范围 $[\sin(\pi/42),\sin(20\pi/42)]\approx[0.0747,0.9972]$，与 $\alpha$ 对称。
训练时连续采样 $k\sim\mathcal U[0,K-1]$（等价于在 $\theta\in[\pi/42,20\pi/42]$ 上线性插值）。
恒等式 $\alpha^2+\sigma^2=\cos^2\theta+\sin^2\theta=1$ 是 VP 的定义；单元测试断言
$|\alpha^2+\sigma^2-1|\le10^{-12}$（float64）。

## 9. 数值实现约定

| 项 | 约定 |
|---|---|
| dtype | 训练 float32（GPU）；数学测试 float64 |
| Gauss–Laguerre | 128 节点，模块级常量，禁止 ≥256（numpy 实现会数值失效） |
| t 族密度/Score | 一律 log-domain + `logsumexp`/`softmax`；$\sigma>0$ 严格 |
| 标准化 | 只用 Train 拟合；std 下限 $10^{-3}$ 防止退化 |
| 有限差分校验 | float64，中心差分，$h=10^{-5}$（float32 下二阶差分会放大舍入误差） |
| seed | `seed_everything(seed)` 固定 Python/NumPy/Torch；每 run 记录 seed |
| checkpoint | 保存 `state_dict` + config hash + git commit + val 指标 |

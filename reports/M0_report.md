# M0 报告：Experimental Foundation

**状态**：实现完成，全部单元测试通过，M0 验证运行通过；**等待独立评审**（未经评审不进入 M1）。
**代码提交**：`43852da`（M0 foundation；本报告随后单独提交）。
**运行配置哈希**：`1360aadaca8db7aefe32d8a53f00d375ca02da8e7e8be006835e8434cd80bfd5`（`configs/m0_foundation.yaml` 解析后）。
**环境**：Windows / Python 3.9.13 / PyTorch 2.7.0.dev+cu128 / RTX 5080（M0 用 CPU float64）。
**协议**：`docs/PROTOCOL.md`（冻结 v1.1）、`docs/MATH.md`。

---

## 1. 本里程碑范围

按任务书 M0 要求实现并验证：

1. 项目基础目录与工程骨架（YAML 配置、模块解耦、CLI、运行 manifest、checkpoint 约定）；
2. 三种 DGP：Gaussian / Mixture / Student-t，共享同一真值滞后图，依赖机制不同；
3. Train / Calibration / Validation / Test **独立轨迹**划分 + 仅 Train 拟合的标准化；
4. Oracle 条件密度、Oracle 加噪条件 Score、Oracle Score Jacobian（标准化空间，解析/数值精确）；
5. 数学单元测试（有限差分、数值积分、标准化链式法则、真/假边精确性、划分独立性）。

**不做**：Teacher、Diffusion、Jacobian-aware 训练（M1–M3）；因果图/真实数据/异常检测（任务书 §8）。

## 2. 新增文件清单

| 类别 | 文件 |
|---|---|
| 配置 | `configs/base.yaml`（全部冻结超参）、`configs/m0_foundation.yaml`、`configs/m1_teacher.yaml`、`configs/m2_diffusion.yaml`、`configs/m3_jacobian.yaml` |
| 文档 | `docs/PROTOCOL.md`（协议冻结）、`docs/MATH.md`（数学推导）、`README.md`、`pyproject.toml` |
| 数据/数学核心 | `src/sadiff/data/dgp.py`、`data/splits.py`、`data/conditionals.py`、`data/oracle.py`、`data/__init__.py` |
| 配置/复现 | `src/sadiff/config.py`、`reproducibility.py`、`log_utils.py` |
| 模型/评价 | `src/sadiff/models/schedule.py`、`src/sadiff/evaluation/metrics.py` |
| 实验/CLI | `src/sadiff/experiments/m0.py`、`src/sadiff/cli/common.py`、`scripts/run_m0.py` |
| 测试 | `tests/conftest.py`、`test_config.py`、`test_dgp.py`、`test_splits.py`、`test_conditionals.py`、`test_oracle.py` |
| 运行产物 | `reports/logs/m0_foundation.log`、`reports/results/m0_foundation.json`、`reports/results/m0_oracle_sensitivity.csv` |

运行产物目录 `artifacts/runs/m0_foundation_s0_*/`（不入库）：`config.yaml`、`config_hash.txt`、`git_commit.txt`、`manifest.json`、`m0_metrics.json`。

## 3. 关键数学实现说明（详见 `docs/MATH.md`）

1. **前向过程**：$u=\alpha(\sigma)y_0+\sigma\varepsilon$，$\alpha(\sigma)=\sqrt{1-\sigma^2}$（VP，$\alpha^2+\sigma^2=1$）；
   噪声尺度 $\theta_k=(k+1)\pi/(2(K+1))$、$\alpha_k=\cos\theta_k$、$\sigma_k=\sin\theta_k$，$K=20$。
   Score 唯一约定 $s_\theta=-\varepsilon_\theta/\sigma$；Jacobian $J_\theta=\partial_c s_\theta$。
2. **DGP 依赖机制**：三种族共享真值图 $(0\to2),(1\to3),(0\to4),(1\to4)$，但
   - gaussian：父项进入条件均值（$\phi x_{\text{own}}+\sum b x_{\text{parent}}$），条件方差恒定；
   - mixture：条件均值/方差与父变量无关；矩匹配二分量的混合权重 $\pi=\sigma(c_m\tanh w)$ 依赖父变量，
     依赖只在高阶矩（偏度/峰度）；
   - student_t：条件均值与父无关；条件尺度 $\varsigma e^{a\tanh w}$ 依赖父变量（异方差）。
   $w_k$ 为父滞后值的等权平均（除以 $\sqrt{|\mathrm{Pa}|}$）。
3. **Oracle 加噪密度**：Gaussian / Mixture 闭式（$V_k=\alpha^2\varsigma_k^2+\sigma^2$，score 为后验加权）；
   Student-t 用 Gaussian scale mixture：$T_\nu=Z\sqrt{\nu/\chi^2_\nu}$，给定 $G\sim\mathrm{Gamma}(\nu/2,1)$
   有 $p_\sigma(u|c)=\int\mathcal N(u;\alpha loc,\alpha^2\varsigma^2\nu/(2g)+\sigma^2)\,d\Gamma(g)$，
   用 **128 节点 Gauss–Laguerre 积分** + `logsumexp`/`softmax` 在 log 域实现（防下溢）。
4. **标准化**：逐节点均值/标准差仅用 Train 拟合；Oracle 直接在标准化空间给出条件参数（逐维仿射的
   Jacobian 链式法则自动满足），因此 $J$ 与所有模型的输入空间一致，满足"同目标/同条件/同尺度/同参数化"。
5. **真值图性质**：非边方向 $\partial s/\partial c_j$ 在解析上恒为 0；真边方向非零。M0 用该性质做
   "非边精确零"与"真边非零"的强化测试。
6. **无信息噪声尺度**：$\alpha\to0$ 端条件敏感性按 $\alpha$ 幂次衰减，用 Val 上 Oracle
   cross-RMS $<10^{-3}$ 定义无信息尺度（mixture 排除 15–19，student_t 排除 19，gaussian 无排除），
   该 mask 预注册在协议 §6，不读取任何模型 Test 结果。

## 4. 单元测试与运行日志

```text
$env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider
59 passed in 5.79s
```

覆盖点（每个族 3 个 DGP 全参数化）：

| 测试文件 | 验证内容 |
|---|---|
| `test_config.py` (8) | YAML defaults 合并、CLI override、配置哈希敏感性、非法配置拒绝、快照往返 |
| `test_dgp.py` (14) | 参数解析、真值图、采样确定性/有限性、平稳性、混合/τ 创新矩、
 **三种依赖机制的统计判别**（均值/方差/偏度分层检验） |
| `test_splits.py` (7) | 独立轨迹种子、仅 Train 标准化、划分相关性、batch 对齐、确定性 |
| `test_conditionals.py` (12) | 条件/加噪密度与 Score 有限差分、与直接卷积/独立 scale-mixture 积分对比、GL 权重归一 |
| `test_oracle.py` (18) | 标准化参数手工核对、$\partial_c s$ 有限差分、非边精确 0、真边非零、batch/逐目标一致、
 Gaussian Jacobian 解析式、依赖机制参数判别 |

**M0 运行日志**：`reports/logs/m0_foundation.log`（包含配置哈希、四个划分种子、逐族检查与结果写入）。
**复现**：`cd phase2; $env:PYTHONPATH='src'; python scripts/run_m0.py`。

## 5. M0 验证结果

### 5.1 数学正确性（float64；Val 划分）

| DGP | score FD 最大误差 | Jacobian FD 最大误差 | Student-t 密度积分相对误差 | 非边最大 \|J\| | 真边 max mean\|J\| | 真边 min mean\|J\|（高噪声端） |
|---|---:|---:|---:|---:|---:|---:|
| gaussian | 1.61e-10 | 4.51e-11 | — | **0.0** | 0.672 | 1.84e-02 |
| mixture | 1.31e-10 | 3.03e-10 | — | **0.0** | 0.440 | 1.66e-05 |
| student_t | 1.06e-09 | 7.24e-10 | 1.28e-06 | **0.0** | 1.370 | 2.03e-03 |

容差：score FD `1e-6`、Jacobian FD `1e-5`、t 密度 `1e-4`、非边 `<1e-10` —— **全部通过**。
（真边 min 出现在 $\alpha\approx0.075$ 的最高噪声端，属预期的 $\alpha$ 幂次衰减，见 §3.6。）

### 5.2 划分独立性与标准化

- 四个划分种子：`train=10001, cal=20001, val=30001, test=40001`（+ 实验 seed）；
- 与 Train 的最大 |Pearson|：gaussian ≤0.055、mixture ≤0.059、student_t ≤0.063 → 独立轨迹；
- Train 标准化后逐节点均值最大偏差 ≤3e-2（浮点），标准差偏差 ≤1e-10；
- 标准化统计量（均值/标准差）写入 JSON 与运行 manifest。

### 5.3 Oracle 条件敏感性（Val，20 个跨节点对；真边 4 条）

| DGP | 真边 $D_{j\to i}$（低/中/高噪声带，×10²） | 非边 $D$ | 依赖 AUROC | informative 尺度 |
|---|---|---|---:|---:|
| gaussian | 0→2: 35.3 / 10.6 / 1.19；1→3: 34.8 / 11.8 / 1.44；0→4: 20.3 / 5.9 / 0.65；1→4: 17.4 / 5.1 / 0.56 | 全 0 | 1.000 | 0–19 |
| mixture | 0→2: 22.0 / 1.02 / 0.0047；1→3: 17.6 / 1.03 / 0.0053；0→4: 11.9 / 0.56 / 0.0024；1→4: 9.9 / 0.47 / 0.0020 | 全 0 | 1.000 | 0–14 |
| student_t | 0→2: 133.4 / 15.1 / 0.77；1→3: 109.9 / 14.6 / 0.83；0→4: 66.4 / 7.3 / 0.35；1→4: 56.0 / 6.2 / 0.29 | 全 0 | 1.000 | 0–18 |

（$D$ 单位为 ×10²，即表值乘以 $10^{-2}$；完整逐对数据见 `reports/results/m0_oracle_sensitivity.csv`。）

**解读**：Oracle 在三种依赖机制下都给出严格为零的非边与显著非零的真边，且 mixture / student_t 的
非零敏感性并不来自条件均值（M0 的统计检验确认二者条件均值与父变量无关）——这为 M3 回答
"扩散能否学到矩统计量看不见的敏感性"提供了干净的真值基础。

## 6. M0 Gate 判定

| Gate | 条件 | 结果 |
|---|---|---|
| M0-G1 | score / Jacobian 有限差分在容差内 | ✅ |
| M0-G2 | Student-t 加噪密度与独立积分在容差内 | ✅ 1.28e-06 |
| M0-G3 | 非边 Jacobian 精确为 0，真边显著非零 | ✅ |
| M0-G4 | 四路独立轨迹 + 仅 Train 标准化 | ✅ |
| M0-G5 | `pytest tests` 全过 | ✅ 59 passed |

## 7. 未解决问题 / 已知边界

1. **Calibration 划分本阶段只生成不使用**：协议预留给后续 Null 校准；M0–M3 的选择只用 Val。
2. **高噪声端无信息尺度**：mixture 在 level≥15、student_t 在 level 19 的 Oracle cross-RMS <1e-3，
   不纳入 headline 聚合（预注册）；逐尺度结果仍报告。
3. **依赖检测的 AUROC 在 20 对抗性极端（4 正/16 负）**：本阶段只用作观察指标，不作为主要终点；
   主要终点是 Jacobian Pearson/NRMSE（M3）。
4. **M0 的 DGP 参数只冻结在 YAML**：任何修改都会改变 config hash 并使旧结果失效（协议 §0 的变更控制）。
5. `scripts/run_m0.py` 末尾的 summary 打印不写入日志文件（日志仅包含 logger 输出）；结果 JSON 为权威来源。

## 8. 复现

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python -m pytest tests -q -p no:cacheprovider          # 59 passed
python scripts/run_m0.py                               # M0 验证 + reports/results/*
```

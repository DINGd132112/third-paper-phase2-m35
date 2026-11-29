# M0 报告：Experimental Foundation

**状态**：实现完成 → 独立评审 `PASS-WITH-MINOR`（两路，无 blocking）→ 评审发现已闭环 → **M0 签核通过，允许进入 M1**。
**代码提交**：`e850758`（M0 评审闭环 + 协议 v1.2；本报告与重新生成的证据随后单独提交）。
**运行配置哈希**：`a3ef9bbe1f269a86c57ed741b9cdcde2476eaaae227a6467ec3846bd1f58c2d0`
（`configs/m0_foundation.yaml` 解析后；与 `artifacts/runs/m0_foundation_s0_a3ef9bbe/config_hash.txt` 一致）。
**证据生成时的 Git 状态**：`commit=e850758`，`dirty=yes`（`dirty_paths` 仅含本次运行自身写的
`reports/logs/m0_foundation.log` 与工作区中与本阶段无关的旧文件，manifest 中完整记录）。
**环境**：Windows / Python 3.9.13 / PyTorch 2.7.0.dev+cu128 / RTX 5080（M0 用 CPU float64）。
**协议**：`docs/PROTOCOL.md` v1.3（M0 时点为 v1.2；v1.3 的修订为评审后口径澄清，见协议变更记录）、`docs/MATH.md`。

---

## 1. 本里程碑范围

按任务书 M0 要求实现并验证：

1. 项目基础目录与工程骨架（YAML 配置、模块解耦、CLI、运行 manifest、checkpoint 约定）；
2. 三种 DGP：Gaussian / Mixture / Student-t，共享同一真值滞后图，依赖机制不同；
3. Train / Calibration / Validation / Test **独立轨迹**划分 + 仅 Train 拟合的标准化；
4. Oracle 条件密度、Oracle 加噪条件 Score、Oracle Score Jacobian（标准化空间，解析/数值精确）；
5. 数学单元测试（有限差分、数值积分、标准化参数、真/假边精确性、划分独立性）。

**不做**（任务书 §8）：Teacher、Diffusion、Jacobian-aware 训练（M1–M3）；因果图/真实数据/异常检测。

## 2. 新增与修改文件清单（M0 范围）

| 类别 | 文件 |
|---|---|
| 配置 | `configs/base.yaml`（全部冻结超参 + eval 口径）、`configs/m0_foundation.yaml`、`configs/m1_teacher.yaml`、`configs/m2_diffusion.yaml`、`configs/m3_jacobian.yaml`（M1–M3 骨架；λ_J 为 0.0 占位，Q 阈值已冻结） |
| 文档 | `docs/PROTOCOL.md`（v1.2）、`docs/MATH.md`、`README.md`、`pyproject.toml` |
| 数据/数学核心 | `src/sadiff/data/dgp.py`、`splits.py`、`conditionals.py`、`oracle.py`、`__init__.py` |
| 配置/复现 | `src/sadiff/config.py`、`reproducibility.py`、`log_utils.py` |
| 评价/模型基础 | `src/sadiff/models/schedule.py`、`src/sadiff/evaluation/metrics.py` |
| 实验/CLI | `src/sadiff/experiments/m0.py`、`src/sadiff/cli/common.py`、`scripts/run_m0.py` |
| 测试 | `tests/conftest.py`、`test_config.py`、`test_dgp.py`、`test_splits.py`、`test_conditionals.py`、`test_oracle.py`、`test_schedule.py`、`test_losses.py`、`test_metrics.py` |
| 评审 | `reviews/M0_math_review.md`（独立数学评审）、`reviews/M0_protocol_review.md`（独立协议/复现评审） |
| 运行证据 | `reports/logs/m0_foundation.log`、`reports/results/m0_foundation.json`、`reports/results/m0_oracle_sensitivity.csv` |

运行产物目录 `artifacts/runs/m0_foundation_s0_a3ef9bbe/`（不入库）：
`config.yaml`、`config_hash.txt`、`git_commit.txt`、`manifest.json`、`m0_foundation.json`、`m0_<family>.json`。

> 说明：`src/sadiff/models/mdn.py`、`losses/`、`trainers/`、`evaluation/{providers,evaluate}.py`、
> `experiments/m1.py`、`scripts/run_m1.py`、`tests/test_mdn.py` 等属于 M1，已在同一代码基上开始实现，
> 不计入 M0 的验收范围（见 `reports/M1_report.md`）。

## 3. 关键数学实现说明（详见 `docs/MATH.md`）

1. **前向过程**：$u=\alpha(\sigma)y_0+\sigma\varepsilon$，$\alpha(\sigma)=\sqrt{1-\sigma^2}$（VP，$\alpha^2+\sigma^2=1$）；
   噪声尺度 $\theta_k=(k+1)\pi/(2(K+1))$、$\alpha_k=\cos\theta_k$、$\sigma_k=\sin\theta_k$，$K=20$；
   训练时 $k\sim\mathcal U[0,K-1]$ 连续采样。
   Score 唯一约定 $s_\theta=-\varepsilon_\theta/\sigma$；Jacobian $J_\theta=\partial_c s_\theta$。
2. **DGP 依赖机制**：三种族共享真值图 $(0\to2),(1\to3),(0\to4),(1\to4)$：
   - gaussian：父项进入条件均值（$\phi x_{\text{own}}+\sum b x_{\text{parent}}$），条件方差恒定；
   - mixture：条件均值/方差与父变量无关；矩匹配二分量的混合权重 $\pi=\sigma(c_m\tanh w)$ 依赖父变量，
     依赖只在高阶矩（偏度/峰度）；
   - student_t：条件均值与父无关；条件尺度 $\varsigma e^{a\tanh w}$ 依赖父变量（异方差）。
   $w_k$ 为父滞后值的等权平均（除以 $\sqrt{|\mathrm{Pa}|}$）。
3. **Oracle 加噪密度**：Gaussian / Mixture 闭式（$V_k=\alpha^2\varsigma_k^2+\sigma^2$，score 为后验加权）；
   Student-t 用 Gaussian scale mixture：$T_\nu=Z\sqrt{\nu/\chi^2_\nu}$，给定 $G\sim\mathrm{Gamma}(\nu/2,1)$
   有 $p_\sigma(u|c)=\int\mathcal N\!\left(u;\alpha loc,\alpha^2\varsigma^2\nu/(2g)+\sigma^2\right)d\Gamma(g)$，
   用 **128 节点 Gauss–Laguerre 积分** + `logsumexp`/`softmax` log 域实现。数值精度见 §5.1 与 MATH §3.3；
   极端尾部（密度 $\lesssim10^{-10}$）有限节点误差会增大，M0 记录实测尾部诊断（非 gate）。
4. **标准化**：逐节点均值/标准差仅用 Train 拟合；Oracle 直接在标准化空间给出条件参数（逐维仿射的
   Jacobian 链式法则自动满足），因此 $J$ 与所有模型的输入空间一致，满足"同目标/同条件/同尺度/同参数化"。
5. **真值图性质**：非边方向 $\partial s/\partial c_j$ 解析恒为 0；真边方向非零。M0 用该性质做
   "非边精确零"与"真边非零"的强化测试。
6. **无信息噪声尺度**：$\alpha\to0$ 端条件敏感性按 $\alpha$ 幂次衰减，用 Val 上 Oracle
   cross-RMS $<10^{-3}$ 定义无信息尺度（gaussian 全 20 个 informative；mixture 0–14；student_t 0–18）。
   mask 的 RNG/样本量/阈值已冻结在协议 §6.2 与 `configs/base.yaml::eval`。
7. **Test 守卫**：`SplitData.sample_batch/sample_conditions` 默认拒绝 Test；M0 不读取 Test。

## 4. 单元测试与运行日志

```text
$env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider
91 passed in 9.08s
```

| 测试文件 | 数量 | 验证内容 |
|---|---:|---|
| `test_config.py` | 8 | YAML defaults 合并、CLI override、配置哈希敏感性、非法配置拒绝、快照往返 |
| `test_dgp.py` | 16 | 参数解析、真值图、采样确定性/有限性、平稳性、混合/τ 创新矩、**三种依赖机制的统计判别** |
| `test_splits.py` | 8 | 独立轨迹种子、仅 Train 标准化、划分相关性、batch 对齐、确定性、**Test 守卫** |
| `test_conditionals.py` | 13 | 条件/加噪密度与 Score 有限差分、直接卷积/独立 scale-mixture 积分对比、GL 权重归一、**文档化精度范围（含尾部）** |
| `test_oracle.py` | 16 | 标准化参数手工核对、$\partial_c s$ 有限差分、非边精确 0、真边非零、batch/逐目标一致、Gaussian Jacobian 解析式、依赖机制参数判别 |
| `test_schedule.py` | 5 | VP 恒等式 $\alpha^2+\sigma^2=1$、网格公式/单调性、连续采样 |
| `test_losses.py` | 4 | DSM/Tweedie 恒等式 $\varepsilon^\ast=-\sigma s^\ast$、DSM 值、$L_J$ 加权、Jacobian 二阶自动微分（float64 有限差分 $\le10^{-8}$） |
| `test_metrics.py` | 4 | Pearson/NRMSE/energy/AUROC/band 边界 |

（`test_mdn.py` 11、`test_evaluation.py` 3、`test_teacher_trainer.py` 3 属于 M1，见 M1 报告；
全仓 91 passed 是当前代码基的总数。）

**M0 运行日志**：`reports/logs/m0_foundation.log`（配置哈希、四划分种子、逐族检查、结果写入）。
**复现**：`cd phase2; $env:PYTHONPATH='src'; python scripts/run_m0.py`（约 3 秒）。

## 5. M0 验证结果

### 5.1 数学正确性（float64；Val 划分；噪声尺度 0/6/13/19）

| DGP | score FD 最大误差 | Jacobian FD 最大误差 | Student-t 密度积分相对误差 | 非边最大 \|J\| | 真边 max mean\|J\| | 真边 min mean\|J\|（高噪声端） |
|---|---:|---:|---:|---:|---:|---:|
| gaussian | 1.61e-10 | 4.51e-11 | — | **0.0** | 0.672 | 1.84e-02 |
| mixture | 1.31e-10 | 3.03e-10 | — | **0.0** | 0.440 | 1.66e-05 |
| student_t | 1.06e-09 | 7.24e-10 | 1.28e-06 | **0.0** | 1.370 | 2.03e-03 |

容差：score FD `1e-6`、Jacobian FD `1e-5`、t 密度 bulk `1e-4`、非边 `<1e-10` —— **全部通过**。
**尾部诊断（M0 评审新增，非 gate）**：student_t 加噪密度在 $|u-\alpha loc|$ 最大的样本
（$|u|=5.55$）处实测最大相对误差 **4.29e-05**；更极端尾部误差会增大（MATH §3.3 已如实限定）。

### 5.2 划分独立性与标准化（Test 未读取）

- 四个划分种子：`train=10001, cal=20001, val=30001, test=40001`；Test 轨迹只生成、**不读取**；
- 与 Train 的最大 |Pearson|：gaussian cal 0.0541 / val 0.0550；mixture 0.0594 / 0.0193；
  student_t 0.0318 / 0.0332 → 独立轨迹；
- 标准化统计量（仅 Train 拟合，逐节点 std）：gaussian `[0.617, 0.571, 1.373, 1.285, 1.394]`、
  mixture `[0.635, 0.579, 1.159, 1.082, 1.152]`、student_t `[0.820, 0.754, 1.947, 1.782, 1.975]`；
  Train 标准化后均值最大偏差 ≤3e-2（浮点），标准差偏差 ≤1e-10。

### 5.3 Oracle 条件敏感性（Val，20 个跨节点对；真边 4 条；$D\times10^2$）

| DGP | 真边 $D$（低/中/高噪声带） | 非边 $D$ | 依赖 AUROC* | informative 尺度 |
|---|---|---|---:|---:|
| gaussian | 0→2: 35.246 / 10.591 / 1.192；1→3: 34.757 / 11.796 / 1.443；0→4: 20.259 / 5.916 / 0.653；1→4: 17.362 / 5.070 / 0.560 | 全 0 | 1.000 | 20（0–19） |
| mixture | 0→2: 22.034 / 1.016 / 0.0047；1→3: 17.550 / 1.033 / 0.0053；0→4: 11.864 / 0.565 / 0.0024；1→4: 9.870 / 0.470 / 0.0020 | 全 0 | 1.000 | 15（0–14） |
| student_t | 0→2: 133.377 / 15.114 / 0.771；1→3: 109.871 / 14.583 / 0.834；0→4: 66.404 / 7.320 / 0.349；1→4: 56.028 / 6.176 / 0.294 | 全 0 | 1.000 | 19（0–18） |

\*Oracle 的 AUROC=1 是构造使然（真值非边精确为 0），只作为参考基线，不是本阶段终点（协议 §7）。
完整逐对数据见 `reports/results/m0_oracle_sensitivity.csv`。

**解读**：三种依赖机制下 Oracle 都给出严格为零的非边与显著非零的真边；mixture / student_t 的
非零敏感性不来自条件均值（§4 的统计检验确认二者条件均值与父变量无关）——这为 M3 回答
"扩散能否学到矩统计量看不见的敏感性"提供了干净真值。

## 6. 独立评审与闭环

| 评审 | 结论 | 文件 |
|---|---|---|
| 数学（独立重推 + 独立数值参考） | **PASS-WITH-MINOR**（无 blocking；M1 可启动） | `reviews/M0_math_review.md` |
| 协议 / 可复现（独立重跑 + 泄漏审计） | **PASS-WITH-MINOR**（无自适应 Test 泄漏） | `reviews/M0_protocol_review.md` |

评审发现与处理（全部闭环）：

| # | 发现 | 处理 |
|---|---|---|
| F1 | M0 划分审计描述性读取了 Test 相关性，与"Test 只在 M3 读取"矛盾 | 移除 test 相关性（`experiments/m0.py` 仅用 cal/val）；Test 守卫单元测试加入 `test_splits.py` |
| F2 | 已入库证据的 manifest 记录的是 M0 提交前的 commit（21de5b2, dirty） | 在 `e850758` 上重跑并重新生成全部证据（本次报告数值即该次运行，manifest 记录 `commit=e850758` + dirty_paths）；`RunContext.repo_root` 默认值修正为仓库根 |
| F3 | 报告若干数值/计数/文件清单与 JSON 不符 | 本版报告逐项按 `reports/results/*.json|csv` 重写（含测试计数、文件清单、artifact 名、尾部数值） |
| F4 | PROTOCOL §2 的 $D$ 记号 $(\mathbb E J)^2$ 与 MATH/code 的 $\mathbb E[J^2]$ 不一致 | 协议升 v1.2：§2 改为 $\mathbb E[J^2]$，§6.3 给出唯一聚合口径 |
| F5 | informative mask 的 RNG/样本量/阈值未冻结 | 协议 §6.2 冻结（Val、Oracle、n_probe=512、seed=777、threshold=1e-3），写入 `configs/base.yaml::eval` |
| F6 | `m3_jacobian.yaml` 在 pilot 前预填 λ_J=0.03 | 改为 0.0 占位；pilot 规则见协议 §4 |
| F7 | MATH 声称的若干测试不存在；mixture 标准化公式缺 $\varsigma_k$；尾差声明过强 | 新增 schedule/losses/metrics/guard 测试；修正 MATH §2.2；按实测重写 §3.3 精度声明 |
| F8 | Q1–Q3 判定聚合不可唯一执行、阈值不在 YAML、AUROC 与"次要指标"冲突 | 协议 §6.3/6.4 精确化；阈值写入 `m3_jacobian.yaml::m3.criteria`；AUROC 仅作观察 |
| F9 | $L_J$ 输出层偏置无梯度（数学性质） | MATH §6.2 记录，并由 `test_losses.py` 断言（文档化，不是缺陷） |

未纳入 M0 的评审建议（属 M1–M3）：λ_J pilot、梯度诊断、M3 聚合/评价 helper、Q 阈值实现的最终接线——
将在 M3 实现并再次评审。

## 7. M0 Gate 判定

| Gate | 条件 | 结果 |
|---|---|---|
| M0-G1 | score / Jacobian 有限差分在容差内 | ✅ |
| M0-G2 | Student-t 加噪密度与独立积分在容差内（bulk） | ✅ 1.28e-06；尾部诊断 4.29e-05 @\|u\|=5.55 |
| M0-G3 | 非边 Jacobian 精确为 0，真边显著非零 | ✅ |
| M0-G4 | 四路独立轨迹 + 仅 Train 标准化 + 默认不读 Test | ✅ |
| M0-G5 | `pytest tests` 全过 | ✅ 91 passed |
| M0-G6 | 独立评审两路 PASS-WITH-MINOR 且发现闭环 | ✅ |

## 8. 未解决问题 / 已知边界

1. **Calibration 划分本阶段只生成不使用**：预留给后续 Null 校准；M0–M3 的选择只用 Val。
2. **Student-t 极端尾部精度**：有限节点 GL 在密度 $\lesssim10^{-10}$ 的尾部误差可增大（实测
   $\le4.3\times10^{-5}$ @ $|u|=5.55$，更远处未保证）；对 M1–M3 的加权影响可忽略。
3. **informative 尺度的边界敏感**：mixture level 14 的 cross-RMS 约 1.22e-3（阈值 1e-3 边缘），
   数学评审验证 mask 在 5 次独立 Val 抽样与全 Val 下稳定；若未来 DGP/参数变更需重新评估。
4. **依赖检测 AUROC（20 对、4 正）**：只作观察，不作为主要终点（协议 §7）。
5. **DGP 参数冻结在 YAML**：任何修改都会改变 config hash 并使旧结果失效（协议 §0 变更控制）。
6. **GPU 非确定性**：M1 起在 CUDA 上训练，同 seed 允许极小浮点差异（报告 mean±std）。

## 9. 复现

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python -m pytest tests -q -p no:cacheprovider          # 91 passed
python scripts/run_m0.py                               # 证据 -> reports/results/*
```

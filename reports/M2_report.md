# M2 报告：VP Conditional Diffusion（ε prediction / Score 转换 / DSM / Standard Trainer）

**状态**：实现与全量实验完成；独立评审 **待进行**（M1+M2 联合评审）。
**代码提交**：`3d4c49c`（M1+M2 implementation）。
**运行配置哈希**：`1be074ce7d8c51c1a5d88594793bb89223818454016042a52f436674b4e08d23`（`configs/m2_diffusion.yaml` 解析后）。
**证据 Git 状态**：`commit=3d4c49c`，`dirty=yes`（dirty 仅含当时未提交的 M3 文件；M3 随后以 `9a876ae` 提交）。
证据：`reports/results/m2/*.json`（15 run）、`reports/results/m2_diffusion_summary.{json,csv}`、
`reports/logs/m2_diffusion.log`；checkpoint `artifacts/runs/m2_<family>_s<seed>_<hash>/diffusion.pt`。
**环境/协议**：同 M1；`docs/PROTOCOL.md` v1.2 §2、§3.2、§5、§6。

## 1. 本里程碑范围

按任务书 M2 要求：VP Conditional Diffusion；ε prediction；正确的 Score 转换；DSM Loss；
Standard Diffusion Trainer。三种 DGP 族 × 5 seeds，共 15 个独立 run；**只使用 Val**（Test 未读取）。

## 2. 新增/修改文件

| 类别 | 文件 |
|---|---|
| 噪声调度 | `src/sadiff/models/schedule.py`（VP：$\alpha^2+\sigma^2=1$，$K=20$，连续 $k$ 采样；M0 已提交，M2 使用/测试） |
| 模型 | `src/sadiff/models/score_net.py`（σ Fourier 特征 + 节点 embedding 的 ε 网络、`diffusion_score`） |
| 损失 | `src/sadiff/losses/dsm.py`（$w(\sigma)\equiv1$ 的 DSM；`losses/__init__` 统一入口） |
| 训练器 | `src/sadiff/trainers/diffusion.py`（Train 拟合 / Val 选 checkpoint；含 M3 的 Jacobian-aware 路径与梯度诊断） |
| 评价 | `src/sadiff/evaluation/providers.py::DiffusionProvider`（$s=-\varepsilon_\theta/\sigma$ + autodiff Jacobian） |
| 实验/CLI | `src/sadiff/experiments/m2.py`、`scripts/run_m2.py` |
| 测试 | `tests/test_diffusion.py`(5)、`tests/test_schedule.py`(5)、`tests/test_losses.py` 中 DSM/Score 转换部分 |
| 证据 | `reports/results/m2/*.json`、`reports/results/m2_diffusion_summary.{json,csv}`、`reports/logs/m2_diffusion.log` |

## 3. 关键数学实现说明（详见 MATH §2–§5）

1. **前向**：$u=\alpha_k y+\sigma_k\varepsilon$，$\alpha_k=\cos\theta_k$，$\sigma_k=\sin\theta_k$，
   $\theta_k=(k+1)\pi/(2(K+1))$，$K=20$；训练时 $k\sim\mathcal U[0,K-1]$ 连续采样（θ 线性插值）。
2. **ε 网络**：输入 $[u,\ c\in\mathbb R^5,\ \mathrm{Fourier}_{8}(\sigma)\in\mathbb R^{16},\ \mathrm{emb}(\text{target})\in\mathbb R^8]$，
   `[128,128]` SiLU MLP → 标量 ε；与 MDN Teacher 使用相同的条件/目标定义。
3. **Score 转换（冻结）**：$s_\theta(u;\sigma,c)=-\varepsilon_\theta(u,\sigma,c)/\sigma$；
   单元测试 `test_score_conversion` 逐元素核对（$<10^{-14}$）。
4. **DSM**：$L_{\mathrm{DSM}}=\mathbb E\,\|\varepsilon-\varepsilon_\theta(u,\sigma,c)\|^2$，$w\equiv1$；
   最优解 $\varepsilon^\ast=-\sigma s^\ast$（MATH §5；`test_losses.py` 用 Gaussian 闭式验证到 $10^{-12}$）。
5. **训练/选择**：AdamW lr $2\times10^{-3}$、wd $10^{-4}$、batch 512、3000 步、梯度裁剪 5；
   每 100 步在固定 Val batch 上计算 DSM，取最小者为 checkpoint（**Test 不参与**）。
6. **Jacobian 诊断**（M2 只诊断、不训练）：$J_\theta=\partial_c s_\theta$ 由 autodiff 得到
   （MATH §6；`test_diffusion.py` float64 有限差分 $<10^{-7}$）。
7. **fixed-noise-at-test（DSM 意义）**：对照 Oracle 时使用同一 (target, c, σ, ε, u)（§5 可比较性约束）。

## 4. 单元测试与运行日志

```text
python -m pytest tests -q -p no:cacheprovider   # 96 passed（全仓；M2 相关 10 个）
```

- `test_schedule.py`：VP 恒等式（$|\alpha^2+\sigma^2-1|\le10^{-12}$）、网格公式/单调性、连续采样。
- `test_diffusion.py`：Score 转换、DSM 值、Jacobian autodiff vs FD、标准 diffusion trainer（Val 选择）、
  Jacobian-aware 路径与梯度诊断（M3 前置）。
- `test_losses.py`：DSM/Tweedie 恒等式（加噪 Gaussian 条件的最优 ε 与 $-σs$ 一致）、L_J 性质。

**运行日志**：`reports/logs/m2_diffusion.log`（3000 步收敛、每 run 最终指标）。
**复现**：`python scripts/run_m2.py`（15 run 约 100 秒 GPU）。

## 5. 结果（Val；5 seeds mean±std）

| DGP | Val DSM ↓ | score RMSE ↓ | score Pearson ↑ | cross-Pearson ↑ | cross-NRMSE ↓ | energy | det. AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 0.4320±0.0119 | 0.1354±0.0164 | 0.9969±0.0006 | **0.9725±0.0067** | 0.3109±0.0193 | 1.465±0.137 | 1.000 |
| mixture | 0.4560±0.0125 | 0.2437±0.0156 | 0.9802±0.0007 | **0.1143±0.0498** | 1.2980±0.0911 | 1.205±0.370 | 0.725±0.184 |
| student_t | 0.4149±0.0192 | 0.2382±0.0151 | 0.9852±0.0019 | **0.8582±0.0205** | 0.5944±0.0396 | 1.198±0.092 | 1.000 |
| overall | 0.4343±0.0222 | 0.2058±0.0536 | 0.9874±0.0073 | 0.6484±0.3949 | 0.7344±0.4330 | 1.290±0.252 | 0.908±0.166 |

按噪声带（cross-Pearson）：

| DGP | low | mid | high |
|---|---:|---:|---:|
| gaussian | 0.9800±0.0067 | 0.9857±0.0047 | 0.9484±0.0116 |
| mixture | 0.0902±0.0500 | 0.1306±0.0496 | 0.1426±0.0485 |
| student_t | 0.8905±0.0109 | 0.8958±0.0183 | **0.7432±0.0461** |

（best_step：gaussian 2300±608、mixture 2220±466、student_t 2440±422；Val DSM 曲线平稳。）

## 6. 关键发现（M2，并直接关联任务书问题 1）

1. **Standard Diffusion 学会了 Score，但不一定学会条件敏感性**：
   - score Pearson 0.985–0.997、score RMSE 0.135–0.244 → ε 预测/Score 学习层面很好；
   - cross-Jacobian Pearson：gaussian **0.973** > student_t **0.858** ≫ mixture **0.114**。
2. **机制依赖性**：Gaussian（均值依赖）上 DSM 本身足以恢复敏感性；student_t（尺度依赖）部分恢复，
   高噪声带明显退化（0.743）；mixture（高阶矩依赖）**几乎完全失败**（各噪声带 0.09–0.14），
   甚至 AUROC 也只有 0.725。
3. 这一结果与 M1 Teacher 的机制依赖模式一致（teacher：0.963/0.940/0.521；standard diffusion：
   0.973/0.858/0.114）→ **"高阶矩依赖" 是本 DGP 设计下最困难的条件敏感性**，也是 M3 Jacobian-aware
   监督（Oracle/Teacher 目标）最应起作用的场景。
4. 训练稳定性：15 run 的 Val DSM 收敛到 0.39–0.47，无发散；mixture 的较高 DSM 反映其条件分布更复杂。

## 7. 未解决问题 / 已知边界

1. M2 只训练 DSM、未使用任何 Jacobian 监督（A 臂基线）；Q1 的最终 Test 判定在 M3 中给出。
2. 评价使用 float32 Oracle（GPU）；与 M0 float64 的公式核对保证一致性，但小数第 4 位存在 ~1e-3 波动。
3. mixture 的高阶敏感性失败提示需要更强的监督（M3 Oracle-JA / Teacher-JA）或不同噪声尺度聚合方式；
   本阶段不调整架构/超参（避免 test-time 调参），留作 M3 结论与后续工作。
4. **独立评审待完成**：M2 与 M1 一并提交评审。

## 8. 复现

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python scripts/run_m2.py     # -> reports/results/m2/*.json, m2_diffusion_summary.*
```

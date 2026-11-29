# M1 报告：MDN Teacher（条件密度 / 加噪 Score / Score Jacobian）

**状态**：实现与全量实验完成；独立评审（M1+M2 联合）**PASS-WITH-MINOR**，发现已闭环（见 §7）。
**修订记录（v1.1，评审后）**：① per-band 指标改为与 informative mask 求交（PROTOCOL v1.3 §6.3）并重聚合；
② overall 指标改为"族种子均值再宏平均"（mean/std 均按族宏平均）；③ 补三族 config hash 与证据 dirty 说明；
④ NLL gap 解读补充逐点误差 caveat；⑤ 补充证据目录/日志约定缺失的说明。
**代码提交**：`e850758`（M1 首提交）、`3d4c49c`（M1+M2 训练/评价代码）；λ/后续修复见 `9a876ae`。
**运行配置哈希**：gaussian `237507f243d7c8483acb69537fe6da5e1bd4597cb7edc1669ef22bfa9d94af42`
（mixture/student_t 的 hash 不同，见 `reports/results/m1/*.json` 的 `config_hash`）。
**证据 Git 状态**：`commit=3d4c49c`，`dirty=yes`；dirty_paths 含当时尚未提交的 `evaluation/evaluate.py`
（随后随 `9a876ae` 提交）与 M3 文件；对数值无影响（评审在 HEAD 上重跑 gaussian/seed0 逐数值一致）。
证据目录：`reports/results/m1/*.json`（15 个 run）、`reports/results/m1_teacher_summary.{json,csv}`、
`reports/logs/m1_teacher.log`；checkpoint 在 `artifacts/runs/m1_<family>_s<seed>_<hash>/teacher.pt`。
**环境**：Python 3.9.13 / PyTorch 2.7.0.dev+cu128 / RTX 5080（CUDA float32 训练；Oracle 同设备 float32 评价）。
**协议**：`docs/PROTOCOL.md` v1.2 §3.1、§5、§6；数学：`docs/MATH.md` §2–§6。

## 1. 本里程碑范围

按任务书 M1 要求：MDN Teacher；条件密度；加噪条件 Score；Score Jacobian；Teacher 与 Oracle 对照。
三种 DGP 族 × 5 个 seed，共 15 个独立 run。**本报告只使用 Val 划分**（Test 未读取）。

## 2. 新增/修改文件

| 类别 | 文件 |
|---|---|
| 模型 | `src/sadiff/models/mdn.py`（MDN、条件密度、加噪闭式密度/Score、Jacobian 自动微分） |
| 损失 | `src/sadiff/losses/nll.py`（mixture NLL）、`losses/jacobian.py` |
| 训练器 | `src/sadiff/trainers/teacher.py`（Train 拟合 / Val 选 checkpoint，含可选 JA 项供 M3 D 臂） |
| 评价 | `src/sadiff/evaluation/providers.py`、`evaluate.py`（固定比较输入、informative mask、逐层/逐带/逐目标指标、依赖 AUROC） |
| 实验/CLI | `src/sadiff/experiments/m1.py`、`scripts/run_m1.py` |
| 测试 | `tests/test_mdn.py`(11)、`tests/test_teacher_trainer.py`(3)、`tests/test_evaluation.py`(3)、`tests/test_losses.py`(4) |
| 证据 | `reports/results/m1/*.json`、`reports/results/m1_teacher_summary.{json,csv}`、`reports/logs/m1_teacher.log` |

## 3. 关键数学实现说明

1. **条件密度**：$p_T(y\mid c)=\sum_{k=1}^{4}\pi_k(c)\mathcal N(y;\mu_k(c),\varsigma_k(c)^2)$，
   $\log\pi=\mathrm{logsoftmax}$，$\log\varsigma$ 截断 $[-8,3]$；输入为标准ized 条件 $c$ + 目标 one-hot。
   NLL $=-\frac1B\sum\log p_T(y_b\mid c_b)$，Train 拟合。
2. **加噪条件密度**（Gaussian 卷积闭式）：$p_{T,\sigma}(u\mid c)=\sum_k\pi_k\mathcal N(u;\alpha\mu_k,\alpha^2\varsigma_k^2+\sigma^2)$；
   Score $s_{T,\sigma}=\partial_u\log p_{T,\sigma}$ 闭式（后验加权），与 Oracle/扩散使用同一 $u=\alpha y+\sigma\varepsilon$
   与同一 $s=-\varepsilon/\sigma$ 参数化（任务书可比较性约束）。
3. **Score Jacobian**：$J_{T,\sigma}=\partial_c s_{T,\sigma}$ 用 `torch.autograd.grad`（对 $c$ 求导，不反传 teacher 参数）。
   测试：自动微分 vs float64 中心差分（$<10^{-7}$）；单分量 MDN 退化为 Gaussian 解析式（$<10^{-12}$）。
4. **检查点选择**：仅 Val 上固定 batch 的 NLL（每 100 步评估，取最小）；Test 不参与。
5. **评价口径**：Val 上固定抽样（eval.seed=777；条件/噪声 RNG 固定），informative 尺度 mask 由 Val+Oracle 冻结；
   cross 指标只在 active target（Oracle cross-RMS>1e-10，即目标 2–4）上聚合；逐层宏平均 → overall。

## 4. 单元测试与运行日志

```text
python -m pytest tests -q -p no:cacheprovider   # 96 passed（全仓；M1 相关 21 个）
```

- `test_mdn.py`：前向形状、条件密度与手工公式一致、NLL=−logp、加噪密度 vs 直接卷积（$<10^{-8}$）、
  加噪 Score 有限差分（$<10^{-6}$）、Jacobian 有限差分（$<10^{-7}$）、单分量 Gaussian 极限。
- `test_teacher_trainer.py`：60 步收敛、Val 选择最优、Jacobian-aware 路径（供 M3）、固定 Val batch。
- `test_evaluation.py`：informative mask、Oracle self-evaluation（Pearson≈1/NRMSE≈0/energy≈1）、teacher 密度评价。

**运行日志**：`reports/logs/m1_teacher.log`（每个 run 的 step/valNLL/指标汇总）。
**复现**：`python scripts/run_m1.py`（15 run 约 80 秒 GPU）。

## 5. 结果（Val；5 seeds mean±std）

| DGP | NLL ↓ | NLL gap vs Oracle ↓ | cross-Pearson ↑ | cross-NRMSE ↓ | energy | score RMSE ↓ | score Pearson ↑ | det. AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 1.1590±0.0190 | 0.0029±0.0031 | **0.9633±0.0084** | 0.2295±0.0222 | 1.058±0.045 | 0.0814±0.0029 | 0.9972±0.0003 | 1.000 |
| mixture | 1.2670±0.0082 | 0.0080±0.0044 | **0.5209±0.0621** | 1.0712±0.0960 | 1.313±0.253 | 0.1293±0.0124 | 0.9923±0.0011 | 1.000 |
| student_t | 1.0645±0.0113 | 0.0138±0.0040 | **0.9404±0.0076** | 0.3571±0.0250 | 1.075±0.063 | 0.1303±0.0081 | 0.9947±0.0004 | 1.000 |
| overall | 1.1635±0.1013 | 0.0082±0.0054 | 0.8082±0.2491 | 0.5526±0.4536 | 1.149±0.143 | 0.1137±0.0279 | 0.9947±0.0025 | 1.000 |

按噪声带（cross-Pearson；已与 informative mask 求交，PROTOCOL v1.3 §6.3）：

| DGP | low (k=0–6) | mid (k=7–13) | high (k=14–19) |
|---|---:|---:|---:|
| gaussian | 0.9492±0.0118 | 0.9677±0.0079 | 0.9746±0.0066 |
| mixture | 0.5690±0.0538 | 0.5043±0.0745 | **0.3004±0.0594** |
| student_t | 0.9375±0.0097 | 0.9547±0.0103 | **0.9245±0.0069** |

> 修订说明：v1.0 报告的 mixture high 0.1298、student_t high 0.8917 是未与 informative mask 求交的错误口径；
> 修正后分别为 0.3004、0.9245（评审独立复算一致）。overall/低/中带不受影响。

## 6. 关键发现（M1）

1. **Teacher 密度拟合接近 Oracle（但非逐点完美）**：NLL gap 仅 0.003–0.014（相对 NLL≈1.1 即 <1.3%）；
   独立评审测得逐点 $|\Delta\log p|\approx0.06$–$0.10$ nats（均值抵消），因此"NLL gap 小"不等于密度处处准确。
   加噪 Score 的 Pearson ≥0.992、RMSE≈0.08–0.13 → 作为 data-driven teacher，其**score 层面**质量很高。
2. **Teacher 的 Score Jacobian 精度强烈依赖依赖机制**：
   - gaussian（均值依赖）：cross-Pearson **0.963**，NRMSE 0.23 → 恢复良好；
   - student_t（尺度依赖）：**0.940**，NRMSE 0.36 → 基本恢复，高噪声带下降到 0.89；
   - mixture（高阶矩依赖）：**0.521**，NRMSE 1.07，高噪声带仅 **0.130** → 明显失败。
3. **"密度拟合好" ≠ "条件敏感性好"**：mixture 的 NLL gap 仅 0.008，但 Jacobian Pearson 仅 0.52。
   这是对 M3 Q3 的**先验上限**：Non-Oracle-JA（C 臂）用该 teacher 的 Jacobian 作监督时，
   其上限应受 teacher 自身 0.52 的限制（协议 §7 已预注册解释该头雁关系）。
4. **依赖检测 AUROC 在 Oracle 意义下无区分度**：teacher 在所有族上 AUROC=1.0（非边预测≈0），
   说明 20 对/4 正边的小图上 AUROC 不敏感；主要终点仍是 Pearson/NRMSE（协议 §7）。
5. 训练稳定：best_step 在 600–2000 之间，Val NLL 曲线平稳，无发散；5 seeds 的 std 较小（gaussian/mixture）。

## 7. 未解决问题 / 已知边界

1. **mixture 高阶依赖未学会**：这是本阶段的重要负结果；M3 将检验 diffusion（尤其 JA 臂）能否超过 teacher。
2. 评价使用 float32 Oracle（GPU）；与 M0 float64 Oracle 的数值差异可忽略（M0 已核对公式），但指标在小数第 4 位可能有 ~1e-3 差异。
3. `nll_gap` 用 Val 随机抽样（2048 点）估计；teacher 与 oracle 用同批样本比较，方差已计入 5-seed std。
4. **独立评审**：M1+M2 数学/协议联合评审均 **PASS-WITH-MINOR**；负结果经独立复算与 checkpoint 诊断确认为真实模型行为。
   评审提出的 per-band 口径与报告数值问题已修复并重聚合（本版表格为修正后数值，无需重训）。

## 8. 复现

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python scripts/run_m1.py     # -> reports/results/m1/*.json, m1_teacher_summary.*
```

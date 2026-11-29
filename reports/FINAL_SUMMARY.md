# FINAL SUMMARY — Sensitivity-Aware Conditional Diffusion（M0–M3 阶段总结）

**结论先行**：本阶段按任务书完成了 M0–M3 的干净实现、严格单元测试、独立评审与预注册实验。
三个研究问题的答案是**条件性/否**：

1. **Standard Diffusion 能否学习条件敏感性？→ 机制依赖，总体"部分能"**：均值依赖（Gaussian）与尺度依赖（Student-t）
   可以；高阶矩依赖（Mixture）不能。
2. **Oracle-JA Diffusion 能否恢复真实 Jacobian？→ 不能**（未达到预注册标准；即使有真实 Jacobian 监督也无效）。
3. **Non-Oracle-JA Diffusion 能否通过 Data-driven Teacher 学习敏感性？→ 不能**（C≈A，无增益）；
   数据驱动 Teacher 的**解析 Jacobian（MDN）总体显著更好**（D 臂总体 0.810 vs C 0.655；
   mixture/student_t 最好、gaussian 的 Pearson 略低于 A/B/C 但 NRMSE 最好）。

**因此当前证据不支持进入因果图阶段**，建议先解决"高阶条件敏感性的可学性"（见 §7）。

---

## 1. 阶段范围与交付

| 里程碑 | 内容 | 状态 / 报告 |
|---|---|---|
| M0 | DGP（Gaussian/Mixture/Student-t）、独立四划分、Oracle Score/Jacobian、数学单测 | ✅ 独立评审通过 → `reports/M0_report.md` |
| M1 | MDN Teacher、条件密度、加噪 Score、Score Jacobian、Teacher-vs-Oracle | ✅ PASS-WITH-MINOR → `reports/M1_report.md` |
| M2 | VP Diffusion、ε prediction、Score 转换、DSM、Standard Trainer | ✅ PASS-WITH-MINOR → `reports/M2_report.md` |
| M3 | Jacobian-aware Loss、Oracle-JA、Non-Oracle-JA、自动微分、梯度诊断、多尺度 A–D 臂与 Q1–Q3 | ✅ 完成（条件性结论）→ `reports/M3_report.md` |

**代码**：`phase2/src/sadiff/`（data / models / losses / targets / trainers / diagnostics→trainers 内 / evaluation / experiments / cli），
`scripts/run_m0.py … run_m3.py` + 两个重聚合脚本；`tests/` 共 **96 passed**。
**协议**：`docs/PROTOCOL.md` v1.3（含全部阈值、划分、聚合口径、Q1–Q3 预注册规则与变更记录）、`docs/MATH.md`。
**评审**：`reviews/M0_math_review.md`、`reviews/M0_protocol_review.md`、`reviews/M1M2_math_review.md`、`reviews/M1M2_protocol_review.md`。
**证据**：`reports/results/m0*`、`m1/*`、`m2/*`、`m3/*`（含 m3_summary/lambda_pilot/teacher_val）与逐 run 日志。
**复现**：所有实验一条命令可复现（README / 各里程碑报告 §8）；关键 config hash、git commit、seed 均落盘在 run manifest 中。

## 2. 三个问题的证据（Test，5 seeds；informative 噪声尺度；预注册口径）

### 2.1 主结果表（Test；宏平均 over 3 DGP families）

| 臂 | cross-Pearson ↑ | cross-NRMSE ↓ | energy | 依赖 AUROC | 说明 |
|---|---:|---:|---:|---:|---|
| A Standard Diffusion | 0.6539±0.4531 | 0.7299±0.5021 | 1.255±0.089 | 0.892±0.188 | DSM only |
| B Oracle-JA | 0.6633±0.4488 | 0.6965±0.4876 | 1.178±0.205 | 0.903±0.168 | 真实 Jacobian 监督（上界诊断） |
| C Non-Oracle-JA | 0.6552±0.4563 | 0.7160±0.5063 | 1.227±0.123 | 0.869±0.227 | 冻结 Teacher Jacobian 监督 |
| **D Jacobian-aware MDN** | **0.8097±0.2552** | **0.5510±0.4731** | **1.158±0.190** | **0.999±0.002** | NLL + 同一 Teacher Jacobian 目标 |

分族（cross-Pearson）：

| DGP | A | B | C | D | Teacher（Val gate） |
|---|---:|---:|---:|---:|---:|
| gaussian（均值依赖） | 0.9682 | 0.9695 | 0.9722 | 0.9656 | 0.9633 |
| mixture（高阶矩依赖） | 0.1345 | 0.1481 | 0.1322 | **0.5152** | 0.5209 |
| student_t（尺度依赖） | 0.8588 | 0.8723 | 0.8611 | **0.9484** | 0.9404 |

### 2.2 预注册判定（`configs/m3_jacobian.yaml::m3.criteria`；总体 = 三族一致才成立）

| 问题 | gaussian | mixture | student_t | 总体 |
|---|---|---|---|---|
| Q1 Standard Diffusion 学敏感性 | yes | no | yes | **mixed** |
| Q2 Oracle-JA 恢复 Jacobian | partial | no | partial | **mixed** |
| Q3 Non-Oracle-JA 学敏感性 | yes | no | partial | **mixed** |

关键量：Q2 的 B 臂 cross-NRMSE（0.299/1.241/0.550）均高于 0.25 阈值，单元提升比例 **0.622** < 0.90
（pooled over 135 (family,seed,target,band) 单元；分族 0.444/0.689/0.733）；
Q3 的 C 相对 A 提升 +0.004/−0.002/+0.002（实质相同），增益比例 $\rho$ = 3.30/−0.17/0.17
（gaussian 的 3.30 来自 $B-A=0.0013$ 的极小分母，属形式放大，实质无增益）。

### 2.3 问题回答

**Q1（Standard Diffusion）**：Score 学习很好（score Pearson 0.987、RMSE 0.206），但条件敏感性只在
均值型/尺度型依赖上恢复；高阶矩型失败（0.135，AUROC 0.675）。→ **"score 学习 ≠ 敏感性学习"**。
注：student_t 的 Q1 "yes" 处于阈值边缘（NRMSE 0.5954 vs 0.60，2/5 seeds 超阈值），结论不稳健；
三族结论不一致（总体 mixed），不宣称普遍成立。

**Q2（Oracle-JA）**：给出真实 Jacobian 作为额外监督后，B 相对 A 仅有噪声级提升（gaussian/student_t 已饱和），
mixture 完全无改善（0.148 vs 0.135）。→ **在冻结的、未归一化的 $L_J$ 加权（λ_J=0.03）下，
监督信号不是瓶颈：扩散 Student 难以恢复 Jacobian**（J 项梯度仅 DSM 的 0.3%–2%，见 §3 梯度诊断）。
该负结论限定于该损失形式/预算；更大 λ、尺度归一化与 $w_J(\sigma)$ 设计留作后续工作。

**Q3（Non-Oracle-JA）**：Teacher Jacobian 本身质量可达 gaussian 0.963 / student_t 0.940，
但蒸馏进扩散 Student 后 C≈A；mixture 上 teacher 只有 0.521、C 0.132。→ **data-driven teacher 不能
把敏感性"传"给扩散 Student**。相反，同一 teacher 目标的 **MDN 臂 D** 显著更好（总 0.810，
mixture 0.515 ≈ teacher 上限）→ **"解析 Jacobian 的 MDN + 数据驱动目标"是当前最有效的敏感性学习路径**。

## 3. 关键科学发现（含负结果）

1. **依赖机制的难度谱**：均值依赖 ≪ 尺度依赖 < 高阶矩依赖（难度递增）。
   高阶矩依赖的 parent-dependent score 信号实测仅占 score RMSE 的 22%/48%/10%（k=0/7/14），
   gaussian 为 53%/193%/139% → 高阶敏感性在 score 层面本身信号弱。
2. **Teacher 负结果可信**：M1 teacher 在 mixture 上 NLL gap 仅 0.003，但 cross-Pearson 0.521——
   "密度拟合好"不等于"敏感性好"（逐点 $|\Delta\log p|\approx0.06$–0.10 nats）。
3. **扩散 JA 负结果可信**：独立评审用 checkpoint 复算 + 有限差分验证确认 J 定义/参数化/评价正确，
   gaussian/student_t 对照成功，排除了实现 bug；失败是真实的优化/可学性问题。
4. **动态评价口径**：informative-噪声尺度 mask、active-target 聚合、band∩mask、三族一致性判定全部预注册并冻结；
   Test 仅用于 M3 最终评价一次。

## 4. 里程碑评审状态

| 里程碑 | 评审结论 | 关键闭环 |
|---|---|---|
| M0 | 两路 PASS-WITH-MINOR → sign-off | Test 描述性读取移除；证据绑定 commit 重生成；尾部精度声明对齐；测试补齐 |
| M1/M2 | 两路 PASS-WITH-MINOR | 负结果可信性独立确认；per-band∩informative、overall 宏平均、provenance/报告数值修正（已重聚合，无需重训） |
| M3 | 首轮 BLOCKING（聚合崩溃 + 口径）→ 修复后聚焦复核 **PASS-WITH-MINOR**（无 blocking） | detection key 修复；三族一致性规则；Q3 Teacher gate 改用 Val；mask 元素-RMS 协议修订；band∩informative 重聚合；D 臂诊断/初始化配对列为限制 |

## 5. 已知限制（不夸大结论）

1. **扩散 JA 无效的原因未完全定位**：λ 网格、J 目标尺度归一、二阶梯度方差、$w_J(\sigma)$ 加权都可能是因素；
   本阶段按预注册冻结损失形式，未做 test-time 调参。
2. **高阶矩依赖**在 teacher/diffusion/JA-diffusion 上一致失败；D 臂仅达到 teacher 上限（0.52）。
3. **A–D 初始化未配对**（同 seed/数据/评价输入，但模型初始化 RNG 不配对）→ Q2/Q3 单元比较保守解读。
4. **D 臂无梯度诊断**（MDN 基线）；梯度诊断覆盖 B/C 与 pilot。
5. **证据目录约定**：run 目录没有独立 `train_log.jsonl`/`val_metrics.json`（历史在 metrics JSON），
   部分 config key 为预留未读取；不影响数值复现（manifest 记录 config hash/seed/git）。
6. 评价用 float32 Oracle（GPU）；与 float64 Oracle 的差异 ≤1.4e-6（评审核对），指标第 4 位可能有 ~1e-3 波动。
7. informative mask 的 mixture level 14 处于阈值边缘（~1.2e-3）；mask 在多次独立 Val 抽样下稳定。
8. Q1 的 student_t "yes" 处于 NRMSE 阈值边缘（2/5 seeds 超 0.60）；Q3 gaussian 的形式 "yes" 是极小分母放大；
   结论以"总体 mixed + 分族如实报告"为准。

## 6. 建议（go/no-go）

- **暂不进入因果图阶段**（多变量因果图、PCMCI+/LiNGAM、Graph-conditioned Diffusion、完整异常检测）。
- 若继续本方向，优先解决：① 高阶条件敏感性的可学性（更强的条件分布族/更大预算/连续噪声加权）；
  ② 扩散 Jacobian 的监督效率（J 目标尺度归一、二阶梯度方差控制、$w_J(\sigma)$ 设计、λ 网格扩展）；
  ③ 以 D 臂（解析 Jacobian MDN）为强基线，只有在同监督下 Student 稳定超过它才值得推进图阶段。

## 7. 复现（最短路径）

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python -m pytest tests -q -p no:cacheprovider          # 96 passed
python scripts/run_m0.py                                # M0 基础验证
python scripts/run_m1.py                                # Teacher vs Oracle（Val）
python scripts/run_m2.py                                # Standard diffusion（Val）
python scripts/run_m3.py --pilot-only                   # Val-only λ_J pilot
python scripts/run_m3.py --skip-pilot                   # A-D arms + Test + Q1-Q3（~28 min GPU）
python scripts/reaggregate_m1_m2.py; python scripts/reaggregate_m3.py
```

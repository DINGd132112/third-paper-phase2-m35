# M3

**评审人**：math-reviewer（独立评审） · **对象**：commit `4f1f73e`（M3 修复后的最终证据；不含 M1/M2 再审计） · **日期**：2026-11-30
**范围**：按 Lead 要求只做聚焦检查：M3 summary/表格 ↔ 75 条 per-run 记录 ↔ 报告数字；Q1–Q3 是否按冻结阈值与"三族一致"规则正确计算；是否还有会误导 M3 结论的数学/证据问题。CPU-only，未重训。

## 结论

> ### **PASS-WITH-MINOR** —— 无 blocking。
>
> 修复后的 M3 证据链与判定逻辑经独立重算**全部成立**：`m3_summary.json` 的族/总体宏平均与 75 条 per-run JSON 逐位一致（max diff = 0.0），报告表格与 summary 一致到 3 位小数舍入，band 表（informative∩band）数值一致，detection-key 修复后的 AUROC 正确；Q1–Q3 从冻结 criteria + 三族一致性规则独立重算与 summary/report **完全相同**（Q1/Q2/Q3 overall 均为 `mixed`）；Teacher Val gate（0.9633/0.5209/0.9404）来自保存 checkpoint 的 Val 重评（split=val），与 M1 Val 指标一致。
>
> 遗留 1 个**非阻塞证据数字错误** + 3 个措辞/脆弱性 minor，均不改变任何 Q 判定或 top-line 结论，但应在最终 sign-off 前修正。

## 独立重算结果（全部通过）

| 检查 | 结果 |
|---|---|
| 60 arm + 15 teacher(Test) + 15 teacher(Val) per-run JSON 存在，CSV 75 行 | ✓ |
| 从 75 条 per-run 重算 4 臂 × 3 族的 family mean±std 与 overall 宏平均（P/NRMSE/energy/full/score/auroc） | 与 `m3_summary.json` **max diff = 0.0** |
| M3_report §3.1/§3.2 数字（A–D overall、3 族 × 4 臂 × 3 指标） | 与独立重算最大偏差 4.7e-4（3 位小数舍入内） |
| Report §3.2 band 表（3 族 × 4 臂 × low/mid/high，informative∩band 重算） | 全部一致（如 mixture A: 0.113/0.152/0.162；D: 0.572/0.492/0.280） |
| detection AUROC（detection-key 修复） | 重算与 summary 一致（A 0.892/B 0.903/C 0.869/D 0.999；D 0.999±0.002） |
| Q2 单元提升（per-family，按生效 band∩informative 单元） | 独立重算 gaussian 0.444 / mixture 0.689 / student_t 0.733 |
| Q3 增益比 ρ=(C−A)/(B−A) | 独立重算 3.30/−0.17/0.17，与 summary/report 一致 |
| Teacher Test cross-Pearson | 重算 0.9642/0.5208/0.9394 = 报告 §3.2 |
| Teacher Val gate（保存 checkpoint，split=val） | 重算 0.9633/0.5209/0.9404 = 报告 §1/§4；`teacher_gate.split="val"` |
| informative mask 在 75 条记录中 | 恰为 3 组：gaussian 20、mixture 0–14、student_t 0–18（与报告 §1 一致） |
| Q1–Q3 verdict 独立重算（criteria + `_consistency_verdict`） | 与 summary/report **完全相同**：Q1 {yes,no,yes,mixed}、Q2 {partial,no,partial,mixed}、Q3 {yes,no,partial,mixed} |
| λ_J = 0.03、arms evaluation_split=test、gate split=val、pilot Val-only | summary/记录核对一致；pilot 配置 6c2a8719 与报告一致 |

## 遗留 findings

| ID | 严重度 | 位置 | 问题 | 最小修复 |
|---|---|---|---|---|
| **M3-R1** | **minor（证据数字错误，非 verdict）** | `src/sadiff/experiments/m3.py:124-141`（`_improvement_fraction`，cell key 为 `(seed, target, band)`，缺 family）；`M3_report.md:88,100`；`FINAL_SUMMARY.md:59` | **Q2 总体"单元提升比例"数字错误。** overall 调用（`m3.py:462`）把 3 个族记录放进同一 dict，`(seed,target,band)` 键跨族覆盖，最后只剩 student_t 的细胞：代码给出的 `q2_improvement_fraction = 0.7333` 实为 **student_t 单族**值。正确 pooled（135 个 (family,seed,target,band) 单元）为 **84/135 = 0.6222**；per-family 0.444/0.689/0.733。**不改变任何判定**：Q2 overall 仍为 mixed，0.6222 仍 < 0.90；per-family verdict 本来就用族内记录（正确）。 | `_improvement_fraction` 的 key 加入 family（或重写为按族 cell 汇总）；重跑 `scripts/reaggregate_m3.py`（无需重训，秒级），更新 M3_report:88/100 与 FINAL_SUMMARY:59 的 0.733→0.622（或改为报告 per-family 0.444/0.689/0.733 + 明确 pooled 定义）。 |
| **M3-R2** | minor（脆弱性） | `M3_report.md:84,98`；per-run `student_t_s*_A.json` | **Q1 student_t 的 "yes" 处于阈值边缘**：5 seed 的 A 臂 cross-NRMSE = [0.5672,0.5871,**0.6169,0.6183**,0.5876]，均值 0.5954 恰好 <0.60（判据用 seed 均值），但 **2/5 个 seed 单独不满足**。三族一致性下 Q1 overall=mixed 不受影响，但报告不应把 student_t Q1 描述成稳健"yes"。 | 在 M3 报告 Q1 处注明"student_t 为边缘通过（均值 0.5954 vs 0.60；2/5 seed 超阈）"。 |
| **M3-R3** | minor（措辞/归因） | `M3_report.md:99-101`、`170-173`；`FINAL_SUMMARY.md:67` | 两处措辞可被误读：① "Q3/Q2 not achieved" 与 Q3 gaussian 形式判定 "yes" 并存——该 yes 仅由 B−A=0.0013 的极小分母放大 ρ=3.30 造成，报告 §4 bullet 已解释，但 top-line 应明确"overall mixed；gaussian 的 yes 是分母伪影（C≈A）"。② "监督信号不是瓶颈，扩散的 Jacobian 可学性/优化是瓶颈"：梯度诊断显示 λ=0.03 下 $L_J$ 项梯度仅为 DSM 的 0.3%–2%（`*_B.json` 30 次诊断，`params_without_jacobian_grad=1/9`），因此负结果**特指"冻结 λ/未归一化 L_J 尺度下的 Oracle-JA"**，无法单独归因于"扩散不可学"；报告 §9 已列 λ 上限/目标尺度归一/二阶梯度方差/噪声加权等待查项，建议 §4.1/§10 与 FINAL_SUMMARY 同步限定为"在冻结损失形式下"。 | 改措辞；不涉及数值。 |
| **M3-R4** | nit（文档一致性） | `docs/PROTOCOL.md:249`（v1.3 §6.3(1)） | v1.3 只把 §6.2 的 mask 明确为元素均方根，但 §6.3(1) active-target 公式仍写成 $\sqrt{E_s\sum_{j\ne i}J^{\ast2}}$（求和），与代码元素-RMS 不一致；1e-10 阈值下 active 集不受影响（source 目标恒 0、target 2–4 远高于阈值）。 | 与 §6.2 同口径改写（元素均方根），消除文字不一致。 |
| **M3-R5** | observation | `M3_report.md:50,105` | "D 臂最强"成立（overall P 0.8097 / NRMSE 0.5510 / AUROC 0.999），但 gaussian 上 D 的 Pearson 0.9656 略低于 A/B/C（NRMSE 0.2289 最好）；报告 §3.2 已列该事实，建议 §4.1/§10 的"最强"明确限定为"总体及 mixture/student_t，gaussian 上与 A 相当"。 | 措辞限定。 |

## 未能验证 / 限制

- 未重训任何 M3 臂（Lead 要求 CPU-only、≤10 min）：以上是对已落盘 75 条 per-run 记录与 checkpoint 派生证据的**确定性重算**；per-run 记录本身的生成过程（GPU 训练）未重跑，但 M3 报告/CSV/summary 与记录三方一致，且 M1/M2 已独立验证同一 provider/evaluator 路径。
- A–D 初始化未配对（报告 §7/§9 已列为限制）：Q2 的单元比较是"评价输入配对"而非训练配对，Q3 增益比受 B−A 小分母影响（已单列）；这些是报告已声明的方法限制，不影响"未达预注册标准"的判定。
- M1/M2 不重新审计（按指示）；其评审结论（PASS-WITH-MINOR，且 band/mask/overall 已按本报告 §7 重聚合）沿用上一轮。

## 结论意见

M3 的数值证据、聚合与 Q1–Q3 判定**可用于 sign-off**；M3-R1（0.622 vs 0.733 与报告两处数字）建议在最终报告/总结中修正（修 key + 重聚合 + 改两处文本，无重训、分钟级），M3-R2/R3/R5 为措辞限定，M3-R4 为协议文字一致性。**无 blocking 项。**

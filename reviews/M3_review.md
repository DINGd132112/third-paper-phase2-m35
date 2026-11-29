# M3 最终聚焦复核（评审闭环后）

**对象**：M3（A–D 臂、Q1–Q3、λ pilot、报告/证据）在修复 commit `4f1f73e` 之后的状态
**方式**：CPU 只读复核：读取已提交 artifacts → 独立重算 summary → 与 M3_report 对照 → 检查 Q 代码/协议/泄漏；未重训、未改动任何文件（临时脚本在 `%TEMP%\m3_final_verify\`）
**仓库**：`git status --porcelain -- phase2` 在复核时仅有一个未跟踪的 `reviews/M3_math_review.md`（他人评审文件），M3 证据均已提交（`reports/results/m3` 共 93 个 tracked 文件：75 per-run + 15 teacher_val + summary/csv/lambda_pilot）。

## 0. 结论

**PASS-WITH-MINOR**

- **F00 已闭环**：`m3.py::_flatten_record` 已从 `jacobian.detection` 取 AUROC/AUPRC；`m3_summary.json` 与 `m3_arm_metrics.csv` 存在；用 75 条已落盘记录**独立重算** arms 的 per-family/overall（含 band∩informative）与 summary **全部一致（0 mismatch）**；M3_report 表格数值与 summary 在显示精度内一致（最大偏差 ≤6e-4，均来自 3 位小数展示舍入）。
- **Q1–Q3 代码与 PROTOCOL v1.3 §6.4 一致**：三族一致性规则已实现（`_consistency_verdict`：全 yes→yes、全 no→no、否则 mixed；记录值 Q1/Q2/Q3 overall 均为 `mixed`）；Q2 单元定义（band∩informative，B>A）与 fraction=**0.7333** 复算一致；Q3 增益比例复算一致（3.303/−0.173/0.171/1.101）；Q3 Teacher gate 使用 **Val**（`teacher_gate.split="val"`，15 个 `teacher_val/*.json` 的 `jacobian.split` 全为 `val`；per-family Val crossP 0.9633/0.5209/0.9404 与 M1 Val 证据一致）。
- **λ pilot 未变且早于 Test**：`reports/results/m3/lambda_pilot.json` 自 `9a876ae` 起无 diff；chosen=0.03 与 `m3_jacobian.yaml` 一致；`9a876ae` commit 时间 02:35:01，早于首个 Test 评价记录（`gaussian_s0_teacher.json` mtime 02:35:11）。PROTOCOL v1.3 changelog 对"Q2/Q3 文本澄清晚于 Test 开始、代码语义在 Test 前冻结"做了如实披露。
- **无剩余 blocking 泄漏问题**：M3 证据中 Test 仅用于最终 A–D/teacher Test 评价；pilot 仅 Val；informative mask 仅 Val；Q3 gate 仅 Val（从冻结 checkpoint 重评）；`allow_test=True` 仅 `m3.py:332,389` 最终评价处。M1/M2 修正值也已核对（band：M1 mixture high 0.3004、student_t high 0.9245；M2 mixture high 0.1696、student_t high 0.7604；overall 改为族宏平均，与 summary 一致）。
- **仍需处理的 minor 项**（见 §2，均不需要重训/重跑 arms）：其中 R1 建议在宣布"CLI 可从零复现"前修掉或写进复现步骤；R2–R8 为文档/溯源小项。

## 1. 已直接验证的事实（证据）

1. `m3_summary.json` 内部一致性：从 60 个 arm JSON 重算 A–D 的 per-family mean±std、overall（族宏平均）、band（对 `per_level` 的 informative∩band 重算）→ 与 summary **逐项一致**；`m3_arm_metrics.csv` 75 行数据 + 18 列。
2. Q verdict 独立重算（直接用 m3.verdict_q1/q2/q3 + `_improvement_fraction`/`_gain_ratio`/`_consistency_verdict`）→ 与 summary **完全相同**：
   `Q1 {gaussian:yes, mixture:no, student_t:yes, overall:mixed}`；`Q2 {partial,no,partial,mixed}`；`Q3 {yes,no,partial,mixed}`。
3. M3_report 表对照：§3.1 overall 4 臂 ×4 指标、§3.2 分族抽样（gaussian-A、mixture-D、student_t-D）、§3.5 band 抽样（mixture A–D low、D 的 high）、teacher Test/Val、Q2 fraction/gain、Q 表 → 全部在显示精度内一致（无真实不符）。
4. teacher_val 记录的 gaussian_s0 overall crossP=**0.9654014874** 与 M1 证据 teacher gaussian s0 完全相等（教师 bit 级一致/Val 固定输入），证明 gate 用的是正确的冻结教师、且只读 Val。
5. `m3_arm_metrics.csv` 76 行（含表头）、18 列；`teacher_val` 15 个文件；`reports/logs/m3_jacobian.log` 已提交（2913 行）；`git ls-files phase2/reports/results/m3` = 93。
6. 已知限制（D 臂无梯度分解、A–D 初始化不配对、run-dir 缺 JSONL/val_metrics、部分 config key 未读）在 `M3_report.md:137-143,159-166` 明确记录——与上一轮评审意见一致，属已披露限制。

## 2. 剩余 minor 项（建议 M3 sign-off 前顺手修，不需重跑）

- **R1【中-低·建议修】`run_arms` 路径会把 Q3 teacher gate 静默退回 Test**
  `m3.py:418`（`_aggregate(...)` 未传 `teacher_val_records`）→ `m3.py:450-453` fallback `teacher_gate.split="test"`。实测：对已落盘记录调用不带 teacher_val 的 `_aggregate` 得到 `split=test`。当前**已提交 summary 合规**（由 `reaggregate_m3.py` 生成，split=val），但 `M3_report.md:155` 的复现命令 `run_m3.py --skip-pilot` 若正常跑完会写出 test-gate summary，与证据不一致（且 Q3 gate 用到 Test）。修复：在 `run_arms` 内对每个 (family,seed) 调用 `evaluate_saved_teacher` 得到 Val teacher 并传入 `_aggregate`；或 `_aggregate` 在缺 teacher_val 时**报错**而非 fallback；并在 M3_report §8 把 `python scripts/reaggregate_m3.py` 列为**必跑**步骤（不是"若中断"）。
- **R2【低】PROTOCOL v1.3 文本与 changelog 不一致**：changelog item 4 写"见 §4 注"，但 §4（PROTOCOL:180-203）没有该注；item 5 称"§5 补记：Q3 Teacher 质量门槛使用 Val"，但 §5（:205-218）与 §6.4 Q3（:278-285）均未写入该句。建议在 §6.4 Q3 或 §5 增一句"Teacher 质量门槛在 Val 上评估（冻结 checkpoint，不读 Test）"并修正 changelog 引用。
- **R3【低-中】M3_report 梯度诊断区间与已提交 JSON 不一致**：报告 §5 写 `||g_DSM||≈0.1–0.47`、`||g_J||≈4e-4–7e-3`（DSM 的 0.3%–2%）；已提交 B/C 记录实际（min–max）：gaussian 0.108–0.497 / 3.6e-4–7.1e-3（≤2.6%）、mixture 0.100–0.392 / 3.4e-4–2.3e-3（≤1.6%）、student_t 0.137–**0.596** / 1.7e-3–**1.55e-2**（≤**7.0%**）。报告 §2 pilot "λ=0.03 ||g_J||≈2–4e-3" 与 `lambda_pilot.json` 该行 last-step（9.2e-4）也不一致（pilot 只存 last-step，无法追溯报告中的区间）。建议改用 JSON 精确区间或注明统计口径；pilot 全量诊断可考虑存档。
- **R4【低】M3_report §6 的 "parent-dependent score 信号占 mixture score RMSE 的 22%/48%/10%" 在 `reports/` 结果中无对应条目**（PROTOCOL §7 要求所有数字可由 reports/ JSON 追溯）；建议补充可追溯分析文件或删除具体数字。
- **R5【低】provenance 字段缺失**：Test teacher record（`m3.py:334-343`）与 teacher_val record（`:544-553`）未记录 `config_hash`/`git`/所用 checkpoint 路径；建议补齐（与 A–D record 一致）。
- **R6【低】`reaggregate_m3.py` 可复核性**：`out_dir = ROOT/reports/results/m3` 硬编码（不读 `run.reports_dir`），无法隔离重跑做验证；teacher checkpoint 选择用 `sorted(glob(...))[-1]`（`:55-59`），建议 assert 唯一并加 `--out-dir`。
- **R7【低】Q3 总体 ρ 的 NaN 语义**：`_gain_ratio`（`m3.py:156-158`）把无定义族静默排除出总体均值，而 v1.3 文本要求"报告 NaN 并注明"；本次三族均可定义，未触发；建议显式记录/断言。
- **R8【低】仓库卫生/状态**：`reviews/M3_math_review.md` 仍未跟踪（若需入库请提交）；M3_report 的"最终 M3 复评待进行"可在本复核入库后更新。

> 综上：M3 的**证据、Q1–Q3 判定、λ 冻结时序与泄漏隔离均通过**；无 blocking item。R1 是唯一需要在"可复现"口径上闭环的代码/文档不一致（不改变任何已提交结果），其余为展示/溯源/文档小项。建议 verdict：**PASS-WITH-MINOR**。

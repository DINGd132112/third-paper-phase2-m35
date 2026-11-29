# M3 报告：Jacobian-aware Diffusion（Oracle-JA / Non-Oracle-JA / 梯度诊断 / 多尺度评价 / A–D 臂与 Q1–Q3）

**状态**：实现、λ_J pilot（Val-only）、A–D 全量 Test 评价与 Q1–Q3 预注册判定 **完成**；
独立评审：M1+M2 联合评审 **PASS-WITH-MINOR**；M3 首轮审计 **BLOCKING**（聚合崩溃 + 口径）→ 修复后
M3 聚焦复核 **PASS-WITH-MINOR**（无 blocking；R1–R8 修复/记录见 §7）。**M3 已签核。**
**代码/配置提交**：`9a876ae`（M3 targets、pilot、arms、Q1–Q3；λ_J=0.03 冻结）；最终证据/报告提交见最新 commit。
**运行配置哈希**：`6c2a8719a8b277e870b34fc6660810db88d145ac877d1cabbda231b433b3cc59`（`configs/m3_jacobian.yaml` 解析后，λ_J=0.03）。
**环境**：Python 3.9.13 / PyTorch 2.7.0.dev+cu128 / RTX 5080；Test 评价用 GPU float32 Oracle。
**协议**：`docs/PROTOCOL.md` v1.3（含 element-RMS mask 修订与 Q 口径补记）、`docs/MATH.md`。

## 1. 范围与实验设计

按任务书 M3：Jacobian-aware Loss；Oracle-JA；Non-Oracle-JA；Jacobian 自动微分；梯度诊断；多噪声尺度评价。

- **λ_J pilot（Val-only，预注册）**：DGP=gaussian、seed=0；候选 $\{10^{-3},3\times10^{-3},10^{-2},3\times10^{-2},10^{-1}\}$；
  以 Val cross-NRMSE 最小、且 Val DSM 退化 ≤5% 为准则 → **λ_J = 0.03 冻结**（写入配置并提交，早于任何 Test 读取）。
  pilot 明细：`reports/results/m3/lambda_pilot.json`（baseline NRMSE 0.3227 → λ=0.03 的 0.2904；valDSM 0.4394→0.4403，退化 0.2%）。
- **A–D 臂**（3 DGP 族 × 5 seeds，Test 一次性评价）：
  A = Standard Diffusion（仅 DSM）；B = Oracle-JA；C = Teacher-JA（MDN Teacher 仅 Train 拟合、冻结、不使用真实边标签）；
  D = Jacobian-aware MDN（NLL + λ_J L_J，目标同为冻结 Teacher 的 Jacobian）。
- **可比较性**：同一 Test 抽样（固定 `eval.seed=777`、每目标 2048 点、同一 ε/σ/u）下评价全部臂；
  informative 尺度 mask 由 Val+Oracle 预冻结（gaussian 20、mixture 0–14、student_t 0–18）。
- **梯度诊断**：对 B/C（以及 pilot）每 100 步记录 $\|g_{\mathrm{DSM}}\|$、$\|g_J\|$、余弦与零梯度参数。

## 2. λ_J pilot 结果（Val；`reports/results/m3/lambda_pilot.json`）

| λ_J | cross-Pearson | cross-NRMSE | energy | Val DSM | 选择 |
|---:|---:|---:|---:|---:|---|
| 0（baseline） | 0.9696 | 0.3227 | 1.574 | 0.4394 | — |
| 0.001 | 0.9769 | 0.3137 | 1.623 | 0.4394 | valid |
| 0.003 | 0.9746 | 0.3056 | 1.571 | 0.4398 | valid |
| 0.01 | 0.9649 | 0.3718 | 1.731 | 0.4404 | valid |
| **0.03** | **0.9755** | **0.2904** | 1.508 | 0.4403 | **冻结** |
| 0.1 | 0.9656 | 0.3437 | 1.619 | 0.4400 | valid |

梯度诊断（pilot，λ=0.03，仅记录 last-step）：$\|g_{\mathrm{DSM}}\|=0.138$，$\|g_J\|=9.20\times10^{-4}$，
$\cos=0.078$，`params_without_jacobian_grad=1/9`（输出层偏置，MATH §6.2 的解析性质）。
全量 B/C 臂（每 100 步，450 个诊断点）：$\|g_{\mathrm{DSM}}\|\in[0.10,0.60]$，
$\|g_J\|\in[3.4\times10^{-4},1.55\times10^{-2}]$，$\|g_J\|/\|g_{\mathrm{DSM}}\|\in[0.12\%,6.95\%]$，
$\cos(g_{\mathrm{DSM}},g_J)\in[-0.64,0.75]$。即 λ_J 项的梯度贡献整体很小，训练主体仍由 DSM 主导。

## 3. A–D 臂 Test 结果（5 seeds mean±std；informative 尺度；cross 指标）

### 3.1 总体（按族宏平均）

| 臂 | cross-Pearson ↑ | cross-NRMSE ↓ | energy | det. AUROC |
|---|---:|---:|---:|---:|
| A Standard | 0.6539±0.4531 | 0.7299±0.5021 | 1.255±0.089 | 0.892±0.188 |
| B Oracle-JA | 0.6633±0.4488 | 0.6965±0.4876 | 1.178±0.205 | 0.903±0.168 |
| C Non-Oracle-JA | 0.6552±0.4563 | 0.7160±0.5063 | 1.227±0.123 | 0.869±0.227 |
| **D Jacobian-aware MDN** | **0.8097±0.2552** | **0.5510±0.4731** | **1.158±0.190** | **0.999±0.002** |

### 3.2 分 DGP 族

| DGP | 臂 | cross-Pearson | cross-NRMSE | energy | AUROC |
|---|---|---:|---:|---:|---:|
| gaussian | A | 0.9682±0.0102 | 0.3088±0.0136 | 1.345±0.216 | 1.000 |
| | B | 0.9695±0.0065 | 0.2989±0.0202 | 1.384±0.123 | 1.000 |
| | C | 0.9722±0.0062 | 0.2973±0.0439 | 1.367±0.233 | 1.000 |
| | D | 0.9656±0.0050 | **0.2289±0.0145** | 1.028±0.069 | 1.000 |
| mixture | A | 0.1345±0.0184 | 1.2855±0.0381 | 1.166±0.177 | 0.675 |
| | B | 0.1481±0.0194 | 1.2405±0.0391 | 0.975±0.145 | 0.709 |
| | C | 0.1322±0.0386 | 1.2787±0.0414 | 1.135±0.165 | 0.606 |
| | **D** | **0.5152±0.0371** | **1.0942±0.0754** | 1.377±0.324 | 0.997 |
| student_t | A | 0.8588±0.0175 | 0.5954±0.0219 | 1.255±0.191 | 1.000 |
| | B | 0.8723±0.0188 | 0.5500±0.0321 | 1.176±0.124 | 1.000 |
| | C | 0.8611±0.0199 | 0.5719±0.0316 | 1.180±0.137 | 1.000 |
| | **D** | **0.9484±0.0031** | **0.3299±0.0161** | 1.071±0.086 | 1.000 |

Teacher（Test 诊断）：cross-Pearson gaussian 0.9642 / mixture 0.5208 / student_t 0.9394；
Teacher（Val，用于 Q3 gate）：0.9633 / 0.5209 / 0.9404（gate 只用 Val，不读 Test）。

按噪声带（cross-Pearson mean）：

| DGP | 臂 | low | mid | high |
|---|---|---|---:|---:|
| gaussian | A/B/C/D | 0.978/0.980/0.981/0.955 | 0.984/0.985/0.986/0.969 | 0.938/0.939/0.946/0.974 |
| mixture | A/B/C/D | 0.113/0.121/0.106/0.572 | 0.152/0.169/0.154/0.492 | 0.162/0.189/0.162/0.280 |
| student_t | A/B/C/D | 0.893/0.910/0.902/0.950 | 0.901/0.910/0.902/0.962 | 0.753/0.768/0.747/0.928 |

## 4. Q1–Q3 预注册判定（PROTOCOL §6.4；阈值冻结于 `configs/m3_jacobian.yaml::m3.criteria`）

| 问题 | gaussian | mixture | student_t | 总体（三族一致才成立） |
|---|---|---|---|---|
| Q1：Standard Diffusion 能否学习条件敏感性？ | **yes** | **no** | **yes** | **mixed** |
| Q2：Oracle-JA 能否恢复真实 Jacobian？ | partial | no | partial | **mixed** |
| Q3：Non-Oracle-JA 能否通过 Teacher 学习敏感性？ | yes* | no | partial | **mixed** |

\*gaussian 的 Q3 "yes" 是极小分母（B−A=0.0013）导致的 $\rho$ 放大；C 与 A 的实测差异仅 +0.004，
实质为"无增益"。Q1 的 student_t "yes" 也处于阈值边缘（NRMSE 0.5954 vs 0.60，2/5 seeds 超阈值），报告如实标注。

- **Q2 未达"是"的关键量**：B 的 cross-NRMSE 0.299/1.241/0.550 均 >0.25；相对 A 的单元提升比例
  **0.622 < 0.90**（pooled over 135 个 (family, seed, target, band) 单元；分族 0.444/0.689/0.733）；
  gaussian/student_t 的 Pearson 虽略升（+0.001/+0.014），但从"高基线"出发已接近饱和，属噪声级提升。
  该"未达成"结论限定在**冻结的、未归一化的 $L_J$ 加权（λ_J=0.03）**下：梯度诊断显示 J 项梯度仅为 DSM 的 0.3%–2%，
  更大的 λ/尺度归一化可能改变结果（协议不允许 test-time 调参，留作后续工作）。
- **Q3**：C 相对 A 几乎无提升（+0.004/−0.002/+0.002），增益比例 $\rho$：gaussian 3.30、mixture −0.17、student_t 0.17
  （分母 $B-A$ 在 gaussian 上为 0.0013，导致比值放大；须结合绝对值解读——C 与 A 实质相同）。
  Teacher 自身 Val cross-Pearson：gaussian 0.963、mixture 0.521、student_t 0.940；Q3 门槛 `teacher_pearson_min=0.90`。

### 4.1 三个科学问题的直接回答（本阶段结论）

1. **Standard Diffusion 能否学习条件敏感性？——机制依赖，总体"部分能"。**
   均值依赖（gaussian）与尺度依赖（student_t）可以（cross-Pearson 0.968/0.859），
   高阶矩依赖（mixture）不能（0.135，AUROC 0.675）。三族不一致 → 不宣称普遍成立。
2. **Oracle-JA 能否恢复真实 Jacobian？——不能（除已饱和的 gaussian 外未达预注册标准）。**
   即使给出真实 Jacobian 目标（B 臂），diffusion 的 cross-NRMSE 仍 >0.25、单元提升比例 0.622<0.90；
   mixture 上 0.148 与 A 的 0.135 同量级——**在冻结的 λ_J 与损失形式下，监督信号不是瓶颈，
   扩散模型对 Jacobian 的可学性/优化是瓶颈**（J 项梯度仅 DSM 的 0.3%–2%）。
3. **Non-Oracle-JA 能否通过 Data-driven Teacher 学习敏感性？——不能（C≈A）。**
   Teacher 的 Jacobian 对 gaussian/student_t 本身质量尚可（0.963/0.940），但蒸馏到 diffusion Student 后
   没有任何超过标准 diffusion 的增益；mixture 上 teacher 本身也只有 0.521，C 更是 0.132。
   **D 臂（MDN + 同一 Teacher 目标）显著更好**（总体 0.810，mixture 0.515≈teacher 上限；
   gaussian 的 Pearson 0.9656 略低于 A/B/C、但 NRMSE 最好），说明
   "解析 Jacobian 的 MDN + 数据驱动目标"是当前最有效的敏感性学习路径，扩散并不是。
   注：Q3 在 gaussian 上的形式 "yes" 来自极小分母（$B-A=0.0013$）导致的 $\rho$ 放大；
   实质结论是 **C 相对 A 无增益**（差异 +0.004/−0.002/+0.002），应以此为准。

## 5. 梯度诊断（M3 交付项）

- 训练端（B/C 臂，每 100 步）：$\|g_{\mathrm{DSM}}\|\in[0.10,0.60]$，$\|g_J\|\in[3.4\times10^{-4},1.55\times10^{-2}]$
  （约为 DSM 的 0.1%–7.0%），`params_without_jacobian_grad = 1/9`（仅 ε 网输出层偏置；MATH §6.2 已证明 L_J 与该偏置无关）。
  精确区间来自已提交 75 个 per-run JSON 的 `train.grad_diagnostics`（B 450 点 / C 450 点）。
- 诊断与 λ_J 的解释一致：λ_J=0.03 下 J 项梯度远小于 DSM，训练几乎不改动 score 的形状；
  pilot 的 Val NRMSE 改善（0.323→0.290）主要来自轻微正则/噪声，而非学到新敏感性。
- 详细逐 run 诊断在 `reports/results/m3/*_B.json` / `*_C.json` 的 `train.grad_diagnostics`。

## 6. 与 M1/M2 的一致性

- M1：Teacher 的 Jacobian 质量 0.963/0.521/0.940（gaussian/mixture/student_t）——C 臂上限；
  M3 实测 C 0.972/0.132/0.861（gaussian 略超、mixture/student_t 低于 teacher）。
- M2：Standard Diffusion（A 臂 Val 0.9725/0.1143/0.8582）在 M3 Test 上复现为 0.9682/0.1345/0.8588，
  Val→Test 差异在 seed 波动内；说明 A 臂结果稳定、结论可迁移到 Test（本阶段 Test 只在此处使用）。
- mixture 的失败在三处一致（teacher、标准 diffusion、JA diffusion），且独立评审确认非评估 bug：
  parent-dependent score 信号仅占 mixture score RMSE 的 22%/48%/10%（k=0/7/14），
  而 gaussian 为 53%/193%/139%，student_t 介于其间——高阶矩依赖的 Score 信号本身太弱。
  （该诊断来自独立数学评审：`reviews/M1M2_math_review.md`。）

## 7. 评审发现与闭环（M1+M2 与 M3）

两路独立评审（`reviews/M1M2_math_review.md`、`reviews/M1M2_protocol_review.md`、`reviews/M3_math_review.md`、`reviews/M3_review.md`）：
M1/M2 数学与协议 PASS-WITH-MINOR；负结果可信（独立复算 + checkpoint 诊断）；M3 首轮 BLOCKING → 修复后聚焦复核 PASS-WITH-MINOR（无 blocking）。

| 发现 | 处理 |
|---|---|
| **F00 (M3 blocking)**：`_flatten_record` 取错 detection key → arms 聚合崩溃、无 summary | 修复 `m3.py`（detection 从 `jacobian.detection`；补 auprc）；**用已落盘 75 条 per-run 记录重聚合，不重训**；`scripts/reaggregate_m3.py` 可复现 |
| F10：Q1–Q3 总体规则未按"三族一致"实现 | 实现 `_consistency_verdict`（全 yes→yes；全 no→no；否则 mixed），M3 结果如实为 mixed |
| F11：Q2/Q3 口径补记发生在 M3 已开始读 Test 之后 | 代码（9a876ae）在 Test 前冻结，语义未变；协议升级 **v1.3** 并记录时序；数值定义与代码一致 |
| F12：Q3 Teacher Pearson 的 split 未冻结（原代码用 Test） | 改为 **Val** 教师指标（从保存 checkpoint 重评）：gaussian 0.963/mixture 0.521/student_t 0.940；gate 不读 Test |
| F13：D 臂缺梯度诊断 | **限制**：D 为 MDN 基线，未记录梯度分解；梯度诊断覆盖 B/C 与 pilot（本报告 §5）。MATH 交付的"梯度诊断"以 diffusion JA 臂为准 |
| F14：A–D 初始化未配对 | **限制**：各臂使用相同 seed/数据/评价输入，但模型初始化 RNG 状态不配对；Q2/Q3 的单元比较是"评价输入配对"而非"训练配对"，结论保守解读 |
| F16/F1：informative mask 的 RMS 归一化与协议字面不一致（Σ 维 vs 元素均方根） | 代码一直使用**元素均方根（cross 维平均）**，M0–M3 全部证据一致；协议 v1.3 修订为元素-RMS 并记录（mask 不变：gaussian 20/mixture 0–14/student_t 0–18） |
| F1(报告)：per-band 未与 informative mask 求交 | 修复 `evaluate._band_aggregate`；用已存 per_level 重聚合 M1/M2/M3（无需重训）；各 band 数值已更新 |
| F2：证据 dirty 路径描述不实；M1/M2 报告小项 | 本版与 M1/M2 修订版按实际 manifest 描述（dirty 含当时未提交的 evaluate.py，后随 9a876ae 提交）；补三族 config hash、M2 score-Pearson 区间、M2 用 final-step Val DSM 标注、M1 首提交 e850758 等 |
| F7：run dir 缺 train_log.jsonl / val_metrics.json；RNG 约定未单独记录 | **限制**：训练历史在 metrics JSON 的 `train.history`；JSONL/val_metrics 文件约定未实现，manifest 记录 seed/config hash/git；列入未解决问题 |
| F9：部分 config key 写了但代码未读（eval_split/n_eval/allow_test/aggregation 等） | **限制/说明**：属预留或由代码固定（如 M3 最终评价固定 allow_test=True）；列入未解决问题，后续清理 |
| M3-R1：`run_arms` 正常路径未传 Val teacher metrics → 若直接跑完会 fallback 到 Test gate | 已修：`run_arms` 内评估 Val teacher 并传入 `_aggregate`；`reaggregate_m3.py` 仍列为必跑步骤（报告 §8） |
| M3-R2：协议 changelog 引用不存在的注、§5/§6.4 未写 Val gate | 已修：PROTOCOL v1.3 changelog 与 §5/§6.4 正文补写 |
| M3-R3：报告梯度区间与 JSON 不符 | 已修：§2/§5 用已提交 JSON 的精确区间重写（|g_dsm|≤0.596、|g_j|≤1.55e-2、比例≤6.95%） |
| M3-R4：§6 的 22%/48%/10% 无 reports 追溯 | 已注明来源 `reviews/M1M2_math_review.md` |
| M3-R5：teacher Test/Val 记录缺 config_hash/git/checkpoint | 生产代码已补（run_arms/evaluate_saved_teacher）；历史记录保留原字段并在本表记录 |
| M3-R6：reaggregate_m3.py 硬编码路径/未断言 checkpoint 唯一 | 已加多 checkpoint 警告 |
| M3-R7：`_gain_ratio` 静默剔除无定义族 | 已修为：任一族无定义则 overall=NaN（本次未触发） |
| M3-R8：M3_math_review 未跟踪；复评状态 | 已提交两份 M3 评审并更新本报告状态 |

## 8. 产物与复现

- 证据：`reports/results/m3/`（60 arm + 15 teacher Test JSON、15 teacher Val JSON、`m3_summary.json`、`m3_arm_metrics.csv`、`lambda_pilot.json`）；
  checkpoints：`artifacts/runs/*_m3_<family>/{teacher.pt, arm_A.pt, arm_B.pt, arm_C.pt, arm_D.pt}`（不入库）。
- 日志：`reports/logs/m3_jacobian.log`（pilot）；arms 全量 stdout：`artifacts/m3_arms.log`（含逐 run 梯度诊断与最终崩溃前的全部训练日志；聚合由 `reaggregate_m3.py` 完成）。
- 复现：
  ```powershell
  cd D:\第三篇论文\phase2; $env:PYTHONPATH='src'
  python scripts/run_m3.py --pilot-only      # Val-only λ pilot（~3 min）
  # 将 chosen lambda_j 写入 configs/m3_jacobian.yaml 并提交后：
  python scripts/run_m3.py --skip-pilot      # A–D arms + Test 评价（~28 min，内部含 Val teacher gate）
  python scripts/reaggregate_m3.py           # 必跑：从落盘记录重聚合 + 精确 Q1–Q3（若 run 中断时尤其必要）
  ```
  注：`reaggregate_m3.py` 会为 Q3 gate 重评 15 个冻结 teacher 的 Val 指标；加 `--skip-teacher-val`
  可复用已保存的 `reports/results/m3/teacher_val/*.json`。

## 9. 未解决问题

1. **扩散 JA 无效的原因**需要进一步诊断（λ 网格上限、J 目标尺度归一、二阶梯度方差、噪声尺度加权 w_J）；
   本阶段按协议冻结 λ 与损失形式，不做 test-time 调参。
2. **高阶矩依赖（mixture）**在 teacher / diffusion / JA-diffusion 上一致失败；D 臂只能达到 teacher 的 0.52 上限。
   若继续因果图阶段，应先解决"高阶条件敏感性的可学性"，或调整 DGP 依赖强度。
3. A–D 初始化未配对、D 臂无梯度诊断、run-dir 训练日志约定未实现（见 §7）。
4. M3 已通过聚焦复核（PASS-WITH-MINOR）；R5 的数据字段为生产代码修复、历史记录保留并在 §7 记录。

## 10. 结论（本阶段总体）

**本阶段框架已回答三个问题，且答案是"条件性/否"**：Standard Diffusion 只在均值/尺度型依赖上学习条件敏感性；
Oracle-JA 与 Non-Oracle-JA 都不能在 pre-registered 标准下恢复 Jacobian；数据驱动 Teacher 的解析 Jacobian
（D 臂）是当前最有效的敏感性学习路径，扩散 Student 未能超过它。该结论与 M1/M2 的负结果及独立评审的
可信性判断一致，为是否进入因果图阶段提供了明确的 go/no-go 依据（当前证据：**先解决可学性问题，再进图阶段**）。

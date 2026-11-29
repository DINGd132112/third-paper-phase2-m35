# M1+M2 数学独立评审（Teacher / Diffusion / Evaluation / 负结果可信性）

**评审人**：math-reviewer（独立评审，未参与实现）
**评审对象**：M1+M2 代码 commit `3d4c49c`；证据 commit `10eabdf`（当前 HEAD，含 M1/M2 证据 + M3 前置代码 `9a876ae`）；项目 `D:\第三篇论文\phase2`
**评审时间**：2026-11-30（M3 arms 任务在当前 GPU 上并行运行中，本评审只用 CPU）
**参考**：`docs/PROTOCOL.md` v1.2、`docs/MATH.md`、`configs/*.yaml`、`reports/M1_report.md`、`reports/M2_report.md`、`reports/results/m1|m2/*.json`、`reports/results/m1|m2_*_summary.{json,csv}`
**独立性声明**：本评审自行实现参考计算（teacher 加噪密度的直接数值卷积、score 的有限差分与后验加权解析式、Tweedie 恒等式、J 的有限差分、独立评价循环、独立聚合重算、独立 checkpoint 诊断），并直接加载已提交 checkpoint 做负结果诊断；未使用实现者的测试结论作为依据，所有临时脚本在 `C:\Users\admin\AppData\Local\Temp\m12_math_review\`（仓库外），仓库内只写本文件。

---

## 0. 结论

> ### **PASS-WITH-MINOR**
>
> **未发现 blocking 问题；M1/M2 的数学实现正确，两个主要负结果（teacher / standard diffusion 在 mixture 高阶矩依赖上失败）经独立诊断判定为"可信的真实负结果"，不是评测实现 bug 的伪影。**
>
> 但发现 **2 项必须在 M3 正式报告前闭环的 major 问题**（均在**评价定义/聚合**层，不在模型数学层，且不改变 M1/M2 负结果的定性结论，可由已保存的 per-level 指标后处理修正）：
> 1. **F1**：informative mask 的统计量归一化与 PROTOCOL §6.2 公式不一致（代码用逐元素 RMS，协议写"对跨节点维求和后的 RMS"，相差 √(N−1)=2 倍），导致 mixture 的冻结 mask 为 0–14，而按协议公式应为 0–15；M1/M2 mixture headline 数值因此有 5%–100% 的偏移（能量类指标最明显）。
> 2. **F2**：per-band 聚合没有按 PROTOCOL §6.3(7) 与 informative 尺度取交集（`evaluate.py::_band_aggregate`），导致 M1/M2 报告与未来 M3 报告的"高噪声带"数字显著失真（M1 mixture high band 报告 0.1298，协议口径 0.3004；NRMSE 19.85 vs 2.16）。
>
> 另有 minor/nit：报告 provenance 措辞（dirty 不止 M3 文件）、M1/M2 "overall" 用 pooled 而非族宏平均、负结果解释中"NLL gap 小 ⇒ 密度几乎一致"的说法过强、M3 代码的 Q1–Q3"总体结论"逻辑与协议末条不一致、M3 `run()` 默认会重跑 pilot 覆盖已冻结 λ、D 臂缺梯度诊断、MATH 引用不存在的测试文件等。
>
> **Sign-off 建议**：M1/M2 数学与实验数值可 sign-off；F1/F2 在 M3 汇总/报告前修正（F1 建议以 PROTOCOL v1.3 amendment 把公式改为已实现的逐元素 RMS，从而与 M0 起冻结的 mask 0–14 / 20 / 0–18 一致，λ pilot 与 arms 训练本身不受影响）；F3–F8 可在 M3 报告中一并处理。

> **M0 评审勘误**：F1 的 mask 归一化差异自 M0 起就存在。我在 M0 评审 §3.8 曾错误地断言"实现与文档公式一致"（当时只核对了数值复现，未发现 √(N−1) 归一化差）；本次更正。该差异不改变 M0 的报告数值（M0 报告保存的是实现值），但 PROTOCOL 公式需修正或代码需改。

---

## 1. 审阅方法与工作树状态

- 评审前查证：`git status` 仅 ` M phase2/reports/logs/m3_jacobian.log`（M3 arms 任务的实时日志），M1/M2 代码/证据与 HEAD 一致。M3 arms 正在 GPU 上运行（当前进度 gaussian s2 左右），本评审全部使用 CPU（Oracle/checkpoint 诊断），未干扰该任务。
- 已提交 checkpoint 通过 `torch.load(map_location="cpu")` 加载，并在 float64 CPU 上重建 DGP/划分/标准化/Oracle 进行诊断。所有 M1/M2 指标复现均与已提交 JSON 逐位一致（见 §3.3），说明 checkpoint 与证据 JSON 对应。
- 未重新训练 15 个 M1 run / 15 个 M2 run（GPU 被 M3 占用且不必要）：改用"已提交 checkpoint + 独立评价循环"重算，结果与 JSON 完全一致。

---

## 2. Findings

严重度：**blocking** = 数学错误/无法验证的核心声明；**major** = 影响后续里程碑结论/报告、须在对应里程碑前修；**minor** = 不改变 M1/M2 定性结论但应闭环；**nit** = 文档/报告瑕疵。

| ID | 严重度 | 位置 | 问题 | 最小修复 |
|---|---|---|---|---|
| **F1** | **major** | `docs/PROTOCOL.md:222-232`（§6.2 公式 line 226）；`src/sadiff/evaluation/evaluate.py:69-85`（`compute_informative_levels` 的 total/count、line 84 的 rms） | **informative mask 的统计量定义与协议公式相差 √(N−1)=2 倍。** PROTOCOL 定义 $\mathrm{RMS}_k=\sqrt{\mathbb E_{\text{样本},i}\sum_{j\ne i}[J^\ast_j]^2}$（先对跨节点维**求和**再取期望），代码实现为 $\sqrt{\mathbb E_{\text{样本},i,j\ne i}[J^{\ast2}_j]}$（对样本×跨节点维**求元素平均**）。因每个 target 恒有 $N-1=4$ 个跨节点维，二者相差 2 倍。后果：按协议公式，mixture level 15 的 sum-RMS = 1.374e-3 ≥ 1e-3 应纳入 informative，而代码 element-RMS = 6.87e-4 < 1e-3 被排除 → **mixture 冻结 mask 为 0–14，而协议口径为 0–15**（gaussian 20、student_t 0–18 两种口径相同）。同源问题也存在于 §6.3(1) 的 active-target 判据（`evaluate.py:178`），但 1e-10 阈值下无实际影响（source 目标 J 恒为 0，target 2–4 远高于阈值）。影响：M1 mixture headline（0–15 口径）cross-Pearson 0.5209→0.5016、NRMSE 1.071→1.213、energy 1.313→1.987；M2 mixture 0.1143→0.1171、1.298→1.517、1.205→2.664。**定性结论不变**（仍为失败），且 λ pilot 在 gaussian 上（mask 两种口径均为全 20 层）不受影响。 | 二选一：**(a) 推荐**：PROTOCOL v1.3 amendment 将 §6.2/§6.3(1) 公式改为已实现的"逐元素 RMS"（与 M0 起冻结的 mask 0–14 一致，无需重算任何数值，只需 amendment 记录）；**(b)** 改代码为 sum-RMS、重算 mask（mixture→0–15），并从已保存的 `per_level` 后处理重算 M1/M2/M3 的 overall（无需重训）；M3 arms 结果可后处理，λ pilot 不受影响。**必须在 M3 报告数字定稿前决定**。 |
| **F2** | **major** | `src/sadiff/evaluation/evaluate.py:99-108`（`_band_aggregate`，调用处 line 237）；`docs/PROTOCOL.md:247-249`（§6.3(7)） | **per-band 聚合未与 informative 尺度取交集。** 协议要求 `band = 该噪声带内（与 informative 尺度取交集）逐层宏平均`，代码对带内**全部** level（含被 mask 排除的 level）取平均。对 mixture/student_t 的 high band（[14,20)）影响最大。实测（5 seed 均值）：M1 mixture high band cross-Pearson 报告 0.1298 / 协议口径 **0.3004**（M1 student_t 0.8917 / **0.9245**）；M2 mixture high 0.1426 / **0.1696**（student_t 0.7432 / **0.7604**）。NRMSE/energy 失真更大：M1 mixture high band NRMSE 20.32（协议口径 2.25）、energy 1270（协议口径 5.60）；M2 mixture high band NRMSE 96.9（协议口径 2.92）、energy 42348（协议口径 8.82）。**headline overall（informative-only，正确）与 Q1–Q3 判定不受影响**（Q2 提升比例的 `_cells` 已正确取交集），但 M1/M2 报告的 band 表与未来 M3 的 band 汇总行不符合冻结协议。 | 给 `_band_aggregate` 传入 mask 并过滤 `row["level"] in informative`；用已保存 `per_level` 重算 M1/M2 报告 band 表（无需重训）；M3 report 的 band 行同样后处理。改完必须更新 M1/M2 报告中的 band 表（尤其 M1 §6.2 的"高噪声带仅 0.130"应改为 0.300 并重述）。 |
| **F3** | minor | `reports/M1_report.md:6`；`reports/M2_report.md:6`；`reports/results/m1|m2/*.json` 的 `git.dirty_paths` | **provenance 描述不准确**：报告称 dirty "仅含当时尚未提交的 M3 文件"，但 15 个 M1 run 与 15 个 M2 run 的 JSON 都记录 `M phase2/src/sadiff/evaluation/evaluate.py`（未提交的评测代码改动，后随 `9a876ae` 提交）。**数值上无害**：我用已提交的 `evaluate.py` 重算 M1/M2 指标，与 JSON 完全一致（见 §3.3），说明该 dirty 版本与提交版本在指标上等价（`9a876ae` 对 evaluate.py 的改动为增量参数/`per_target_level`，不改指标公式）。 | 更正报告措辞；或提交后重跑证据。建议在 M3 报告中记录"evidence 生成时 evaluator 为 dirty 版本、重算一致"。 |
| **F4** | minor | `src/sadiff/experiments/m1.py:85-89`；`m2.py:75-79`；`reports/M1_report.md:64`；`reports/M2_report.md:66` | M1/M2 summary 的 `overall` 是 15 个 run 的 **pooled** mean±std，而 PROTOCOL §6.3(7) 定义总体为"先按族求 seed 均值，再对族等权宏平均"。等 run 数下两口径的均值相同，但 std 不同（M1 cross-Pearson 0.2132 pooled vs 0.2491 macro；M2 0.3949 vs 0.4660），pooled std 低估跨族差异。M3 `_aggregate` 已按协议用 macro_average（正确）。 | M1/M2 报告显式标注"pooled across families"或改用 macro 口径；M3 沿用 macro。 |
| **F5** | minor | `reports/M1_report.md:76-77`、`:82-84`；`docs/MATH.md` §5 | **负结果解释中"NLL gap 小 ⇒ 密度/score 质量很高"的说法过强，且未指出 NLL gap 是均值（可抵消）。** 实测 M1 mixture teacher：NLL gap 0.00307（我的复现与 JSON 一致到 1e-7），但逐样本 $|\Delta\log p|$ 的分箱均值约 **0.06–0.10 nats**；"忽略 w 依赖"的对称混合替代模型的 NLL 代价仅 0.008（target 4）/0.024（target 3）/0.030（target 2）nats/样本——即 w 依赖在 KL 意义下极弱，却在 score Jacobian 意义下是**唯一的父依赖信号**。这恰好解释"密度近似好、J 差"并不矛盾，但报告应改写为"KL 级接近、逐点密度误差 6–10%"，避免读者误以为密度已近乎完美。 | 修正 M1 报告 §6.1/§6.3 的措辞；在 M3 解释 Q3 时引用逐点误差与 J 的关系。 |
| **F6** | minor | `src/sadiff/experiments/m3.py:455-466`；`docs/PROTOCOL.md:275` | **Q1–Q3 的"overall"判定**由 macro 平均指标直接套用 verdict 函数得到，而协议 §6.4 末条规定"总体结论 = 三族结论一致时成立，否则如实报告分族差异"。若三族分族结论不一致，代码的 `overall` 可能给出误导性的 yes/no/partial。 | 用"三族分族 verdict 一致则取之一致值，否则 overall='mixed'"的规则替换；per-family verdict 保留。 |
| **F7** | minor | `src/sadiff/experiments/m3.py:503-507`；`scripts/run_m3.py:64-72` | `run()` 默认 `run_pilot=True`，会**重跑 pilot 并用新结果覆盖**配置文件里已冻结的 λ（当前 arms 任务用 `--skip-pilot` 正确读取了冻结值 0.03，故不受影响）；若有人直接 `python scripts/run_m3.py`（无参数）会重新选择 λ，违反"λ 已冻结"。 | 默认改用配置中的冻结 λ；只有显式 `--pilot-only` 才跑 pilot；`--skip-pilot` 与默认行为一致。 |
| **F8** | minor | `src/sadiff/trainers/diffusion.py:173-199`、`trainers/teacher.py:102-123`；`docs/MATH.md:177-183` | **梯度诊断只对 diffusion trainer 实现**；D 臂（TeacherTrainer + $L_J$）没有梯度诊断，而 MATH §6.2 要求记录 $\|g_{\rm DSM}\|$、$\|g_J\|$、cosine、每个参数是否从 $L_J$ 得到非零梯度，并写入 `diag/loss_split_grads.jsonl`。实现只在训练指标 JSON 里存聚合字段（`grad_norm_dsm/grad_norm_jacobian/grad_cosine/params_without_jacobian_grad`），没有 per-parameter JSONL 文件。 | ① 为 TeacherTrainer 的 JA 路径补同样的诊断；② 按 MATH 写 `diag/loss_split_grads.jsonl`（或修订 MATH 以匹配现有 JSON 字段）。 |
| **F9** | nit | `src/sadiff/experiments/m3.py:213-214,242-244` | pilot 的"≤5% DSM 退化"判据用的是 `history[-1]["val_dsm"]`（最后一步），而不是所选 checkpoint 的 val DSM；实测所有候选与 baseline 差 <0.3%，远小于 5%，不影响 chosen λ。 | 用 checkpoint-selected val DSM；或在方法中注明口径。 |
| **F10** | nit | `docs/MATH.md:174-175`、`:182`；`docs/MATH.md:88` | MATH 仍引用 `tests/test_jacobian_loss.py`（不存在；实际覆盖在 `tests/test_losses.py`）与 `diag/loss_split_grads.jsonl`（未产生）；MATH §4.3 说 Teacher 的加噪 Score "由 §3.2 的闭式给出"，但 §3.2 是 2 分量 DGP 混合，teacher（4 分量）的加噪密度/score 闭式只在 PROTOCOL §3.1 给出——数学上完全同构，但文档引用不精确。 | 更新 MATH 引用与文件名；在 MATH 补 teacher 加噪闭式（或注明同 PROTOCOL §3.1）。 |
| **F11** | nit | `src/sadiff/evaluation/metrics.py:19-20,36-39` | `pearson` 对常值输入返回 0.0、`energy_ratio` 对零 target 返回 NaN 的约定未在协议中定义；当前数据未触发"预测恒零"情形（若有，0.0 会人为拉低平均 Pearson）。 | 在协议/文档中记录该约定，或统一为 NaN 并在聚合中显式处理。 |
| **F12** | observation | `src/sadiff/experiments/m3.py:294-312` | M3 arms 会**重新训练**冻结 teacher（而非加载 M1 checkpoint），与协议 §4 "冻结的 MDN Teacher"字面有差异；实测 gaussian s0 重训 teacher 与 M1 checkpoint **逐参数完全相同**（max diff 0.0，same best_step），且只接触 Train，因此数值等价；但建议直接复用 M1 checkpoint 以省算力并强化 provenance。 | 可选：C/D 臂从 M1 checkpoint 加载 teacher；如保留重训，在报告注明等价性验证。 |
| **F13** | observation | — | （非缺陷）M1/M2 的 evidence 用 float32 Oracle 评价；实测 float32 vs float64 Oracle 对 cross-Pearson 的影响 ≤8e-8（mixture teacher），student_t Oracle J 的相对差 ≤1.4e-6、corr=1.0——报告"~1e-3 差异可忽略"成立且更小。 | 无。 |

> 备注：F1/F2 是**评价定义层**的偏差，不改变 M1/M2 的数学模型正确性，也不改变"teacher/diffusion 在 mixture 高阶矩依赖上失败"这一负结果的定性有效性（两种口径下结论一致，见 §4）；但 M1/M2 报告中受影响的数字（mixture headline 的 NRMSE/energy、band 表）应在 M3 报告前用 F1/F2 的修正口径更新。

---

## 3. 独立数学验证（任务 1–3）

### 3.1 Teacher 数学（任务 1）

**独立方法**：随机初始化的 4 分量 MDN（float64，`hidden=(32,32)`）与已提交的 mixture/student_t/gaussian teacher checkpoint（seed 0）；参考值用 `scipy.integrate.quad` 对 teacher 条件密度直接卷积、对 score 做中心差分、按 MATH 的后验加权公式独立实现。

| 检查 | 结果 |
|---|---|
| $\log\pi$ 归一化 | 偏差 2.2e-16 |
| 条件密度归一化（∫p dy，y∈[-40,40]） | 1.0000000000（3 例） |
| **加噪密度** $p_{T,\sigma}=\sum_k\pi_k\mathcal N(u;\alpha\mu_k,\alpha^2\varsigma_k^2+\sigma^2)$ vs 直接卷积（4 分量，含 $\alpha{=}0.997/\sigma{=}0.075$ 与 $\alpha{=}0.075/\sigma{=}0.997$ 两端） | **最大相对误差 2.1e-15** |
| 加噪 Score vs $\partial_u\log p$ 有限差分 | 最大 1.7e-11（相对 1.7e-10） |
| Score vs 独立后验加权解析式 | **逐位 0.0** |
| **DSM/Tweedie 恒等式** $E[\varepsilon\vert u]=-\sigma s_T$（4 分量混合，含两端噪声） | 最大 7.0e-15 |
| 单分量 MDN 退化为 Gaussian 解析密度/Score | 逐位 0.0 |
| **Score Jacobian** $J_T=\partial_c s_T$ autodiff vs 中心差分（$h=10^{-6}$，4 个 $\alpha/\sigma$） | 最大 3.6e-10 |
| **已提交 mixture teacher checkpoint** 上的 J vs FD / Score vs FD | 4.0e-10 / 7.8e-11 |
| 训练用 teacher NLL 复现（`evaluate_teacher_density`，float64 CPU） | mixture/gaussian/student_t 与 JSON 差 ≤1e-7（s0 gap 0.0030694 / 0.0026726 / 0.0200802） |

**结论**：teacher 的 closed-form 加噪密度、Score、Jacobian 与训练损失全部正确；score 参数化 $s=-\varepsilon/\sigma$ 在 teacher 上成立（Tweedie 恒等式 1e-15）。`evaluate.py` 中 provider 与 Oracle 使用**完全相同**的 (target, c, ε, α, σ, u)：实测 float32 provider 与 float64 oracle 的 $u$ 差 ≤3.6e-7（仅 dtype 舍入），可比较性约束满足。teacher 作为 pseudo-target 时确实冻结：`TeacherJacobianTarget` 下所有参数 `requires_grad=False`、eval mode、返回的 J detached（已验证）。

### 3.2 Diffusion / DSM / 梯度诊断（任务 2）

**独立方法**：float64 CPU ScoreNet + 手工构造 batch 直接调用 `DiffusionTrainer._loss_parts/_gradient_diagnostics`；float64 有限差分；Gaussian 条件闭式。

| 检查 | 结果 |
|---|---|
| $\varepsilon_\theta$ 输出语义 + `diffusion_score` $s=-\varepsilon_\theta/\sigma$ | 逐位 0.0（标量/向量 σ 均验证） |
| 加噪链路 $u=\alpha y+\sigma\varepsilon$（trainer 内） | 逐位 0.0 |
| DSM 值 vs 手工 $\frac1B\sum(\varepsilon_{pred}-\varepsilon)^2$ | 逐位一致 |
| 总损失 = DSM + $\lambda_J L_J$ | 残差 3.8e-17 |
| $J_\theta=\partial_c s_\theta$ autodiff vs FD（float64，含 trainer 内路径） | 1.4e-10 / 5.6e-11 |
| **梯度分解** $g_{\rm total}=g_{\rm DSM}+\lambda_J g_{L_J}$（优化器 step 前、梯度裁剪前） | 最大差 1.0e-17（9 个参数逐一比对） |
| **MATH §6.2 输出层偏置性质**：仅 `head.bias` 的 $L_J$ 梯度为 0（`params_without_jacobian_grad=1/9`）；把 head.bias 平移 1.234 后 Score 变化 13.05 而 **J 变化 0.0** | 成立；与 pilot JSON 记录的 `zero_jac_params=1/9` 一致 |
| 梯度诊断不破坏计算图（诊断后 `total.backward()` 与直接 autograd 对比） | 逐位 0.0 |
| Tweedie 恒等式（Gaussian 条件，3 组参数 × 3 个噪声尺度） | 最大 8.9e-16 |
| 训练/选择隔离（代码审阅） | checkpoint 选择只看 Val 固定 batch；Train 采样仅 `"train"`；Test 采样被 `allow_test` 守卫（committed 版本 `evaluate.py:129-130`） |

**结论**：$\varepsilon$-prediction 语义、Score 转换、DSM、二阶 autodiff 与梯度诊断的数学实现均正确；MATH §6.2 的"输出层偏置对 $L_J$ 无梯度"在实现中精确成立（只有 1 个参数零梯度，正是 head.bias），这为 M3 的梯度诊断提供了可信自动化证据。

### 3.3 评价数学、聚合、报告一致性（任务 3、5）

**独立方法**：用自写评价循环（不调用 `evaluate_jacobians`）在 Val 的固定输入上重算 20 个 level × 5 targets 的 cross 指标；独立重算 mask、per-band、overall、seed mean±std；逐项对照 JSON 与报告表格。

**复现结果（逐位）**

| 项目 | 结果 |
|---|---|
| M1 mixture s0（checkpoint 重算）：per-level cross-Pearson/NRMSE/energy vs JSON | 20/20 个 level **逐位一致**（例：k0 0.5882/0.812/0.466；k7 0.6600/0.778/0.748；k14 0.3213/2.162/5.158）；overall 0.5752688/1.0089211/1.2972669 vs JSON 0.57527/1.00892/1.29727 |
| M2 mixture s0：同上 | 20/20 level 一致；overall 0.087437/1.353833/1.424532 vs JSON 0.08744/1.35383/1.42453 |
| M1 teacher NLL/gap（`evaluate_teacher_density`） | 与 JSON 差 ≤1e-7（3 族） |
| informative mask：30 个 M1/M2 run 的 `informative_levels` | 每族全部相同，且与 M0 v1.2 一致（gaussian 20 / mixture 0–14 / student_t 0–18） |
| M1/M2 是否读取 Test | 30 个 run 的 `jacobian.split` 全部为 `"val"`；代码中 Test 采样被守卫拒绝（committed `evaluate.py:129-130`；split 采样器默认 `allow_test=False`） |
| overall = informative levels 上的 per-level 均值 | 30 个 run 的最大偏差 **0.0** |
| seed mean±std = 5 个 seed 的样本 std（ddof=1） | 与 summary JSON 逐位一致 |
| 报告表格 vs summary JSON（78 个数字：M1/M2 家族表、overall 行、band 表） | 77 个在显示精度内一致；1 个为舍入（M1 overall energy 报告 1.149 vs JSON 1.14848）。**报告数字忠实于 JSON** |
| 声明的 best_step（M1 600–2000；M2 2300±608 / 2220±466 / 2440±422） | 与 JSON 完全一致 |
| 声明的 "96 passed" | 实测 **96 passed in 9.81s**（CPU）；test_mdn 11 / test_teacher_trainer 3 / test_evaluation 3 / test_losses 4 / test_diffusion 5 / test_schedule 5，与报告一致 |
| 报告的配置哈希（M1 gaussian `237507f2…`、M2 gaussian `1be074ce…`） | 由当前配置重算 **完全一致** |
| M1/M2 报告声称 Test 未读取 | 成立（JSON/代码双查） |

**聚合口径的偏差（对比 PROTOCOL §6.3/§6.2）**——除 F1/F2/F4 外均正确：

- `overall` = informative levels 上"逐层先对 active targets 宏平均、再对层等权平均" ✓（30/30 run 重算偏差 0）；
- `active target` 判据实现为 sqrt(mean over dims) 而协议为 sqrt(E_s Σ_dims)（差 2 倍，F1 同源），但阈值 1e-10 下 source 目标 J 恒为 0、target 2–4 远大于阈值，**实际 active 集合与协议一致**；
- band 聚合未取 informative 交集（F2）；
- M1/M2 summary 的 overall 用 pooled 而非族宏平均（F4，均值不变、std 不同）；
- NaN 约定：`pearson` 对常值返回 0.0、`energy_ratio` 对零 target 返回 NaN（active-target 过滤使零 target 不进入 cross 指标；未观察到"预测恒零"→无实际影响）。

**负结果数字的独立性**：两个核心负结果指标均由我的独立评价循环逐位复现（见上表），说明报告中的 0.5209（M1 mixture）与 0.1143（M2 mixture）不是记录/汇总错误。

### 3.4 λ_J pilot 与 Q1–Q3 判定（代码审阅 + 证据核对）

- **pilot 选择逻辑**（`m3.py::run_lambda_pilot`，`PROTOCOL §4`）：仅 Val；候选 grid `{1e-3,3e-3,1e-2,3e-2,1e-1}`；先训 λ=0 baseline，再对每候选以"Val DSM 退化 ≤5% 相对 λ=0"筛 valid，在 valid 中取 Val cross-NRMSE 最小者。我用 JSON 独立重算：valid = 全部 5 个候选，argmin cross-NRMSE = **0.03**（0.2904，候选值依次 0.3137/0.3056/0.3718/0.2904/0.3437）→ chosen 0.03，与冻结配置/报告一致。pilot JSON 的 `split="val"`、committed pilot 日志不含任何 Test 读取；pilot 配置快照与当前冻结配置的差异**仅** `lambda_j` 0.0→0.03（已核对全部字段），符合"pilot 前以 0.0 占位、pilot 后写回"的协议流程。pilot baseline 与 M2 gaussian s0 的已提交指标**逐位相同**（cross-Pearson 0.9696408012、NRMSE 0.3226732035），说明 pilot 使用的 evaluator 与 M2 证据一致。
- **pilot 迭代 provenance**：`artifacts/runs/` 里存在更早的 pilot 运行 `008bb848`（只有 3 个候选、selected-data 口径下 baseline NRMSE 1.1988、chosen 0.0），该运行未被采用；最终冻结的是 `359d5fd8`（完整 grid）。建议在 M3 报告用一句话记录"早期 pilot 作废"的原因（评测代码修正/候选网格扩充），以免读者困惑。
- **Q1–Q3 verdict 函数**：逐条与 PROTOCOL v1.2 §6.4/config `m3.criteria` 对照一致（Q1: P≥0.80 & NRMSE≤0.60 / partial P≥0.50；Q2: P≥0.95 & NRMSE≤0.25 & energy∈[0.8,1.25] & improve≥0.90 / partial P≥0.85；Q3: P≥0.90 & NRMSE≤0.40 & gain≥0.90 & teacher≥0.90 / partial P≥0.80 或 gain≥0.50）；`improve_fraction` 的单元定义（seed, active target, band，band 内 informative levels 的平均）与 §6.4 一致（`_cells` 已正确取 informative 交集）；`gain_ratio` 的 (C−A)/(B−A) 逐族→等权平均与 §6.4 一致。**但 overall verdict 的实现与 §6.4 末条不一致（F6）**。
- **M3 当前运行状态**（仅作观察，非本次结论）：gaussian s0 的 A/B/C/D 臂已产出（cross-Pearson 0.9727/0.9718/0.9640/0.9725；D 臂 NRMSE 0.2044 优于 A 0.2914），其余 family/seed 仍在运行；M3 的 Q1–Q3 最终结论本次不评估。M3 arms 中重训的 gaussian s0 teacher 与 M1 checkpoint **逐参数相同**（max diff 0.0）。

---

## 4. 两个负结果的可信性诊断（任务 4，最重要）

### 4.1 结论（先行）

**两个负结果是可信的真实现象，不是评测 bug 的伪影。** 在 M0 的 Oracle 数学（已独立验证）、teacher/diffusion 的 J 定义（autodiff vs FD ≤1e-9）、同一 $(i,c,\sigma,\varepsilon,u)$ 输入、float32/float64（影响 <1e-6）、以及 Gaussian/student_t 对照组（同代码/同 evaluator 取得 0.95–0.98）全部成立的前提下，mixture 上的失败可由"**父依赖信号相对于模型 score 误差过小**"定量解释：

| 族 | 父依赖 score 信号 $\sqrt{\mathbb E\sum_{j\ne i}J^{\ast2}}$（k=0/7/14） | M2 score RMSE（k=0/7/14） | 信号/误差 | M2 cross-Pearson（k=0/7/14） |
|---|---:|---:|---:|---:|
| mixture | 0.234 / 0.070 / 0.0055 | 1.069 / 0.147 / 0.058 | **0.22 / 0.48 / 0.10** | **0.046 / 0.087 / 0.140** |
| gaussian（对照） | 0.262 / 0.173 / 0.069 | 0.490 / 0.089 / 0.050 | **0.53 / 1.93 / 1.39** | **0.946 / 0.986 / 0.982** |
| student_t（对照） | 0.598 / 0.215 / 0.059 | 0.868 / 0.177 / 0.079 | 0.69 / 1.21 / 0.75 | 0.833 / 0.931 / 0.883 |

即：DSM 训练只约束 score 的整体 L2 误差，而"父依赖"只占 score 的极小一部分；当这部分小于模型自身的 score 误差（mixture 全部 informative 层），用 $\partial_c$ 求导后自然无法恢复。gaussian/student_t 的父依赖信号大于/接近 score 误差，因此能恢复——这正好解释 M1/M2 报告的"机制依赖"模式，而**不是** J 定义、条件尺度或目标/噪声不匹配的问题。

### 4.2 M1 teacher 负结果诊断（mixture seed0，已提交 checkpoint）

**A. 报告数字复现**：独立评价循环与 JSON 逐位一致（§3.3）。

**B. J 的逐维分解（cross targets，k=0/7/14）**：

| target/level | 真边维 Pearson / energy / rms_pred vs rms_oracle | 非边维 rms_pred（真值=0） |
|---|---|---|
| t2 k0 | dim0: **0.609 / 0.380 / 0.393 vs 0.637** | 0.078–0.147 |
| t2 k7 | dim0: **0.727 / 0.551 / 0.137 vs 0.184** | 0.038–0.058 |
| t2 k14 | dim0: **0.420 / 2.667 / 0.0235 vs 0.0144**（幅度过冲） | 0.014–0.018 |

即 teacher 在真边方向上**幅度系统性衰减**（低噪声能量仅 0.38–0.55）且在非边维上有同量级虚假敏感性；pooled cross-Pearson 0.57 的亏损主要来自这两点，而非 J 计算错误（J vs FD：4e-10）。

**C. teacher 学到了什么/没学到什么**：teacher 的 implied conditional mean 与 oracle 相关 **0.994**，条件方差保持常数（误差 2–3%），甚至 implied **偏度对 w 的依赖也学到了**（corr(skew_T, skew_O)=0.884/0.916/0.927，node 2/3/4），但幅度被压缩/畸变（如 node2：w=+0.16 处 oracle −0.126 vs teacher −0.035；max |skew 误差| 0.574）。而 mixture 的父 Jacobian 正比于 $\partial(\text{skew})/\partial w$（$\alpha^3$ 阶），因此偏度幅度的误差被求导放大 → J 衰减 + 误差。
**D. NLL gap 为何小**：teacher 逐样本 $|\Delta\log p|$ 的分箱均值 0.063–0.101 nats（mean gap 仅 0.0031，正负抵消）；"完全忽略 w"的对称 surrogate 的 KL 代价仅 0.008/0.024/0.030 nats（node4/3/2）——w 依赖在 KL 意义下极弱，但它是 J 的唯一信号源。故"NLL gap 0.003–0.014"**不能**推出"条件密度近乎一致"；F5 建议修正报告措辞。
**E. 跨 seed 一致性**（teacher s0 vs s1，同一评价输入）：k0/k7 时 corr(s0,O)=0.54–0.69、corr(s1,O)=0.42–0.54、**corr(s0,s1)=0.45–0.62**（两个独立训练集上的模型彼此一致性接近它们与 oracle 的一致性 → 共同的系统性欠拟合，而不是随机噪声；k14 时 corr(s0,s1)=0.18–0.26 < corr with oracle 0.25–0.38 → 高噪声由噪声主导）。
**F. 训练充分性**：mixture s0 的 Val NLL 在最后 1100 步从 1.1038 缓慢降至 1.0982（best_step 1600，仍在缓降），说明在冻结的 2000 步/4 分量 MLP 预算下 teacher 仍有轻微欠拟合；这属于"该配置下"的负结果，报告 §7 已声明不调参，结论应加"under the frozen architecture/budget"限定。

### 4.3 M2 standard diffusion 负结果诊断（mixture seed0，已提交 checkpoint）

**A. 报告数字复现**：逐位一致（§3.3）。

**B. J 的逐维分解**：k0 时真边维 Pearson 仅 0.160（t2 dim0）/0.066（t3 dim1）/0.146、0.095（t4 dim0/dim1），energy 0.02–0.20（**幅度衰减 5 倍**）；同时非边维预测 rms 0.088–0.139，与真边维预测幅度同量级（oracle 非边维=0）。即模型的 $\partial_c s$ 主要是"与 c 无真实关系的网络噪声"，而不是 oracle 模式。k10–k14 真边维 Pearson 升到 0.23–0.35，但 energy 升到 2.8–16（oracle 在高噪声端 J 已很小，模型的虚假导数相对更大）。
**C. eps 空间分析**：$J_\theta=-\frac1\sigma\partial_c\varepsilon_\theta$，而 DSM 训练目标 $\varepsilon$ 本身几乎与 c 无关（固定 u 下 $\varepsilon^\ast$ 的 c-依赖只占其方差极小部分）。实测"$\partial_c\varepsilon^\ast$ 信号 vs $\partial_c\varepsilon$ 误差"之比：k0 0.79、k7 0.36、k12 0.20、k19 2.24（全维口径）；在 cross 维上更小。即**用 DSM 学到的 $\varepsilon$ 精度不足以在求导后恢复父敏感性**。
**D. 噪声地板/跨 seed**：trained cross-J rms 在 k0 为 0.116，而**未训练**同架构网络为 0.157、oracle 0.306；k7 trained 0.035 vs untrained 0.021 vs oracle 0.089；k14 trained 0.023 vs untrained 0.013 vs oracle 0.0072。跨 seed（s0 vs s1）在 k0/k7 的 corr(J0,J1)=0.02–0.44，且与 oracle 的相关仅 0.03–0.20——说明训练后的 c-导数大多停留在**初始化噪声量级**，而不是对某个错误定义的一致收敛（若 evaluator/J 定义有系统错误，两个 seed 应给出彼此高度一致的错误预测）。
**E. 训练充分性/稳定性**：15 个 run 的 Val DSM 收敛到 0.394–0.473（报告 0.39–0.47 成立），mixture s0 的 best_step=1900，3000 步内已平台；不是发散或早停异常。
**F. 对照**：同代码的 gaussian 标准 diffusion cross-Pearson 0.945–0.987（cross signal/score error 1.4–1.9），student_t 0.83–0.93（0.7–1.2）——同一 evaluator、同一 provider、同一训练器，只有"父依赖信号弱"的 mixture 崩掉，符合可信的机制依赖现象。

### 4.4 负结果可信性判定

**判定：可信（high confidence）**，理由汇总：
1. 两个关键数字由**独立评价循环**逐位复现，且 J 的 autodiff 在真实评价输入上与 FD 一致（≤1e-9），排除 J 定义/求导 bug；
2. provider 与 Oracle 使用相同 $(i,c,\sigma,\varepsilon,u)$（u 差 3.6e-7 仅 dtype 舍入）、float32/float64 差异 ≤1.4e-6，排除目标/噪声/尺度不匹配；
3. gaussian/student_t 对照在同代码下成功（0.95–0.99 / 0.83–0.93），排除条件缩放/嵌入/evaluator 全局错误；
4. teacher 的 moment 诊断直接解释了 mixture 失败机制（偏度 w-依赖幅度被压缩 → 求导放大）；diffusion 的 SNR 分析（父依赖信号 / score 误差 = 0.10–0.48）与 gaussian 对照（1.4–1.9）定量预测了恢复/失败模式；
5. 跨 seed 与 noise-floor 分析显示失败是"模型特定噪声/共同欠拟合"，不是一致的系统性错误函数；
6. NLL/KL 对 w-依赖的敏感度极低（0.008–0.030 nats）而 J 对它是唯一的信号——"密度好、敏感性差"在数学上不矛盾。

**必要的限定（应写入 M3 结论）**：
- 负结果是**在该冻结架构/优化预算/DSM 目标下**的结论；mixture teacher Val NLL 仍在缓降、diffusion 的 c-导数约在初始化噪声量级，不能排除更大容量/更长训练/不同噪声加权可改善（本阶段不调参，属协议内合理范围）。
- M2 的 pooled cross-Pearson 被协议定义中"非边维真值为 0"稀释：按单条真边维计算，mixture k0/k7 的 Pearson 为 0.16/0.20（仍低，结论不变）；报告若用 pooled 值 0.11，应注明口径。
- F1/F2 修正后 mixture 的具体数字会变化（M1 cross-Pearson 0.52→0.50，M2 0.114→0.117；NRMSE 1.07→1.21 / 1.30→1.52），但"失败"的定性结论不变。

---

## 5. 未能验证 / 限制

1. **M3 最终结果与 Q1–Q3**：arms 任务当前仍在 GPU 上运行（仅 gaussian s0/s1/s2 部分产出），本次只做 M3 代码审阅（pilot 逻辑、verdict 函数、评估复用），未评价最终 Test 结论。
2. **未重训 M1/M2 的 30 个 run**（GPU 被 M3 占用且不必要）：用已提交 checkpoint 重算指标逐位复现，但"训练过程本身"（优化器轨迹、GPU 非确定性）只做了代码审阅；报告中"80/100 秒 GPU"的运行时间声明未验证。
3. **信息论最优性**：本评审证明"父依赖信号 vs score 误差"解释了失败（SNR 论证），但未证明在任何更大模型/更长训练下不可学习——负结果的可信性限定在冻结配置内。
4. **M1/M2 证据的 dirty 状态**：evidence 生成时 `evaluation/evaluate.py` 被修改过（F3）；虽用提交版 evaluator 复现一致，但无法逐字节证明 dirty 内容与提交版相同（指标层面等价已证）。
5. **PLACEHOLDER-未验证**：MATH §6.2 的 `diag/loss_split_grads.jsonl`、D 臂梯度诊断、M3 各臂最终 Test 指标均未到可验证状态。
6. **多 GPU/跨平台浮点确定性**未测试（M3 重训 teacher 与 M1 checkpoint 逐参数相同说明同机同配置可复现）。

---

## 6. 建议的修复优先级

**M3 正式报告前（必须）**
1. **F1**：决定 mask 归一化口径。推荐 PROTOCOL v1.3 amendment：把 §6.2/§6.3(1) 的公式改为代码实现的逐元素 RMS（保留已冻结的 mask 20/15/19 与全部 M1/M2/M3 数值；λ pilot 不受影响）。若选择改代码，则重算 mask（mixture→0–15）、用 per-level 数据后处理 M1/M2/M3 的 overall/band，并重跑 pilot（gaussian 不受影响，可选）。
2. **F2**：修 `_band_aggregate` 使其与 informative 取交集；用 per-level 后处理更新 M1/M2 band 表（M1 mixture high band 0.1298→0.3004 等）。
3. **F6**：将 Q1–Q3 的 overall 判定改为"三族一致"规则。
4. **F8**：为 D 臂补梯度诊断，或修订 MATH §6.2 使诊断口径与现状一致。

**M1/M2 报告勘误（低成本）**
5. F3（provenance 措辞）、F4（overall 口径标注）、F5（NLL gap 解释）、F9/F10（pilot 口径、MATH 引用）、F11（NaN 约定）。
6. M1/M2 band 表随 F2 一并更新。

**可保持现状（观察项）**
7. F12（M3 重训 teacher 与 M1 checkpoint 逐参数相同，等价；建议后续复用 checkpoint 省算力）。
8. F13（float32 Oracle 影响 <1e-6，无问题）。

---

## 附录 A：证据脚本（均在 `C:\Users\admin\AppData\Local\Temp\m12_math_review\`，仓库外）

| 脚本 | 内容 |
|---|---|
| `rev_mdn_math.py` | teacher 加噪密度 vs 直接卷积、Score/J FD、后验加权式、Tweedie、checkpoint FD |
| `rev_dsm_math.py` | score 转换、DSM 组成、J autodiff vs FD、梯度分解、head.bias 性质、diagnostics 图完整性 |
| `rev_teacher_diag.py` | M1 mixture teacher 独立评价复现、逐维 J 分解、跨 seed 一致性、条件矩/偏度诊断、NLL 分箱、忽略 w 的 NLL 代价 |
| `rev_diffusion_diag.py` | M2 mixture diffusion 独立评价复现、逐维 J 分解、跨 seed、eps 空间 SNR、J vs FD、未训练网络噪声地板、gaussian 对照 |
| `rev_snr.py` | 父依赖 score 信号 vs M1/M2 score 误差（三族逐 level）、训练曲线尾部 |
| `rev_eval_math.py` | mask/输入确定性、band/overall/active-target 聚合、summary↔报告数字核对、pilot 与 criteria 核对 |
| `rev_final_checks.py` | 30 run mask 一致性、Test 读取检查、float32/float64 影响、pilot 配置快照 diff、M3 日志、pytest 复跑 |
| `rev_band.py` / `rev_mask_stat.py` / `rev_mask_impact.py` | F2 的 band 偏差量化、F1 的 mask 归一化差异与 headline 影响量化 |
| `rev_extra.py` | teacher NLL 复现、pseudo-target 冻结、provider/oracle 输入一致、M3 teacher 与 M1 checkpoint 比对、verdict 逻辑表 |
| `rev_dtype_student.py` | student_t Oracle float32 vs float64 J/score 差异 |

## 附录 B：关键数字速查

- Teacher 数学：加噪密度 vs 直接卷积 2.1e-15；Score FD 1.7e-11；J FD 3.6e-10（checkpoint 4.0e-10）；Tweedie 7e-15；单分量极限 0。
- Diffusion：score 转换 0；J FD 1.4e-10（trainer 5.6e-11）；梯度分解 1e-17；零 $L_J$ 梯度参数 = {head.bias}（1/9），J 对 head.bias 平移 0 变化而 Score 变化 13.05。
- 评价复现：M1/M2 mixture s0 20/20 level 逐位一致；mask 30/30 run 一致（gaussian 20 / mixture 0–14 / student_t 0–18）；overall 重算偏差 0；报告 78 数字 77 一致 + 1 舍入；96 tests passed；float32/float64 交叉影响 ≤1.4e-6。
- F1 影响：mixture 协议口径 mask = 0–15；M1 mixture overall 0.5209/1.0712/1.3130 → 0.5016/1.2134/1.9872；M2 mixture 0.1143/1.2980/1.2051 → 0.1171/1.5168/2.6643。
- F2 影响（M1/M2 家族 seed 均值，报告 vs 协议口径）：M1 mixture high band crossP 0.1298→0.3004（NRMSE 20.32→2.25，energy 1270→5.60）；M1 student_t high 0.8917→0.9245；M2 mixture high 0.1426→0.1696（NRMSE 96.9→2.92，energy 42348→8.82）；M2 student_t high 0.7432→0.7604。
- 负结果：M1 mixture s0 overall crossP/NRMSE/E = 0.57527/1.00892/1.29727；M2 mixture s0 = 0.08744/1.35383/1.42453；teacher NLL gap s0 = 0.0030694（逐点 |Δlog p| 0.06–0.10）；cross-signal/score-error（k0/7/14）：M1 mixture 0.91/0.72/0.18，gaussian 1.61/1.78/1.96；M2 mixture 0.22/0.48/0.10，gaussian 0.53/1.93/1.39。
- λ pilot：baseline gaussian s0 = M2 gaussian s0（0.9696408/0.3226732/1.5736131 逐位相同）；valid=全部 5 候选；chosen 0.03 = argmin NRMSE 0.2904；配置快照与冻结配置只差 `lambda_j`；committed pilot 日志无 Test。

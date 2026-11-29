# M1 + M2 独立协议 / 可复现性评审报告

**评审对象**：`D:\第三篇论文\phase2`，M1（MDN Teacher）+ M2（标准 VP Conditional Diffusion）
**代码提交**：`3d4c49c`（M1+M2 实现；M1 实现实际首提交见 F6）；**证据提交**：`10eabdf`（HEAD；`reports/results/m1|m2`、summary、logs、M1/M2 报告）
**协议版本**：`docs/PROTOCOL.md` v1.2（committed at `e850758` / `9a876ae`；工作区存在未提交的 M3 相关文本修订，见 F11）；`docs/MATH.md`
**评审人**：独立协议 / 可复现性审计（未参与实现；只读代码 + 独立重跑 + 数值复算；临时文件在 `%TEMP%\m1m2_review\`，仓库内只新增本文件）
**环境**：Windows 10 / Python 3.9.13 / PyTorch 2.7.0.dev20250227+cu128 / RTX 5080（与证据 manifest 一致）

---

## 0. 结论

**M1/M2：PASS-WITH-MINOR（实质通过；附必须闭环项）。M3：当前 BLOCKING（F00 聚合崩溃 + F10–F16 未闭环，见 §2.3）。**

- **无泄漏**：M1/M2 的所有代码路径与证据只使用 Train（训练）+ Val（checkpoint 选择 / 评价）；Test 采样器默认抛 `PermissionError`，全仓只有 M3 最终评价显式传 `allow_test=True`（§4）。
- **可复现性通过（且强于一般要求）**：独立重跑 M1 `gaussian/seed0` 与 M2 `gaussian/seed0`，与已提交证据的**全部非元数据数值逐叶完全相等**（§5.2）；独立重跑 λ_J pilot 与已提交 `lambda_pilot.json` 的 baseline/5 个候选/选择结果**完全相等**（§8.2）；训练在本机 GPU 上是确定性的。
- **M1/M2 报告数值与 summary JSON/CSV 完全一致**（我用脚本逐表核对：M1 8 指标×4 组 + 3×3 band；M2 7 指标×4 组 + 3×3 band，全部在显示精度内一致；§6）。
- **负结果可信**：M1 的 "mixture 密度拟合好但 Jacobian Pearson 0.52"、M2 的 "mixture cross-Pearson 0.11" 经独立复算、教师/扩散 J 的有限差分校验、以及教师条件分布参数直接对照，判定为**真实模型行为（高阶矩依赖下的二阶敏感度难学）**，不是评估/聚合 bug（§7）。
- **但有 1 项 M1/M2 报告-协议不一致必须修正**（F1）：per-band 聚合没有与 informative mask 取交集（PROTOCOL v1.2 §6.3 第 7 条），导致 M1/M2 的 mixture/student_t 高噪声带数值错误（仅需从已存 per-run JSON 重聚合，**无需重训**）。
- **M3 当前为 BLOCKING（新发现，2026-11-30 02:56 实测）**：`scripts/run_m3.py --skip-pilot` 的全量 arms run 在写完 75 个 per-run JSON（60 arm + 15 teacher）之后、聚合阶段崩溃：`m3.py:74-86` 的 `_flatten_record` 从 `jac["overall"]` 读取 `detection_auroc`（实际在 `jac["detection"]["auroc"]`）→ `KeyError: 'detection_auroc'`；因此**没有生成 `m3_summary.json` / `m3_arm_metrics.csv`，Q1–Q3 verdict 从未被计算**（日志止于最后一个 arm，无 "M3 done"）。修复只需一行 + 仅重聚合（per-run JSON 齐全，无需重训），但修复前 M3 无法 sign-off（F00）。
- **M3 sign-off 前还必须闭环**（否则本评审升级为 BLOCKING）：F1（含 M3 band 汇总）、F10（Q1–Q3 "三族一致"总体规则未实现；用当前已产出的 arms 记录实测：三族 verdict 均不一致，代码仍会输出 overall verdict）、F11（Q2/Q3 协议文本修订发生在 M3 已开始读 Test 之后且未提交/未升版本）、F12（Q3 Teacher 指标 split 未冻结；实测 Test teacher overall crossP=0.8081 < 0.90，Q3 "是" 不可达）、F13（D 臂缺梯度诊断）、F14（A–D 初始化不配对）、F16（informative mask 公式/实现归一化口径不一致，可能改变 M3 headline）。

> 放行建议：M1/M2 可 sign-off，条件是按 F1 修正后重新生成 M1/M2 报告的 band 数值（并顺手修正 F3–F9 的文档项）；M3 需先修复 F00 并重聚合，再完成 F10–F16 后才能 sign-off。均不涉及重训（F1/F00 均可由已存 `per_level`/per-run JSON 重算）。

---

## 1. 范围与方法

实际执行的独立验证（非仅阅读）：

| # | 验证 | 结果 |
|---|---|---|
| V1 | `pytest`（PYTHONPATH=src，禁用插件自动加载） | **96 passed in 9.60s**；逐文件计数与 M1/M2 报告一致（§9） |
| V2 | 重跑 M1 `--families gaussian --seeds 0`（报告/artifacts 目录隔离到 `artifacts/*_audit*`） | 与 `reports/results/m1/gaussian_s0.json` **全部数值逐叶相同**（0 差异） |
| V3 | 重跑 M2 `--families gaussian --seeds 0`（同上） | 与 `reports/results/m2/gaussian_s0.json` **全部数值逐叶相同**（0 差异） |
| V4 | 重跑 λ_J pilot（`run_m3.py --pilot-only`，隔离输出目录） | 与 `reports/results/m3/lambda_pilot.json` baseline/5 候选/选择 **完全一致**（chosen=0.03） |
| V5 | 逐文检查 M1/M2 evidence JSON 的 split 字段 | 30 个 run 全部 `split=val`；无 Test 字段 |
| V6 | 独立复算 stored per-level / overall / band 指标（从固定输入重算 teacher、diffusion 的 J 与 Oracle J） | per-level 与 overall 与 stored **逐位一致**；band 与 stored 一致但与协议不符（F1） |
| V7 | 教师/扩散 J 的有限差分校验（加载 checkpoint，float32 中央差分） | teacher rel err 5.1e-3（h=1e-4）；diffusion rel err 7.4e-4（h=1e-3）→ J 计算实现正确 |
| V8 | M1/M2 配置哈希从 `3d4c49c` 的 configs 重建 | 三族哈希全部复现（M1 237507f2/cb409b2b/6aaae320；M2 1be074ce/cec78b66/41e21e25） |
| V9 | artifacts 审计：15+15 个 run 目录、manifest/hash/checkpoint 元数据 | 全部一致；checkpoint 内 config_hash/git 与 manifest 一致 |
| V10 | M3 λ pilot / Q1–Q3 代码定向检查 + 合成阈值边界测试 | 见 §8 |

---

## 2. 发现清单（severity / file:line / 问题 / 最小修复）

### 2.1 M1/M2 报告与协议不一致（必须在 sign-off 前修正）

#### F1【中·必须修复】per-band 聚合未与 informative mask 取交集（违反 PROTOCOL v1.2 §6.3 第 7 条）
- **位置**：`src/sadiff/evaluation/evaluate.py:99-108`（`_band_aggregate` 仅按 band 区间过滤，未用 mask）；调用处 `:237`（`per_band = _band_aggregate(per_level, bands, levels)`，`levels=range(20)`）。协议：`docs/PROTOCOL.md:247-248`（"band = 该噪声带内（与 informative 尺度取交集）逐层宏平均"）。
- **证据（从已提交 per-run JSON 的 `per_level` + `informative_levels` 复算，M1/M2 报告显示值与协议正确值）**：

| 报告 | 报告/JSON 显示值（全部 levels in band） | 协议正确值（informative ∩ band） |
|---|---|---|
| M1 mixture high | **0.1298±0.0281** | **0.3004±0.0594** |
| M1 student_t high | 0.8917±0.0111 | 0.9245±0.0069 |
| M2 mixture high | **0.1426±0.0485** | **0.1696±0.0603** |
| M2 student_t high | 0.7432±0.0461 | 0.7604±0.0438 |

  gaussian 三带、以及各族的 low/mid 带不受影响（都在 informative 集内）。受影响的是 mixture（mask 0–14，high 带只应含 k=14）与 student_t（mask 0–18，high 带应为 14–18）。
- **影响范围**：M1_report.md:70-72、M2_report.md:72-74 的 band 表；M1_report.md:80-81、M2_report.md:84 的正文数字（mixture 高噪声带 "0.130"、student_t "0.89" 等）；M3 `m3.py:67-71,84-86` 的 band 汇总将继承同一 bug（**Q2 判定不受影响**：`m3.py:89-99` 的 `_cells` 已正确过滤 informative levels）。
- **最小修复**：`_band_aggregate(...)` 增加 `informative_levels` 参数（或在 `:237` 传 `informative_levels` 而非 `levels`）；用已存 run JSON 的 `per_level`/`informative_levels` 重新生成 M1/M2/M3 的 band 汇总与报告（**无需重训**）。建议同时在 `tests/test_evaluation.py` 加"band 仅含 informative levels"单测。
- 严重度：中（主指标 overall 正确、结论方向不变，但报告数字与冻结协议不符）。

#### F2【中·必须修复/披露】M1/M2 证据运行使用了未提交的 `evaluate.py`；报告的 dirty 说明不实
- **位置/证据**：所有 30 个 M1/M2 per-run JSON 的 `git.dirty_paths` 含 `"M phase2/src/sadiff/evaluation/evaluate.py"`（例如 `reports/results/m1/gaussian_s0.json` 的 `git.dirty_paths`）；而记录的 `git.commit=3d4c49c` 中 `evaluate.py` 没有 `allow_test` 参数、也没有 `per_target_level` 输出（`git show 3d4c49c:phase2/src/sadiff/evaluation/evaluate.py`），证据 JSON 中却包含 `per_target_level` → 证据确实是用**当时工作区的 9a876ae 版本 evaluate.py** 生成的。`M1_report.md:6` / `M2_report.md:6` 声称 "dirty 仅含当时尚未提交的 M3 文件" —— 实际还含被修改的 M1/M2 评价代码、M1/M2 自身证据文件与父仓库大量无关 dirty 项。
- **对数值的影响：无**。我在 HEAD（10eabdf）完整代码上重跑 M1/M2 gaussian/seed0，得到与已提交证据**逐叶完全一致**的数值（V2/V3），即该未提交修改不改变任何报告指标（它在 val 路径上行为等价，仅增加 `per_target_level` 输出与 Test guard）。
- **最小修复（二选一）**：(a) 报告注明"证据生成时工作区的 evaluate.py 为 9a876ae 版本（dirty paths 有记录），数值已由 10eabdf 重跑复现一致"；或 (b) 在 `10eabdf` 状态重跑 15+15 个 run（M1 约 80 s、M2 约 95 s GPU）重生成证据并提交——注意重跑会因无法完全不动 artifacts 而需隔离目录。同时修正报告第 6 行的 dirty 描述。
- 严重度：中（provenance；不影响结论数值，但"记录 git commit"规则被破坏）。

### 2.2 M1/M2 报告/证据的次要一致性问题

#### F3【低】报告只报了 gaussian 的配置哈希；实际 15 run 有 3 个 per-family 哈希
- `M1_report.md:5` 的 `237507f2…` 只是 `data.family=gaussian` 的 merged config hash；mixture/student_t run 的 `config_hash` 分别为 `cb409b2b…` / `6aaae320…`（M2 对应 `1be074ce…`/`cec78b66…`/`41e21e25…`）。原因：`m1.py:131-133`/`m2.py:121-123` 用 family-merged cfg 建 RunContext。三族哈希均可由 `3d4c49c` 的 configs 精确重建（V8）。
- 修复：报告中列出三族哈希，或注明 "报告头 hash 为 gaussian run 的 hash"。

#### F4【低】M2 报告正文的 score Pearson 区间与表格不符
- `M2_report.md:81` "score Pearson 0.985–0.997"；表 `M2_report.md:64` 的 mixture 为 **0.9802±0.0007**（三族实际范围 0.9802–0.9969）。修复：改为 0.980–0.997。

#### F5【低】M2 报告 "Val DSM" 列实为最终步（step 3000）的 Val DSM，而非最佳 checkpoint 的 Val DSM
- `m2.py:142`：`val_dsm = result.history[-1]["val_dsm"]`；checkpoint 选择用的是最小 `val_total`（λ=0 时等于 val_dsm），两者不同（例如 gaussian s0：best_val 0.43710 vs history[-1] 0.43945）。三族报告值 vs best-checkpoint 均值：gaussian 0.4320 vs 0.4298；mixture 0.4560 vs 0.4544；student_t 0.4149 vs 0.4131。
- 修复：表头改为 "final-step Val DSM"，或改用 `best_val`（并保持 summary 字段语义一致）。

#### F6【低】M1 报告"代码提交 3d4c49c（M1 代码首次提交）"不实
- `M1_report.md:4`。实际 M1 代码（`models/mdn.py`、`trainers/teacher.py`、`evaluation/providers.py`、`evaluation/evaluate.py`、`experiments/m1.py`、`scripts/run_m1.py`、`tests/test_mdn.py` 等）首次提交于 **`e850758`（02:22:41，"M0 review closure …; M1 MDN teacher implementation"）**；`3d4c49c` 是 M2 提交（附带 M1 providers/evaluate 的小改动）。修复：报告写 "M1 首提交 e850758，M2 提交 3d4c49c"。

#### F7【低-中】run 目录缺少 PROTOCOL §5/§8 约定的 `train_log.jsonl` / `val_metrics.json`；"随机数状态约定"未记录
- 实际 run 目录：`config.yaml / config_hash.txt / git_commit.txt / manifest.json / m1_teacher.json|m2_diffusion.json / teacher.pt|diffusion.pt`；训练 history 与 val 指标内嵌在单个 metrics JSON 中，但协议 §8（`:284`）明确列 `train_log.jsonl`、`val_metrics.json`；§5（`:204-205`）要求记录"随机数状态约定"——manifest 只有 seed，未记录 trainer 的 RNG 派生（`np seed`、torch `seed+991/997`、val batch `seed*7919+17/29`）。
- 修复：写入 `train_log.jsonl`（history 逐行）与 `val_metrics.json`；manifest 增加 `rng` 块（或更新协议使单 JSON 成为合法约定）。

#### F8【低】报告 §2 "新增/修改文件" 清单不完整
- M1 报告漏列 `src/sadiff/{models,evaluation,trainers,losses}/__init__.py`、`data/oracle.py` 修改等；M2 报告漏列 `evaluation/__init__.py`、`models/__init__.py`、`losses/__init__.py`、`trainers/__init__.py`、`losses/jacobian.py` 修改等。不影响结论；建议补全或改用 `git show --stat` 引用。

#### F9【低-中】配置中存在"写了但不被读取"的键（易被误认为生效）
- `m1.eval_split`、`m1.n_eval`、`m1.noise_levels`（`m2` 同）；`m3.eval_split`、`m3.allow_test`、`m3.n_eval`、`m3.aggregation`；`base.eval.report_levels`；`diffusion.jacobian.weight_mode`、`sigma_weight`（trainer 从不传权重）。代码实际硬编码 `"val"`/`"test"`、`eval.n_samples`、identity/one。当前数值与代码行为一致，但违反"配置即唯一参数来源"的精神，且 M3 若改这些键不会生效。
- 修复：读取这些键并在代码中 assert/使用，或删除/加注释 "documentation only（代码不回读）"。

#### F18【低】M1/M2 summary 的 `overall` 行 std 是 15 个 run 的 pooled 标准差，而非 PROTOCOL §6.3 的"先按族求 seed 均值再跨族"离散度
- 均值与 family-macro 平均值相同（每族恰好 5 seed），但 std 语义不同（如 M1 cross-Pearson：pooled std 0.2132 vs family-mean 的 std 0.2491）。协议 §6.3 只定义了总体均值；建议报告注明 overall ± 使用 pooled 15-run 样本标准差，或改为 family-macro mean ± std(family means)。

### 2.3 M3 接口 / Q1–Q3 判定代码（Lead 指定的定向检查；结果尚未评审）

#### F00【BLOCKING·M3】Q1–Q3 聚合/verdict 代码在真实全量 run 上崩溃：`KeyError: 'detection_auroc'`，M3 summary/verdict 从未生成
- **位置**：`src/sadiff/experiments/m3.py:74-86`（`_flatten_record`）：`overall = record["jacobian"]["overall"]`；`METRIC_KEYS` 含 `"detection_auroc"`（`m3.py:39-43`），但 `overall` 字典没有该键（键为 cross_pearson/cross_nrmse/cross_energy/full_pearson/full_nrmse/score_rmse/score_pearson/n_active_targets；AUROC 在 `record["jacobian"]["detection"]["auroc"]`）→ `m3.py:84` `float(overall["detection_auroc"])` 抛 `KeyError`。
- **实测**：`scripts/run_m3.py --skip-pilot`（02:35:03 启动）在 02:56:09 写完最后一个 `student_t_s4_D.json` 后进程退出；`reports/results/m3/` 有 **76 个 JSON（60 arm + 15 teacher + lambda_pilot）**，但**没有** `m3_summary.json`、`m3_arm_metrics.csv`；`reports/logs/m3_jacobian.log` 止于最后一条 arm 日志、无 "M3 done" 行。用这 75 条已落盘记录在内存中调用 `m3._aggregate(...)` 复现：
  ```text
  File "src/sadiff/experiments/m3.py", line 84, in _flatten_record
      row[key] = float(overall[key])
  KeyError: 'detection_auroc'
  ```
- **影响**：M3 的 Q1–Q3 verdict 与 arms summary 不存在；当前 M3 证据不完整（per-run 指标在，但汇总/判定缺失）。
- **最小修复（一行 + 仅重聚合，无需重训）**：
  ```python
  # m3.py:_flatten_record，在 METRIC_KEYS 循环之后（或循环内特判）加：
  row["detection_auroc"] = float(record["jacobian"]["detection"]["auroc"])
  ```
  然后仅调用 `m3._aggregate(...)` + `_write_csv(...)` 重生成 summary（我们实测修复后聚合可完整运行、无其他异常）。同时补一个 `m3` 聚合/判定的单元测试（用 1–2 条合成 record）防止回归。
- 备注：该 bug 还说明 M1/M2 的 `_flatten_run`（各自正确处理 detection）与 M3 的 `_flatten_record` 不一致——建议统一聚合 helper。

#### F10【中·M3 sign-off 前必须】Q1–Q3 "总体结论 = 三族结论一致时成立" 的规则没有实现
- 协议：`docs/PROTOCOL.md:271`（"判定以 3 个 DGP 族分别报告；总体结论 = 三族结论一致时成立，否则如实报告分族差异，不得只报总体"）。
- 代码：`src/sadiff/experiments/m3.py:430-466` 对所有 arm 直接计算 `verdicts[q]["overall"]`（对 macro 指标套阈值 / 对 pooled cells 求比例），**没有检查三族 verdict 是否一致**。若三族结论不同（例如 gaussian=yes、mixture=no、student_t=partial），代码仍会输出一个 "overall" verdict，报告若直接引用即违反预注册规则。
- **实测证据（非假设）**：用当前已落盘的 75 条 arms/teacher record、经 F00 一行修复后的内存聚合，三族 verdict 全部不一致，而代码仍无条件产出 overall：
  - Q1: `{gaussian: yes, mixture: no, student_t: yes}` → 代码 overall=`partial`；
  - Q2: `{gaussian: partial, mixture: no, student_t: partial}` → overall=`no`；
  - Q3: `{gaussian: yes, mixture: no, student_t: partial}` → overall=`partial`。
  按 PROTOCOL §6.4 最后一条，此时**总体结论不成立**，只能如实报告分族差异；报告若写 "overall=partial/no" 即违反预注册。
- 修复：`_aggregate` 增加一致性逻辑：三族 verdict 相同才给 overall verdict，否则 `overall="inconsistent"` 并强制报告分族结论；M3 报告模板同步。

#### F11【中·M3 sign-off 前必须】Q2/Q3 判定定义的 PROTOCOL 文本修订发生在 M3 已开始读取 Test 之后，且未提交/未升版本
- 时间线（实测）：M3 代码+阈值 commit `9a876ae` = **02:35:01**；`scripts/run_m3.py --skip-pilot` 进程启动 = **02:35:03**；首个 Test 评价写入 `reports/results/m3/gaussian_s0_teacher.json` = **02:35:11**；`docs/PROTOCOL.md` 工作区修改时间 = **02:36:17**（diff 内容：Q2 单元定义精确化、Q3 增益比例定义精确化；见 `git diff phase2/docs/PROTOCOL.md`）。
- 结论：**操作定义（代码）确实在首次 Test 读取前冻结**（m3.py 自 9a876ae 起未修改），且工作区修订与代码实现一致（Q2 cell = band∩informative 平均、B>A 记提升；Q3 ρ_family=(C−A)/(B−A)，总体为族等权平均）。但**协议文本**在 Test 读取开始后被改、未提交、未升版本，违反 PROTOCOL §0（`:4-5`：修改必须升版本 + amendment 记录 + 重生成受影响结果）与"M3 首次读取 Test 之前冻结"的表述。
- 修复：将工作区修订作为 v1.3 amendment 提交（附时间戳与"该文本只是把 9a876ae 代码已有定义文档化"的说明）；在 M3 报告中记录该 amendment 的提交时间晚于首个 Test 读取这一事实；此后冻结。

#### F12【中·M3 sign-off 前必须】Q3 的 "Teacher 自身 overall cross-Pearson" 评估 split 未冻结
- 代码：`m3.py:449-454` 使用 `teacher_per_family[...]`，其值来自 `:308-311` 的 **Test** 教师评价；而 M1 报告的 Teacher 质量在 **Val**（`M1_report.md:59-64`，overall 0.8082），Q3 阈值 `teacher_pearson_min=0.90`（`configs/m3_jacobian.yaml:48`）。协议 §6.4 未写 split。
- 风险：若 Test≈Val（0.81），Q3 "是" 在 Teacher 项上结构性不可达；若评审者按 Val 理解，结论可能不同。必须在 M3 前冻结 split（建议明确写 Test，因为 Q3 是最终 Test 判定；或写 Val 并同步改代码）。
- 修复：协议 amendment 中明确 split 与聚合（macro over families, seed mean），代码按此执行。

#### F13【中·M3 sign-off 前必须】D 臂缺少 MATH §6.2 要求的梯度诊断
- `MATH.md:177-183` 要求 J-aware 训练必须记录 `||g_DSM||`、`||g_J||`、cos、逐参数是否得到 J 梯度（`diag/loss_split_grads.jsonl`）。B/C 臂有 30 条 `grad_diagnostics`（实测 `reports/results/m3/gaussian_s0_{B,C}.json`），但 D 臂用 `TeacherTrainer`（`m3.py:344-352`）且其 `fit()` 不产生诊断 → `gaussian_s0_D.json` 的 `train.grad_diagnostics=[]`（当前 run 实测）。另外所有诊断都内嵌在 metrics JSON 中，没有 `diag/loss_split_grads.jsonl` 文件。
- 修复：给 `TeacherTrainer` 的 J-aware 路径加同款 split-gradient 诊断；或将 D 臂 J 部分改为用 `DiffusionTrainer` 的诊断接口；并写 JSONL 文件（或修订 MATH 与 PROTOCOL 的产物约定）。

#### F14【中·M3 结论可信度】A–D 臂初始化不一致，Q2 配对比较存在混杂
- 代码：`m3.py:286-388` 每个 (family,seed) 先训练 teacher，再依次训练 A/B/C/D；模型在各自 `Trainer.__init__` 中用**全局 torch RNG** 初始化（`trainers/*.py:66,86`），而 teacher 训练已推进 RNG 状态，A/B/C/D 的初始权重互不相同；训练数据流与噪声流虽由各 trainer 自己的 `np rng(seed)` / `torch.Generator(seed+991/997)` 保证逐臂相同，但**配对比较（Q2 的 (seed,target,band) 单元、Q3 的 (C−A)/(B−A)）不是同初始化配对**。确定性重跑不受影响（已验证），但 Q2/Q3 的结论会混入初始化方差。
- 修复（低成本）：在创建每个 arm 模型前重置到固定种子（如 `torch.manual_seed(seed*1000+arm_index)`），或先创建全部模型再统一训练；至少在 M3 报告中声明该限制并用 5-seed 均值/方差解释。

#### F15【低-中·M3】λ pilot provenance 与 `--skip-pilot` 的未校验
- 已验证：pilot 证据的 `config_hash=359d5fd8…` 可由 `3d4c49c` 的 m3 config（`lambda_j: 0.0` 占位）精确重建；pilot 运行 02:32:16–02:34:53，M3 代码 4 s 后（02:35:01）以 `9a876ae` 提交，λ=0.03 写回配置并 commit；首个 Test 读取在 02:35:11 → **λ 冻结早于 Test 读取** ✓。重跑 pilot 结果与提交完全一致 → **可复现** ✓。
- 但 pilot 运行时记录的 `git.commit=3d4c49c` 不含 pilot 代码（m3.py/targets/aggregate 当时为 untracked），属 provenance 不完整（与 M0 F2 同类）；建议报告注明，或从 `9a876ae` 重跑 pilot（约 160 s GPU，已验证可复现）。
- 另外 `scripts/run_m3.py:64-69` 的 `--skip-pilot` 只检查 `lambda_j>0`，**不校验** `reports/results/m3/lambda_pilot.json` 存在且 `chosen_lambda == config lambda_j` → 若有人改配置不会被发现；`run_m3.py` 默认路径（无 `--pilot-only/--skip-pilot`）会**重跑 pilot 并用新选择值**（`m3.py:504-507`），与"使用冻结 λ"不一致；建议最终证据必须走 `--skip-pilot` 并加一致性断言。

#### F16【中·M3 sign-off 前必须】informative mask 的公式与实现归一化口径不一致
- `PROTOCOL.md:224-229`：`RMS_k = sqrt(E_{样本,i} Σ_{j≠i} [J*_j]^2)`；代码 `evaluate.py:69-84` 实际是 `sqrt( Σ_{s,i,j} J² / (n_samples × n_targets × (N−1)) )` = `sqrt(E_{s,i,j} J²)`，即比协议公式**少除以 (N−1)=4**（等价于协议公式/2）。同样，active-target 阈值（`evaluate.py:178` 的 `oracle_cross_norm`）代码是"cross 维均方根"，协议写 `Σ_j`。
- 当前冻结 mask（M0 提交，M1/M2 复算一致）是用代码口径得到：gaussian 0–19、mixture 0–14、student_t 0–18；若按协议字面（多 ×2），**mixture level 15（代码 RMS 6.87e-4 → 1.37e-3）会变成 informative**，M3 headline 的 level 集合会改变。
- 修复：在 M3 前将 PROTOCOL 公式改为与代码一致（明确 `E_{样本,目标,cross-j}`），并在 amendment 中记录；M0 已冻结的数值与 mask 不需要变（但协议文字必须准确）。

#### F17【低】M3 teacher 记录缺 config_hash/git；M3 log 在证据 commit 中被提交为空文件
- `m3.py:312-324` 的 `teacher_record` 没有 `config_hash`/`git` 字段（A–D record 有）；建议补齐。`10eabdf` 将 `reports/logs/m3_jacobian.log` 提交为空 blob（`e69de29`，因为 arms run 在 commit 时正在写该文件）；当前工作区该 log 为未提交修改。M3 最终证据 commit 必须包含完整 log。

---

## 3. 泄漏审计（明确声明）

**结论：M1/M2 无任何 Test 泄漏；M3 的 pilot/训练路径也无 Test 使用（最终评价除外）。**

1. **M1/M2 证据只用 Val**：30 个 per-run JSON 的 `jacobian.split`、`informative.split`、`density.split` 全部为 `"val"`（V5）；`m1.py:146-154`、`m2.py:136-141` 显式传 `"val"`；训练只在 `Train` 上取 batch（`trainers/*.py:88-92,107-113`），checkpoint 选择只在固定 Val batch 上（`teacher.py:75-86,159-178`；`diffusion.py:115-127,230-248`）。
2. **Test 守卫存在且被测试**：`data/splits.py:58-66`（`sample_batch/sample_conditions` 默认 `PermissionError`）；`tests/test_splits.py:96-101` 覆盖；全仓 `allow_test=True` 只出现在 `experiments/m3.py:310,367`（M3 最终评价）。M1/M2 代码路径无 `allow_test=True`。
3. **informative mask 仅 Val + Oracle**：`evaluate.py:55-93`（`compute_informative_levels` 固定 `"val"`；`eval.n_probe=512`、`eval.seed=777`，与 PROTOCOL v1.2 §6.2 一致）；M1/M2 各 run 的 mask 与 M0 冻结 mask 一致（20/15/19 个 informative levels）。
4. **固定比较输入**：`evaluate.py:31-44` 的 `fixed_conditions` / `fixed_noise` 使用冻结公式（`eval.seed+101*target`；`eval.seed+100003*level+7*target+1`），`u=α y+σ ε` 同时供 provider 与 Oracle；我独立重算 per-level 指标与 stored **完全一致**（V6），证明同一 (i,c,σ,ε,u) 被 teacher/diffusion/oracle 共享。
5. **Non-Oracle 臂无 Oracle J**：`m3.py:325-339` 的 B 臂用 `OracleJacobianTarget`，C/D 臂用 `TeacherJacobianTarget(teacher_model)`（`targets/teacher.py`），teacher 由 `TeacherTrainer` 仅在 Train 上拟合、Val 选择（冻结：`requires_grad_(False)` + `eval()`）；审计中已确认 M3 的 frozen teacher 与 M1 的 teacher checkpoint **state_dict 逐参数相同**（gaussian s0）。真实邻接矩阵只在评估的 AUROC（次要指标）作为 label 使用。
6. **λ pilot 无 Test**：`run_lambda_pilot`（`m3.py:188-265`）只调用 `trainer.fit()`（Train）与 `_evaluate(..., "val", ...)`；无 `allow_test=True`；pilot JSON `split="val"`。
7. **唯一潜在混入**：`M1/M2` 评价用的是 **Val 的子采样**（每 target 2048 个固定点），不是完整 Val；这是协议预注册的固定抽样，非泄漏。Test 轨迹在 `build_splits` 中被确定性生成（4 个 split 都生成），但 M1/M2 路径从不采样/评价 Test（守卫 + grep 已确认）。

---

## 4. 可复现性审计（明确声明 + 证据）

**结论：M1/M2 与 λ pilot 在本环境可精确复现（逐数值相同）；证据 provenance 有 F2/F15 的文档级缺陷。**

### 4.1 独立重跑（不覆盖提交目录）
```powershell
python scripts/run_m1.py --families gaussian --seeds 0 `
  --set run.reports_dir=artifacts/m1_audit_reports --set run.artifacts_dir=artifacts/m1_audit_runs
python scripts/run_m2.py --families gaussian --seeds 0 `
  --set run.reports_dir=artifacts/m2_audit_reports --set run.artifacts_dir=artifacts/m2_audit_runs
python scripts/run_m3.py --pilot-only `
  --set run.reports_dir=artifacts/m3_audit_reports --set run.artifacts_dir=artifacts/m3_audit_runs
```
结果：
- M1 gaussian/seed0：与 `reports/results/m1/gaussian_s0.json` 除 `config_hash/git/elapsed_sec/device` 外 **0 个差异叶**（cross-Pearson 0.9654014874…、NRMSE 0.22733136…、energy 1.10160119…、valNLL 1.172488… 全部逐位相同）。
- M2 gaussian/seed0：同样 **0 差异叶**（crossP 0.9696408012…、NRMSE 0.3226732035…、energy 1.5736130986…、valDSM 0.43944855…）。
- λ pilot：`baseline` + 5 个候选的 crossP/NRMSE/energy/valDSM/best_step 与已提交 `lambda_pilot.json` **完全一致**；`chosen_lambda=0.03`、`valid_candidates=[0.001,0.003,0.01,0.03,0.1]` 一致。

### 4.2 配置哈希 / manifest / checkpoint
- 从 `3d4c49c` 提交的 configs 重建：M1 top hash `237507f2…`，per-family `cb409b2b…`(mixture)/`6aaae320…`(student_t)；M2 `1be074ce…`/`cec78b66…`/`41e21e25…` —— 与 30 个 evidence JSON 的 `config_hash` 全部一致（V8）。
- 15+15 个 run 的 artifacts 目录：`manifest.config_hash == config_hash.txt == config_hash(config.yaml snapshot) == evidence JSON.config_hash`；`manifest.seed` 与 run seed 一致；checkpoint 内 `config_hash/git/seed` 与 manifest 一致；所有 15+15 个 checkpoint 均存在（V9）。环境记录 python 3.9.13 / torch 2.7.0.dev20250227+cu128 / RTX 5080。
- 训练确定性：pilot baseline 指标与 **02:30 独立运行的 M2 gaussian_s0 证据完全相同**（crossP/ NRMSE/energy/valDSM 全部逐位相等），说明本机 GPU 训练对该配置是确定性的；因此 F2 的 evaluate.py 未提交修改不影响数值这一结论是实证的。

### 4.3 pytest
```powershell
$env:PYTHONPATH='src'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';
python -m pytest tests -q -p no:cacheprovider
# 96 passed in 9.60s
```
逐文件：conditionals 13 / config 8 / dgp 16 / diffusion 5 / evaluation 3 / losses 4 / mdn 11 / metrics 4 / oracle 16 / schedule 5 / splits 8 / teacher_trainer 3 = **96**。测试内容抽检为实质数学测试（NLL/加噪密度/Score FD/Jacobian FD/单分量极限/DSM-Tweedie/固定 Val batch/仅 Train 标准化/Test 守卫），与 M1/M2 报告 §4 的计数一致（M1 相关 21、M2 相关 10）。

---

## 5. 报告 ↔ JSON / CSV 数值核对

用脚本把报告表格（M1 §5、M2 §5、band 表）与 summary JSON（并用 rows 重算验证 summary 聚合）对照：**报告所有表格数值与 summary JSON 完全一致**（M1 8 指标×4 组 + 3×3 bands；M2 7 指标×4 组 + 3×3 bands；容差 6e-4/2e-3 全部通过）。CSV 与 JSON rows 逐 cell 一致（0 mismatch）。即"M1/M2 报告 ↔ JSON/CSV"本身是忠实的；问题只在 **F1（JSON 的 band 字段与协议定义不符）**、**F3–F6（报告头部/正文/标签）**。

---

## 6. 负结果合理性检查（M1 "NLL gap 0.008 vs mixture cross-Pearson 0.52"；M2 mixture 0.114）

**结论：均为真实模型行为，不是 Jacobian 计算/聚合 bug。**

1. **重算一致**：用固定输入独立重算 M1 mixture s0 与 M2 mixture s0 的 per-level cross-Pearson/NRMSE，与 stored 逐位相同（k=0: M1 0.5882、M2 0.0463；k=7: 0.6600/0.0870；k=12: 0.4666/0.1128；k=14: 0.3213/0.1401）→ 评估/聚合 pipeline 与证据一致。
2. **J 实现正确**：加载 checkpoint 后对 teacher 与 diffusion 的 score 做中央差分，teacher max|J−J_FD|/max|J| ≈ 5.1e-3（float32, h=1e-4）、diffusion ≈ 7.4e-4（h=1e-3）→ autodiff J 无实现错误。
3. **M1 mixture 负结果来源**：直接比较条件分布参数（target 2，parent c0 ∈ {−1.5,−0.75,0,0.75,1.5}）：teacher 的偏度近似跟踪 Oracle（+0.512/−0.352 vs Oracle +0.321/−0.321），但混入 ⩽0.08 的虚假均值依赖、方差略小（0.725 vs 0.744），导致 J 在真边方向仅中等相关（edge-dims Pearson k=0 0.639、k=7 0.746），且非边方向有非零泄漏（full cross-Pearson 0.588 < edge-dims 0.639 的稀释即来自此）；NLL gap 0.003 与一阶 score Pearson 0.992 说明密度值拟合很好 → "值好、导数差" 一致，符合高阶矩依赖 + 无导数监督的解释。
4. **M2 mixture 负结果来源**：diffusion 的 J 幅度整体偏小（target 2/3/4 在 k=7 的 edge-dim RMS 0.051/0.043/0.047 vs Oracle 0.184/0.185/0.125），非边方向也有 0.03 量级泄漏；score 值本身 RMSE/Pearson 尚可（overall Pearson 0.987）→ DSM 只监督 score 值、不监督 score 的 c-导数，导致条件敏感度被平滑掉。该现象与 M1 的机制依赖模式一致，非 M2 评估错误。
5. 注意：由于 cross-Pearson 的定义包含 `j≠i` 的**全部** 4 个源维度（其中 3 个 Oracle=0 的非边维度），模型在非边上的假阳性会稀释 Pearson；M1/M2 报告的数字是协议预注册口径，保留；但解释时应说明"非边泄漏"对 mixture/student_t 指标的稀释作用（本报告已给出 edge-dims 分解）。

---

## 7. M3 λ_J pilot / Q1–Q3 代码检查（结果未评审）

### 7.1 pilot（可复现性 / Val-only / 冻结）
- 选择逻辑（`m3.py:242-244`）：`valid = rows[1:] where val_dsm ≤ baseline*(1+0.05)`；`chosen = argmin cross_nrmse(valid)`。用提交的 rows 重算：所有 5 个候选均 valid；NRMSE 依次 0.3137/0.3056/0.3718/**0.2904**/0.3437 → chosen=0.03 ✓；`configs/m3_jacobian.yaml:13` `lambda_j: 0.03` 与之一致 ✓。
- Val-only：pilot 无 `allow_test=True`、JSON `split="val"`；Test 首次读取（02:35:11）晚于 λ 冻结（02:35:01 commit + 02:34:53 pilot 结束）✓。
- 可复现：独立重跑 pilot 与提交 JSON 完全一致 ✓（§4.1）。
- provenance：pilot 运行时 M3 代码未提交（`git.commit=3d4c49c`，dirty paths 含未跟踪的 m3.py/targets/aggregate），4 s 后以 `9a876ae` 提交；数值可复现，但报告应注明（F15）。
- `--skip-pilot` 未校验 pilot JSON 与 config 一致性（F15）。

### 7.2 Q1–Q3 verdict 代码
- 阈值读取：`m3.py:143-182` 严格按 `cfg["m3"]["criteria"]`；阈值在 `e850758`（02:22:41）已存在于 m3 config，早于任何 Test 读取 ✓；config 数值与 v1.2 §6.4 的语义一致（我已用合成边界值验证 `>=`/`<=`/energy 区间/partial 分支行为正确）。
- Q2 单元定义：`m3.py:89-99` 的 `_cells` 对 (target, band) 只取 informative levels 的平均，`_improvement_fraction`（`:102-118`）按 (seed,target,band) 单元比较 B>A，与工作区协议修订一致 ✓；Q2 判定不受 F1 band bug 影响（`_cells` 未用 `per_band`）。
- Q3 增益比例：`m3.py:121-137` 按族 seed 均值 overall Pearson 计算 (C−A)/(B−A)，总体取有限族值的平均；工作区修订说"若 B−A≤0 该族 NaN 并注明"——代码 NaN 族会被静默排除出总体均值，语义有轻微偏差（建议明确 overall 在存在 NaN 时的处理）。
- **F10**：`_aggregate` 的 `verdicts[q]["overall"]` 未按"三族一致"规则产生。
- **F12**：Q3 Teacher Pearson 用 Test（未冻结 split）。
- 建议：为 verdict/aggregate 增加单元测试（当前 `tests/` 中没有覆盖 `verdict_q1/q2/q3`、`_improvement_fraction`、`_gain_ratio`、`macro_average` 的测试）；F19。
- **注意：本次全量 arms run 在进入 `_aggregate` 时即因 F00 崩溃（`KeyError: 'detection_auroc'`），因此上述 verdict 语义检查只能通过"加载已落盘 per-run JSON + 内存修复"复现；M3 正式 evidence 必须按 F00 修复并重聚合后重跑 verdict 生成。**

---

## 8. 协议 / 配置 / 代码常量一致性（M1/M2 部分）

已核对一致：Teacher（4 分量、[128,128] SiLU、lr 2e-3、wd 1e-4、batch 512、2000 步、clip 5、eval/100、logς∈[−8,3]，one-hot target），Diffusion（[128,128] SiLU、σ-Fourier 8 频率、node embedding 8、lr 2e-3、wd 1e-4、batch 512、3000 步、clip 5、eval/100、w=1），VP 网格 K=20/θ=(k+1)π/42，Score 参数化 s=−ε/σ，eval.n_samples=2048、eval.n_probe=512、eval.seed=777、informative threshold 1e-3、bands 低/中/高 [0,7)/[7,14)/[14,20)，split 种子基数，λ 候选网格与 5% 退化，A–D 臂映射。

不一致/缺口：F9（inert config keys）、F16（mask 公式）、F10–F12（Q 语义）、F7（run-dir 产物）、F2/F15（provenance）。

---

## 9. 单元测试范围（针对 M1/M2/M3 接口）
- 覆盖良好：MDN 密度/score/Jacobian（FD、卷积、单分量极限）、Trainer 收敛/Val 选择/固定 Val batch、DSM/Tweedie/Jacobian loss、score 转换、扩散 J FD、informative mask（Val、阈值一致性、衰减）、Oracle self-eval、split Test 守卫、schedule VP 恒等式、metrics 原语。
- 缺口：`_band_aggregate` 的 informative∩band 语义无测试（导致 F1 未被发现）；`m3.verdict_*` / `_improvement_fraction` / `_gain_ratio` / `aggregate.macro_average` / `pearson_gain_ratio` 无测试；`evaluate_jacobians` 拒绝 Test 无测试（只有 sampler 守卫有）。

---

## 10. 复评条件

1. **F1**：修正 `_band_aggregate`，用已存 `per_level`/`informative_levels` 重生成 M1/M2 band 数值与正文（无需重训），并更新 `reports/M1_report.md`、`reports/M2_report.md`；M3 的 band 汇总同样修正。
2. **F2**：报告注明 evaluate.py 的 dirty 版本事实，或在 `10eabdf` 状态重跑 M1/M2 证据（80/95 s GPU）并提交；修正 dirty 描述。
3. **F3–F6/F8/F9/F18**：修正报告头部 hash（三族）、M2 正文 score-Range、Val DSM 标签、M1 首提交说明、文件清单、inert config 说明、overall std 说明。
4. **F7**：至少写入 `val_metrics.json` 与 `train_log.jsonl`，或在 PROTOCOL 中修订 run-dir 约定并记录 RNG 约定。
5. **M3 sign-off 前**：F00（修复 `_flatten_record` 的 detection_auroc KeyError，重聚合生成 `m3_summary.json`/`m3_arm_metrics.csv`/verdict）、F10（三族一致总体规则）、F11（协议修订作为 amendment 提交并记录时序）、F12（教师 split 冻结）、F13（D 臂诊断）、F14（arm 初始化/配对说明）、F16（mask 公式）、F15（pilot provenance + --skip-pilot 断言）、F17（teacher record/ log）。
6. 建议补测试：band 聚合、Q verdict/aggregate 辅助函数、evaluate 拒绝 Test。

---

## 附录 A：关键命令与输出（节选）

```text
# pytest
$env:PYTHONPATH='src'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';
python -m pytest tests -q -p no:cacheprovider
........................................................ [100%]
96 passed in 9.60s

# 独立重跑（隔离目录，不覆盖提交证据）
python scripts/run_m1.py --families gaussian --seeds 0 ^
  --set run.reports_dir=artifacts/m1_audit_reports --set run.artifacts_dir=artifacts/m1_audit_runs
-> [m1 gaussian s0] step=1000 valNLL=1.1725 (gap +0.0027) crossP=0.9654 NRMSE=0.2273 E=1.102 AUROC=1.000
与 reports/results/m1/gaussian_s0.json：非元数据数值 0 差异叶

python scripts/run_m2.py --families gaussian --seeds 0 ...
-> valDSM=0.4394 crossP=0.9696 NRMSE=0.3227
与 reports/results/m2/gaussian_s0.json：非元数据数值 0 差异叶

python scripts/run_m3.py --pilot-only ...（isolated reports_dir/artifacts_dir）
-> lambda 0.001/0.003/0.01/0.03/0.1 -> NRMSE 0.3137/0.3056/0.3718/0.2904/0.3437
   chosen lambda_J = 0.03 (valid candidates: [0.001, 0.003, 0.01, 0.03, 0.1])
   与 reports/results/m3/lambda_pilot.json 非元数据完全一致（chosen=0.03）

# 配置哈希重建（git show 3d4c49c 的 configs → load_config）
m1: top 237507f2, gaussian 237507f2, mixture cb409b2b, student_t 6aaae320
m2: top 1be074ce, gaussian 1be074ce, mixture cec78b66, student_t 41e21e25
（与 30 个 evidence JSON 的 config_hash 全部一致）

# band 修正值（从 stored per_level + informative_levels 复算）
M1 mixture high: 0.1298±0.0281 -> 0.3004±0.0594
M1 student_t high: 0.8917±0.0111 -> 0.9245±0.0069
M2 mixture high: 0.1426±0.0485 -> 0.1696±0.0603
M2 student_t high: 0.7432±0.0461 -> 0.7604±0.0438

# M3 全量 arms run 崩溃复现（只读：加载已落盘 75 条 per-run JSON 后内存调用 m3._aggregate）
arm_records: 60 teacher_records: 15
File "src/sadiff/experiments/m3.py", line 84, in _flatten_record
    row[key] = float(overall[key])
KeyError: 'detection_auroc'
# 说明：run_m3.py --skip-pilot（02:35:03 启动）在 02:56:09 写完最后一个 arm record 后退出；
# reports/results/m3/ 无 m3_summary.json / m3_arm_metrics.csv；logs 无 "M3 done" 行。
# 内存中补 row["detection_auroc"]=float(jac["detection"]["auroc"]) 后聚合可完整运行（见 F00/F10）。
```

## 附录 B：仓库卫生
- 所有重跑/复算仅写入 `artifacts/m1_audit_reports/`、`artifacts/m2_audit_reports/`、`artifacts/m3_audit_reports/`、`artifacts/m1_audit_runs/`、`artifacts/m2_audit_runs/`、`artifacts/m3_audit_runs/`（均在 gitignore 的 `artifacts/` 下）；未改写 `reports/results/m1|m2`、summary、logs 或 artifacts 中对应提交证据的 run dir。
- 仓库内唯一新增文件为本评审：`phase2/reviews/M1M2_protocol_review.md`。审计时工作区已有的 `M phase2/docs/PROTOCOL.md`（M3 相关 Q2/Q3 文本修订）、`M phase2/reports/logs/m3_jacobian.log` 及大量未跟踪 M3 结果由 M3 arms run 产生，不是本评审的改动。
- pytest 使用 `PYTHONDONTWRITEBYTECODE=1`、`-p no:cacheprovider`；未产生新的 tracked 文件。

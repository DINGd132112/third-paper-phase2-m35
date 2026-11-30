# M3.5 结果完整性独立复核（Results Integrity Review）

> **复核对象**：M3.5 正式证据提交 `526baeecacfb800c997b0016b437ef1981182dce`（570 runs / 0 failures），
> 及其报告 `M35_RESULTS.md`、`M35_ABLATION_REPORT.md`、`M35_FINAL_REPORT.md`、`M35_FAILURE_ANALYSIS.md`、
> 冻结协议 `M35_PROTOCOL_ADDENDUM.md` v1.1、`M35_MATH.md`、`M35_IMPLEMENTATION.md`。
> **复核时 HEAD**：`a5d9448`（复核期间 Lead 连续提交了 `3270325` 报告数字修正与 `a5d9448` manifest/runner 变更；
> `a5d9448` 只改了 `run_manifest*.json` 与 runner 的 manifest 写法；除 `run_manifest.json` 外，其余 8 个证据数据文件仍与 `526baee` 逐字节一致）。
> **复核方式**：独立只读脚本 + 全量/分层重算（未调用仓库聚合/分析函数），脚本存于
> `artifacts/review_scratch/`（`verify_m35.py`、`check_reports2.py`、`query_stats.py`）；未修改源码/配置/测试/
> 证据/报告；仅本 review 文件与其 scratch 产物。
> **复核时间**：2026-11-30 14:32–14:50（Asia/Shanghai）。

---

## 1. 结论（Verdict）

**BLOCKING（仅报告/协议文本层面）——证据与统计本身通过。**

- **证据层面 PASS**：570/570 个 run 记录齐全、状态全部 `completed`、0 失败；逐 run 指标、分族/宏平均、
  paired 统计（bootstrap CI、sign-flip、Holm）、六组 Q 判定均可由 run 记录**独立精确复现**
  （聚合/配对/Holm 复算 0 处不符；重新执行 `reaggregate_m35.py`+`analyze_m35.py` 后 8 个证据数据文件
  SHA-256 **逐字节一致**，`run_manifest.json` 仅因复核期间新提交 `a5d9448` 变化）；数据隔离（A0≙D0、E 的 anchor_nll≙D0 nll、A2/B2 deepcopy、Test Guard、
  Oracle 仅 B 臂与评价）与 M0–M3 证据未被修改均已验证。
- **报告层面 BLOCKING**：`M35_FINAL_REPORT.md` 至少 3 处将**未通过 Holm 控制**（甚至未达未校正 p<0.05）
  的差异写成"显著"（R-01/R-03）；冻结协议 Q1 的 CRPS 门槛文本与实现方向相反（R-02）。这些是**文本/文档
  修正**，不需要重跑实验，也不改变任何预注册 Q 判定；但在修正前不能作为 "FINAL" 交付。
- 另有 9 项 MINOR/INFO（数字舍入、符号、PICP 诊断表述、协议变更记录、manifest/日志溯源等），见 §3。

**报告数字不匹配清单（摘要）**：H vs A 的"显著"（R-01）；E vs D1 score RMSE 的"显著"与 CRPS 宏平均数值
（R-03）；闭式 PICP 0.86 应为 ≈0.899（R-04）；G mixture crossP 0.377→0.376（R-05）；H vs H_random
dz 0.98→0.838（R-06）；FINAL 的 E vs D1 mixture 符号 +0.001→−0.0015（R-07）；FINAL C 成本比 3.32→3.29（R-08）。

---

## 2. 独立复核执行记录（全部为实际执行）

环境：`cd D:\第三篇论文\phase2; $env:PYTHONPATH='src'`；Python `D:\Anaconda\python.exe`。

| # | 检查 | 命令/方法 | 结果 |
|---|---|---|---|
| 2.1 | 测试套件 | `python -m pytest tests -q -p no:cacheprovider` | **148 passed in 13.64s**（与报告一致） |
| 2.2 | 证据重聚合可复现 | `python scripts/reaggregate_m35.py`；`python scripts/analyze_m35.py` | 9 个 committed 文件（aggregated/analysis/analysis_tables/failures/paired_tests.json/.csv/per_run/report_tables）**SHA-256 全部相同**；`run_manifest.json` 仅因复核期间新提交 `a5d9448` 而变化；被脚本以 `mode="w"` 重写的 `reports/logs/m35.log` 已按备份逐字节还原 |
| 2.3 | run 记录完整性 | 独立脚本枚举 570 个目录 | 570/570；10 类必需文件齐全（`config.json`/`config_sha256.txt`/`git_commit.txt`/`seed.json`/`run_status.json`/`checkpoint.pt`/`train_log.jsonl`/`val_metrics.json`/`test_metrics.json`/`efficiency.json`）；0 failed；`failures.json=[]`；无 smoke 混入（config 全为 teacher 2000 / diffusion 3000 / batch 512 / λ_J=0.03 / hidden [128,128]；updates 为 2000/3000/500/0；无 smoke 标记） |
| 2.4 | config SHA | 对每个 run 的 `config.json` 重算 canonical SHA-256 并与 `config_sha256.txt`+`run_status.config_sha256` 比对 | **0 不符**；3 个族配置哈希（a1355b…/d1b885…/2d6236…）；同 (family,seed) 的 split_seeds 跨方法完全一致 |
| 2.5 | `per_run.csv` ↔ 落盘指标 | 570 行 × 全部指标列重算比对（18,270 个数值单元） | 全部一致（唯一差异为聚合器对 D0/D1/A0 的 `params_trainable=0` 覆盖为总参数，属代码注释的显式规则） |
| 2.6 | 分族/宏平均重算 | 独立实现 mean±SD(n=10) 与宏平均（先族内再等权），19 方法 × 3 族 × 56 指标 | 与 `aggregated.json` **0 处不符**（最大差 <1e-9）；宏平均 n=3（跨族），SD 为跨族离散度（报告已注明其不可用于显著性判断） |
| 2.7 | 配对统计重算 | 独立实现 per-seed 配对差、bootstrap 10,000（复刻 sha256 稳定 RNG）、精确 sign-flip p、Cohen's dz | analysis.json 58 个配对比较 + paired_tests.json 的 15 个重点比较（E vs A/C/D1、F vs A/D1、G vs A/D1、H vs H_random、H_frozen vs H、B3 vs A、F vs B3、A2 vs E、G_β vs G、A_wide vs A…）**0 处不符**（CI 复现到 1e-6）；n=10 |
| 2.8 | 宏平均 = 逐 seed 族均值 | 对比"逐 seed 三族均值再配对"与"30 个值混合池化" | E vs A macro crossP = **0.15239050823101472**（= analysis.json）；平衡设计下两者数值相同（3 族×10 seeds 无缺失），算法实现为逐 seed 族平均（`_paired_series`），与协议 §8 一致 |
| 2.9 | Holm 校正 | 对 analysis.json 六个 Q block 内 p 值独立重做 Holm | **0 处不符**（例：Q1 E>A p=0.001953→p_holm=0.013672；Q5 E vs D1 p=0.015625→p_holm=0.046875；Q4 H vs H_random p=0.009766→p_holm=0.048828） |
| 2.10 | 协议门复算 | 按 §9 用重算值独立重推 Q1–Q6 的 beat/mixture/crps/cost、Q2 features/capacity、Q3 better_A/better_D1、Q4 final_gain/convergence、Q5 winners | 与 analysis.json **全部一致**：Q1 `improves_diffusion_only`；Q2 `improves_diffusion_only`；Q3 `efficiency_or_fit_gain_only`；Q4 `supported_initialization`；Q5 `MDN_remains_best`（winners=[]）；Q6 归因比较值与 JSON 一致 |
| 2.11 | 隔离一致性 | (a) A0 vs D0 全指标；(b) E 的 anchor_nll vs D0 nll；(c) 所有依赖 Teacher 方法的 teacher 训练成本 vs D0 训练时间；(d) test_metrics 的 split 字段 | (a) 30 seeds×全指标 **0 差异**（A0 即 D0 冻结权重独立记录）；(b) **0 差异**（证明 E 用的 anchor 确为同一个 D0）；(c) **0 不符**；(d) 全部 `split="test"`，仅出现在最终评价产物；训练日志/Val 文件无 Test 指标 |
| 2.12 | 代码/测试审计 | Test Guard、Oracle 使用、deepcopy、A2/B2、A_wide、H 迁移 | `evaluate_hybrid` 默认 `split="val"`,`allow_test=False`；runner 仅在最终评价传 `allow_test=True`；`OracleJacobianTarget` 仅 B 臂；A2/B2 `copy.deepcopy(teacher)`；`test_m35_leakage.py` 含 runner 级 D0 checkpoint 前后逐位不变测试；A2 步数 500、A_wide width=136/23,297（gap 1.85%<5%）、H 迁移 17,920/0.3283、H_init_only updates=0 均与记录一致 |
| 2.13 | M0–M3 冻结性 | 检查 5 个 M3.5 提交的文件清单 + `git log -- phase2/docs/PROTOCOL.md phase2/docs/MATH.md phase2/reports/results/m0*…` | M3.5 提交**未触碰**任何 M0–M3 报告/结果/协议/数学文档（`PROTOCOL.md`/`MATH.md` 最后修改仍在 M3 提交）；`phase2/` 工作区相对 HEAD 干净；`artifacts/` 为 gitignore 的逐 run 记录 |
| 2.14 | 报告表格对账 | 解析 `M35_RESULTS.md` §2 三族+宏平均 4 张表全部单元格，§6 效率表、FINAL §5 效率表、§7 区域表，并抽查两张报告 executive summary/Q1–Q5 表格 50+ 个数字 | 主表（4 张）**0 处不符**；区域表 **0 处不符**；效率表仅 C vs A 比值舍入不符（R-08）；抽查中 R-01/R-03/R-04/R-05/R-06/R-07 所列不符；其余（+0.1524/CI、+0.398、12.2%、2.19×、1.93×、0.524 vs 0.526、−0.0094/p=0.047、H_frozen +0.1293/p=0.043、B3 +0.0314、F−B3 0.0154/p=0.246、A_wide FLOPs 45,936、H 迁移 17,920/0.328、H_init_only Val DSM 0.9930、D1 0.812/0.554/1.000 等）**全部核实** |
| 2.15 | 分布估计器诊断 | 由逐 run 记录重算 | 解析臂闭式 CRPS mixture 均值 **0.5006**、采样估计器偏差 **+3.51%**（与报告"+3.5%"一致）；全体 CFRPS 采样-闭式偏差中位 **+3.40%**（报告"+3.4%"）；采样 PICP 均值 **0.8621**（D0/D1），闭式 **0.8989/0.8991**；m=64 经验 90% 区间期望覆盖率独立计算 **≈0.872–0.875**（报告"≈0.875/向下约 0.026"可接受）。**但报告把闭式 PICP 写成 0.86、并称 MDN 略欠覆盖，与数据不符（R-04）** |
| 2.16 | 报告限制项核对 | 逐条对照 FINAL §7 / FAILURE §4 / RESULTS §9 | PF 估计器偏差方向+量级、E/A2 的 1/σ² 加权、A2/B2 预算不同、初始化不配对、λ_J 冻结未归一化、区域 NRMSE 不稳定、H 弱证据、NLL 仅解析臂、不报告 PF-NLL、provenance dirty 标记均有**如实披露**；负结果（Q1/Q2/Q3/Q5 未过门槛、E 显著差于 D1、MDN 仍最佳）**未被软化** |

---

## 3. Findings（按严重度）

| ID | 严重度 | 位置 | 问题 | 证据（复核实测） | 建议修复 |
|---|---|---|---|---|---|
| **R-01** | **BLOCKING（报告）** | `reports/M35_FINAL_REPORT.md` L21、L155、L192 | 将 H 相对 A 的改善写成"显著"："F/G/H 也分别显著优于 A（+0.047/+0.097/+0.021）"、"E/F/G/H 相对 A 均显著改善"、"四种融合都显著优于 Standard Diffusion" | H vs A macro crossP：**+0.0210**，未校正 p=**0.03711**，aggregation-level Holm p_holm=**0.33398**；H vs A **不属于任何预注册 Q block**（Q4 只预注册 H vs H_random），4 项 Holm 校正后 p≈0.148，仍不显著。协议 §8 规定显著性=Holm p<0.05 且 n≥8 且 CI 方向。F/G vs A 只在 Q2/Q3 block 内显著（p_holm=0.016/0.012），H 无对应预注册检验 | 改为"F、G 在各自预注册 block 内显著优于 A；H 相对 A 有数值改善但未通过多重校正显著性检验"；同步修正"情形 F""四种融合"措辞；或在协议中补注册 H vs A 检验后重算（不建议，属事后改动） |
| **R-02** | **MAJOR（协议/实现一致性）** | `docs/M35_PROTOCOL_ADDENDUM.md` §9 L173 vs `src/sadiff/experiments/m35_analysis.py` L239–L242（docstring L7） | 冻结协议写"CRPS 相对 A 不退化：配对差 95% CI **下界 > −5%** 的 A 臂 CRPS（`q1_crps_ci_lower_rel=-0.05`）"；实现检查的是 **上界 < +5%**（代码注释亦写 upper bound），docstring 却仍写 lower bound。两规则不等价 | E vs A CRPS 配对差 CI=[−0.0719,−0.0336]（macro）；`ci_low/A_CRPS = −12.84%`（按协议文本不通过）；`ci_high/A_CRPS = −6.00%`（按实现通过）。Q1 verdict 不受影响（mixture 12.2%<20% 已否决），但若其他门通过，两种实现会给出不同 Q1 | 以 §12 变更控制发布 v1.2 澄清"不劣性"规则（上界 <+5% 为预期语义），同步修正 docstring/config 键名；或改代码为文档语义并重跑 `analyze_m35.py`（预期 Q1 verdict 不变）。两者择一，须记录受影响的判定 |
| **R-03** | **MAJOR（报告数字/显著性）** | `reports/M35_RESULTS.md` L17；`reports/M35_FINAL_REPORT.md` L133–L134 | (a) 称 E 的 score RMSE "仍显著差于 MDN"；(b) FINAL Q5 写"score RMSE 显著更差（macro +0.0055）"；(c) FINAL Q5 的 CRPS 宏平均数值写成 +0.032 [0.020,0.044]（实为 mixture 值） | (a)(b) E vs D1 macro score RMSE：差 **+0.00546**，未校正 sign-flip p=**0.05664**（>0.05），CI [+0.0009,+0.0101]，aggregation-level Holm p_holm=**0.510** → **未达到显著**；(c) E vs D1 macro CRPS：**+0.0295 [+0.0189,+0.0436]**；mixture CRPS：+0.0323 [+0.0201,+0.0442]。报告表格 §4 未列 score RMSE/CRPS 的 p 值，易误读 | (a)(b) 删除"显著"或给出 p 值并说明 ns；(c) 改为 macro +0.0295 [0.0189,0.0436]，mixture +0.0323；Q5 主结论（MDN 仍最佳）不受影响 |
| R-04 | MINOR（报告数字） | `reports/M35_RESULTS.md` L157–L158 | "解析 MDN 臂闭式 0.86（略低于名义 0.90…MDN 略欠覆盖）；采样估计器对同一模型给出 0.86" | 闭式 PICP@90（D0/D1）：gaussian 0.8986/0.8984，mixture 0.8981/0.8973，student_t 0.8994/0.9014（均值≈**0.899**，接近名义 0.90）；**0.86 是采样估计器值**（均值 0.862）。"闭式 0.86、MDN 欠覆盖"与数据不符；"采样估计器同模型 0.86"方向正确 | 改为"解析臂闭式 PICP≈0.90（校准良好）；采样估计器同模型给出 ≈0.86，为向下有限样本偏差，不作校准优劣解释" |
| R-05 | MINOR（报告舍入） | `M35_RESULTS.md` L79；`M35_FINAL_REPORT.md` L22 | G 的 mixture crossP 写成 **0.377** | `aggregated.json`：G mixture crossP=**0.376470**，保留 3 位应为 **0.376** | 改为 0.376（或 0.3765±0.0465 同主表） |
| R-06 | MINOR（报告数字） | `M35_RESULTS.md` L143（§4 配对表） | H vs H_random 的 Cohen's dz 写 **+0.98** | `analysis.json` q4 该比较 cohen_dz=**0.8383**；配对差 +0.02125 / SD≈0.02535 → 0.84 | 改为 **+0.84** |
| R-07 | MINOR（报告符号） | `M35_FINAL_REPORT.md` L64 | "E vs D1（macro crossP）…；mixture **+0.001**（ns）" | `analysis.json`：E vs D1 mixture crossP = **−0.001547**（p_holm 0.838，ns）；M35_RESULTS §4 表中数值正确（−0.0015） | 改为 **−0.0015** |
| R-08 | MINOR（报告舍入） | `M35_FINAL_REPORT.md` L171 | C 的 total train / vs A 写 **3.32** | 精确值 18.5843 / 5.6425 = **3.2936**（M35_RESULTS §6 写 3.3 是对的）；3.32 是用两位小数 18.6/5.6 反算的舍入误差 | 改为 **3.29**（或 3.3） |
| R-09 | MINOR（协议变更控制） | `M35_PROTOCOL_ADDENDUM.md` §9 L184、§12 L207–L227 | 冻结后 v1.1.1 代码改动未在 §12 版本记录中登记：Q5 由文档写的"BestHybrid vs D1"改为"**全部 4 个融合方法 vs D1、12 项 Holm**"（更严格，winners 仍为空，verdict 不变）；另含 detection AUROC 映射、analysis 完成守卫等。协议仍标 v1.1 | 代码 `m35_analysis.py` L350–L376 与文档 §9 Q5 文本不一致；§12 只有 v1.0/v1.1 两条 | 在协议中补登 **v1.1.1**（说明改动、受影响 run/分析；正式结果生成于修复之后）；或回退代码到文档语义并重算（不推荐，现实现更保守） |
| R-10 | MINOR（manifest/溯源，复核期间新增提交 `a5d9448`） | `reports/results/m35/run_manifest.json`（HEAD） | 合并 manifest 顶层 `completed=540, skipped=30`，与实际 **570 个 completed run 记录**不一致（`method_counts` 19×30=570 全 completed，自相矛盾）；`git_commit` 字段是重建时 HEAD `3270325`，不是产生 run 的 `e7e069d`/`c34fd3d` | 根因：D0 run 在 `_ensure_teacher` 中完成并落盘，循环里对 D0 走 `_is_done→skipped`（`m35_runner.py` L530），故 main 阶段 summary 为 240 completed+30 skipped；`526baee` 的旧 manifest（stage=ablations, 300）同样只覆盖最后一次调用 | 合并 manifest 应把 30 个 D0 计入 completed（或注明 skipped 仅为"循环内已由 teacher 路径完成"），并分别记录 main/ablation 的代码提交；不要把重建时的 HEAD 当成 run 的 git_commit。建议以逐 run `run_status.json`（570 completed、0 failed）为权威 |
| R-11 | MINOR（日志/溯源） | `reports/logs/m35.log`（44 B） | committed 日志只有一行 `14:27:54 | INFO | re-aggregating M3.5 runs`；正式运行日志在 gitignore 的 `artifacts/m35_main.log`/`m35_ablations.log`；`log_utils.get_logger` 用 `mode="w"`，每次调用会截断同名日志 | 复核期间重跑 `reaggregate` 后该日志被重写（已按备份还原，SHA-256 728339E8…） | 在报告中注明正式运行日志路径（artifacts/，可复现但未入库）；或将 main/ablations 日志副本纳入 `reports/logs/`；logger 可改 append/分离文件名 |
| R-12 | MINOR（run 记录字段） | 全部 570 个 run 目录 | 协议 §10 列出的每 run `error.log` 在成功 run 中**不存在**（仅失败路径写）；0 失败故当前无影响 | 570 目录文件清单中无 `error.log`；`m35_runner.py` L577 仅在异常时写 | 成功 run 也写空 `error.log`，或修订协议 §10 措辞为"失败时生成 error.log" |
| R-13 | INFO（冻结代码边界） | M3.5 提交 `1331820` 等 | M3.5 提交对若干 M0–M3 源文件做了**向后兼容/增量**修改：`data/oracle.py`（device/dtype）、`models/mdn.py`（`_col` device/dtype）、`trainers/diffusion.py`（可选 model/param_groups/distill hooks）、包 `__init__` 导出、`tests/conftest.py`。M0–M3 **证据/报告/协议/数学文档未被修改**，148 tests 通过，改动对 M0–M3 行为无影响 | 上述 diff 均为可选参数/设备兼容处理；M0–M3 结果文件最后修改时间与提交仍为 M3 阶段 | 在 `M35_IMPLEMENTATION.md`/报告 §"与 M0–M3 关系"中明确写出"冻结代码新增向后兼容 hooks（不改默认行为）"，避免"完全不改动 M0–M3 代码"的歧义 |

**未发现的问题（明确排除）**：未发现 Test 泄漏、Test 选择、Teacher 污染、Oracle 泄漏、失败 run 被删、
seed 被挑选、按结果改规则、或证据/聚合/统计造假；Q1–Q6 的 verdict 与预注册规则（按实现语义）一致；
负结果表述总体诚实（E 未过 Q1 门槛、未超 D1、G 只算效率/拟合收益、H 弱支持均有披露）。

---

## 4. 关键独立数值（供 Lead 快速核对）

- Q1：E vs A macro crossP **+0.1524 [+0.1453,+0.1589]**，Holm p=0.0137；E vs C **+0.1481**；
  mixture crossP **+0.3977**；mixture NRMSE 改善 **12.24%**（门槛 20% → 不过）；E vs A CRPS **−0.0544
  [−0.0719,−0.0336]**；成本比 **2.186×**（≤3×，含 Teacher）。`improves_diffusion_only`。
- Q2：F vs A **+0.0468**（Q2 block Holm 0.0156）；mixture **+0.0971**；B3 vs A **+0.0314**（显著）；
  F vs B3 **+0.0154**（ns）；A_wide vs A **+0.0017**（ns）；A_wide 23,297 vs F 23,737（−1.85%）。
- Q3：G vs A **+0.0972**；G vs D1 **−0.0646**（Holm 显著更差）；score gap 0.0993/0.0801；
  `efficiency_or_fit_gain_only`。
- Q4：H vs H_random **+0.0213 [+0.0079,+0.0374]**，Holm p=**0.0488**（仅此单一指标显著；
  RMSE/NRMSE/CRPS p_holm≈0.20 ns；收敛 median +83 steps,p=0.75）；H_frozen vs H mixture +0.1293,p=0.043。
- Q5：E vs D1 macro **−0.0094 [−0.0145,−0.0037]**，Holm p=0.0469（显著更差）；mixture **−0.0015**（ns）；
  F/G/H vs D1 均显著更差；Q5 winners=∅。
- 效率（macro，含 Teacher 训练）：A 5.64s、E 12.34s（2.19×）、F 12.43（2.20×）、G 12.67（2.25×）、
  H 11.25（1.99×）、D1 21.18（3.75×）；E FLOPs 79,616 vs A 41,216（1.93×）。
- 隔离：A0 与 D0 全指标逐位一致（30 组）；E.anchor_nll 与 D0.nll 逐位一致（30 组）；
  teacher 成本一致（420 组）；test_metrics 的 split 全为 "test"。

---

## 5. 交付物完整性检查（对照任务书）

| 交付项 | 状态 | 证据 |
|---|---|---|
| 代码模块/接口：所有 Score 模型实现 `score`/`score_and_jacobian` | PASS | `models/base.py` 提供统一 `ScoreModel.score_and_jacobian`（autograd），`diffusion_score/hybrid_anchor_residual/mdn_conditioned_diffusion/mdn_diffusion_init/mdn_score_distillation/noisy_mdn_score` 均实现 `score`；`test_jacobian_consistency.py` 验证统一 Jacobian 定义；148 tests 通过 |
| ≥8 类数学/隔离测试 | PASS | 8 个 M3.5 测试文件（anchor_residual、conditioned_diffusion、distillation、jacobian_consistency、m35_leakage、m35_protocol、mdn_initialization、noisy_mdn_score）+ 既有测试，共 **148 passed** |
| CLI：`run_m35.py`（--method/--dgp/--seeds/--stage/--smoke/--resume/--force）、`reaggregate_m35.py`、`analyze_m35.py` | PASS | 三脚本存在且实测成功（重聚合/分析重跑输出逐字节一致） |
| 每 run 记录：config/SHA/git/seed/DGP/method/params/updates/checkpoint/train_log/val/test/train time/status | PASS（error.log 见 R-12） | 570/570 目录 10 类文件齐全；`efficiency.json` 含 params/updates/耗时；`run_status.json` 状态 completed；`error.log` 仅失败时生成 |
| 4 份报告 + 3 份文档 | PASS | M35_RESULTS/ABLATION/FINAL/FAILURE + PROTOCOL_ADDENDUM/MATH/IMPLEMENTATION（README 已更新） |
| 570-run 矩阵（19×3×10，0 失败） | PASS | 570/570 completed；`failures.json=[]`；无 smoke 污染 |
| 逐 seed 结果、分族/宏平均、配对统计、消融、效率、区域、失败分析 | PASS | `per_run.csv` 570 行；`aggregated.json`/`paired_tests.*`/`analysis.json`/`report_tables.md`；ABLATION 对照 A0/A2/A_wide/B2/B3/G_β/H_random/H_init_only/H_frozen；区域表 `regions`；FAILURE 报告区分技术失败/科学负结果/解释边界 |
| 可复现性（pytest/scripts/config SHA/git） | PASS | 148 passed；两脚本重跑证据字节一致；run 级 config SHA/commit 记录完整（main=e7e069d、ablation=c34fd3d；dirty=yes 来自仓库既有无关未提交文件，报告 FAILURE §4.10 已披露；M0–M3 证据未动） |
| 数据隔离/泄漏（Test Guard、Oracle 仅 B/评价、A2/B2 deepcopy） | PASS | 见 §2.11–2.12；无 Test 进入训练/选择；A0≙D0、E anchor 与 D0 一致；runner 级隔离测试存在 |
| 冻结 M0–M3 证据不被 M3.5 修改 | PASS | 提交清单与 git log 核实；M0–M3 报告/结果/协议/数学文档时间戳与提交未变；`phase2/` 工作区干净（R-13 为源码增量 hook 的披露性说明） |
| smoke 与正式证据隔离 | PASS | 正式结果目录仅 9 个证据文件；run_root 仅 570 个正式 run；config 无 smoke 参数；smoke 目录不在 `reports/results/m35` |
| 报告数字 ↔ JSON 一致性 | **PASS-WITH-MINOR** | 主表/区域表 0 不符；exec/Q 表格 6 处数字/措辞问题（R-01/R-03–R-08） |
| 协议 ↔ 实现一致性 | **PASS-WITH-MINOR** | Q1 CRPS 门槛方向不符（R-02，verdict 不变）；Q5 实现比文档更严格且未登记 v1.1.1（R-09） |

---

## 6. 结论与放行条件

1. **证据、聚合、统计、隔离、可复现性：PASS**，可继续作为论文/后续阶段的数据基础。
2. **放行前必须修正（不重跑）**：R-01（FINAL"显著"过度声明，BLOCKING）、R-02（Q1 CRPS 门槛文本 vs 实现，MAJOR）、
   R-03（E vs D1 score RMSE 显著性过度声明 + CRPS 宏平均数值，MAJOR）。
3. 建议同批修正 R-04–R-13（数字/符号/舍入/PICP 表述/协议变更记录/manifest 与日志溯源）；
   其中 R-10 的 `run_manifest.json` 建议直接以逐 run 记录（570 completed / 0 failed）重建并明确 provenance。
4. 修正后只需重跑 `pytest` + `analyze_m35.py`（文本修正不影响数值），并复核 diff；**无需重跑 570-run**。
5. 本复核未修改任何证据/源码/报告；仅新增本文件与 `artifacts/review_scratch/` 下独立脚本、备份与日志
   （`committed_backup/` 为复核前证据副本；离线 scratch，不入库）。

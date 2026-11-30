# M3.5 协议 / 数据隔离 / 评价一致性 / 统计与可复现性独立复核

**对象**：M3.5（MDN-Diffusion 融合 E/F/G/H + 基线 + 消融）代码、配置、协议附录、runner/aggregation/analysis、测试与运行记录
**方式**：只读复核（`pytest`、只读 Python 脚本、`git`）。**未修改任何源码/配置/测试/已有实验记录**；仅创建本复核文件。未以正式 M3.5 Test 指标值作为任何结论依据（正式矩阵复核时仍在运行：main stage、gaussian seed 0–7 已完成、无 error.log、0 failed；`reports/results/m35/` 仍为空）。
**复核时点**：2026-11-30 12:33–12:44（Asia/Shanghai），HEAD=`1331820`，父提交=`125415d`（M3 sign-off）。

## 0. 结论

**BLOCKING**

核心隔离与评价复用大体成立：Train/Val/Test 分离、Test Guard、informative mask（Val+Oracle）、teacher Val-only checkpoint、Oracle 仅 B 臂+评价、所有方法经同一 `evaluate_jacobians` 口径、M0–M3 证据未被改动、`pytest` 134 passed 均独立验证通过（§4）。

但以下问题会在正式消融与正式判定前直接破坏预注册结论，必须修复后才可 sign off：

1. **A_wide 参数匹配对照失效，当前实现与 A 完全相同**（§2 B01）——Q2(iv) 容量控制无法成立；
2. **Q1–Q3 预注册门槛未实现或实现方向与冻结附录不一致**（B02–B04），Q5 用 Test 均值选 BestHybrid（M02）；
3. **统计判定未接 Holm、无最小 n 约束**（B05）；
4. **聚合器在未完成/失败矩阵上直接崩溃**，失败 seed 的 n 处理不可用（B06）；
5. resume 不校验 config hash/git commit，stale run 可被静默当正式证据（H01）。

> 说明：B02–B04 的修复大多**不需要重跑已完成的 main 实验**（q1/q2/q3 的门槛量均可由已落盘 `test_metrics.json`/`efficiency.json` 重算）；B01 只需在 ablation stage 运行前改 A_wide 配置/网格；B06/M01 为纯代码修复。正式 main 仍在跑，时间窗口足够。

## 1. 预注册规则（附录 §9） vs 实现（`experiments/m35_analysis.py`）逐条对照

| 规则 | 附录要求 | 当前实现 | 判定 |
|---|---|---|---|
| Q1 | E 显著优于 A **和** C；mixture cross-NRMSE **≥20% 改善**；CRPS 相对 A **CI 下界 > −5%**；成本相对 A **≤3×** | `beat_a/beat_c` 仅用 macro cross-Pearson 的 p<0.05+CI（可接受）；mixture 仅 `mean_diff<0`（:170–174，且 :172 的 `a_nrmse` 计算后未使用）；CRPS 仅 `mean_diff≤0`（:175–176）；**成本门槛完全未实现**（:181–184） | ❌ 不匹配 |
| Q2 | (i) F vs A 显著；(ii) mixture 成立；(iii) B3 显著退化到 **B0/A 水平附近**；(iv) A_wide 无同样增益 | (i)(ii) 已实现；`B3_vs_A` 计算（:194）但未使用，只检查 F>B3（:202–204）；`capacity_controlled` 计算（:205–207）但**未进入 verdict**（:210–211） | ❌ 不匹配 |
| Q3 | G 相对 A 改善 **DSM/Score**；最终 Jacobian **≈D1 或更差** → 只能定位效率/拟合收益；需报告 Student–Teacher 差异 | 前置条件用 cross-Pearson（:223）；`g_matches_d1` 计算（:225）但**未使用**，G≈D1 会落到 `supported_distillation`（:230–233）；无 Student–Teacher 差异指标 | ❌ 不匹配 |
| Q4 | H vs C2-0；仅早期收敛更快、最终无显著差异 → 训练效率优化 | 最终差异用 macro cross-Pearson（:243）；收敛只在 gaussian 上、以中位数符号判定、无检验（:302–310, :244）；`H_init_only` 诊断恒 NaN（H06） | ⚠ 部分 |
| Q5 | BestHybrid vs D1（重点 mixture）；未超过则如实报告 | BestHybrid 由 **Test macro cross-Pearson 均值**选出（:136–156）；`any(families+macro)` 显著即判"超过"（:258–259），无多重校正、未限定 mixture | ❌ 不匹配 |
| Q6 | 由 A0/A1/A2、B0/B1/B2/B3、C1-*、C2-*、A_wide 与统一预算共同归因 | 仅输出若干配对 cross-Pearson 与 params_ratio_vs_A（:263–284）；**A1/B0/B1/C1-0/C1-1/C1-2 在方法表中不存在**（附录 §2 未定义），无时间/FLOPs/ckpt 相对 A 成本 | ⚠ 部分/文档缺陷 |

## 2. Findings

### 2.1 阻断项

| ID | 严重度 | 位置 | 问题 | 证据 | 建议修复 |
|---|---|---|---|---|---|
| B01 | 阻断 | `src/sadiff/experiments/m35_registry.py:30-58`、`m35_runner.py:346-359`、`configs/m35.yaml:29`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:121`、`docs/M35_IMPLEMENTATION.md:94` | A_wide 参数匹配控制失效：实现以 **F 的可训练扩散参数**为目标、在离散宽度表里取"最近"，但最近宽度 128 恰为 A 自身；且"±5%"从未断言/记录；附录写"匹配 E"，代码/实现文档写"匹配 F"，两者不一致（E 的可训练参数=20921=A，按附录字面也会选出 A） | 独立复算（CPU 构造 config/MDN）：F trainable=**23737**；宽度表 128→**20921（−11.86%）**、160→31193（+31.4%），无 ±5% 可行宽度；A=E=20921。→ A_wide 训练路径与 A 完全同构（同 seed 同 init 同损失），Q2(iv)"A_wide 无同样增益"是**空洞对照**；`capacity_controlled=not significant` 还会因 A_wide≡A 而假性为 True | 把 A_wide 的 hidden 改为可命中目标的元组/细网格（如 (128,160)、(144,144) 等），显式 assert `|Δ|/target ≤ 5%`（否则中止），在 `efficiency.json` 记录 gap 与 pass/fail；把"匹配对象"（建议 F 的 trainable）写进附录并 **version bump**；A_wide 尚未运行，只需改消融配置后重跑该消融 |
| B02 | 阻断 | `src/sadiff/experiments/m35_analysis.py:158-184`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:158-160` | Q1 三条冻结门槛未实现/实现不同：①"mixture cross-NRMSE 至少改善 20%"→ 仅 `mean_diff<0`；②"CRPS CI 下界 > −5%"→ 仅 `mean_diff≤0`（无 CI、无 5% 相对容差）；③"成本相对 A ≤3×"→ 完全缺失 | 代码行见左；:172 `a_nrmse` 赋值后未使用，说明 20% 规则被写了一半；`E_vs_A_crps` 仅有 `mean_diff` 参与判定（:175–176）；verdict 分支（:181–184）无 cost 变量 | 按附录逐字实现三条门槛（阈值从新 `configs/m35.yaml::m35.criteria` 读取并在分析前提交）；成本用"方法 train_time + 该 (family,seed) D0 teacher train_time"与 A 对比（D0 记录已在盘上，无需重跑）；补单测 |
| B03 | 阻断 | `src/sadiff/experiments/m35_analysis.py:186-213`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:161-163` | Q2 两条门槛未接入 verdict：(iii) 只验证 F>B3，未验证 B3 退化到 B0/A 水平附近（`B3_vs_A` 已于 :194 计算但未用）；(iv) `capacity_controlled` 于 :205–207 计算但 :210–211 的 verdict 未使用 | 代码行见左；`q2.update(...)` 虽写入布尔值，但 `if beat_a and mixture_ok and b3_degrades` 分支不含 `capacity_controlled` | 明确 (iii) 的"B0 水平"（建议 = A 或 F-random 基线，需在附录中定义）；verdict 加入 (iv)；（iv）依赖 B01 修复 |
| B04 | 阻断 | `src/sadiff/experiments/m35_analysis.py:215-233`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:164-165` | Q3 规则方向错误：冻结规则是"最终 Jacobian **≈D1 或更差** → 只能定位为效率/拟合收益"，代码只在 **显著差于 D1** 时才降级；`g_matches_d1`（:225）计算后未使用，G≈D1 会被判 `supported_distillation`。另外前置条件应为"G 相对 A 改善 DSM/Score"，代码用 cross-Pearson；且"报告 Student–Teacher 差异"完全未实现 | 代码行见左；`g_matches_d1` 无任何引用 | 按规则改成 `if g_better_than_a and (g_matches_d1 or g_worse_than_d1): efficiency_or_fit_gain_only`；前置条件改用 score_rmse / val_dsm；补 Student 与 Teacher 的 score/Jacobian 差异（可在 eval 阶段用冻结 teacher 对同一固定输入算，无需重训） |
| B05 | 阻断 | `src/sadiff/experiments/m35_analysis.py:66-90`；`m35_aggregation.py:276-281`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:150-154` | 统计判定与预注册不一致：verdict 路径一律用**未校正**的 p<0.05+CI；`paired_tests.json` 里已算出的 `p_holm` 只覆盖 macro×[A,C,D1]，analysis 从未读取；`_compare`/`_significant` 不检查 n，失败/缺失 seed 会让某个"显著"结论在 n=2、3 等情况下成立且不标注 | `_significant`（:80–90）无 n/Holm；analysis 不读 `paired_tests.json` 的 `p_holm`（:112 只读文件，随后未使用）；aggregation 的 `pvalues` 仅 reference_methods 集合（:227）且只在 `family=="macro"` 时写入（:274–275） | 为 Q 判定建立显式比较族（Q1: E-vs-A/E-vs-C；Q2: F-vs-A/F-vs-B3/A_wide-vs-A；Q3: G-vs-A/G-vs-D1；Q5: BestHybrid-vs-D1），统一输出 raw p、Holm p、CI、n；预注册"最小完成 seed 数"（建议 n=10 或 ≥9 且报告缺失原因），不满足即标 `incomplete` 而非 supported；补 unit test（当前无任何 verdict 逻辑测试） |
| B06 | 阻断 | `src/sadiff/experiments/m35_aggregation.py:249-255` | 聚合器在**未完成/失败矩阵上直接崩溃**：family 级配对分支组装 `lrows/rrows` 时**未过滤 `status=="completed"`**（与 macro 分支 :241-244 不一致），缺失 run 的 `_run_row` 提前 return 造成 `[None]`，`if not lrows` 不拦截 `[None]`，下一行 `float(lrows[0])` 抛 TypeError。失败 seed 的"n 处理"因此不可用，`reaggregate_m35.py` 在正式分析前无法产出 `paired_tests.json/failures.json` | 只读复现：`aggregate(cfg, write=False)` 在复核时（gaussian seed 0–7 完成、8–9 缺失）抛 `TypeError: float() argument must be ... not 'NoneType'`，位置 :255；构造 `[None]` 时 `not [None] == False` | 两个分支统一为 `status=="completed"` 且 `value is not None/isfinite` 才入对；输出 `n_missing`；补 partial/failed 矩阵单测（使用伪 run 目录） |
| H01 | 高 | `src/sadiff/experiments/m35_runner.py:140-143,169-174,230,307-312,403-404`；对照 `docs/PROTOCOL.md:214-218` | resume 只检查 `status==completed` + checkpoint 存在，**从不比较**已写入的 `config_sha256.txt` 与当前 config hash、也不比较 git commit；checkpoint payload 不含 config_hash/git（M0–M3 冻结协议 §5 要求 checkpoint 内含二者）。配置/代码变更后重复命令会静默把 stale run 当正式证据复用（teacher 复用同理）；`--force` 只能人工兜底 | `_is_done` 全函数见左；`config_sha256` 只有写（:230）无读（全仓库 grep 仅写/记录）；实测 D0/A checkpoint keys=`method,family,seed,model_state,best_val,best_step`，无 hash/git；smoke 靠独立 `run_root` 隔离（`m35_configs.py:135-139`）尚可，但 stale 配置无法隔离 | `_is_done` 读回 `config_sha256.txt` 与 `_config_hash(family_cfg)`、`git_commit.txt` 与当前 `git_state()` 比较；不一致标 stale 并默认重跑（或 `--allow-stale` 显式放行）；checkpoint 写入 config_hash/git/commit；写 `manifest.json`（git dirty_paths/environment） |

### 2.2 高/中/低项

| ID | 严重度 | 位置 | 问题 | 证据 | 建议修复 |
|---|---|---|---|---|---|
| H02 | 高 | `src/sadiff/experiments/m35_runner.py:266-277`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:116-121,143-144` | 预算/效率记录错误且未计 MDN 训练成本：`budget` 对所有方法硬编码 `diffusion.steps/batch/lr`（D0/D1 实为 teacher 2000 步；A2 实为 500 步；H_init_only 0 步；D0/A0 的 2000 更新均被记成 3000、lr=2e-3）；融合方法（C/E/F/G/H/A2/B2）依赖 D0 teacher，但其 `train_time_sec` 不含 teacher 训练时间，Q1 的"成本 ≤3×"与 §7.4"含 MDN 训练成本"无从计算；D0/A0 `params_trainable=0`（`NoisyMDNScore.freeze`，`models/noisy_mdn_score.py:35-44`） | 读 D0 gaussian s0 `efficiency.json`：`updates=3000, lr=0.002, observed_samples=1536000`，而 run_status 显示 teacher 训练 2000 步；D0 `params_trainable=0`；E/F 的 `train_time_sec`（7.7/7.8s）与该 (family,seed) D0 teacher 时间（5.8s）未合并 | 各分支记录真实 steps/lr/可训练参数；aggregation 增加 `teacher_train_time_sec` 并按 (family,seed) 从 D0 记录合并；analysis 输出 time/FLOPs/ckpt 相对 A 比值；D0 记录训练时可训练参数量而非部署冻结量 |
| H03 | 高 | `configs/m35.yaml:22-25`；`docs/M35_PROTOCOL_ADDENDUM.md:93-95,164-165` | β 的预注册 Val 选择规则（Val 上 Student Jacobian 与 data-driven Teacher Jacobian 的 cross-NRMSE 最小）无任何实现：`m35.distillation.selection` 是死配置键（全源码 grep 无读取）；Q3 要求的 Student–Teacher 差异也不产出 | grep `selection|val_teacher_jacobian` 仅 config 一处；models/trainers/analysis 无 student-teacher Jacobian 指标 | 实现 Val-only selector 并写 `reports/results/m35/beta_selection.json`（含候选表与选择依据），或在附录 **version bump** 说明主实验 β=1.0 直接预注册、ablation 仅报告不选择；补 Student–Teacher 差异指标 |
| H04 | 高 | `src/sadiff/experiments/m35_runner.py:430-433,476-489`；`scripts/run_m35.py:64`；`m35_aggregation.py:283` | 失败记录不完整：teacher 构建失败只写 logger + 内存 `failed` 列表，**不写 run 目录/run_status/error.log**，且 `run_manifest.json` 每次调用重写会覆盖上一轮失败；`failures.json` 条目无 error 文本；CLI 即使有失败仍 `return 0`（自动化会把部分失败当成功） | 代码行见左；当前 matrices 尚无失败可对照，但路径明确 | teacher 失败也创建 run_dir/status/error.log；manifest 改为带时间戳的历史/追加；failures.json 加 error 摘要；CLI 在 failed>0 时返回非 0（或显式 `--allow-failures`） |
| H05 | 高 | `src/sadiff/evaluation/evaluate_hybrid.py:39,43`；`evaluate_distribution.py:135,138,200,203`；`evaluate_jacobian.py:21,25`；`evaluate_score.py:21,25` | 新的 M3.5 评价 API 默认值不安全：`split="test", allow_test=True`。冻结协议要求"只有最终评价显式传 `allow_test=True`"，默认应拒绝 Test；任何误用/未来调用会静默读 Test（现 runner 显式传参，故当前无泄漏） | 代码行见左；核心 `evaluate.py::evaluate_jacobians` 默认 `allow_test=False`（:124），新 wrapper 反而放宽 | 默认改 `split="val", allow_test=False`；runner 显式 `split="test", allow_test=True`；加测试断言默认拒绝 Test |
| H06 | 高 | `src/sadiff/experiments/m35_runner.py:366-369`；`m35_aggregation.py:84-101`；`m35_analysis.py:313-316` | Q4 的 `H_init_only` 诊断永久丢失：runner 把 `initial_val_dsm` 写进 `efficiency.json::extra`，但 `_run_row` 只抽取 `HEADLINE/EFFICIENCY` 与 `budget`，从不合并 `extra`；analysis 从 row 读 `initial_val_dsm` → 恒 NaN | 三处代码行见左；`_run_row`（:84–101）无 extra 处理 | `_run_row` 暴露 `extra`（至少白名单字段），或把 `initial_val_dsm` 提升到 efficiency 顶层；补断言测试 |
| H07 | 高 | `src/sadiff/experiments/m35_analysis.py:72` | analysis 的 bootstrap CI **跨进程不可复现**：`np.random.default_rng(hash((a,b,metric,family)) % 2**32)` 依赖 Python 字符串 hash 随机化；`analysis.json`/`analysis_tables.md` 的 CI 每次重跑略有不同，边界 verdict 可能翻转（aggregation 用固定 20261130，没这个问题） | 两个独立 Python 进程对同一 tuple 输出 hash：`-5591996562340480280` vs `8205667199130174675`；analysis 无 `PYTHONHASHSEED` 设置（grep 无） | 用 `hashlib.sha256(f"{...}".encode()).digest()` 派生固定 seed，或从 config 读固定 seed；把用到的 rng seed 写进 analysis.json |
| M01 | 中 | `src/sadiff/experiments/m35_runner.py:158-162`；对照 `src/sadiff/experiments/m3.py:314-317` | informative mask 实现口径偏离 M3：M3 在每个 (family, **seed**) 的 Val 上重新计算（`m3.py:314-317`），M3.5 每族只算一次（首个 seed，`_mask_cache`），其余 seed 复用 | 独立重算 seed 0/1 的 mask：gaussian 20/20、mixture 0–14、student_t 0–18 **完全一致**，故当前风险低；但"与 M3 相同代码/配置"不成立，阈值附近 seed 仍可能不同 | 改为按 (family,seed) 计算（512 probe×20 level 成本低）；或若有意冻结 seed-0 mask，在附录写明并记录理由/影响分析 |
| M02 | 中 | `src/sadiff/experiments/m35_analysis.py:136-156,252-261` | Q5 的 BestHybrid 用 **Test macro cross-Pearson 均值**选择，再在同一 Test 上比较 D1 → winner's-curse/选择偏差；附录未定义 BestHybrid 选择规则。且"any family 显著"判定超过 D1，无多重校正，也未落实"重点 mixture" | 代码行见左；`best_overall = best["cross_pearson"]`（:156）来自 per-run test 指标 | 在附录定义 BestHybrid 选择规则（建议 Val 指标冻结，或明确"预注册单一混合方法 vs D1"）；按选择规则重算并报告全部 E/F/G/H vs D1；重复比较加 Holm |
| M03 | 中 | `docs/M35_PROTOCOL_ADDENDUM.md:161-163,169-170,121` | 冻结附录自身不可完全实现：Q2(iii)/Q6 引用 **A1、B0、B1、C1-0、C1-1、C1-2 等未定义方法 ID**（§2 表只有 A/A0/A2/A_wide/B2/B3/G_β/H_*）；"BestHybrid"选择规则未定义；A_wide"匹配 E"与"trainable/total 参数量"歧义（见 B01） | 附录行见左；`m35_configs.py::ALL_METHODS` 无上述 ID | 升 v1.1 修正附录：方法 ID 一一声明、BestHybrid 选择规则、A_wide 匹配对象与口径；受影响 run 说明（Q 判定重算，无需重训） |
| M04 | 中 | `configs/m35.yaml`（无 criteria 块）；对照 `configs/m3_jacobian.yaml::m3.criteria`、`docs/M35_PROTOCOL_ADDENDUM.md:156-171` | M3.5 的预注册阈值（20%、−5%、3×、±5%、最小 n）**未外置进配置**，只存在于附录文字/或根本缺失；M3 的 Q1–Q3 阈值已外置并要求 Test 前 commit，M3.5 无法审计"阈值先冻结" | config 无 criteria 键（全文 57 行）；analysis 硬编码方向/0.05 | 新增 `m35.criteria`（全部阈值+最小 n），在正式分析前 commit；analysis 只从 config 读；记录该 config hash |
| M05 | 中 | `git status`（HEAD=`1331820`）；`src/sadiff/experiments/m35_runner.py:229-235`；对照 `src/sadiff/reproducibility.py:49-66`、`docs/PROTOCOL.md:214-215`、附录 §11（:185-188） | 溯源缺口：`docs/M35_IMPLEMENTATION.md` **未提交**（唯一记录 mdn.py/oracle.py 两处冻结模块设备补丁与实现说明的文档不在 git 中）；run 目录 `git_commit.txt` 只有 commit/branch/dirty，**无 dirty 路径列表**（M3 的 `RunContext` manifest 有 `dirty_paths`）；run 目录无 `manifest.json`/environment；`config.json` 是全族共用 config（无 method id/方法级覆盖，`m35_configs.py::method_config` 从未被 runner 调用），A_wide 宽度、G β 等只在 `efficiency.json::extra` | `git status --porcelain`：`?? phase2/docs/M35_IMPLEMENTATION.md`；`git_commit.txt` 三行；`_record` :229–235 写入内容如左；`method_config` 无调用点 | 提交 M35_IMPLEMENTATION（并补记设备补丁）；`_record` 写 `manifest.json`（含 `git_state` 全字段、environment、method id、方法级 config）；`config.json` 用 `method_config` 生成 |
| M06 | 中 | `src/sadiff/evaluation/evaluate_distribution.py:146-189`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:137` | 附录要求"混合 E 仅报告 Anchor NLL 作诊断"，实现只对 `NoisyMDNScore` 算 NLL；E/F/G/H 等一律 PF-ODE 采样、`nll=NaN`，E 的 Anchor NLL 诊断缺失 | 读 E gaussian s0 `test_metrics.json::distribution`：`kind=pf_ode_sampling, nll=NaN`；代码 `is_analytic = isinstance(model, NoisyMDNScore)`（:146–149） | 对 `HybridAnchorResidual`（`model.anchor`）额外用闭式 mixture NLL 输出 `anchor_nll` 字段（不改变主指标） |
| M07 | 中 | `src/sadiff/evaluation/evaluate_distribution.py:195-266`；对照 `docs/M35_PROTOCOL_ADDENDUM.md:144-146` | 区域指标口径细节偏离/未说明：噪声采样用 `np.random.default_rng(eval_seed+7*target+level)`，与冻结主评价 `fixed_noise` 公式（`evaluate.py:41-44`）不同；low-density 的 10% 分位在每个 target 的 512 条件子样本上算而非固定 Test 分位；只取 `report_levels=[2,9,16]` 且不与 informative mask 相交；inactive target 可能产生 NaN jac_pearson | 代码行见左；Frozen `fixed_noise` 见 `evaluate.py:41-44` | 复用 `fixed_conditions/fixed_noise`；在 Test 上先固定分位阈值（或明确每 target 分位）；与 informative mask 求交；过滤 inactive target 并报告 n |
| M08 | 中 | `src/sadiff/experiments/m35_runner.py:228,249,280-284` | `run_status.json` 的 `started_at` 是 `_record` 开始时间（训练后），`finished_at` 是记录结束；对已完成 run，二者只反映"写记录"耗时（实测 D0 gaussian s0：started/finished 差 ≈0.83s，而 `train_time_sec=5.8s`），不能用于审计训练时长/失败定位 | 读 D0 gaussian s0 `run_status.json` 与 `efficiency.json` 对比 | 训练开始即写 running 状态（已有 :453–456 分支，但 `_record` 又覆盖 started_at）；补 `train_started_at/train_finished_at` |
| M09 | 中 | `tests/test_m35_leakage.py:14-40,49-53`；`tests/test_m35_protocol.py:54-79` | 测试覆盖不足：①泄漏测试只实际训练 `TeacherTrainer`/`DiffusionTrainer`，未覆盖新增 E/F/G/H/A2/B2/B3/H_* trainers（虽均继承 `DiffusionTrainer`、风险低）；②`test_runner_evaluation_is_explicit_about_test` 仅检查 runner 源码含字符串 `allow_test=True`（注释也会通过），属弱测试；③`test_informative_mask_frozen` 只断言 `len==20` 与 `mask[0]==1`；④**无任何** aggregation partial/failed、analysis Q1–Q6 verdict、Holm、A_wide ±5%、resume-stale、β 选择测试 | 测试文件行见左；`pytest` 134 passed 但上述逻辑无覆盖 | 补：partial/failed 矩阵聚合单测、用构造 rows 驱动 Q1–Q6 的边界单测（阈值前/后）、A_wide gap 断言、resume stale 单测、泄漏测试扩展到全部 trainers |
| M10 | 中 | `src/sadiff/experiments/m35_runner.py:358-359` | A_wide 记录键名 `attention_width`（应为 hidden width），且无"±5% pass/fail"与匹配对象字段；`parameter_table` 有但无断言/告警 | 代码行见左；实际未运行无法看落盘，但代码确定 | 改名 `hidden_width`，记录 `match_target/params/gap_pct/within_5pct`，超出即失败 |
| L01 | 低 | `scripts/run_m35.py:36-38`；对照附录 §10（:175-176） | CLI 未提供字面 `--resume`（默认开启，只给 `--no-resume`）；附录写 "`--resume/--force`"。语义存在但 CLI 与文档不完全一致 | 代码行见左 | 增加 `--resume/--no-resume` 互斥（或改附录措辞）；不影响结果 |
| L02 | 低 | `scripts/run_m35.py:49-50`；`m35_configs.py:135-147`；`m35_runner.py:280-284` | smoke 隔离主要靠目录（`artifacts/m35_smoke_runs`、`artifacts/m35_smoke_reports`），config.json 内有 `m35.smoke=true`，但 `run_status.json` 无 smoke 标志；现存 `reports/logs/m35_smoke.log` 不在文档所述 smoke 目录，且 smoke run/report 目录已被清空 —— 事后无法证明 smoke 未进入正式证据（当前 `reports/results/m35` 为空、正式 run 用独立 run_root，实际隔离成立） | 目录检查：`artifacts/m35_smoke_runs/m35_smoke_reports` 均不存在；`reports/logs/m35_smoke.log` 存在；`reports/results/m35` 空 | `run_status.json`/checkpoint 写 `smoke` 标志；smoke 日志写入 smoke 目录；正式 run 启动时断言 run_root 不含 smoke 且 results_root 为空/一致 |
| L03 | 低 | `src/sadiff/experiments/m35_runner.py:200-209,241-253,302-315`；对照附录 §4（:110-112） | Test 评价由 `_record` 在每个 run 训练后立即执行，且 **D0 teacher 的 Test 指标在其他融合方法训练前就开始写盘**（交错执行），与文档"Test 由独立最终评价阶段读取"的表述不符；代码上无回读路径（`_read_test_metrics` 只用于日志），未发现实际泄漏 | 代码行见左；`_evaluate` 显式 `split="test", allow_test=True` | 若坚持"独立评价阶段"措辞：新增 `--stage evaluate`（只读 checkpoint 评价 Test）或把 Test 评价从 `_record` 拆出；否则修正文档措辞并说明"每 run 训练后独立评价、不回流" |
| L04 | 低 | `src/sadiff/experiments/m35_analysis.py:302-310,244`；对照附录 §9 Q4（:166-167） | Q4 收敛判定只在 gaussian 上取中位数符号（无检验、无跨族一致性），"仅早期收敛更快"的操作化不充分 | 代码行见左 | 按预注册用（建议）三族 paired CI 或与最终差异联合规则，并写进附录 |
| L05 | 低 | `src/sadiff/experiments/m35_analysis.py:319-340` | 情形标签字母（"A:/B:/C:/D:/E:/F:"）与任务书 §14 情形标签、方法 ID（A/B/C/D0/D1/E/F/G/H）混用，易误读；Q1/Q2 的标签字母与方法 ID 冲突 | 代码行见左 | 用任务书情形编号 + 明确映射表；或在报告中同时列"方法 ID"与"情形标签" |

## 3. 按任务 7 项检查的独立结论

1. **数据隔离：PASS（有 1 个 high 级默认值隐患 H05、1 个 low 级阶段措辞 L03）**
   - 仅 `m35_runner.py:200-209` 一处 `split="test"` + `allow_test=True`（grep 全 `src/` 确认）；`evaluate.py::evaluate_jacobians`（:132–133）与 `SplitData` 采样器（`splits.py:59-66`）默认拒绝 Test；Test 只在 `_record` 评价阶段被采样。
   - 无 Test 参与选择：teacher 只在 `teacher.py:78-86`（Val batches）上选 checkpoint；`DiffusionTrainer._make_val_batches`（:128-140）同样 Val；`joint_finetune` 用 `helper.val_batches`（`train_anchor_residual.py:94-130`）；全部 M3.5 trainer 继承 `DiffusionTrainer` 且不重写采样路径。
   - Oracle 仅用于：B 臂 `OracleJacobianTarget(oracle)`（`m35_runner.py:321`，全 runner 恰 1 次）、informative mask（`evaluate.py:55-93`，split="val"）、Test 评价真值、区域分析定义（附录 §7.5 允许）；无 Non-Oracle 目标/初始化/选择使用 Oracle。
   - teacher 在 Train 上拟合（`teacher.py:88-92`），checkpoint 在 Val 选择（:159–180）；Test Guard 测试非空洞（实际训练并 monkeypatch `sample_batch/sample_conditions`，见 `test_m35_leakage.py:14-40`）。
2. **评价一致性：PASS（口径层面）；区域指标细节留 M07**
   - `evaluation/evaluate.py` 与 `metrics.py` **未被 M3.5 提交修改**（`git diff HEAD^ HEAD --name-status` 不含它们）；所有方法统一 `evaluate_model → evaluate_jacobians`（`evaluate_hybrid.py:33-69`），A/B/C/E/F/G/H 等均为 `ScoreModel` 适配，Jacobian 定义 `∂s/∂c` 由 `base.py:46-53` 唯一实现；`test_jacobian_consistency.py` 对 diffusion/MDN/hybrid/conditioned/encoder-init 5 类模型做有限差分校验并通过。
   - informative mask/active target/bands/aggregation 均为冻结 M3 代码；mask 值独立复算与 M3 记录一致（seeds 0/1 完全相同，见 M01）；分布/区域指标为新增且附录预注册（分析型 MDN 闭式 NLL/CRPS/PIT；Score 类 PF-ODE CRPS/PICP，无 PF-NLL）；同一 (c,ε,u) 固定输入对所有方法共享（`evaluate.py:31-44,155-175`）。
   - 无方法特定指标定义；D0/D1/A0 与其它方法的区别仅是模型类型决定的合法估计器（附录 §7.1）。
3. **公平/预算：部分 PASS，有 high 项 H02 + 阻断 B01**：主对比同为 3000 diffusion 更新/512 batch（A/B/C/E/F/G/H，`configs/base.yaml:61-80` + `m35.yaml`）；D0/D1 为冻结的 2000 步 MDN；A2=500、B2=3000 已在附录 §5 标注为消融（`M35_IMPLEMENTATION.md:160-170` 亦披露）。但 A_wide 控制失效（B01）、MDN 训练成本未计入（H02）。
4. **Runner 正确性：部分 PASS**：resume/force 语义存在、失败 catch 写入 error.log/status（:476-485）、smoke 独立目录、每 run 目录文件齐全（`config.json/config_sha256/git_commit/seed/run_status/checkpoint/train_log/val_metrics/test_metrics/efficiency`，实测 D0/A/F/E）；checkpoint 全部 Val-only 选择。但 H01（stale）、H04（teacher 失败不落盘/manifest 覆盖/CLI exit 0）、H02（预算记录错）需修。
5. **统计：部分 PASS**：sign-flip 实现经独立暴力枚举验证正确（n=4：0.375 完全一致；全零→1.0；n=1→1.0）；Holm 实现正确（0.001/0.02/0.5 → 0.003/0.04/0.5）；bootstrap 固定 rng 时确定。失败 seed 不删除（failures.json/per_run 全量）。但 B05（无 Holm/最小 n）、B06（聚合崩溃）、H07（analysis CI 不可复现）、M02（BestHybrid 选 Test）需修。
6. **可复现性：部分 PASS**：CLI 支持 method/dgp/seeds/stage/smoke/resume（`run_m35.py`；resume 见 L01）；`reaggregate_m35.py`/`analyze_m35.py` 存在；config hash 实测与记录一致（独立重算 gaussian family hash `0e40d9b5f6e...` == `artifacts/m35_runs/D0/gaussian/s0/config_sha256.txt`）；git commit 记录；M0–M3 证据未动（`git diff HEAD^ HEAD -- reports artifacts reviews` 无变化；工作区无 tracked 修改；`docs/PROTOCOL.md` 未变）。但 H01/M05/H07 影响"可复现"口径。
7. **测试：134 passed（11.03s）**，命令 `$env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider`。泄漏测试**非空洞**（真实训练 + 采样器 patch 断言 train/val 被用且 test 未用；guard 测试断言 PermissionError），但覆盖不完整（M09）。

## 4. 其余已独立验证的事实（摘要）

- `pytest`：`134 passed in 11.03s`，0 failed。
- Git：`git log` HEAD=`1331820`"M3.5: ..." → 父 `125415d`"M3 sign-off"；M0–M3 历史完整；HEAD 提交中 `reports/ artifacts/ reviews/` 无文件变更（仅新增 `docs/M35_MATH.md`、`docs/M35_PROTOCOL_ADDENDUM.md`）；工作区 tracked 文件干净，仅 `?? docs/M35_IMPLEMENTATION.md`、`?? reports/logs/m35.log`、`?? reports/logs/m35_smoke.log`。
- 冻结模块改动仅设备兼容：`models/mdn.py:34`（`_col` 显式 `.to(device,dtype)`）、`data/oracle.py:103-104,132`（`y.to(device,dtype)`），同设备/同 dtype 时为 no-op；`trainers/diffusion.py` 新增参数默认 `None/0`，M0–M3 路径行为不变（diff 已逐行核对）。
- 正式 run 状态（只读，复核时 12:40）：main stage 进行中；gaussian seeds 0–7 的 9 个主方法多数 completed、无 `error.log`、无 failed；`reports/results/m35` 为空（run_manifest 尚未写）。据此无法也无需复核正式 Test 数值。
- A_wide 参数独立复算：F trainable=23737，E=A=20921；宽度表 64/96/128/160/... → 6521/12697/**20921**/31193/43513/...；最近宽度 128，gap=−11.86%。
- 聚合 dry-run（`aggregate(cfg, write=False)`，不写正式结果）在未完成矩阵抛 `TypeError` @ `m35_aggregation.py:255`（见 B06）。

## 5. 建议修复顺序（在正式消融/正式判定前）

1. **B06** 聚合器 partial/failed 修复 + 单测（先行，保证正式矩阵跑完前可随时重聚合）；
2. **B01** A_wide 匹配规则/网格与断言（ablation stage 尚未运行，可直接改）；
3. **B02/B03/B04 + M02/M04** 按附录逐字重写 Q1–Q3 与 Q5 判定、阈值外置 `m35.criteria`、BestHybrid 选择规则（不需要重跑主实验；用已落盘指标重算）；
4. **B05** Holm + 最小 n 纳入 verdict 与报告；
5. **H01/M05** resume 校验 + manifest/checkpoint provenance（正式证据完整性）；
6. **H02/H03/H06/H07/M06/M09** 效率与诊断记录、β/Q3 差异、analysis 确定性、测试补齐；
7. **H04/H05/M03/M07/L01–L05** 失败记录、API 默认值、附录 version bump 与文档小项。

## 6. 本次复核限制

- 未读取/未使用正式 M3.5 Test 指标数值作为结论依据；正式矩阵未完成，`aggregated.json/analysis.json/paired_tests.json` 尚不存在，故未端到端运行 `reaggregate_m35.py/analyze_m35.py`（避免在正式结果目录写入）；改用 `aggregate(..., write=False)` 验证聚合器行为。
- 未重训任何模型、未运行消融；A_wide 参数匹配结论来自独立构造模型计数（CPU），与代码路径一致。
- 仅在 `reviews/M35_protocol_review.md` 写入本文件；未改动任何源码/配置/测试/已有实验记录。

---

# Re-review (v1.1, commit `e7e069d`)

**方式**：只读复核修复 commit `e7e069d`（父 `1331820`）；未修改源码/配置/测试，仅追加本节。正式矩阵已从干净状态重跑（复核时仅 D0/A gaussian s0 完成、B running；`reports/results/m35/` 为空）。未使用任何正式 Test 指标数值。

## 6.1 结论

**PASS-WITH-MINOR（6 个阻断项全部 RESOLVED）**

`pytest`：**146 passed in 13.87s**（0 failed）。5 个指定回归测试单独通过（1.30s）。保留的 minor 项中，**H01 的 stale 校验只做了一半**（见 R01）与**分析脚本可在矩阵未完成时写出正式 analysis.json**（R05）建议在最终 sign-off 前修；其余为记录/文档/默认值小项，不影响当前正式重跑。

## 6.2 阻断项闭环（逐项证据）

| ID | 状态 | 验证证据 |
|---|---|---|
| B01 A_wide | **RESOLVED** | `m35_registry.py:42-48` 细网格（64…152/160…320）+ 小目标低宽度网格；`m35_runner.py:418-438` 计算 `gap` 并在 `gap > 0.05` 时直接 `RuntimeError`（硬校验，:423-427）。生产配置（configs/m35.yaml）独立复算：F trainable=23737，选中 **width=136, params=23297, gap=−1.85%**（≤5%，且≠A 的 128）；宽度 140 实为 +3.35%。`test_m35_protocol.py::test_parameter_matched_control` 通过（断言 gap≤5% 且 width≠128）。⚠ 与 lead 描述的"width=140/gap≈1.4%"不一致，实际为 136/−1.85%（不影响合规性，请以实测为准）；`configs/m35.yaml` 的 `wide.tolerance: 0.05` **未被代码读取**（runner 用常量 `PARAM_MATCH_TOLERANCE`），见 R08。 |
| B02 Q1 门槛 | **RESOLVED** | `m35_analysis.py:217-247`：`_holm_block` 后 `beat_a/beat_c`；`mixture_gain=(A_nrmse−E_nrmse)/A_nrmse` 与 `q1_mixture_nrmse_improvement=0.20` 比较；`crps_ok=(E−A crps 的 ci_low)/A_crps > −0.05`；`cost_ratio=_cost_ratio(E)`（`total_train_time_sec`，含 teacher 时间）≤3.0；五项全满足才 `supported_anchor`。阈值来自 `configs/m35.yaml::m35.stats.criteria`（`_criteria`，:68-71）。 |
| B03 Q2 门槛 | **RESOLVED** | `m35_analysis.py:265-284`：`features_required` = F 显著>B3 且 B3 相对 A 不显著提升（与 v1.1 附录 §9 Q2(iii) 一致）；`capacity_controlled` 由 A_wide vs A 显著性取反，且**已进入 verdict**（:281）；A_wide 缺失时标 `pending` 而非 supported（:278-280）。 |
| B04 Q3 规则 | **RESOLVED** | `m35_analysis.py:298-311`：`better_a` = G 显著改善 score_rmse 或 cross-Pearson；`better_d1` = G 显著优于 D1；只有 `better_a and better_d1` 才 `supported_distillation`，否则 `efficiency_or_fit_gain_only`（G≈D1 或更差 → 效率/拟合标签）。Student–Teacher 诊断已实现：`evaluate_hybrid.py:33-82` 新增 `score_gap()`，runner 仅对 G 传 `reference_score_model=NoisyMDNScore(teacher)`（`m35_runner.py:409-413`），经 `test_metrics.score_gap` → aggregation `score_gap_rmse/nrmse` → analysis Q3 报告（:304-305）。 |
| B05 Holm/min_n | **RESOLVED** | `m35_analysis.py:74-94`：`_holm_block` 对每个 Q 比较块做 Holm，`_sig` 要求 `p_holm<alpha`、`n≥min_n(=8)`、CI 方向一致；`configs/m35.yaml:41-53` 显式 `stats.alpha/min_n/criteria`。`test_analysis_gate_uses_holm_and_min_n` 通过。`_convergence` 也改为 `hashlib` 固定种子（:137）。 |
| B06 聚合崩溃 | **RESOLVED** | 只读复现：正式矩阵仅有 2 个 completed run 时 `aggregate(cfg, write=False)` 正常返回 `rows=570, failures=568`（无异常）。`m35_aggregation.py:203-238` 统一 `_completed()` 过滤 + `_finite()` 检查 None/NaN；`failures` 全量入表（:343）；teacher 时间按 (family,seed) 从 D0 合并（:258-269）；bootstrap 改用 `stable_seed`（sha256，:68-71,233）→ 跨进程可复现。 |
| H01 provenance/resume | **部分 RESOLVED（保留 R01）** | checkpoint 已含 `config_sha256/git_commit/git_dirty`（实测 D0/A gaussian s0 checkpoint keys；`m35_runner.py:182-188,305-308`）；`run_status` 含 config_sha/git；`run_manifest(.smoke)` 含 config sha/git（:580）；A2/B2 已用 `copy.deepcopy(teacher)`（:403,456）并有回归测试。**但 `_is_done`（:148-162）只比较 checkpoint 内的 hash 与 status 内的 hash，二者都是当次运行写入，配置改变后仍相等 → 不会识别"当前配置已变"的 stale run；git commit 也未与当前 HEAD 比较**。当前重跑用已提交 config（`e7e069d`），无实际污染；但"resume 不得静默复用 stale run"的保证仍不完整。 |

## 6.3 其余修复抽查（RESOLVED/部分）

- **H02 效率记录**：D0 新记录 `budget.updates=2000`（teacher steps）、`teacher_train_time_sec/total_train_time_sec` 已写入（实测 D0 gaussian s0）；A 记录 `updates=3000`；A2 用 `joint_finetune_steps`、H_init_only=0（`m35_runner.py:241-272`）；aggregation 合并 D0 teacher 时间（:258-269）。残余 minor：D0/A0 `params_trainable=0`（冻结部署语义，见 R10）。
- **H03 β**：v1.1 附录 §12 变更记录明确"β 固定 1.0、不做 Val 选择；G_β 仅敏感性消融"（`configs/m35.yaml:22-25` + 附录 v1.1 item 3）——按变更控制升版解决；Student–Teacher gap 已实现（见 B04）。
- **H04 失败记录**：teacher 失败现在写 `error.log`+`run_status.json`（`m35_runner.py:505-516`）；CLI 有失败时 `return 1`（`scripts/run_m35.py` diff）；manifest 区分 `run_manifest_smoke.json`；`git show` 见 :61-66。
- **H05 API 默认值**：`evaluate_hybrid.py:91,95`、`evaluate_jacobian.py:21,25`、`evaluate_score.py:21,25` 已改为 `split="val", allow_test=False`——**但 `evaluate_distribution.py:135,138,222,225` 的 `distribution_metrics/region_metrics` 仍默认 `split="test", allow_test=True`**（R02）。
- **H06 init-only 诊断**：`EXTRA_KEYS` 增加 `initial_val_dsm` 等（`m35_aggregation.py:43-47,129-132`），analysis Q4 读取（`m35_analysis.py:329`）。
- **H07 analysis 确定性**：`_compare` 由 aggregation 统一实现并使用 `stable_seed`；`_convergence` 用 hashlib（R01 之外已消除 Python hash 随机化）。
- **M35-M1 共享 teacher 污染（math review 追加）**：A2（:456）、B2（:403）deepcopy；E/F/G/H 只读 teacher 或复制权重；回归测试 `test_joint_finetune_uses_private_anchor_copy`、`test_teacher_is_copied_before_mutating_ablations` 通过（后者是 grep 式源码检查，见 R09）。
- **数据隔离再验证**：mask 改为**每 (family, seed)** 计算（`m35_runner.py:175-178`，与 M3 `m3.py:314-317` 一致）；新增 `test_new_m35_trainers_never_sample_test` 覆盖 E/F/G/H/A2/B2/B3/H_* 训练路径（通过）；smoke 独立目录 `artifacts/m35_smoke_runs`、`artifacts/m35_smoke_reports`（config 内 `m35.smoke=true`；正式 `artifacts/m35_runs` 与 `reports/results/m35` 干净）。M0–M3 冻结代码（`evaluate.py`、`splits.py`、`trainers/*.py`）未被 v1.1 修改（`git show --stat e7e069d` 不含这些文件）。
- **分布指标公平性（额外修复）**：`evaluate_distribution.py:140-210` 改为 **所有 arm 共用同一 PF-ODE 采样 CRPS/PICP 估计器**（解析 MDN 额外保留 `crps_closed/picp90_closed/nll/pit_ks` 诊断），消除 MDN 闭式 vs 采样的口径混杂。

## 6.4 仍需处理（minor，不影响当前重跑）

| ID | 严重度 | 位置 | 问题/证据 | 建议 |
|---|---|---|---|---|
| R01 | 中 | `m35_runner.py:148-162` | `_is_done` 比较 checkpoint-vs-status hash（均为当次写入），**未与当前 `_config_hash(family_cfg)` 比较**，也未比较 git commit；配置变更后重复命令仍会静默 skip stale run（无语义测试覆盖）。H01 的"config-hash mismatch"声明仅部分成立 | `_is_done(..., expected_sha)` 传入当前 hash 比较；比较 git commit；不一致时 `failed/skipped_stale` 并默认重跑；补单测 |
| R02 | 中 | `evaluate_distribution.py:135,138,222,225` | `distribution_metrics`/`region_metrics` 仍默认 `split="test", allow_test=True`（其它 wrapper 已安全）；runner 显式传参时无泄漏，但违反"只有最终评价显式 allow_test"的纪律 | 默认改 `split="val", allow_test=False`，runner 显式传；测试断言默认拒绝 Test |
| R03 | 中 | `m35_aggregation.py:91-92` | detection 指标映射错误：`test_metrics.jacobian.detection` 的键是 `auroc/auprc`（`metrics.py::auroc_auprc`），而 HEADLINE 用 `detection_auroc/detection_auprc` 且 `key in jac["detection"]` 永不命中 → `per_run.csv/aggregated.json` 缺 dependency AUROC/AUPRC（附录 §7.3 要求报告，虽为次要指标） | 显式映射 `detection_auroc→detection.auroc`、`detection_auprc→detection.auprc` |
| R04 | 中 | `m35_analysis.py:183-201` | Q5 的 BestHybrid 仍由 **Test macro cross-Pearson 均值**选出，附录 v1.1 未定义选择规则（M02 原始问题保留）；后续在同一 Test 上比较 D1 有 selection bias | 在附录预注册 BestHybrid 选择规则（固定方法或 Val 指标），或明确报告为 post-hoc 并只作描述、不据此宣称超过 D1 |
| R05 | 中 | `scripts/reaggregate_m35.py` / `m35_analysis.py` | 无"矩阵完成度"门槛：聚合 dry-run 在仅 2/570 completed 时也返回 570 rows/568 failures；若此刻运行 `reaggregate_m35.py` 会写入部分矩阵的 `analysis.json/analysis_tables.md`（Q 判定虽受 min_n≥8 抑制，但可被误当正式证据） | analysis 前断言每个 (method,family) 完成数或全部预期 run 状态，否则拒绝写正式输出（或写带 `matrix_incomplete=true` 的隔离文件）；记录 matrix completion hash |
| R06 | 低 | `m35_runner.py:298-301` | run 目录 `git_commit.txt` 仍只有 commit/branch/dirty，**无 dirty 路径列表**；checkpoint 有 `git_dirty` 但无路径（M0–M3 §5 要求），M05 仅部分解决 | 写 `manifest.json`（`git_state` 全字段含 dirty_paths、environment） |
| R07 | 低 | `scripts/run_m35.py:36-38` | 仍无字面 `--resume`（默认开、提供 `--no-resume`），附录 v1.1 §10 仍写 `--resume/--force`（L01 保留） | 增 `--resume/--no-resume` 互斥或改附录措辞 |
| R08 | 低 | `configs/m35.yaml:31` + `m35_runner.py:74,437` | `m35.wide.tolerance: 0.05` 未被读取（runner 硬编码常量），配置与代码可能漂移；A_wide extra 键名仍为 `attention_width`（应为 hidden_width） | 从 config 读 tolerance；改键名 |
| R09 | 低 | `tests/test_m35_leakage.py:104-111`、`test_anchor_residual.py:137` | `test_teacher_is_copied_before_mutating_ablations` / `test_runner_copies_teacher_for_mutating_ablations` 为**源码字符串 grep**（`copy.deepcopy(teacher)` 计数），不会发现 runner 实际把共享 teacher 传入 A2/B2 的回归（代码当前正确，仅测试偏弱） | 用 `m35_runner._execute` 或构造 runner 的集成测试断言 D0 teacher state 在 A2/B2 后不变 |
| R10 | 低 | `efficiency.json`（D0/A0） | `params_trainable=0`（`NoisyMDNScore.freeze` 的部署语义），与"训练时 19468 可训练参数"不同；Q6 效率表可能误读 | 在 efficiency 中额外记录 `params_trainable_at_train` |
| R11 | 低 | `evaluate_distribution.py:266` | 区域指标噪声仍用自有 `default_rng(eval_seed+7*target+level)`，与冻结 `fixed_noise` 公式不同（M07 残余；仅分析用、同模型间公平） | 复用 `fixed_noise` |

## 6.5 更正与确认

- **A_wide 实测**：生产配置实际选中 `width=136, params=23297, gap=−1.85%`（不是消息中的 width=140/gap≈1.4%；140 对应 +3.35%）。仍满足附录 ±5% 与"≠A"要求，`test_parameter_matched_control` 通过。
- `pytest` 总数与消息一致：**146 passed**（13.87s）。
- v1.1 commit 未修改 M0–M3 冻结协议/评价代码与历史结果；`git status` 仅 `?? phase2/reports/logs/m35.log`（正式重跑日志，artifacts 已 gitignore）。
- 正式重跑从干净状态开始：`artifacts/m35_runs` 仅新 run（D0/A completed，B running），smoke 完全隔离在 `artifacts/m35_smoke_*`，`reports/results/m35/` 为空；未发现修复前的正式 Test 证据残留。

**最终 verdict：PASS-WITH-MINOR**（6 个阻断项全部闭环；R01/R05 建议在最终 sign-off 前处理，其余 minor 可随报告修订）。

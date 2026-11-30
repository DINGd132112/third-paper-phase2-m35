# M3.5 数学与实现独立评审（MDN-Diffusion 融合）

**评审人**：reviewer-m35-math（独立评审） · **日期**：2026-11-30 · **对象**：M3.5 当前工作区（`src/sadiff/`、`configs/m35.yaml`、`tests/`；主矩阵 6/10 seeds 已落盘，消融尚未运行）
**范围**：按 Lead 要求只做数学与实现审查：noisy MDN score（密度/score/Jacobian）、E/F/G/H 四方法、评价口径与分布指标、测试套件。**未改任何 src/config/tests**；仅新增 `artifacts/m35_review_checks.py`、`artifacts/m35_review_checks.json` 与本文件。
**冻结依据**：`docs/M35_PROTOCOL_ADDENDUM.md`（v1.0）、`docs/M35_MATH.md`、`docs/M35_IMPLEMENTATION.md`、M0–M3 `docs/MATH.md`/`PROTOCOL.md` 与 `models/mdn.py`、`data/conditionals.py`、`evaluation/evaluate.py`。

## 结论

> ### **BLOCKING（仅针对尚未运行的消融/对照阶段；E/F/G/H 数学本身 PASS）**
>
> - **数学部分全部通过**：noisy MDN 的密度/score/Jacobian 与独立数值分析一致（误差 1e-16/1e-11/1e-10）；E 的残差目标在条件期望意义下**无偏**（9 个 (σ,u) 点最大误差 6.7e-16）；E 的 hybrid Jacobian 严格等于两分支之和；F 的链式 Jacobian `J=-(1/σ)(∂ε/∂c+∂ε/∂φ·∂φ/∂c)` 逐项验证（误差 6.9e-18），B3 无原始 c 时只剩 φ 链、且 c 梯度经 φ 正常回传（无隐藏 detach）；G 的 teacher 与 student 严格同 `(u,c,σ)`、stop-grad 生效；H 只迁移 `trunk[0]/trunk[2]`（4 个张量、17,920 参数、ratio 0.3283），混合头不复制，H_frozen 编码器确实冻结；CRPS 闭式与独立数值积分一致（5.6e-17），PF-ODE 公式在 100 步下对精确 score 的 CRPS 偏差 ≈0.04%；134 个测试全部通过；M3 评价口径（固定输入/mask/active-target/band）对各类模型一致。
> - **但两处实现/控制问题会在下一步直接污染消融与 Q2/Q6 证据，必须在 `--stage ablations` 前修复**：
>   1. **M35-M1（BLOCKING）**：runner 在同一 `(family, seed)` 内**共享同一个 D0 teacher 对象**；A2 的 `unfreeze_anchor` 与 B2 的 `unfreeze_mdn` 会**原地改写**该对象，导致 B2 的初始化、B3/G_β/H_init_only/H_frozen 的 teacher 已不是冻结的 D0 teacher（违反协议 §2"同一个 D0 Teacher"）。主矩阵顺序 D0,A,B,C,D1,E,F,G,H 不含 A2/B2，故**已落盘的主矩阵不受影响**；消融尚未运行，属可修问题。
>   2. **M35-M2（BLOCKING for Q2(iv)）**：A_wide 参数匹配以 F 可训练参数（23,737）为目标、宽度网格 [64,96,128,160,…] 只能选 128（20,921，−11.9%，超出协议 ±5%），而 128 宽标准扩散**恰与 A 完全相同**（20,921），即 A_wide≡A，容量对照退化为空对照。
> - 其余 8 项为 MEDIUM/LOW（CRPS 采样估计偏差、PICP@90 采样分位数偏差、β 选择准则未实现、Q1/Q2/Q3 判定门与协议不一致、mask 缓存粒度、文档数值不一致、E Anchor-NLL 诊断缺失、关键测试缺失等），不阻塞数学正确性，但应在正式消融/报告前处理。

## 1. 逐项核验结论（Lead 指定的 7 项）

| # | 检查项 | 结果 | 关键证据 |
|---|---|---|---|
| 1 | Noisy MDN score：VP 卷积闭式、score、`V=α²ς²+σ²`、`s=-ε/σ` 符号 | **PASS** | 密度 vs 直接卷积 `quad`：max rel err **3.3e-16**；闭式密度 vs 同一 quad：**3.3e-16**；`noisy_mdn_score` vs `d/du log p_quad`：**2.7e-11**；Jacobian vs 中心差分：**1.5e-10**（float64，σ∈{0.2,0.6,0.95}）。数学与 `data/conditionals.py::noised_score`（mixture 分支）形式完全一致：`Σ_k ω_k(-d_k/V_k)`、`ω=softmax(logπ_k - d²/(2V)-½logV)`，无符号错误。 |
| 2 | E：`s=s_MDN,σ+r`，`r*=-ε/σ-s_MDN,σ`，MSE 无偏，hybrid Jacobian=分支和（含 MDN 输入梯度） | **PASS** | 条件期望数值验证：对 Gaussian 条件分布，用后验 `ε` 求积算 `E[r*|u,c]`，与 `s_true-s_anchor` 比较，9 个 (σ,u) 点 max err **6.7e-16**（无偏性成立，且不依赖权重形式）；`J_hybrid-(J_anchor+J_res)`=**0.0**；残差全零时 hybrid=anchor（**0.0**）；`r*=target` 时 L_res=**0.0**。`base.py::ScoreModel.score_and_jacobian` 对 c 建图后 autodiff，anchor 冻结参数但**未 detach 输入**，J 包含 MDN 对 c 的输入梯度。 |
| 3 | F：φ(c) 对 c 可微、MDN 冻结、链式 `J=-(1/σ)(dε/dc+dε/dφ·dφ/dc)`、B3 去原始 c、无隐藏 detach | **PASS** | 独立三分解验证（`artifacts/m35_review_checks.py` §3）：全模型 `J_total` vs `J_chain` max err **6.9e-18**；原始 c 项 9.7e-3、φ 链项 1.6e-3 均非零；B3（`use_original_condition=False`）`J_total` vs φ 链项 **8.7e-19**、原始项恒 0、φ 链项 1.1e-3；B3 下 `∂s/∂c` 经 φ 回传非零（8.5e-3），MDN 参数全部 `requires_grad=False`。特征 22 维、π 归一、熵/标准差/距离/极差均有限。 |
| 4 | G：teacher/student 同 `(u,c,σ)`、teacher stop-grad、`L_DSM+βL_distill`、teacher 无 test/oracle 泄漏 | **PASS（G 本身）** | 在 `_loss_parts` 上打桩记录 teacher 收到 `(u,c,σ)`，与 student batch 逐元素 diff=**0.0**；teacher 目标与 `noisy_mdn_score` 一致（0.0）；单步优化后 teacher 参数 **0 变化**、梯度 max=**0**；teacher=D0 由 `TeacherTrainer` 仅在 Train 拟合、Val 选择（`trainers/teacher.py` 只 `sample_batch("train"/"val")`），Oracle 不参与 teacher。**注意**：该结论对主矩阵 G 成立；消融阶段的 G_β 因 M35-M1 使用被 A2/B2 改写过的 teacher，不成立。 |
| 5 | H：仅迁移兼容形状（MDN trunk 前两层）、混合头不复制、报告计数正确、frozen 变体真冻结 | **PASS** | 真实配置：迁移 4 个张量、`num_transferred=17,920`=Σ(trunk[0]+trunk[2] 的 weight/bias)，`num_total=54,585`，ratio=**0.3282953**，三项互相一致；非编码器参数（sigma_proj/trunk/head/node）迁移前后完全不变；H_frozen 的 `cond_encoder` 参数**不在 optimizer** 中且 `fit()` 后逐位不变；`transfer_mdn_encoder` 对形状不兼容直接 `ValueError`。 |
| 6 | 评价一致性：全模型同 score/Jacobian 定义与冻结 M3 评价；CRPS 闭式正确；PF-ODE 公式且仅用于分布指标；区域定义 | **PASS（核心），2 处偏差见 M35-M7/M35-M4** | 所有模型经 `ScoreModelProvider`→M3 `evaluate_jacobians`：hybrid 与 NoisyMDN 的 `levels/informative_levels/per_level.n_active_targets/per_band` **逐项相同**；固定 eval 输入（`fixed_conditions` seed=777）、band∩informative、cross/full 口径未改。CRPS 闭式 vs CRPS 定义数值积分（`∫(F(x)-1{x≥y})²dx`）：**5.6e-17**。PF-ODE `dy/dσ=-σ/α²(y+s)` 与实现一致；用"自身精确 score 的 MDN"做闭环检验，100 步时采样 CRPS 0.54446 vs 闭式 0.54466（偏差 0.04%），25 步偏差 13%（说明 100 步可用，但不宜更少）；PF 采样只出现在 `distribution_metrics`（非解析臂 nll=NaN，未实现 PF-NLL）。区域 `Peak |π−0.5|>0.35`、`Interpeak |π−0.5|≤0.10`、`Low-density logp<Test 10% 分位` 与协议 §7.5 一致。 |
| 7 | 测试套件 | **PASS（134 passed, 12.26s）+ 缺关键测试** | `cd phase2; $env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider` → **134 passed**。独立性评估与缺失清单见 §3。 |

## 2. Findings

| ID | 严重度 | 位置 | 问题 | 证据 | 推荐修复 |
|---|---|---|---|---|---|
| **M35-M1** | **BLOCKING（消融阶段）** | `src/sadiff/experiments/m35_runner.py:425-434,458-460,379-381`；`src/sadiff/trainers/train_anchor_residual.py:90`；`src/sadiff/trainers/train_conditioned_diffusion.py:43-47` | **同一 `(family,seed)` 内所有方法共享同一个 D0 MDN teacher 对象。** A2 分支 `HybridAnchorResidual(anchor=teacher,…)` 后 `joint_finetune` 调 `unfreeze_anchor()`；B2 分支 `ConditionedDiffusionTrainer(end_to_end=True)` 调 `unfreeze_mdn()` 并把 MDN 参数加入优化器——两者都**原地更新共享 teacher**。后果：(i) B2 的 MDN 初始化不是 D0 而是 A2 微调后的 MDN（协议 §2 表/§5 要求 B2 用 D0 权重初始化）；(ii) 其后的 B3、G_beta_0.1、G_beta_10、H_init_only、H_frozen 使用的 teacher 已被 A2+B2 改写，违反协议 §2"所有需要 Teacher 的方法使用同一个 D0 Teacher"，直接污染 Q6 归因与 G_β/B3/H 的解释。主矩阵不含 A2/B2 且不改写 teacher，故已落盘主矩阵不受影响；消融尚未运行，属"运行前必修"。 | 复现（CPU，tiny cfg）：`joint_finetune(steps=3)` 后共享 teacher 的 **10 个张量全部改变**；`ConditionedDiffusionTrainer(end_to_end=True)` 单步更新后共享 teacher **10 个张量全部改变**；A2 50 步 + B2 50 步后 teacher score 相对 RMS 变化 0.63%（max 0.0137），满预算（500/3000 步）更大。另：正式产物中 `E/gaussian/s0` checkpoint 的 `anchor.*` 与 `D0/gaussian/s0` teacher 逐位相等（True），证明 `HybridAnchorResidual` 包装的正是共享对象。 | A2/B2 构造前从 D0 checkpoint 深拷贝/重载 teacher（`copy.deepcopy(teacher)` 或 `MDN.from_config + load_state_dict(D0 state)`），把副本传给 `HybridAnchorResidual`/`ConditionedDiffusionTrainer`；或每个方法执行前 `_ensure_teacher` 重载。加回归测试：A2/B2 `_execute` 前后 D0 teacher `state_dict` 不变（可直接 monkeypatch `M35Runner` 或断言 tensor 全等）。 |
| **M35-M2** | **BLOCKING for Q2(iv)（对照退化）** | `src/sadiff/experiments/m35_registry.py:30-58,61-64`；`src/sadiff/experiments/m35_runner.py:346-359`；`configs/m35.yaml:29`；协议 §5（`M35_PROTOCOL_ADDENDUM.md:121`） | **A_wide 退化为 A 的重复 run，容量对照失效。** 代码以 **F 的可训练参数 23,737** 为目标；宽度网格 [64,96,128,160,192,224,256,320] 下标准扩散参数为 `w²+33w+313`，最近的是 w=128 = **20,921（gap −11.9%）**，而 w=160=31,193（+31.4%）。w=128 标准扩散的参数/结构**与 A 完全一致（20,921）**，同 seed 下 A_wide 与 A 实际为同一模型 → Q2(iv)"A_wide 无同样增益 ⇒ 排除容量效应"变成空对照；同时违反协议 §5"按 E 参数量匹配（±5%）"（E 总参数 40,389 / 可训练 20,921，两种解释下当前选择都不满足）。 | 真实配置计算：F trainable=23,737；E total=40,389；E trainable=20,921；A=A_wide(width128)=20,921；gap=−11.86%。 | 明确"匹配 E 的总参数（40,389，含冻结 MDN）"并细化网格（128–200、步长 4/8；如 w=140 → 24,533 才接近 F 的 23,737、w=184–185 才接近 E 总参数）；在预计算阶段强制 ≤5% 并记录；加测试断言 `chosen_width != A 的 128`。 |
| **M35-M3** | MEDIUM | `src/sadiff/evaluation/evaluate_distribution.py:115-124`；`docs/M35_MATH.md:170-171`；`configs/m35.yaml:32` | **采样 CRPS 估计量有 O(1/m) 系统偏差。** 估计式用 `1/(2m²)Σ_{i,j}|x_i-x_j|`（含 i=j 的 0），其期望 = CRPS + E\|X−X'\|/(2m)。m=32 时实测偏差 **+0.01718**（N(0,1) 的 CRPS 0.23369 → 0.25087，相对 **+7.3%**），与理论 `E|X-X'|/(2m)=0.01763` 一致。解析 MDN 臂用闭式 CRPS（无偏），score 臂用采样 CRPS（偏大）→ 跨臂 CRPS 比较（如 Q5 BestHybrid vs D1、D0/D1 vs E/F/G/H）会系统性高估 score 臂的 CRPS。 | 4000 次 MC 期望：0.250871 vs 精确 0.233695；理论偏差 0.017631。 | 改用无偏成对项 `1/(m(m-1))Σ_{i≠j}|x_i-x_j|`（或 pinball 形式的 U 统计量），配置 m=32→更大（如 256）；在报告中标注"采样 CRPS 仅供同估计量内比较"；同步修改 MATH §7.3 的公式与"m=64"文字。 |
| **M35-M4** | MEDIUM | `src/sadiff/evaluation/evaluate_distribution.py:177-179`；协议 §7.1（`:139`） | **score 臂的 PICP@90 用 m=32 采样分位数，覆盖率系统偏低。** 解析 MDN 臂用精确分位数得到 0.90；score 臂从 32 个样本取 5%/95% 分位，期望覆盖率实测 **0.8535**（理论 ≈0.85），即所有扩散/混合/蒸馏/初始化臂的 PICP 被系统性低估约 4.6–5 pp，跨臂不可比、并会错误显示"校准变差"。 | MC（4000 次，N(0,1)）：期望覆盖率 0.8535 vs 目标 0.90；解析臂按定义 0.90。 | 增大 `n_pf_samples`（≥256 时偏差约 −0.6pp）或用绘制位置修正的分位数/覆盖带；报告明确标注采样 PICP 的偏差量级（按 m 给出）；同样在 `M35_IMPLEMENTATION.md` 的"m=32"限制中量化。 |
| **M35-M5** | MEDIUM | `configs/m35.yaml:24-25`；协议 §3.3（`:91-95`） | **协议规定的 G_β 选择准则未实现。** 配置声明 `distillation.selection: val_teacher_jacobian_nrmse`，但该键在全库无任何读取；`DistillationTrainer` 只按 `val_total = val_dsm + β·val_distill` 选 checkpoint，也没有"Val 上 student Jacobian vs data-driven teacher Jacobian cross-NRMSE"的计算。与协议"β∈{0.1,1,10} 只用于 Val 上的选择（该准则）"不一致；G_β 的 checkpoint 选择因此与预注册不符。 | `grep -rn "val_teacher_jacobian_nrmse\|selection"` 仅命中配置/手册，无实现；`diffusion.py:268` 用 `val_total` 选 best。 | 在 `DistillationTrainer`（或独立 Val 选择脚本）实现 teacher-Jacobian cross-NRMSE 的 checkpoint 选择并在 `G_β` 上使用；或按协议 §12 升版本、明确记录"改用 val_total"及影响 run 后再跑消融。 |
| **M35-M6** | MEDIUM（分析层，影响结论标签） | `src/sadiff/experiments/m35_analysis.py:168-181,195-210,220-233` | **Q1/Q2/Q3 判定门与预注册规则不一致。** (a) Q2 verdict 只用 `beat_A ∧ mixture_ok ∧ b3_degrades`，**未包含** `capacity_controlled`（协议 Q2(iv) 要求 A_wide 无同样增益；该量算了却在 `:210` 丢弃）；(b) Q1 的 CRPS 只检查 `mean_diff ≤ 0`，未要求协议 Q1 的"CI 下界 > −5%"，mixture 改善只要求 `mean_diff<0`，未要求"≥20% 改善"；(c) Q3 仅在 `g_worse_than_d1` 时归为 efficiency/fit，若 G≈D1（协议明确"≈D1 或更差"只能定位为效率/拟合收益）会落入 `supported_distillation`（`:230-233`）。 | 代码行如左；`g_matches_d1` 计算后在 verdict 中未使用。 | 按协议 §9 硬编码判定门：Q1 用 `ci_low > -0.05*|CRPS_A|` 与 mixture 相对改善 ≥20%；Q2 要求 `capacity_controlled` 为 True 才可 `supported_features`（且当前 A_wide 退化时最多报 `inconclusive/improves_diffusion_only`）；Q3 把 `g_matches_d1 or g_worse_than_d1` 都归入 `efficiency_or_fit_gain_only`。 |
| **M35-M7** | LOW | `src/sadiff/experiments/m35_runner.py:117-118,159-161`；对照 `src/sadiff/experiments/m3.py:313-317` | **informative mask 按 family 缓存，而非按 (family, seed)。** 冻结 M3 评价对每个 seed 用该 seed 的 Val/oracle 计算 mask；M3.5 只用该 family 首个被处理 seed 的 mask 复用给所有 seed，属评价口径偏差。实测本数据集上 seeds 0–2 三族的 mask 完全相同（gaussian 0–19、mixture 0–14、student_t 0–18），**当前无实际影响**，但换 seed/阈值/配置后可能不同，且与"完全复用 M3 评价"的声明不完全一致。 | `_mask_cache[family]`；M3 `run_arms` 在 seed 循环内 `compute_informative_levels`。 | 缓存键改为 `(family, seed)`（计算成本可忽略，或按 (family,seed) 预计算）。 |
| **M35-M8** | LOW | `docs/M35_MATH.md:95,165,171`；`configs/m35.yaml:32-33`；`docs/M35_IMPLEMENTATION.md:164` | **文档/配置数值不一致。** ① MATH §7.2 写 PF-ODE "M=200 步"，实现/配置 `pf_steps=100`；② MATH §7.3 写采样 CRPS "m=64"，配置 `n_pf_samples=32`（实现说明写 32）；③ MATH §4.1 写特征为有符号两两差 `{μ_k−μ_l}`，代码用 `.abs()`（协议 §3.2 写"两两距离"，**代码符合协议、MATH 文字错**）；④ MATH §9 表承诺的"采样 CRPS m=4096 误差<0.02"无对应测试；"蒸馏 σ 对齐""F 梯度回传且 MDN .grad is None"虽有测试但均为弱/重复测试（见 M35-M10）。 | 配置/代码/文档原文对比。 | 统一文档到实现（或调配置到文档）；MATH §4.1 改成距离；把 MATH §9 表与实际测试一一对齐。 |
| **M35-M9** | LOW | 协议 §7.1（`:137-139`）；`src/sadiff/evaluation/evaluate_distribution.py:180-189` | **协议要求"混合 E 仅报告 Anchor NLL 作诊断"，但未实现。** `distribution_metrics` 只对 `NoisyMDNScore` 输出 NLL，E/F/G/H 的 `nll` 均为 NaN，runner 的 `extra` 也无 E-anchor NLL；E 的分布拟合诊断缺这一项。 | `is_analytic` 仅认 `NoisyMDNScore`；无 anchor-NLL 代码路径。 | 评价 E 时从 checkpoint 的 `anchor.*` 重建 MDN，计算 Test Clean NLL（解析）写入 `test_metrics["distribution"]["anchor_nll"]`。 |
| **M35-M10** | MEDIUM（缺关键测试） | `tests/`（`test_conditioned_diffusion.py:59-71,74-83`；`test_distillation.py:60-70`；`test_m35_leakage.py:49-61`；`test_m35_protocol.py:68-121`） | **关键路径缺少独立/行为测试，现有 134 个测试存在若干"半恒真"项：** ①**完全没有 `sample_pf_ode` 测试**——所有 score 臂 CRPS/PICP 都依赖它（公式+离散化+起始分布），却无任何数值测试；②F 的 `test_mdn_parameters_frozen_but_input_gradient_flows` 只要 `c.grad≠0` 即通过，**若 φ(c) 被 detach 也会通过**（原始 c 路径仍给梯度），未真正验证"冻结参数≠detach 输入"，也未测 MATH §4.2 的链式分解；③G 的 `test_teacher_and_student_share_noise_scale` 与 `test_teacher_score_matches_noisy_mdn` 实质重复（都只验证 wrapper==闭式），**没有测试 trainer 在同一 (u,c,σ) 调用 teacher**（本次我用打桩补验）；④无 E 残差目标无偏性统计测试；⑤无 CRPS 采样收敛测试（MATH §9 承诺的 m=4096 未测，且实际暴露了 M35-M3 的偏差）；⑥无"A2/B2 不改写共享 teacher"测试（可捕获 M35-M1）；⑦无 A_wide 参数匹配/±5%/非退化测试；⑧leakage 测试只覆盖 `TeacherTrainer`/`DiffusionTrainer`，未覆盖 4 个新 M3.5 trainer；⑨`test_runner_evaluation_is_explicit_about_test`、`test_oracle_jacobian_target_only_used_by_arm_B` 是**源码字符串 grep**，脆弱且非行为测试。 | pytest 全绿（134 passed）但上述缺项均可在不改变现有测试的情况下存在。 | 分别补：PF-ODE 对解析 Gaussian/精确-score MDN 的 CRPS/PICP 回归测试；B3 下 `φ` 被 detach 应导致 `c.grad==0` 的反事实测试 + 链式分解测试；DistillationTrainer 打桩对齐测试；E 无偏性 MC 测试；CRPS 估计量偏差/收敛测试；A2/B2 后 D0 teacher 不变测试；A_wide 参数匹配断言；新 trainer 的 train/val-only 泄漏测试。 |
| **M35-M11** | INFO（解释性） | `src/sadiff/losses/residual_dsm.py:24-35`；`src/sadiff/losses/hybrid_objective.py:21-27` | **E/A2 的目标隐含 1/σ² 权重，与 A/B/C/G 的 DSM 项（eps 空间、权重 1）不同。** 由 `r+s_a+ε/σ=(ε−ε_θ)/σ` 可知 `L_res=E[‖ε−ε_θ‖²/σ²]`；A2 的 `hybrid_dsm_loss` 同理。协议 §3.1/§3.3 就是这样规定，故**不是实现错误**，但 E vs A 的比较同时混入了 anchor 与损失加权差异；解读 E/A2 的 Score RMSE 提升时应说明。 | 代数恒等式；MATH §3.1 公式。 | 在 M35_RESULTS/报告的方法章节披露权重差异；如做 E vs A 的严格归因，可补一臂"A + 1/σ² 加权 DSM"作损失权重控制。 |

## 3. 测试套件评估

- **运行**：`cd D:\第三篇论文\phase2; $env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider` → **134 passed in 12.26s**（与 `M35_IMPLEMENTATION.md` 的 134 一致）。
- **独立预期值**（合格的）：`test_noisy_density_matches_direct_convolution`（scipy `quad` 直接卷积，真独立）；`test_crps_single_gaussian_matches_analytic` / `test_crps_matches_monte_carlo_mixture`（解析单高斯公式 + 40 万样本 MC）；`test_*_jacobian_*`（autodiff vs 中心差分，半独立但有效）；`test_transfer_only_compatible_parameters`（直接比对 state_dict 与"混合头不变"）；`test_freeze_encoder`/`test_init_trainer_smoke_and_frozen_encoder`（冻结行为逐位验证）；`test_test_guard_is_enforced`、`test_split_sampler_refuses_test_by_default`（行为测试）。
- **半恒真/脆弱**：`test_teacher_score_matches_noisy_mdn` 与 `test_teacher_and_student_share_noise_scale`（wrapper 直接调用同一函数，属恒真）；`test_distillation_loss_zero_and_gradient_stop`（只验证 loss 内部 `detach`）；`test_mdn_parameters_frozen_but_input_gradient_flows`（见 M35-M10②）；`test_b3_without_raw_condition_differs`（只测输出不同）；`test_m35_leakage` 的两个源码 grep 测试；`test_anchor_residual` 多为实现恒等式而非独立数学。
- **缺失但关键**：见 M35-M10。其中 **PF-ODE 测试缺失**与 **F φ-路径反事实测试缺失** 属最优先（前者影响全部分布指标，后者是方法 F 的核心声明）。

## 4. 独立检查（本次实际执行）

脚本：`artifacts/m35_review_checks.py`（CPU/float64，独立重算；输出 `artifacts/m35_review_checks.json`）。

| 检查 | 结果 |
|---|---|
| noisy MDN 密度 vs 自写卷积 `quad`（σ∈{0.2,0.6,0.95}×u 网格） | max rel err 3.3e-16 |
| 闭式 `ΣπN(u;αμ,α²ς²+σ²)` vs 同一 quad | max rel err 3.3e-16 |
| `noisy_mdn_score` vs `d/du log p_quad`（h=1e-5） | max abs err 2.7e-11 |
| Jacobian vs 中心差分（h=1e-6） | max abs err 1.5e-10 |
| E 无偏性：`E[r*|u,c]` vs `s_true−s_anchor`（ε 后验求积，3σ×3u） | max abs err 6.7e-16 |
| E：`J_hybrid−(J_anchor+J_res)`；零残差；`r*` 处 L_res | 0.0；0.0；0.0 |
| F：`J_total` vs `−(1/σ)(J_raw+J_φJ_φc)`；B3 同式；B3 `c.grad` | 6.9e-18；8.7e-19；8.5e-3（非零） |
| G：teacher 收到与 student 相同 u/c/σ；teacher 单步后不变/无梯度 | 0.0；0 变化、grad max 0 |
| H：迁移 numel/entries/ratio；非编码器参数；frozen 编码器在 optimizer/训练后 | 17,920（=期望）/4/0.328294；全部未变；不在 optimizer、逐位不变 |
| CRPS 闭式 vs 数值积分 `∫(F−1{x≥y})²dx` | 5.6e-17 |
| CRPS 采样估计偏差（m=32，N(0,1)，4000 MC） | +0.01718（理论 0.01763）→ 相对 +7.3% |
| PF-ODE 闭环（MDN 自身精确 score）：steps 25/100/400 | 采样 CRPS 0.6157/0.54446/0.52993 vs 闭式 0.54466 |
| PICP@90 采样分位数期望覆盖率（m=32） | 0.8535（解析 0.90） |
| 评价一致性：hybrid vs NoisyMDN 的 levels/mask/active/bands | 逐项相同 |
| 共享 teacher 被 A2/B2 原地改写（tiny cfg） | A2 3 步：10/10 张量改变；B2 1 步：10/10；score 相对 RMS 变化 0.63%（50+50 步） |
| A_wide 匹配计算（真实配置） | F trainable=23,737；选 w=128 → 20,921（−11.9%）= A；E total=40,389 |

**限制**：未重训任何正式 run（仅 CPU tiny 复现与数值重算）；未运行正式消融（其尚未生成，M35-M1 为潜在污染）；主矩阵 GPU 训练过程未复跑。

## 5. 结论意见

M3.5 的**数学推导与 E/F/G/H 核心实现是正确的**，可据此继续；但 **M35-M1（共享 teacher 被 A2/B2 改写）与 M35-M2（A_wide 退化为 A）必须在运行 `--stage ablations` 之前修复**，否则 B2/B3/G_β/H_init_only/H_frozen 与 Q2(iv)/Q6 的证据不成立。M35-M3/M4（分布指标跨臂偏差）与 M35-M5/M6（选择准则/判定门与协议不符）会直接影响 Q1/Q5/Q6 的解读，建议在消融与最终分析前一并修复；其余 LOW 项可在报告阶段处理。

---

# Re-review（v1.1，commit `e7e069d`）

**评审人**：reviewer-m35-math（同一评审人） · **日期**：2026-11-30 · **对象**：`e7e069d`（M3.5 v1.1，独立复核后的修订；正式矩阵重跑前）
**方法**：`git diff 1331820..e7e069d` 逐文件复核 + 全量 pytest + 独立 CPU tiny 数值/端到端复验（脚本 `artifacts/m35_rereview_checks.py`，输出 `artifacts/m35_rereview_checks.json`；scratch run 目录 `artifacts/m35_rereview_runs/`，**未读取/未改动正在进行的正式 Test 指标**）。**未修改任何 src/config/tests**。
**测试**：`python -m pytest tests -q -p no:cacheprovider` → **146 passed in 13.35s**（v1.0 为 134）。
**数学核心未变**：`git diff` 显示 `src/sadiff/models/`、`losses/`、`trainers/`（除评估/runner 接线）无改动，故原 §1（noisy MDN、E 无偏性/Jacobian、F 链式、G 对齐、H 迁移）的 PASS 结论继续有效。

## Findings 状态

| ID | 状态 | 复核证据 |
|---|---|---|
| M35-M1 共享 teacher 被 A2/B2 改写 | **RESOLVED** | 代码：A2 `anchor_copy = copy.deepcopy(teacher)`（`m35_runner.py:455-457`）、B2 `mdn_for_model = copy.deepcopy(teacher)`（`:400`）。**端到端行为复验**（tiny cfg，gaussian s0）：先跑 D0 并快照，再同一 runner pass 依次跑 E→A2→F→B2→B3→G_beta_0.1→H_init_only；结束后 D0 checkpoint 逐位不变（True）；A2 的 `anchor.*` 与 B2 的 `mdn.*` 各 10/10 张量相对 D0 已改变（说明确实在**私有副本**上训练）；H_init_only 的 `cond_encoder.0/2` 权重与**未污染**的 D0 `trunk.0/2` 逐位相等（True）。新增回归测试 `test_joint_finetune_uses_private_anchor_copy`、`test_teacher_is_copied_before_mutating_ablations` 存在（后者仍为源码 grep，见 N3）。 |
| M35-M2 A_wide 退化为 A | **RESOLVED**（数值与 lead 描述略有差异） | 真实配置实测：F trainable=**23,737**，细网格选中 **width=136 / 23,297 / gap=1.85%**（≤5%，且 ≠128；A=20,921）。lead 所述"≈140 / ≈1.4%"为近似，实际为 136/1.85%，不影响结论。runner 在 gap>5% 时抛 `RuntimeError`（`m35_runner.py:433-437`，`PARAM_MATCH_TOLERANCE=0.05`）；用 monkeypatch 注入 width=128 的坏匹配后，A_wide run 记为 `failed` 且错误信息含 "cannot match F trainable params"（行为验证通过）。协议 v1.1 已明确"匹配 F 可训练扩散参数、±5% 硬性、A 即 E 的可训练容量对照"。测试 `test_parameter_matched_control` 断言 gap≤5% 且 width≠A。 |
| M35-M3 采样 CRPS 偏差 | **RESOLVED（估计器口径）**，余 1 处文档 nit（N2） | 现在所有臂（含解析 MDN）都走同一 `sample_pf_ode`+`_crps_from_samples`（m=64，100 步），解析闭式仅作诊断（`crps_closed` 等）；跨臂主对比同估计器 → 口径一致，配对差中偏差近似抵消。实测 m=64 时该估计量仍**向上**偏 +0.00803（N(0,1) 的 CRPS 0.23369→0.24172，**+3.44%**；理论 ≈E\|X−X'\|/(2m)）。MATH §7.3 已写"同一估计器用于所有臂、偏差在报告中量化"，但**未给出 CRPS 偏差方向/量级公式**（仅 PICP 写了向下），且配对抵消只是近似（偏差项含模型自身 E\|X−X'\|，跨模型不完全相同）。 |
| M35-M4 PICP 采样分位数偏低 | **RESOLVED（口径+披露）** | 所有臂用同一 PF 采样分位数（m=64），跨臂可比；实测 m=64 期望覆盖率 **0.8745**（vs 0.90 向下 ≈2.6pp），MATH §7.3 明确写"采样分位数有限样本覆盖率会略低于 90%，不能解释为校准差异"；解析臂另报精确 `picp90_closed`。tiny 复验：解析 MDN `picp90=0.85`（采样） vs `picp90_closed=0.90`，方向一致。 |
| M35-M5 β 选择准则未实现 | **RESOLVED** | 协议 v1.1 §3.3：β=1.0 预注册、**不做任何 Val/Test 选择**，G_β∈{0.1,10} 仅敏感性；`configs/m35.yaml` 删除 `selection: val_teacher_jacobian_nrmse`，改为 `note`；代码无任何 β 选择路径，G_β 仅作独立 run 报告（Q6 引用）。 |
| M35-M6 Q1/Q2/Q3 判定门与协议不符 | **RESOLVED** | 代码复核：Q1 同时要求 `beat_A ∧ beat_C ∧ mixture_gain≥20% ∧ crps_ci_ok(ci_low/a_crps > −5%) ∧ cost_ratio≤3×`（`m35_analysis.py:203-247`）；Q2 要求 `F>B3 显著 ∧ B3 相对 A 无显著提升 ∧ capacity_controlled=True`，A_wide 缺失时明确 `pending` 而非默认通过（`:249-284`）；Q3 仅在 `better_a ∧ better_d1` 判 `supported_distillation`，否则 `efficiency_or_fit_gain_only`（`:286-311`）。显著性统一 `_sig`=Holm p<α ∧ n≥min_n ∧ CI 方向（`:82-90`），阈值来自 `m35.stats.criteria`；student–teacher gap 由 `evaluate_hybrid.score_gap` 产生（`score_rmse_vs_reference/score_nrmse_vs_reference`），经 aggregation 映射为 `score_gap_rmse/nrmse`（实测 G_beta run 该字段有限）。 |
| M35-M7 mask 按 family 缓存 | **RESOLVED** | `_mask_cache` 键改为 `(family, seed)`，`_prepare_data` 按 seed 计算（`m35_runner.py:172-176`），与冻结 M3 的 per-seed mask 一致。 |
| M35-M8 文档/配置不一致 | **PARTIAL** | 已修：MATH §7.2 改为对数网格/M=100（smoke 20）、§7.3 m=64、§3.1 增补 E/A 的 1/σ² 加权披露（M35-M11 一并 RESOLVED）。**仍 OPEN**：MATH §4.1 特征仍写 `{μ_k−μ_l}_{k<l}`（无绝对值），代码用 `.abs()`（协议 §3.2 写"两两距离"，代码正确、MATH 文字仍错）——纯文档，见 N1。 |
| M35-M9 E Anchor-NLL 缺失 | **RESOLVED** | `distribution_metrics` 对非解析臂若存在 `.anchor`（HybridAnchorResidual）即计算 `anchor_nll`；实测 hybrid 的 `anchor_nll` 有限、`nll` 为 NaN（符合"仅解析 MDN 报 NLL"）。协议 §7.1 同步改为 E/A2 报 Anchor NLL。 |
| M35-M10 关键测试缺失 | **RESOLVED-with-minor** | 新增且全通过：PF-ODE 恢复测试（`test_pf_ode_sampler_recovers_mdn_conditional`，200 步/1024 样本 vs 闭式均值与 CRPS）、F φ-路径反事实（`test_mdn_feature_path_contributes_to_jacobian`，detach φ 后 J 必须改变）、E 残差无偏性 MC、CRPS 采样收敛、4 个新 trainer 的 train/val-only 泄漏、A_wide 匹配、score_gap 诊断、runner 教师拷贝。残留测试质量 nit 见 N3/N4。 |
| M35-M11 E/A 目标加权差异未披露 | **RESOLVED** | MATH §3.1 新增"E/A2 为 Score 空间 1/σ² 加权、与 A 的 ε-空间未加权 DSM 的可比性披露"；协议 §5/§9 同步。 |

## 新增问题（均 minor，不阻塞）

- **N1（minor，文档）**：MATH §4.1 的 `{μ_k−μ_l}` 与代码 `.abs()` 仍不一致（与 M35-M8③ 同一处未修）。建议改成 `{|μ_k−μ_l|}` 或"分量均值两两距离"，与协议 §3.2 对齐。
- **N2（minor，文档）**：MATH §7.3 未写 CRPS 采样偏差的**方向与量级**。建议补一句：该估计量期望 = CRPS + E\|X−X'\|/(2m)（**向上**偏；m=64 时 N(0,1) 实测 +0.008/+3.4%），PICP 采样分位数**向下**偏（m=64 实测 0.8745）；配对差中仅近似抵消（偏差含模型自身 E\|X−X'\|）。
- **N3（minor，测试质量）**：M35-M1 的回归测试中，`test_runner_copies_teacher_for_mutating_ablations`（test_anchor_residual.py）与 `test_teacher_is_copied_before_mutating_ablations`（test_m35_leakage.py）仍为源码字符串 grep；`test_joint_finetune_uses_private_anchor_copy` 是 trainer 级（由测试自己 deepcopy），**没有** runner 级行为测试。建议补一个 tiny `M35Runner` 端到端测试：跑 D0 → A2/B2 后断言 D0 checkpoint 逐位不变（本次复核已用 scratch run 外部验证通过，故不影响结论）。
- **N4（minor，测试强度）**：`test_residual_target_is_unbiased_for_the_residual_score` 允许误差 0.15（相对 score 量级偏松）；建议用更多样本/报告 MC 标准误或把容差收紧到 ~3–5 倍标准误。
- **N5（observation）**：解析 MDN 臂现在也要跑 PF-ODE 采样（正式配置 128 条件/目标 ×5 目标 ×64 样本 ×100 步 ≈ 4×10⁶ 次 score 前向/run），测试指标计算成本明显上升；属预期代价，建议在 efficiency 报告注明（不影响数学/口径）。

## Re-review 结论

> ### **PASS-WITH-MINOR —— 无 blocking；M35-M1/M2/M3/M4/M5/M6/M7/M9/M11 全部 RESOLVED（M35-M8 仅剩 §4.1 文档一处；M35-M10 仅剩测试质量 nit）**
>
> v1.1 的修复在代码、文档、测试三个层面均与独立复核意见一致；关键修复（私有 teacher 深拷贝、A_wide 细网格+±5% 硬校验、统一 PF 采样估计器、β 固定、Q 判定门、per-seed mask、Anchor NLL、score-gap）均经**独立行为/数值复验**通过。剩余 N1–N5 均为文档/测试质量 minor，不改变任何方法数学、评价口径或预注册判定逻辑，可在正式报告阶段处理；**正式矩阵可以继续运行**。

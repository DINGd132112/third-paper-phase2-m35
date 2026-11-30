# M3.5 实现说明（代码映射、接口、运行记录）

> 实现日期：2026-11-30。代码基于 M0–M3 的 `src/sadiff/` 扩展，**未重写**任何冻结模块；
> 冻结的 M0–M3 训练器/评价器仅做了向后兼容的扩展（新增可选参数，默认行为不变）。

## 1. 代码结构（新增与复用）

```text
phase2/
├── configs/m35.yaml                     # M3.5 配置（继承 base.yaml；10 seeds / beta / eval）
├── docs/M35_PROTOCOL_ADDENDUM.md         # 冻结协议附录
├── docs/M35_MATH.md                     # 数学推导与测试判定
├── docs/M35_IMPLEMENTATION.md           # 本文件
├── scripts/run_m35.py                   # 统一入口（stage/method/dgp/seeds/smoke/resume）
├── scripts/reaggregate_m35.py           # 重聚合 + 分析
├── scripts/analyze_m35.py               # 独立分析
├── src/sadiff/
│   ├── models/
│   │   ├── base.py                      # ScoreModel 统一接口；alpha_of_sigma / sigma_vector
│   │   ├── noisy_mdn_score.py           # s_{MDN,σ} 与解析 Jacobian（autodiff）
│   │   ├── diffusion_score.py           # ScoreNet → ScoreModel 适配（s=-ε/σ）
│   │   ├── hybrid_anchor_residual.py    # 方法 E：s_MDN + r_θ；A2 解冻/参数组
│   │   ├── mdn_conditioned_diffusion.py # 方法 F：φ_MDN(c) 特征 + 条件扩散；B2/B3 支持
│   │   ├── mdn_score_distillation.py    # 方法 G：Teacher 包装 + DistilledDiffusion
│   │   └── mdn_diffusion_init.py        # 方法 H：兼容编码器 + 参数迁移报告
│   ├── losses/
│   │   ├── residual_dsm.py              # r* = -ε/σ - s_MDN；L_res
│   │   ├── distillation.py              # L_distill（stop-grad）
│   │   └── hybrid_objective.py          # 混合 Score 的 DSM（A2 联合微调）
│   ├── trainers/
│   │   ├── train_anchor_residual.py     # E 训练器 + A2 joint_finetune()
│   │   ├── train_conditioned_diffusion.py
│   │   ├── train_distillation.py
│   │   └── train_mdn_initialized.py      # H / H_random / H_frozen / H_init_only
│   ├── evaluation/
│   │   ├── evaluate_hybrid.py           # ScoreModel → M3 provider；统一 evaluate_model
│   │   ├── evaluate_score.py / evaluate_jacobian.py  # 冻结 M3 口径的薄包装
│   │   ├── evaluate_distribution.py     # 混合闭式 CRPS/NLL/PIT + PF-ODE 采样 CRPS/PICP + 区域指标
│   │   └── evaluate_efficiency.py       # 参数量/FLOPs/延迟/显存/checkpoint 大小
│   └── experiments/
│       ├── m35_configs.py               # 配置加载、方法元数据、smoke 覆盖
│       ├── m35_registry.py              # 方法注册表、参数匹配宽度搜索
│       ├── m35_runner.py                # 全矩阵运行、断点恢复、失败记录、run 记录
│       ├── m35_aggregation.py           # 逐 run 表、mean±SD、宏平均、配对统计（置换检验/CI/Holm）
│       └── m35_analysis.py              # Q1–Q6 判定、情形标签、效率/失败分析
└── tests/ (新增 8 个 M3.5 测试文件；总计 148 passed)
```

复用（未修改语义）：`data/`（DGP/划分/Oracle）、`models/mdn.py`、`models/score_net.py`、
`models/schedule.py`、`losses/nll.py|dsm.py|jacobian.py`、`targets/`、`trainers/teacher.py|diffusion.py`、
`evaluation/evaluate.py|metrics.py|providers.py|aggregate.py`、`reproducibility.py`、`config.py`。

对冻结模块的两处**向后兼容**修改（默认行为不变，M0–M3 证据未受影响）：

1. `models/mdn.py::_col`：把标量/向量广播参数显式搬到 `ref` 的设备与 dtype（修复 evaluation 时
   `alpha` 在 CPU、target 在 GPU 的跨设备错误；训练路径原本已同设备，故 M0–M3 结果不变）。
2. `data/oracle.py::conditional_log_prob/conditional_score`：显式把 `y` 搬到 Oracle 设备（同上，仅设备修复）。

`trainers/diffusion.py` 的可选扩展：`model=`（注入任意 ε 网络）、`param_groups=`（B2 分组学习率）、
`distill_teacher=/distill_beta=`（方法 G）。三者在 M0–M3 路径下均取默认值 `None/0`，行为不变。

## 2. 统一接口与评价口径

```python
model.score(u, c, target, sigma) -> (B,)                 # s(u; c, σ)，VP: u = α(σ)y + σε
model.score_and_jacobian(u, c, target, sigma) -> (s, J)   # J = ds/dc ∈ R^N，autodiff
```

- 所有模型（A/B/C/D0/D1/E/F/G/H 及全部消融）最终都包装/实现为 `ScoreModel`，
  由 `ScoreModelProvider` 适配到 M3 的 `evaluate_jacobians`；**Jacobian 定义、mask、active target、
  per-level/band/overall 聚合完全一致**，不存在为某方法选择更有利评价口径的路径。
- 冻结语义：VP 前向、噪声尺度 K=20、λ_J=0.03、informative mask（element-RMS 口径）、
  固定 eval 输入（seed 777）、Test Guard（`allow_test` 显式开启）。

## 3. 各方法实现要点

| 方法 | 关键实现 |
|---|---|
| D0 | `TeacherTrainer`（NLL，Val 选择）；唯一 Teacher 来源（Train only） |
| A | `DiffusionTrainer`（DSM） |
| B | `DiffusionTrainer(jacobian_target=OracleJacobianTarget)`，λ_J=0.03 |
| C | `DiffusionTrainer(jacobian_target=TeacherJacobianTarget(D0))` |
| D1 | `TeacherTrainer(jacobian_target=TeacherJacobianTarget(D0))` |
| E | `AnchorResidualTrainer`：冻结 MDN anchor，残差网络回归 `r*=-ε/σ-s_MDN`；`HybridAnchorResidual.score` |
| A2 | 从 E checkpoint 出发 `joint_finetune`：混合 Score 的 DSM，MDN lr=1e-4，500 步 |
| F | `MDNConditionedScoreNet`：输入 `[u, c或∅, φ_MDN(c), Fourier_σ, node_emb]`；MDN 冻结但图连到 c |
| B2 | F + `unfreeze_mdn()` + 参数组（扩散 2e-3 / MDN 1e-4），3000 步 |
| B3 | F 去除原始 c 输入（`use_original_condition=False`） |
| G | `DistillationTrainer`：`L = L_DSM + β·E||s_S - s_T||²`，β=1；G_beta_0.1/10 为消融 |
| H | `MDNInitTrainer`：`Linear(2N,H)-SiLU-Linear(H,H)` 条件编码器，迁移 MDN trunk 前两层（形状严格校验） |
| H_random | 同架构、`transfer=False`、DSM 训练 |
| H_init_only | 仅迁移、不训练，评估初始 Score/Jacobian + 初始 Val DSM |
| H_frozen | 迁移后冻结条件编码器训练其余部分 |
| A_wide | 参数量匹配控制：搜索标准扩散 hidden 宽度（细网格 64–320，含 124/128/132/136/140/144/148/152），
| | 使**可训练参数量匹配 F 的可训练扩散参数**（硬性 ±5%，否则实验报错）；E 残差网络与 A 同构，A 即 E 的可训练容量对照 |
| A0 | 复用 D0 权重的 MDN anchor-only 记录（独立评价与 run 记录） |

上表由 `experiments/m35_runner.py::_execute` 分派；方法元数据在 `m35_configs.py::METHODS`。

## 4. Run 记录（可复现性）

每 run：`artifacts/m35_runs/<method>/<dgp>/s<seed>/`
`config.json`、`config_sha256.txt`、`git_commit.txt`（commit/branch/dirty）、`seed.json`、
`run_status.json`（status/时间戳/错误）、`checkpoint.pt`（模型 state + best val/step + 迁移报告等）、
`train_log.jsonl`（逐评估点训练/验证曲线）、`val_metrics.json`、`test_metrics.json`（独立评价阶段）、
`efficiency.json`（预算 + 参数/FLOPs/延迟/显存/checkpoint 大小 + 方法额外字段）、`error.log`（失败时）。

- **断点恢复与溯源**：checkpoint 保存 `config_sha256`/`git_commit`；resume 时若 checkpoint 的
  config SHA-256 与当前 (family) 配置不一致则视为 stale 并重跑（避免静默复用旧证据）；
  `run_status.json`/`git_commit.txt` 记录 commit/branch/dirty；每 run 的 `efficiency.json` 记录
  `teacher_train_time_sec` 与 `total_train_time_sec`（Teacher 成本计入需要 Teacher 的方法）。
- smoke run 写入 `artifacts/m35_smoke_runs`、`artifacts/m35_smoke_reports`，**不计入正式结果**，
  正式矩阵运行前已清空 smoke 目录。
- Test 指标只由 `_record` 中的独立评价阶段产生（`allow_test=True` 显式传入）；
  训练/Trainer 只使用 Train/Val（测试 `test_m35_leakage.py` 用猴子补丁强制验证）。

## 5. 聚合、统计与分析

`m35_aggregation.py`：

- 逐 run 表 `per_run.csv`；逐族/宏平均 `aggregated.json`；区域指标（mixture）`regions` 字段。
- 配对统计：同 seed 配对差 → bootstrap 95% CI（10,000 次）、精确 sign-flip 置换 p 值（n≤20，
  否则正态近似）、Cohen's dz；多方法比较 Holm 校正；输出 `paired_tests.json/csv`。
- 失败/缺失 run 进入 `failures.json`，不删除。

`m35_analysis.py`：按协议 §9 的预注册规则输出 Q1–Q6 `verdict`、情形标签 A–F、
BestHybrid vs D1 的逐族配对表、效率归因（参数/FLOPs/训练时间/ckpt 相对 A）、收敛速度
（`steps_to_90pct_val_dsm`）与失败清单。`analysis_tables.md` 供报告引用。

## 6. 运行方式

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python -m pytest tests -q -p no:cacheprovider        # 148 passed
python scripts/run_m35.py --smoke                    # 代码路径 smoke（不计入正式结果）
python scripts/run_m35.py --stage main               # 9 主方法 x 3 DGP x 10 seeds
python scripts/run_m35.py --stage ablations          # 全部消融/控制
python scripts/reaggregate_m35.py                    # 逐 run 表 + 配对统计 + 判定
python scripts/analyze_m35.py                        # 独立分析
```

单方法/单 DGP/单 seed 调试：`--method E F --dgp mixture --seeds 0 1`；
中段恢复：重复同一命令（默认 resume）；强制重跑：`--force`；配置覆盖：`--set key.sub=value`。

## 7. 与任务书模块清单的对应

任务书 §11 建议的模块名与实现位置的对应关系（功能等价，命名按现有项目风格）：

| 任务书建议 | 实现位置 |
|---|---|
| `noisy_mdn_score.py` | `models/noisy_mdn_score.py` |
| `hybrid_anchor_residual.py` | `models/hybrid_anchor_residual.py` |
| `mdn_conditioned_diffusion.py` | `models/mdn_conditioned_diffusion.py` |
| `mdn_score_distillation.py` | `models/mdn_score_distillation.py` |
| `mdn_diffusion_init.py` | `models/mdn_diffusion_init.py` |
| `residual_dsm.py` / `distillation.py` / `hybrid_objective.py` | `losses/` 同名模块 |
| `train_anchor_residual.py` / `train_conditioned_diffusion.py` / `train_distillation.py` / `train_mdn_initialized.py` | `trainers/` 同名模块 |
| `evaluate_hybrid.py` / `evaluate_score.py` / `evaluate_jacobian.py` / `evaluate_distribution.py` / `evaluate_efficiency.py` | `evaluation/` 同名模块 |
| `m35_registry.py` / `m35_configs.py` / `m35_runner.py` / `m35_aggregation.py` / `m35_analysis.py` | `experiments/` 同名模块 |
| `run_m35.py` / `reaggregate_m35.py` / `analyze_m35.py` | `scripts/` 同名脚本 |
| 测试 8 文件 | `tests/test_noisy_mdn_score.py`、`test_anchor_residual.py`、`test_conditioned_diffusion.py`、`test_distillation.py`、`test_mdn_initialization.py`、`test_jacobian_consistency.py`、`test_m35_protocol.py`、`test_m35_leakage.py` |

## 8. 已知限制（如实记录）

1. 任务书 `y_σ = y + σε` 与冻结 VP 前向 `αy+σε` 的差异按协议 §1.1 处理（采用冻结定义，披露偏差）。
2. 分布指标：**跨臂主对比统一使用 PF-ODE 采样估计器**（所有模型：`crps`/`picp90`，
   m=64 样本、100 步、128 条件/目标）；解析 MDN 臂额外报告闭式 `crps_closed`/`picp90_closed`/
   `pit_ks`/`nll` 作为诊断；E/A2 报告 `anchor_nll`。**不报告 PF-NLL**（沿用 M0–M3 对该量的排除）；
   采样估计的有限样本偏差在报告中量化并披露（配对比较中同估计器偏差基本抵消）。
3. 架构不同导致初始化无法完全配对：同 seed 数据/评价输入完全配对；相同架构（如 A/B/C、D0/D1）
   在 `seed_everything(seed)` 下初始化可配对，跨架构（如 F vs A）不完全配对（报告披露）。
4. 区域指标只在 mixture DGP 上报告；区域由 Oracle 责任度/密度定义，仅用于分析，不参与训练或选择。
5. 计算效率的 FLOPs 为单样本前向估计（`torch.utils.flop_counter`），不含反向；训练/推理耗时含
   batch 固定（512/512）测量，受设备负载影响，跨 run 比较应看相对量与中位数。
6. A2/B2 是消融（联合微调/端到端），其预算与主方法不同，已在协议 §5 与报告中说明，不用于主对比。
7. E/A2 的残差损失在 Score 空间等价于 $1/\sigma^2$ 加权的 A 臂 DSM；与 A 的对比需在报告中披露该口径差异。
8. PF-ODE 采样分布指标的有限样本偏差（m=64）与采样分位数 PICP 的向下偏差在报告中量化，不用于模型选择。

## 9. 独立复核后的修复（v1.1，2026-11-30）

两份独立复核（`reviews/M35_math_review.md`、`reviews/M35_protocol_review.md`）在正式矩阵生成前发现的问题
及修复；修复后 `pytest` 为 148 passed，正式矩阵全量重跑（v1.1 之前的只有 smoke，无正式证据）：

| 复核项 | 修复 |
|---|---|
| M35-M1 A2/B2 原地改写共享 D0 Teacher | runner 对 A2 anchor、B2 MDN 使用 `copy.deepcopy(teacher)`；新增回归测试（A2 不改写 D0、B2 端到端用私有拷贝） |
| M35-M2/B01 A_wide 退化为 A | 匹配目标明确为 F 可训练参数；细宽度网格（含 124–152）；±5% 硬校验（不满足直接报错）；A 作为 E 的容量对照并在协议说明 |
| B02 Q1 门槛缺失 | 实现 20% mixture NRMSE、CRPS CI 下界 >-5%、成本 ≤3×（含 Teacher 成本）三条门槛 |
| B03/B04 Q2/Q3 门槛未接入 | Q2 接入 B3 退化 + B3 vs A + A_wide 容量对照；Q3 改为"必须显著优于 D1 才算蒸馏支持，≈/差于 D1 归为效率/拟合收益"，并报告 Student–Teacher score gap |
| B05 统计门槛 | 所有判定使用 Holm 校正 p、配对 n≥8、CI 方向；阈值外置到 `m35.stats.criteria` |
| B06 聚合器崩溃 | 只使用 completed 行、过滤 None/non-finite；失败/missing run 进入 failures.json 并报告 n |
| H01 resume 溯源 | checkpoint 存 config SHA-256/git commit；resume 校验 config hash，stale 重跑 |
| H02 效率预算/Teacher 成本 | 按方法记录真实 updates/batch/lr（D0/D1=teacher steps、A2=500、H_init_only=0）；记录 teacher 训练时间与总训练时间 |
| H03 β 选择规则 | 协议 v1.1 明确 β=1.0 预注册、G_β 仅敏感性消融（不做 Val 选择） |
| H04 失败记录 | teacher 失败也写 D0 的 failed 状态 + error.log；run_manifest 含 failed/skipped；CLI 有失败时返回非零 |
| H05 评价默认值 | `evaluate_model`/`evaluate_score`/`evaluate_jacobian` 默认 `split="val"`, `allow_test=False` |
| H06 H_init_only 诊断 | aggregation 读取 efficiency.extra，initial_val_dsm 不再恒 NaN |
| H07 bootstrap 可复现 | RNG 种子用 SHA-256 稳定派生，替代 Python `hash()` |
| M35-M3/M4 分布指标不可比 | 所有臂统一 PF-ODE 采样 CRPS/PICP（m=64，100 步）；解析臂另报闭式诊断；报告有限样本偏差 |
| M35-M7 mask 缓存 | 每 (family, seed) 从 Val+Oracle 计算，不再跨 seed 缓存 |
| M35-M8 文档数值 | MATH/协议与配置对齐（m=64、100 步、阈值、方法 ID） |
| M35-M10 缺失测试 | 新增 PF-ODE 恢复测试、F φ-路径反事实、E 无偏性（后验加权 MC）、CRPS 估计器收敛、A2/B2 Teacher 隔离、A_wide 匹配、新 trainer Test 泄漏测试，共 148 tests |
| 协议引用未定义 ID | 协议 §9/§12 改为实际方法 ID（A0/A2/B2/B3/G_β/H_random/H_init_only/H_frozen） |

## 10. 结果完整性复核（v1.2 文本修正，不重跑 run）

独立结果复核（`reviews/M35_results_review.md`）对 570 个 run 记录、聚合 JSON、配对统计、Holm 校正、
Q1–Q6 判定、隔离性与可复现性做了独立重算：**证据与统计层面 PASS**（分族/宏平均 0 处不符、58 个配对比较
0 处不符、Q verdict 可复现；`reaggregate`/`analyze` 重跑与已提交结果逐字节一致；pytest 148 passed；
A0≡D0、E anchor_nll≡D0 NLL、Teacher 成本一致、A2/B2 深拷贝、Oracle 仅 B/评价、Test Guard 生效）。
复核发现的问题均属**报告/协议文本层面**，已按 v1.2 修正、无需重跑：

| 复核项 | 修复 |
|---|---|
| R-01 H vs A 被误写为"显著优于" | `M35_FINAL_REPORT` 更正：H vs A 不属于预注册 block（aggregation-level Holm p=0.334），不显著；H 的显著证据是 H vs H_random（Q4） |
| R-02 协议 Q1 CRPS 条件方向文本笔误 | 协议 v1.2 澄清为"配对差 CI **上界** < +5% of A CRPS"（实现自 v1.1 起即按上界检查）；Q1 结论不依赖此项（mixture 20% 门槛已独立否决） |
| R-03 E vs D1 score RMSE 被误写"显著"、Q5 CRPS 宏值误用 mixture 值 | 报告改为：score RMSE raw p=0.057 / Holm p=0.51（不显著）；CRPS macro +0.0295 [0.0189,0.0436]（raw p=0.002；aggregation Holm p=0.105）、mixture +0.0323 [0.0201,0.0442] |
| R-04 闭式 PICP 误写 0.86 | 更正为闭式 ≈0.899（解析 MDN），采样 ≈0.862 的 −0.037 偏差来自 m=64 采样分位数；跨臂仅比较同一采样估计器 |
| R-05/R-06/R-07/R-08 数字/符号/成本比小误差 | G mixture crossP 0.3765、H vs H_random dz 0.838、E vs D1 mixture −0.0015、C 成本比 3.29 |
| R-09 协议变更记录缺失 | 协议 v1.2 登记 v1.1.1 的 Q5 全融合臂 Holm、resume hash、manifest 分阶段等实现修订 |
| R-10 manifest 计数语义不清 | `run_manifest.json` 增加 `stage_completed/stage_skipped/records_completed/records_total`；`records_completed=570`（skipped 为复用已完成记录），移除歧义字段 |
| R-11 正式 run 日志不入库/仅一行 | 完整正式日志入库：`reports/logs/m35_main.log`、`reports/logs/m35_ablations.log`（1.87MB/1.28MB）；`m35.log` 为复聚合/分析日志 |
| R-12 成功 run 无 error.log | 符合设计：`error.log` 仅在失败 run 写入；失败/缺失统一进 `failures.json` |
| R-13 M0–M3 源码被设备修复 | 已在协议 v1.2/本文件披露：仅两处向后兼容 device/dtype 修复，不改变计算语义；M0–M3 证据/报告/协议/数学文档未被 M3.5 提交修改 |

复核后重新运行 `pytest`（148 passed）与 `reaggregate_m35.py`/`analyze_m35.py`，除 `run_manifest.json`
（语义修正）外结果文件逐字节一致；判定（Q1–Q5、情形标签、go/no-go）不变。

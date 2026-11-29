# M0 独立协议 / 可复现性评审报告

**评审对象**：`D:\第三篇论文\phase2` 的 M0 基线（代码 commit `43852da`，报告 commit `5460f12`；父仓库 `D:\第三篇论文`）
**评审人**：独立协议 / 可复现性审计（未参与代码编写；只读审查 + 独立重跑 + 数值交叉核对）
**评审日期**：2026-11-30
**评审环境**：Windows 10，Python 3.9.13，PyTorch 2.7.0.dev20250227+cu128，NumPy 1.26.40

---

## 0. 结论

**PASS-WITH-MINOR（条件性通过）**

- **M0 的数学实质通过**：三种 DGP（Gaussian / Mixture / Student-t）、四路独立轨迹划分、仅 Train 拟合的标准化、Oracle 条件密度 / 加噪 Score / Score Jacobian 的解析与数值验证（有限差分、Gauss–Laguerre 积分）全部与 `reports/results/m0_foundation.json`、`m0_oracle_sensitivity.csv` 一致（见 §6、§7）。
- **无自适应 Test 泄漏**：全部代码中没有任何用 Test 指标做选择 / 调参 / early-stopping 的路径；标准化只用 Train；informative mask 只用 Val；四个 split 的种子全部来自 YAML 且互不相同（见 §4）。
- **可复现性（数值层面）通过**：独立重跑 `python scripts/run_m0.py` 得到与已入库结果**数值完全一致**的输出（CSV 字节一致；JSON 除 `git` 块外完全一致；日志除时间戳外一致）；配置快照 / 配置 SHA-256 / seed / run manifest 机制实际可用（见 §5）。
- **但存在 2 项应在 M1 启动前闭环的整改项**（均只涉及协议文本与证据再生成，不涉及算法改动；见 F1、F2）：
  - **F1**：M0 运行**确实读取了 Test split**（`m0.py:48-54` 用 train-vs-test 相关性做"划分独立性"诊断），与 `docs/PROTOCOL.md` 的"Test 只在 M3 读取"字面规定及代码 docstring 的"Test is not read"矛盾；且该 Test 派生数值进入了已提交的 JSON / 报告 / Gate 证据。
  - **F2**：已入库 M0 证据记录的 git commit 是 `21de5b2`（M0 代码提交之前的状态，`dirty=yes`），而报告声称代码提交为 `43852da`；即证据无法通过其自身记录字段绑定到代码 commit（数值已由本次独立重跑验证可复现）。
- 另有 M3 正式运行前**必须**解决的协议一致性问题（F3–F5、F10）与 M1–M3 接口缺口（§9）。

> 放行建议：M1 可以启动开发；但 M0 正式 sign-off、以及 M1 任何"仅 Val"结果/报告产生之前，必须闭环 F1、F2（约 0.5–1 小时工作量）。F3–F5、F10 必须在 M3 正式运行前闭环。若团队拒绝修订 F1/F2，本评审升级为 BLOCKING。

---

## 1. 评审范围与证据方法

审查文件：`docs/PROTOCOL.md`、`docs/MATH.md`、`README.md`、`configs/*.yaml`（5 个）、`src/sadiff/**`（17 个 py）、`scripts/run_m0.py`、`tests/**`（6 个 py）、`reports/M0_report.md`、`reports/logs/m0_foundation.log`、`reports/results/*`、`pyproject.toml`、`.gitignore`、`git` 历史与 `artifacts/runs/*`。

独立执行的验证（全部在本机实际运行，非仅阅读）：

| # | 验证 | 结果 |
|---|---|---|
| V1 | `git log --oneline -3` / `git show --stat 43852da` / commit 时间 | 见附录 A.1 |
| V2 | `$env:PYTHONPATH='src'; python -m pytest tests -q -p no:cacheprovider` | **59 passed in 5.84s**（code 0） |
| V3 | pytest 逐文件 collect-only 计数 | config 8 / dgp **16** / splits 7 / conditionals 12 / oracle **16** |
| V4 | 备份原结果 → 运行 `$env:PYTHONPATH='src'; python scripts/run_m0.py` → 对比 → 恢复 | code 0；数值一致；仓库已恢复（见 §5） |
| V5 | `load_config` 重算配置哈希；快照 → 重算哈希 | `1360aada…`，与报告 / `config_hash.txt` 一致 |
| V6 | 用临时目录实测 `RunContext` manifest / checkpoint 约定 | 7 个产物文件齐全，checkpoint 内含 config_hash/git/seed/run_id（见 §5.4） |
| V7 | informative mask 稳健性：n_pairs∈{500,2000,8000}、3 组不同 RNG 偏移重算 | 三族 mask 完全不变（见 §4.3） |
| V8 | 报告 §5.1/§5.3 全部数值 vs JSON/CSV 逐项核对 | 1 处数值、若干文件/计数不符（见 §6） |
| V9 | `git ls-files phase2` vs 报告"新增文件清单" | 38 个 tracked；报告漏列 6 个（见 §6） |

仓库状态：评审只新增本文件（`reviews/M0_protocol_review.md`）；重跑产生的 `reports/results/*`、`reports/logs/*` 已从临时备份恢复，`artifacts/runs/m0_foundation_s0_1360aada/` 亦已恢复为原始文件；`git status --porcelain -- phase2` 在写入本文件前为空（见附录 B）。

---

## 2. 发现清单

严重度：**中** = 协议 / 证据 / 接口不一致，须在指定里程碑前闭环；**低** = 文档 / 报告 / 测试质量问题，不改变任何数值结论。

### 2.1 M1 启动前必须闭环

#### F1【中】M0 读取 Test split 做描述性诊断，与冻结协议及代码声明矛盾

- **位置**：`src/sadiff/experiments/m0.py:48-54`
  ```python
  for other in ("cal", "val", "test"):          # line 48
      ...
      corr = np.corrcoef(splits.raw["train"][:n, node], splits.raw[other][:n, node])[0, 1]
      correlations[other] = float(np.max(vals))  # written into report JSON
  ```
  冲突声明：`m0.py:7`（"Test is not read"）、`m0.py:10`（"Only Val is read here"）、`docs/PROTOCOL.md:94`（"Test 只在 M3 最终评价阶段被读取"）、`docs/PROTOCOL.md:181-190`（M0/M1/M2 报告指标：Val + Train 诊断，不允许 Test）。
- **证据**：`reports/results/m0_foundation.json` 的 `families.*.splits.max_abs_corr_with_train` 含 `"test"` 键（gaussian 0.02834；mixture 0.03719；student_t **0.06261**）；`reports/M0_report.md:99` 声称 "student_t ≤0.063" —— 该数值正是 **Test 派生**（student_t 的 cal/val 分别为 0.03183/0.03319，test 为 0.06261）。
- **影响**：**没有自适应泄漏**（该相关性只写入报告；没有任何选择 / 调参 / 分支依赖它；informative mask 只用 Val，见 §4）。但：(a) 违反冻结协议"Test 只在 M3 读取"的字面规定；(b) Test 派生数值进入了报告 §5.2 与 Gate G4（"四路独立轨迹"）的证据；(c) `PROTOCOL.md:90` 又要求 M0 "生成后断言……轨迹逐元素不相同"——这条断言本身就需要读取 Test，因此协议内部自相矛盾，应一并修订。
- **最小修复（二选一，并重生成 JSON / 报告 / log）**：
  - (a) 从 `_split_audit` 移除 `"test"`，M0 只报 cal/val 相关性；Test 的独立性留到 M3 首次读取时一次性核验；或
  - (b) 在 PROTOCOL 升版中明确："M0 允许对 Test 做**仅观测、不参与任何选择**的划分独立性诊断"，同步修改 `m0.py:7/10` docstring 与报告措辞，并在报告中披露含 Test 的数值；
  并同时实现或删除 `PROTOCOL.md:90` 的"轨迹逐元素不相同"断言（见 F14）。

#### F2【中】已入库 M0 证据的 git commit 是 M0 代码提交之前的 commit，与报告声称的 `43852da` 不一致

- **位置**：`reports/results/m0_foundation.json:402-406`（`"git": {"commit": "21de5b2…", "branch": "main", "dirty": "yes"}`）；`artifacts/runs/m0_foundation_s0_1360aada/git_commit.txt`（`commit=21de5b2… / dirty=yes`）；`reports/M0_report.md:5`（"代码提交：`43852da`"）。
- **证据**：`git log` 显示 `43852da` 提交时间 `2026-11-30 01:59:45`，而 run manifest 的 `created_at=01:59:30`、`finished_at=01:59:32` —— 证据在代码提交前 13 s 生成；当时 HEAD 为 `21de5b2`（P0 基础设施修复提交），M0 代码全部是未提交文件。
- **影响**：不改变数值结论——本次独立重跑（从含 `43852da` 代码的 HEAD 出发）复现了全部数值（§5）；但按项目规则"保存 git commit 作为可复现证据"，该字段目前**不能把证据绑定到代码 commit**，且报告中的"代码提交"陈述对读者有误导。
- **最小修复**：在 `43852da`（或之后）的完整状态重跑 `python scripts/run_m0.py`，重生成并提交 `reports/results/*`、`reports/logs/*`（并在报告注明实际 commit 与运行时间）；同时把 `git_state` 的 dirty 检查限定到 `phase2/`（见 F12，否则父仓库的无关改动会让 dirty 永远为 yes）。若团队选择不重跑，则必须把报告 §"代码提交"改为如实描述"证据生成于 `21de5b2` + 未提交工作区，已由独立重跑验证数值一致"。

### 2.2 M3 正式运行前必须闭环（不阻塞 M1）

#### F3【中】依赖统计量 D 的定义在 PROTOCOL/MATH/M0 实现三处不一致

- **位置 / 三处定义**：
  1. `docs/PROTOCOL.md:122-123`：$D_{j\to i}=\mathbb E_{y,\sigma\in\mathcal K_{\text{info}}}[J_\theta(\cdot)_j]^2$ —— **期望后再平方**，且限定 informative 尺度；
  2. `docs/PROTOCOL.md:213-214`：$D_{j,i}=\mathbb E_{\text{样本},\sigma}[J_\theta^2]$ —— 期望内平方（E[J²]），**未限 informative**；
  3. `docs/MATH.md:179-182`：$D_{j,i}=\frac{1}{|\mathcal S||\mathcal K_{\text{info}}|}\sum_{s,k\in\mathcal K_{\text{info}}}J^2$ —— E[J²] 且限定 informative。
  M0 实现/CSV：`src/sadiff/experiments/m0.py:213-216`（对 20 个尺度取平均）、`:229-233`（写出 `D_all`），`:236-240`（AUROC 使用 `D_all`）→ **全部 20 个尺度的平均**，与 MATH §7 的 informative-only 口径不同；CSV 无 informative-only D 列。定量差异：用 M0 已冻结 mask 复算，mixture 真边 D 从 0.08069（全尺度）变为 0.10758（informative-only），student_t 从 0.5220 变为 0.5495；M0 中非边恒 0 所以 AUROC 不受影响，但 **M3 headline 的 D/AUROC 会受口径影响**。
- **最小修复**：PROTOCOL 与 MATH 统一为一个定义（建议 MATH §7），M0 CSV 增加 `D_info`（informative-only）列或在文档中声明 `D_all` 为诊断量；M3 代码严格按统一口径实现。**M3 前必须**。

#### F4【中】Q1–Q3 预注册判定规则存在无法唯一执行 / 内部冲突之处

- **位置**：`docs/PROTOCOL.md:219-235`（Q1–Q3），相关：`:181-190`（隔离表）、`:196-205`（固定抽样与 informative mask）、`:207-216`（指标定义）、`:237-244`（§7 解释约定）。
- **问题**：
  1. "overall cross-Pearson / cross-NRMSE" 未定义聚合顺序与权重（先目标、后尺度、后 seed、后 DGP 族；族等权还是样本合并？均值还是中位数？）；
  2. Q2 "相对 A 臂在 ≥90% 的 (seed, 目标, 噪声带) 单元上 Pearson 提升"：单元总数未定义（是否含 3 个 DGP 族？= 5×5×3×3 还是 5×5×3？）、"提升"的最小幅度未定义（>0？≥某个 d？）、单元内 Pearson 的样本/维度展平口径未定义；且"噪声带"含无信息尺度（mixture 高带 [14,20) 含已被 mask 排除的 15–19），与 `PROTOCOL.md:219` "headline 指标只在 informative 尺度上聚合"**直接冲突**；
  3. Q3 "相对 A 的 Pearson 增益 ≥90% 的（B 相对 A 的增益）"：增益比值在 (B−A)≤0 时未定义/不稳定；"Teacher 自身 cross-Pearson ≥0.90" 未指定在 Val 还是 Test、哪些尺度/目标聚合；
  4. Q1 把"依赖 AUROC ≥0.90"作为答"是"的必要条件，而 `PROTOCOL.md:242-243` 明确"依赖发现的 AUROC 作为观察指标，不作为本阶段主要终点"——内部矛盾。
- **最小修复**：在 PROTOCOL 升版中给出**公式级**定义与固定聚合顺序（建议附伪代码），把 Q 阈值与聚合参数放进 YAML（如 `eval.q_criteria`，目前 YAML 中完全没有 Q1–Q3 阈值），并把 band 定义改为"与 informative mask 求交"。**M3 前必须**。

#### F5【中】informative mask 的归属、按族粒度与持久化方式未冻结

- **位置**：阈值只在 `configs/m0_foundation.yaml:17`（`m0.informative_rms_threshold: 1.0e-3`）；`configs/base.yaml`、`configs/m1/m2/m3.yaml` 均无该参数，也没有单独的 mask 产物。
- **问题**：(a) `PROTOCOL.md:199-205` 只说"在 Val 上用 Oracle 计算每个尺度的 cross-RMS"，未说明 mask 是否**按 DGP 族分别**计算；实现与报告是三族不同 mask（gaussian 0–19、mixture 0–14、student_t 0–18，见 `m0.py:245-247`、`m0_foundation.json`、`M0_report.md:107-109`），这是实现选择而非协议明文；(b) mask 只存在于 `reports/results/m0_foundation.json` 的 `families.*.sensitivity.informative_levels`，没有独立冻结文件，M3 配置中也无引用；(c) 计算 mask 的样本数 `n_pairs=2000` 属 m0 段配置，M3 配置没有该段——若 M3 重算，参数来源不明确。
- **稳健性核查（本次实测）**：以 n_pairs∈{500,2000,8000} 和 3 组 RNG 偏移重算，三族 mask 完全不变（mixture level 14 的 RMS 在 0.00117–0.00124 之间，>1e-3；level 15 在 0.00069–0.00077，<1e-3）——mask 本身稳健，问题在**协议/产物层面未冻结**。
- **最小修复**：把阈值与（按族的）mask 提升到 `base.yaml`（或新增 `configs/eval_frozen.yaml`），把 mask 写入独立产物（如 `reports/results/informative_scales.json`）并在 M3 配置中引用；PROTOCOL 明确"按族计算"。**M3 前必须**。

#### F10【中】`lambda_j: 0.03` 在 pilot 之前已预填进 M3 配置

- **位置**：`configs/m3_jacobian.yaml:13`（`lambda_j: 0.03  # pilot 冻结后写回`），而 `docs/PROTOCOL.md:173-177` 规定 λ_J 由 Val-only pilot（候选网格见 `m3_jacobian.yaml:19-24`）选择后写入；M3 代码尚不存在、pilot 未运行。
- **影响**：该值既无来源，也可能在 pilot 未运行时被当作"已冻结超参"静默使用（违反"预注册 + 不得静默修改"）。
- **最小修复**：改为 `lambda_j: null`（或删除），M3 代码在 pilot 未完成时显式报错；或注释明确"占位值，禁止用于正式结果"。**M3 前必须**。

### 2.3 文档 / 报告 / 测试质量（低–中，可随 M1/M2/M3 处理）

#### F6【中-低】MATH.md 声称"已存在/已完成"的测试与仓库不符

- `MATH.md:199-200` 声称"单元测试断言 |α²+σ²−1| ≤ 1e-12（float64）"——**不存在**任何引用 `VPSchedule` 或断言 VP 恒等式的测试（`grep` tests/：只有 `test_config.py:28` 断言 `n_levels==20`；`test_conditionals.py:24`、`test_oracle.py:18` 的 LEVELS 是手写四舍五入值，如 0.9972²+0.0747²≈0.99999，并非精确网格点）。建议新增 `tests/test_schedule.py`：断言 θ_k=(k+1)π/42、α=cosθ、σ=sinθ、|α²+σ²−1|≤1e-12、`sample_k∈[0,19]`。
- `MATH.md:113-121` 声称"单元测试用原始空间有限差分交叉验证标准化空间的 J（见 tests/test_oracle.py）"——实际 `test_oracle.py:85-104` 的有限差分在**标准化空间**（扰动 c_std）；只有解析式校验（`:173-187`）。应改文档措辞或补"原始空间 FD"测试。
- `MATH.md:137-147` 声称"测试用该式验证 Score 转换与 DSM 的一致性"——**没有**任何 DSM / ε*=−σs* 测试（grep `DSM|epsilon|optimal` 无匹配）。
- `MATH.md:99-103` 声称 Student-t 加噪密度与"`scipy.integrate.quad` **直接对 t 卷积**"的参考比较——实际参考（`test_conditionals.py:49-80`、`experiments/m0.py:59-70`）用的是**同一 scale-mixture 表示**的自适应 quad，验证的是 128 点 Gauss–Laguerre 积分精度，而不是 t 密度卷积推导本身；建议补一个直接 $p_\sigma(u)=\int t_\nu((y-m)/s)/s\cdot\mathcal N(u-\alpha y;\sigma)\,dy$ 的独立参考测试（或改文档措辞）。
- `MATH.md:166-167` 引用 `tests/test_jacobian_loss.py`（不存在）；若为 M3 计划，应标注"计划（M3）"。

#### F7【中-低】"pytest 覆盖所有核心数学"未完全满足；报告 §4 测试计数错误

- 现有 59 个测试全部通过（实测 5.84 s），且抽样检查**有实质内容**（有限差分、数值积分、独立划分、真/假边精确性、DGP 机制统计判别），不是占位测试。
- 但以下核心模块**无测试**：`src/sadiff/evaluation/metrics.py`（pearson / normalized_rmse / energy_ratio / auroc_auprc / mean_std / band_index —— M3 headline 直接依赖）、`src/sadiff/models/schedule.py`（VP 网格，M1/M2 都用）、`experiments/m0.py` 的 informative-mask 计算（仅 run 级间接验证）。
- 报告 §4 计数错误：`test_dgp.py` 实际 **16**（报告写 14），`test_oracle.py` 实际 **16**（报告写 18）；总数 59 正确。
- **修复**：新增 `tests/test_schedule.py`、`tests/test_metrics.py`、mask 计算的单元测试；更新报告表格。

#### F8【低】报告数值 / 文件清单不一致（全部为显示或清单问题，不改变结论）

详见 §6 的 mismatch 表。

#### F9【低】协议版本号不一致

- `docs/PROTOCOL.md:3`："状态：**冻结（v1.0）**"；`:19`："设计原则（v1.1）"；`reports/M0_report.md:7`："**冻结 v1.1**"。同一文件版本自相矛盾，且无 changelog / amendment 记录。修复：统一版本号，并在 `reports/amendments/` 留下变更记录（符合 PROTOCOL:4-5 的自定规则）。

#### F11【中】`RunContext` 默认 `repo_root` 解析错误（M1–M3 证据风险）

- **位置**：`src/sadiff/reproducibility.py:143`：`repo = ... else Path(__file__).resolve().parents[4]`。对 `phase2/src/sadiff/reproducibility.py` 而言 `parents[4] = D:\`（实测），不是父仓库 `D:\第三篇论文`（`parents[3]`），`D:\` 不是 git 仓库 → `git_state` 返回空 commit（其异常被吞掉）。M0 因 `m0.py:266-269` 显式传入 `repo_root` 未受影响；M1–M3 若使用默认值会**静默**写出空 git commit 的 manifest。
- **修复**：默认改为 `parents[3]`；在 manifest 写出前校验 repo_root 是 git 仓库；加单测。

#### F12【中】run 元数据 / CLI 的可复现性缺口（M1–M3 会放大）

1. `run_m0.py:24` 硬编码 `seed=0`，`--seeds` 被 parser 接受但**静默忽略**；`m0.run` 的 `device_name` 参数（`m0.py:255`）在函数体内从未使用（`:251-262` 固定 `CPU`/`F64`），`--device` 同样无效；而 `run.device: cuda` 仍写入配置快照（运行实际为 CPU float64），config 快照/manifest **不记录生效的 device/dtype**。
2. `--families` 子集不写入 config 快照/manifest（`m0.run:260,269` 用顶层 cfg 建 RunContext 与哈希）；`--device` 在 `cli/common.py:37` 记录 hash **之后**才覆盖（`:38-40`），日志 hash 与 manifest hash 可能不一致（M0 默认未触发）。
3. `reproducibility.py:62` 的 dirty 标记用父仓库**全量** `git status --porcelain`；父仓库有大量与 phase2 无关的改动 / 未跟踪文件（实测 `git status` 数十项）→ dirty 永远为 `yes`，无法判断 phase2 自身是否干净。
4. `run_id` 只含 `config_hash[:8]` + seed（`reproducibility.py:112-116`），不 zap 时间戳/UUID；同一配置重跑会**覆盖**同一 `artifacts/runs/<run_id>/`（本次实测即覆盖了 21de5b2 那次运行的 manifest），历史证据被静默替换。
- **修复**：RunContext 创建前把 CLI 选择（families/seeds/device/overrides）并入 cfg 再统一哈希；dirty 检查限定 `phase2/`（或 `src,tests,configs,docs,scripts`）；run_id 加时间戳或短 UUID，或重跑时自动归档旧 run；`--seeds/--device` 要么真正生效、要么从 parser 移除（M0 明确固定 seed 0 / CPU）。

#### F13【低】M0 诊断参数未全部 YAML 化；`m0.val_split` 配置项从未被读取

- `m0.py:84-85,150,194,196` 的固定 RNG 种子（20261130 / 7 / 1000+target / 2000+target）、`:138,145` 的 1e-10 / 1e-3 判据、`:152-154` 的 t 验证目标/样本数均为代码常量（核心 DGP/超参已全部 YAML 化，故仅部分违反"关键参数在 YAML"）。
- `configs/m0_foundation.yaml:18` 的 `val_split: val` 从未被读取（`m0.py:94,153,195,270` 硬编码 `"val"`）→ 修改该配置无任何效果，属误导性参数。

#### F14【低】PROTOCOL §1.3 的"轨迹逐元素不相同"断言未实现

- `docs/PROTOCOL.md:90` 要求"生成后断言：四个划分的种子互不相同；轨迹逐元素不相同（同 seed 可复现）"。`splits.py:94-118` 只断言种子互异（`:103-104`）和形状/有限性（`:110-114`），**没有**逐元素差异断言；`test_splits.py` 也只有相关性阈值测试。修复：在 `build_splits` 加断言（如 `not np.array_equal(raw[a], raw[b])` 对所有 a≠b）或在 PROTOCOL 中删除该要求。

#### F15【低】MATH §2.2 mixture 标准化公式漏乘节点尺度 ς_k

- `MATH.md:44-45` 写 $\tilde\mu_k=(m_0+\mu_k-\mu_i)/\varsigma_i^{\text{std}}$、$\tilde v_k=v/\varsigma_i^{\text{std},2}$；实现（`oracle.py:83-92`）为 $(loc_{raw}+\varsigma_k\mu^{rel}_k-\mu_i)/\varsigma_i^{\text{std}}$ 与 $\varsigma_k^2 v/\varsigma_i^{\text{std},2}$。冻结 DGP 中**目标节点** ς_k=1（`base.yaml:23`），故 M0 报出的目标结果不受影响；但源节点 ς=0.5，且该公式会被 M1–M3 引用。修复：MATH 公式补 ς_k（与 PROTOCOL §1.2 一致）。

#### F16【中】Test 隔离在接口层不可强制（M1/M2 误用风险）

- `splits.py:94-118` 每次 `build_splits` 都生成 test；`SplitData.sample_batch` / `sample_conditions`（`splits.py:54-91`）接受任意 split 字符串（含 `"test"`），无 `allow_test` 守卫；`m1_teacher.yaml:11` / `m2_diffusion.yaml:16` 的 `eval_split: val` 只是配置注释，当前无代码读取/校验。M1/M2 若误用 Test 进行训练或选择，代码层不会报错。
- **修复**：sampler 增加 `allow_test: bool = False` 参数（M3 最终评价显式打开），或在 `build_splits` 中惰性生成 Test；在 trainer 入口 assert `eval_split == "val"`。

#### F17【中-低】配置验证过浅 + 评估配置重复源（静默漂移风险）

- `config.py:107-149` 的 `validate_config` 只检查必填段与少量边界：**不校验** DGP 冻结常量（如 K=20、phi/scale/edges、mixture c,m、student nu,a）、split 步数、seed base 是否为冻结值、`eval.bands` / `report_levels`、families 列表等。YAML 改动虽会改变 config hash 并使旧结果失效，但不会报错，缺乏"不得静默修改 DGP/评价定义"的程序化护栏。
- 重复配置源：`eval.n_samples`（base）与 `m1/m2/m3.n_eval`、`eval.report_levels`（base）与 `m1/m2.noise_levels` 并存，未来代码若各读各的会漂移。
- **修复**：加入协议常量校验（或 `tests/test_protocol_constants.py`）；删除重复键或强制一致性校验。

#### F18【低】有限差分步长约定不一致

- `MATH.md:210` 约定 FD 用 h=1e-5；`tests/test_oracle.py:96,99` 用 h=1e-6（M0 运行用 config 的 1e-5，`m0.py:83,95-114`）。统一或在 MATH 中说明例外。

#### F19【低】PROTOCOL 交叉引用错误

- `docs/PROTOCOL.md:12` 写"回答三个问题（§7.4）"，但 §7 无 7.4 小节（Q1–Q3 实际在 §6）。

---

## 3. Requirements Traceability（M0 任务书 + 全项目编码规则）

状态：**满足 / 部分 / 缺失**；证据为 `file:line`。

| # | 要求 / 规则 | 状态 | 证据 |
|---|---|---|---|
| M0-1 | 项目基础目录与工程骨架 | **满足** | `README.md:22-40`；`git ls-files phase2` 38 个文件；包结构 `src/sadiff/{data,models,evaluation,experiments,cli}` |
| M0-2 | Gaussian DGP | **满足** | `src/sadiff/data/dgp.py:74-90,147-151`；`configs/base.yaml:11-29`；`tests/test_dgp.py:31-57,118-152`（均值依赖统计检验） |
| M0-3 | Mixture DGP | **满足** | `dgp.py:151-158`；`base.yaml:30-32`；`tests/test_dgp.py:80-106,146-149`（E[η]=0、Var=1、偏度依赖） |
| M0-4 | Student-t DGP | **满足** | `dgp.py:159-160`；`base.yaml:33-35`；`tests/test_dgp.py:108-115,150-152`（尺度依赖） |
| M0-5 | Train/Cal/Val/Test 独立轨迹 | **满足**（附注 F1/F14） | 种子来自配置：`data/splits.py:98-106`（`seed_base + seed`）；仅 Train 拟合标准化：`:116`；`config.py:126-128` 校验种子互异；`tests/test_splits.py:37-59`；JSON 记录 seeds |
| M0-6 | Oracle 条件密度 / Score / Jacobian | **满足** | `data/oracle.py:66-97,112-151`；`data/conditionals.py:81-173`；有限差分与 GL 积分在 `tests/test_oracle.py`、`test_conditionals.py`；运行数值见 `m0_foundation.json` |
| M0-7 | 数学单元测试 | **部分** | 59 passed（实测）；缺 schedule / metrics / mask 测试（F7）、MATH 声称的部分测试不存在（F6） |
| R1 | 所有关键参数只来自 YAML | **部分** | 核心 DGP/超参全部 YAML 且参与 config hash（`config.py:35-51,70-82`）；但 M0 诊断种子/判据硬编码（F13），CLI `--seeds/--device` 无效（F12） |
| R2 | 模型/损失/Jacobian/训练器/评价解耦，禁止单文件逻辑堆叠 | **满足（M0 范围）** | `data/`（DGP、划分、Oracle）、`models/schedule.py`、`evaluation/metrics.py`、`experiments/m0.py`、`config/reproducibility` 分离；`experiments/m0.py` 只做编排；损失/训练器/诊断属 M1–M3 尚未实现（README 已列为计划） |
| R3 | 关键函数类型注解 | **部分** | AST 核查：绝大多数函数有返回注解；未标注参数：`oracle.py:112,115,121,131`（`alpha`,`sigma`）、`m0.py:35,73,174`（`splits`）、`m0.py:251`（`logger`） |
| R4 | 保存完整配置 + seed + git commit + checkpoints | **部分** | 快照/哈希/seed/metrics 实测可用（`config.py:85-90`；`reproducibility.py:148-181`；见 §5.4）；但已入库证据的 git commit 错位（F2），dirty 范围过宽（F12），run 目录会被同配置重跑覆盖（F12）；checkpoint 约定实测可用（M0 无需保存 checkpoint，符合"M1 起才有 checkpoint"） |
| R5 | 各 split 独立轨迹 | **满足** | 不同 seed 的独立流 `splits.py:98-106`；观测 |corr| ≤0.063（JSON）；缺逐元素断言 F14 |
| R6 | 所有核心数学有 pytest | **部分** | 59 tests（`tests/` 6 文件）；缺 metrics/schedule/mask（F7） |
| R7 | 所有实验可由命令行复现 | **满足（M0）** | 实测 `$env:PYTHONPATH='src'; python scripts/run_m0.py` exit 0；数值确定性见 §5；README M1–M3 命令对应脚本尚不存在（属未来里程碑，不算 M0 缺失，但 README 作为"复现命令"清单对当前状态有误导性，`README.md:42-52`） |
| R8 | 不得用 Test 做 checkpoint 选择 / 超参选择 | **满足（无选择）**，但见 F1 | M0 无 checkpoint / 训练 / 选择代码；grep 无任何按 Test 指标分支；informative mask 仅 Val（§4） |
| R9 | 不得静默修改 DGP / 评价定义 | **部分** | config hash 使旧结果失效（`config.py:70-82`）+ 部分常量被测试固定；但协议内部口径不一致（F3/F4/F9）、`validate_config` 浅（F17） |

---

## 4. Test-data Leakage 审计（明确声明）

**结论：未发现任何自适应 Test 泄漏（no adaptive leakage）；但存在一处描述性 Test 读取，违反协议字面规定并进入已提交报告（F1）。**

1. **用于选择/调参的 Test 使用：无。** `grep -rn 'test' src/` 的全部命中：`data/splits.py`、`data/dgp.py`、`config.py` 中的 split 名称与配置键；`experiments/m0.py:7,10`（docstring）、`:48`（唯一数据读取）。M0 没有任何 checkpoint / 早停 / 超参选择 / 模型选择代码；全部阈值（有限差分容差、非边 1e-10、mask 1e-3）均为代码或 YAML 常量，不依赖任何 Test 数值。
2. **标准化仅 Train**：`data/splits.py:116`（`Standardizer.fit(raw["train"])`）；`Standardizer.fit` 只用传入数组（`:28-32`）；`tests/test_splits.py:46-52` 验证 mean/std 等于 Train 统计。
3. **划分种子来自 YAML 且互异**：`splits.py:100-106`（`int(spec["seed_base"]) + int(seed)`）；`config.py:126-128` 强制 4 个 seed_base 互异；`base.yaml:38-41`；JSON `families.*.splits.seeds`；`tests/test_splits.py:37-43`。不同 seed / 不同 split 的随机流独立（`np.random.default_rng(seed)`）。
4. **informative mask 只由 Oracle + Val 决定**：`experiments/m0.py:195`（`sample_conditions("val", ...)`）、`:217-218`、`:245-247`（mask 由 Val cross-RMS 与阈值产生）；未使用任何模型/Test 结果。稳健性实测见 §1 V7。
5. **唯一的 Test 数据读取**：`m0.py:48-54` 的 train-vs-test 相关性诊断；其数值写入 `m0_foundation.json`，并作为报告 §5.2 的 student_t ≤0.063 出现在提交文本中；该值不参与任何后续计算/选择，但构成 Gate G4 证据的一部分 → 由 F1 处理（移除或协议明确允许并披露）。
6. **未来风险（非 M0 事实）**：`build_splits` 无条件生成 Test、`sample_*` 接受 `"test"` 无守卫（F16）；M1/M2/M3 代码尚未实现，暂无其他路径。

---

## 5. Reproducibility 审计（明确声明 + 证据）

**结论：数值可复现性通过；证据溯源字段不完整（F2）。**

### 5.1 独立重跑命令与结果

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH='src'; python scripts/run_m0.py
# exit code 0，约 2.0 s（manifest duration_sec=2.03）
# 输出：
# gaussian   AUROC=1.0000 AUPRC=1.0000 min_true_edge_D=8.019e-02 max_nontrue_edge_D=0.000e+00 checks_pass=True
# mixture    AUROC=1.0000 AUPRC=1.0000 min_true_edge_D=3.620e-02 max_nontrue_edge_D=0.000e+00 checks_pass=True
# student_t  AUROC=1.0000 AUPRC=1.0000 min_true_edge_D=2.186e-01 max_nontrue_edge_D=0.000e+00 checks_pass=True
```

### 5.2 确定性对比（备份 → 重跑 → 对比 → 恢复）

| 文件 | 重跑前 SHA-256 | 重跑后 SHA-256 | 判定 |
|---|---|---|---|
| `reports/results/m0_oracle_sensitivity.csv` | `CDAA0808…6A74B76A8` | `CDAA0808…6A74B76A8` | **字节完全一致**（3189 bytes） |
| `reports/results/m0_foundation.json` | `7E8C407A…372951A` | `F3EF0F57…2268EBB0` | 除 `git` 块外 **内容一致**（Python `json.load` 后去掉 `git` 键，`a == b` → `True`）；差异仅 `commit: 21de5b2 → 5460f12`（均 `dirty=yes`） |
| `reports/logs/m0_foundation.log` | `782B8891…ED5A35` | `B123E46F…A081BB` | 仅**时间戳**不同；去掉每行 `HH:MM:SS` 前缀后逐行一致（`Compare-Object` 空） |

结论：M0 的数值结果（有限差分误差、积分误差、Oracle 敏感性、informative mask、AUROC）在**同配置下完全确定**；JSON 的 `git` 块与日志时间戳是设计上的非确定字段。重跑还覆盖了 `artifacts/runs/m0_foundation_s0_1360aada/`，事后已从临时备份恢复（恢复后哈希与上表"重跑前"一致；`git_commit.txt` 恢复为 `21de5b2`）。

### 5.3 配置 / manifest 约定验证（"actually exists and works"）

实测（`artifacts/runs/m0_foundation_s0_1360aada/`）：

- `config.yaml`：完整解析配置快照（含 `m0` 段），与当前 `load_config('configs/m0_foundation.yaml')` 的非 `_` 键内容**完全相等**；
- `config_hash.txt`：`1360aadaca8db7aefe32d8a53f00d375ca02da8e7e8be006835e8434cd80bfd5`，与 `config_hash(snapshot)` 及 `config_hash(load_config(...))` 三方一致（重算验证）；run 目录名 `m0_foundation_s0_1360aada` 使用同一 hash 前 8 位；
- `git_commit.txt` / `manifest.json.git`：`commit=21de5b2…`、`branch=main`、`dirty=yes` —— 存在且格式正确，但**不是报告声称的代码 commit `43852da`**（F2）；
- `manifest.json`：`seed=0`、`config_hash`、`environment`（Python 3.9.13 / torch 2.7.0.dev20250227+cu128 / CUDA 可用 RTX 5080）、`created_at/finished_at/duration_sec`；
- 指标产物：run 目录含 `m0_foundation.json` + `m0_gaussian.json` + `m0_mixture.json` + `m0_student_t.json`（**不存在报告 §2 所称的 `m0_metrics.json`**，见 §6）。
- **checkpoint 约定**（M1 起使用）：用临时 artifacts 目录实测 `RunContext.create → write_metrics → save_checkpoint → finish`，生成 `config.yaml / config_hash.txt / git_commit.txt / manifest.json / val_metrics.json / checkpoint.pt`，checkpoint 内含 `config_hash / git / seed / run_id`，与 manifest 一致 —— 约定可用（M0 不保存 checkpoint 是合理的）。
- 快照哈希在写盘-读回后不变（YAML 往返稳定）。

### 5.4 pytest

```powershell
$env:PYTHONPATH='src'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';
python -m pytest tests -q -p no:cacheprovider
# 59 passed in 5.84s
```

抽样检查测试内容（非仅计数）：有限差分校验（`test_conditionals.py:94-116`、`test_oracle.py:85-104`）、独立 scale-mixture 积分（`test_conditionals.py:49-80,127-139`）、仅 Train 标准化（`test_splits.py:46-52`）、非边 J 精确 0 / 真边非零（`test_oracle.py:107-135`）、Gaussian J 解析式（`test_oracle.py:173-187`）、DGP 依赖机制统计判别（`test_dgp.py:118-152`）均为实质数学断言。测试缺口见 F6/F7。

---

## 6. Report ↔ JSON / CSV 数值核对（mismatch 清单）

核对对象：`reports/M0_report.md` vs `reports/results/m0_foundation.json`、`m0_oracle_sensitivity.csv`、pytest 实际、`git ls-files`。

### 6.1 数值

| 报告位置 | 报告值 / 陈述 | 实测 | 判定 |
|---|---|---|---|
| §5.1 全表（score FD / Jacobian FD / t 积分误差 / 非边 / 真边 max,min，共 18 个数） | 1.61e-10 … 2.03e-03 | JSON 对应值逐一吻合（3 位有效数字） | ✅ |
| §5.3 全表（12 边 × 3 带 = 36 个数） | 35.3 / 10.6 / 1.19 … 56.0 / 6.2 / 0.29 | CSV×100 后按显示精度核对 | 35 项 ✅；**1 项不符**：gaussian 0→2 **低带** 报告 `35.3`，CSV `0.35246098×100 = 35.246`（该精度应为 35.2；差 0.05 非显示舍入可解释） |
| §5.2 mixture 最大 |ρ| 上界 | `≤0.059` | JSON `max_abs_corr_with_train.mixture` = cal 0.059409、val 0.019303、test 0.037191 → max **0.059409** | ❌ 上界写小（应 ≤0.060 或 ≤0.0595） |
| §5.2 gaussian 上界 | `≤0.055` | max = 0.054964（val） | ✅ |
| §5.2 student_t 上界 | `≤0.063` | max = 0.062610（**test**） | 数值 ✅，但为 Test 派生（F1） |
| §5.2 四划分种子 | 10001/20001/30001/40001（+seed） | 与 JSON 一致 | ✅ |
| §5.2 Train 标准化后均值偏差 | `≤3e-2` | JSON 1.87e-16 / 8.31e-17 / 2.15e-16 | 数值上成立，但该界无信息（疑为 3e-16 笔误） |
| §5.2 Train 标准化后 std 偏差 | `≤1e-10` | JSON 5.11e-15 / 2.66e-15 / 2.44e-15 | ✅ |
| §5.3 informative 尺度 | gaussian 0–19 / mixture 0–14 / student_t 0–18 | JSON `informative_levels` 一致 | ✅ |
| §6 Gate G1–G5 | 全部 ✅ / `59 passed` | JSON `all_pass=true`；实测 59 passed | ✅ |
| 头部配置哈希 | `1360aada…80bfd5` | 重算一致 | ✅ |
| 头部代码提交 | `43852da` | JSON/artifact `git.commit=21de5b2` | ❌（F2） |

### 6.2 文件 / 陈述

| 报告位置 | 陈述 | 实际 | 判定 |
|---|---|---|---|
| §2 运行产物 | 运行目录含 `m0_metrics.json` | 实际为 `m0_foundation.json` + `m0_gaussian.json` + `m0_mixture.json` + `m0_student_t.json`；无 `m0_metrics.json` | ❌ 名称错误 |
| §5.2 | "标准化统计量写入 JSON 与运行 **manifest**" | `manifest.json` 键：run_id/tag/seed/config_hash/config_path/git/environment/created_at/run_dir/duration_sec/finished_at —— **不含 standardizer**；standardizer 在 reports JSON 与 run 目录 `m0_<family>.json` | ❌ |
| §4 测试表 | `test_dgp.py` (14)、`test_oracle.py` (18) | 实测 collect-only：dgp **16**、oracle **16**（config 8 / splits 7 / conditionals 12 正确；总数 59 正确） | ❌ 两项计数错误 |
| §4 测试表行 73-74、77-78 | 两行 Markdown 跨物理行断开（无行尾 `|`） | 表格渲染会被破坏 | ❌ 格式 |
| §2 新增文件清单 | 31 类文件 | `git ls-files phase2` 38 个；**漏列 6 个 tracked 文件**：`.gitignore`、`src/sadiff/__init__.py`、`src/sadiff/cli/__init__.py`、`src/sadiff/evaluation/__init__.py`、`src/sadiff/experiments/__init__.py`、`src/sadiff/models/__init__.py` | 不完整（无"多列"） |
| README（非 M0 报告）`README.md:29-33,49-51` | 目录结构含 `losses/ targets/ trainers/ diagnostics/`，复现命令含 `run_m1.py/run_m2.py/run_m3.py` | 当前均不存在（M1–M3 未实现） | 前瞻性描述，但作为"复现命令"清单对现状有误导；建议标注"计划（M1–M3）" |

---

## 7. 协议自一致性（PROTOCOL / MATH / config / code）

**已核对一致（✓）的冻结项**：节点数/阶数 N=5/order1（PROTOCOL §1.1 vs `base.yaml:12-41`）；φ/scale/edge 系数（§1.1 vs base.yaml:16-29，`tests/test_dgp.py:31-57`）；mixture c_m=2.0/M=1.5、student ν=5/a=1（§1.2 vs base.yaml:30-35）；split 步数/种子基数/burn-in（§1.3/§9 vs base.yaml:36-41，`splits.py:97`）；VP 网格 K=20、θ_k=(k+1)π/42、σ=sinθ（§2/§9 vs `schedule.py:31-46`）；headline 尺度 {2,9,16}（§2/§9 vs base.yaml:86）；训练/评价噪声带（§6 vs base.yaml:87-90）；Teacher 4 分量/[128,128] SiLU/2000 步/batch 512/lr 2e-3/wd 1e-4/clip 5.0/eval 每 100 步/logς 截断 [-8,3]（§3.1/§9 vs base.yaml:46-59）；Diffusion [128,128] SiLU/Fourier 8/node embedding 8/3000 步/lr 2e-3/wd 1e-4/batch 512/clip 5.0（§3.2/§9 vs base.yaml:61-80）；DSM w(σ)≡1（§3.2/§9 vs base.yaml:74）；λ_J 候选网格 {1e-3,3e-3,1e-2,3e-2,1e-1} 与 ≤5% DSM 退化（§4 vs m3_jacobian.yaml:19-24）；A/B/C/D 臂映射（§4 vs m3_jacobian.yaml:25-29）；M1/M2 只用 Val、M3 用 Test（§5 vs m1/m2/m3 配置）；GL 128 节点（MATH §9 允许模块级常量 vs conditionals.py:26）；std 下限 1e-3（MATH §9 vs splits.py:29）；M0 容差与阈值（m0 配置 vs m0.py 读取）。

**不一致 / 歧义（按 §2 发现编号）**：

| 编号 | 位置 | 问题 |
|---|---|---|
| F3 | PROTOCOL:122-123 vs :213-214 vs MATH:179-182 vs m0.py:213-240 | D 统计量三种口径；M0 CSV 用全 20 尺度 |
| F4 | PROTOCOL:219-235 vs :242-243；:207-216 | Q1–Q3 聚合/"提升"/"增益比例"/Teacher split 未定义；band 含无信息尺度与 informative-only 规则冲突；Q1 把 AUROC 当必要条件 vs §7 观察指标 |
| F5 | PROTOCOL:199-205 vs m0.py:217,245-247 | mask 是否按族、如何冻结未在协议中写明；阈值只在 m0 配置 |
| F9 | PROTOCOL:3 vs :19 vs M0_report:7 | 冻结版本 v1.0 vs v1.1 |
| F10 | m3_jacobian.yaml:13 vs PROTOCOL:173-177 | λ_J 在 pilot 前预填 |
| F6 | MATH:99-103,113-121,137-147,166-167,199-200 | 声称的测试不存在 / 与实现不符 |
| F15 | MATH:44-45 vs oracle.py:83-92 | mixture 标准化公式漏 ς_k |
| F14 | PROTOCOL:90 vs splits.py:94-118 | "轨迹逐元素不相同"断言未实现 |
| F18 | MATH:210 vs test_oracle.py:96,99 | FD 步长 1e-5 vs 1e-6 |
| F19 | PROTOCOL:12 | "§7.4" 交叉引用不存在 |
| F17 | config.py:107-149 | 验证过浅；base eval.* 与 m1/m2/m3 的 n_eval/noise_levels 重复配置源 |

**预注册时间线**：`docs/PROTOCOL.md`、`docs/MATH.md`、`configs/*` 与全部代码均在 **43852da（2026-11-30 01:59:45）** 一次性引入；此后只有 **5460f12（02:00:20）** 添加 `reports/M0_report.md`。仓库中不存在任何 M1–M3 结果或 Test 结果（`reports/results/` 仅 `m0_*`）。因此 Q1–Q3 阈值与 informative mask 规则**确实写于任何 Test 结果产生之前** ✓。需注意：mask 的实际计算发生在 01:59:30（早于 PROTOCOL commit 15 s），但只使用 Val + Oracle，不依赖任何模型/Test 结果，故不影响预注册有效性；不过建议在 amendment 中记录实际冻结时间。**可执行性/无歧义性不满足**（F3/F4/F5）。

---

## 8. 实验完整性风险（对 M1–M3 结论的威胁）

1. **Test 隔离仅靠约定**：M0 已有一次描述性 Test 读取（F1）；M1–M3 的 `build_splits`/sampler 无 `allow_test` 守卫（F16），且 `m3_jacobian.yaml:30` 的 `eval_split: test` 无代码校验——若 M3 训练/pilot 意外读取 test，无法在代码层发现。**优先级最高**。
2. **D / Q / mask 口径未唯一确定**（F3/F4/F5）：这会直接决定 M3 headline 与 Q1–Q3 结论；若在 M3 首次读取 Test 后再"解释"，将破坏预注册的可信度。必须在 M3 前冻结为公式级定义。
3. **λ_J 预填 0.03**（F10）：存在"pilot 未做就开始正式实验"的静默风险。
4. **关键指标/调度器缺少单测**（F7）：M3 headline（Pearson/NRMSE/energy ratio/AUROC/mean±std 聚合）目前只有原语函数且无测试，计算实现错误不会被发现。
5. **证据机制缺陷**（F2/F11/F12）：默认 repo_root 错、dirty 全仓库、run_id 覆盖、CLI 选择不入快照；这些会导致 M1–M3 的"可复现证据"不可靠或不可追溯。
6. **配置验证过浅**（F17）：协议常量（K=20、split 步数、seed base、band）改错不会报错；虽有 hash 失效机制，但无显式护栏。
7. **AUROC 统计粒度粗**：仅 20 个跨节点对、4 个正例，AUROC 粒度 1/64；Q1 的 0.90 阈值对单次排序交换较敏感；建议同时报告每族/每 seed 结果与置信区间（预注册补充）。
8. **GPU 非确定性**：PROTOCOL:252 已允许极小浮点差异；但 Q1–Q3 阈值接近边界时可能因非确定性翻转，必须按预注册的 mean±std 聚合与固定 seed 报告。
9. **报告把 Test 派生统计用于 Gate G4 证据**（F1）：即使无数值影响，也削弱"Val-only"声明的可信度。

---

## 9. M1 / M2 / M3 接口检查（阻塞性缺口）

### M1（MDN Teacher）
- 现有可复用：`configs/m1_teacher.yaml`（eval_split=val、n_eval=2048、noise_levels）；`data/splits.py` 的 `sample_batch/sample_conditions`；`Oracle.noised_log_prob / noised_score / noised_score_and_jacobian`（可做 Teacher-vs-Oracle 对照）；`VPSchedule.grid`；`reproducibility.RunContext`；`evaluation/metrics.py` 原语。
- **缺口**：
  - 模型/损失/训练器代码尚不存在（`models/teacher.py`、`losses/nll.py`、`trainers/teacher.py`）——属 M1 待实现，符合计划；
  - **固定 Val 评估 batch** helper 不存在（PROTOCOL §3.1 "Val 固定 batch"；配置 `teacher.n_eval_batches=8, eval_batch_size=512`，`base.yaml:58-59`）——需实现可复用的固定 batch（固定 RNG），否则 checkpoint 选择不可复现；
  - 目标节点 one-hot helper 不存在（trivial）；
  - 最佳 checkpoint 选择（Val NLL 最小）与 `checkpoint.pt` 保存/加载 helper（`load_checkpoint`）需实现；
  - **先决修复**：F11（默认 repo_root）、F12（CLI seed/device/快照）、F16（test 守卫）、F7（schedule/metrics 测试）。

### M2（VP Diffusion）
- 现有可复用：`models/schedule.py`（网格 + `sample_k`）、`configs/m2_diffusion.yaml`、`conditionals.py`（用于 Oracle Score 对照）、`SplitData`。
- **缺口**：
  - σ-Fourier 特征构造器、ε 网络、DSM loss、Standard Trainer、Score 转换与 Oracle 的逐尺度 RMSE/Pearson 聚合均需实现；
  - **固定评估 batch + 逐尺度聚合指标** helper 缺失（同 M1）；
  - 训练 RNG 约定未文档化（`schedule.sample_k` 需要 `torch.Generator`；建议统一 `seed_everything` + 每 run 记录 generator seed）；
  - `checks`: VP 恒等式 / 网格测试缺失（F6/F7），建议 M2 之前补齐。

### M3（Jacobian-aware Loss / 评估）
- 现有可复用：`Oracle.noised_score_and_jacobian` / `batch_noised_score_and_jacobian`（解析 J 真值）、`VPSchedule`、`metrics.py` 原语、`configs/m3_jacobian.yaml`（arms/pilot 配置）、pre-registered mask 数值（m0 JSON）。
- **缺口（直接影响 M3 结论可信度）**：
  1. **"同 batch 同 (i,c,σ,ε,u)" 的可比较采样器不存在**（PROTOCOL §4:169-172 的核心约束）——需要 `sensitivity_batch` helper：固定 target、c、k、ε，生成 u 后供 Oracle/Teacher/Diffusion 分别求 s 与 J；当前 `SplitData` 只能随机采样，无法保证同噪声尺度/同 ε。**M3 blocker**（M3 前必须）。
  2. **指标聚合 helper 缺失**：cross-Jacobian Pearson（样本×源维度展平、按目标/尺度/带/seed/族）、normalized RMSE、energy ratio、informative-only D 矩阵与 AUROC/AUPRC、mean±std 聚合。`metrics.py` 只有线性原语；**M3 blocker**。
  3. **informative mask 的独立产物/加载接口缺失**（F5）——M3 若重算会引入口径漂移。**M3 blocker**。
  4. **λ_J pilot 代码与冻结机制缺失**（F10）——需要 Val-only pilot、DSM 退化 ≤5% 约束、写回 YAML 并记录 hash。**M3 blocker**。
  5. **梯度诊断缺失**（MATH §6.2：`diag/loss_split_grads.jsonl`、cos(g_DSM,g_J)、逐参数非零检查）。
  6. **J target 构造**：Oracle J 已可用；Teacher J（冻结）需要第二阶/一阶 autograd 封装；`diffusion.jacobian.target` 校验仅允许 none|oracle|teacher（config.py:141-143），D 臂（MDN baseline）需要额外的 `nll` 训练路径。
  7. **Test 一次性评价守卫**：缺少 `allow_test=True` 的显式入口与"trainer 禁止 test"的 assert（F16）。
  8. **Q1–Q3 阈值不在 YAML**（F4）：M3 评估器不应把阈值硬编码在代码里。
  9. 评价抽样：PROTOCOL §6 要求"每目标节点 2048 个时间点，固定 RNG seed"（base.yaml:83-85 有 `n_samples=2048/seed=777`），但无对应 helper/约定——M3 需实现逐目标独立固定 RNG。
  10. 报告的 Arm 结果聚合（5 seed mean±std、逐族 + overall）无代码。

---

## 10. 复评条件

完成以下项目后，建议对本报告做一次轻量复评（预计 < 0.5 天）：

1. F1：二选一修订（移除 test 诊断 或 协议升版允许并披露），重生成 `reports/results/*`、`reports/logs/*`，报告 §5.2 同步。
2. F2：在 `43852da`（或之后）状态重跑 M0，确认新 JSON/manifest 中 `git.commit=43852da`（或对应的代码提交）、`dirty` 限定到 phase2 后为 `no`；重生成并提交结果。
3. F8：修正报告数值/计数/文件名/文件清单；重新提交报告。
4. F9：统一 PROTOCOL 版本号并加 changelog/amendment。
5. F11/F12/F16：在 M1 代码落地前修复（RunContext 默认 root、CLI 入快照、dirty 范围、run_id、test 守卫）。
6. M3 前：F3/F4/F5/F10 冻结（公式级 D/Q/mask 定义 + λ pilot + YAML 阈值）。
7. M1/M2 前：F6/F7 补齐 schedule/metrics/mask 测试。

复评只需重跑：`pytest`、`python scripts/run_m0.py`、报告数值核对脚本（本次的 4 个临时脚本可作为参考，位于 `%TEMP%\m0_protocol_review\`）。

---

## 附录 A：关键证据命令与输出（节选）

### A.1 git 历史与提交时间

```text
$ git -C D:\第三篇论文 log --oneline -3
5460f12 M0 report: foundation verification results, math notes, logs, open issues
43852da M0: sensitivity-aware diffusion foundation (DGP, independent splits, oracle score/Jacobian, math tests)
21de5b2 P0 infrastructure repair: ...

$ git log -1 --format='%h %ci' 43852da   ->  43852da 2026-11-30 01:59:45 +0800
$ git log -1 --format='%h %ci' 5460f12   ->  5460f12 2026-11-30 02:00:20 +0800

$ git show --stat 43852da | head
 phase2/... 37 files changed, 3507 insertions(+)
（M0 运行 manifest：created_at=2026-11-30T01:59:30，finished_at=01:59:32 → 早于代码提交）
```

### A.2 重跑与哈希（备份 → 重跑 → 恢复）

```text
PRE : m0_foundation.json 7E8C407A00011B9E494AFB15731F1F128ACE287969351C38F47A23F7B372951A
      m0_oracle_sensitivity.csv CDAA080851B49AE6C77975C7B91267BBC08E6B41CE91C61B1E656268A74B76A8
      m0_foundation.log 782B8891F99D153B96C56F2A21EBEBCA5E694BA10A24B21E0820B7521EED5A35
RUN : $env:PYTHONPATH='src'; python scripts/run_m0.py   → exit 0
POST: m0_foundation.json F3EF0F57...（仅 git 块不同：21de5b2→5460f12，dirty=yes）
      m0_oracle_sensitivity.csv CDAA0808...（字节一致，3189 bytes）
      m0_foundation.log B123E46F...（仅时间戳不同；归一化后 Compare-Object 为空）
REST: 三个文件恢复后哈希 = PRE（恢复验证通过）；git status --porcelain -- phase2 为空
```

### A.3 manifest / checkpoint 约定实测

```text
artifacts/runs/m0_foundation_s0_1360aada/config_hash.txt = 1360aada…80bfd5
（sha256(canonical_json(snapshot)) 与 sha256(canonical_json(load_config)) 均等于该值）
manifest keys: run_id, tag, seed(0), config_hash, config_path, git{commit:21de5b2,dirty:yes},
               environment{python 3.9.13, torch 2.7.0.dev20250227+cu128, cuda RTX 5080}, created_at, finished_at
run dir 文件: config.yaml, config_hash.txt, git_commit.txt, manifest.json,
              m0_foundation.json, m0_gaussian.json, m0_mixture.json, m0_student_t.json
临时 RunContext 探针: checkpoint.pt 内含 model/val_metrics/config_hash/git/seed/run_id/step（约定可用）
```

### A.4 informative mask 稳健性

```text
threshold = 0.001
gaussian : n_pairs 500/2000/8000 × 3 RNG 偏移 → 均 [0..19]
mixture  : 均 [0..14]（level14 RMS 0.00117–0.00124；level15 RMS 0.00069–0.00077）
student_t: 均 [0..18]
informative-only D（复算）：mixture 0→2: 0.08069(all) → 0.10758(info)；
                             student_t 1→4: 0.21860(all) → 0.23010(info)
```

### A.5 pytest

```text
$env:PYTHONPATH='src'; $env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1';
python -m pytest tests -q -p no:cacheprovider
...........................................................  [100%]
59 passed in 5.84s

collect-only per file: conditionals 12 / config 8 / dgp 16 / oracle 16 / splits 7
```

## 附录 B：仓库卫生

- 仅新增 `reviews/M0_protocol_review.md`；未修改任何源码/配置/文档/测试/报告。
- 重跑覆盖的 `reports/results/m0_foundation.json`、`reports/results/m0_oracle_sensitivity.csv`、`reports/logs/m0_foundation.log` 及 `artifacts/runs/m0_foundation_s0_1360aada/*` 已全部从 `%TEMP%\m0_protocol_review\` 的备份恢复；恢复哈希与重跑前一致。
- `git status --porcelain -- phase2` 在写入本文件前为空；仓库中原有的大量无关改动（paper/、code/、results/ 等）不是本次评审产生的。

# M0 数学独立评审（Math / Oracle / DGP）

**评审人**：math-reviewer（独立评审，未参与实现）
**评审对象**：M0 冻结状态 = 代码 commit `43852da` + 报告 commit `5460f12`（`phase2/` 子目录）
**评审时间**：2026-11-30
**参考文件**：`docs/PROTOCOL.md`（v1.1 冻结）、`docs/MATH.md`、`configs/*.yaml`、`reports/M0_report.md`、`reports/results/*`
**独立性声明**：本评审未使用实现者的测试或报告结论作为依据。DGP / 标准化 / Oracle 条件分布 / 加噪密度 / Score / Jacobian 均按 `docs/PROTOCOL.md` §1–§2 与 `docs/MATH.md` §2–§4 的公式**另行实现**（`C:\Users\admin\AppData\Local\Temp\m0_math_review\` 下脚本，见附录 A），参考值用 `scipy.integrate.quad` 直接卷积、t 变量积分、Gamma 尺度混合积分、逆 Gamma（W 空间）积分、以及不同阶数的 `roots_genlaguerre` 独立计算；随后与仓库代码逐项对比。所有数值均在本机 float64 下得到。

---

## 0. 结论

> ### **PASS-WITH-MINOR**
>
> **未发现 blocking 问题。** 三种 DGP 的条件分布、标准化参数变换、VP 加噪密度/Score 公式、Score Jacobian（含非边精确为零、真边非零、batch/逐目标一致）、三种"依赖机制"的统计声明、四路独立划分与仅 Train 标准化、以及全部冻结参数——均经独立计算验证正确；M0 运行结果可由当前代码逐位复现（JSON 家族块 0 差异、CSV 60/60 行 0 差异、59/59 测试通过）。
>
> **无 major 问题。** 列出的 7 个 minor 与 8 个 nit 不改变任何数值结论；其中 F1（Student-t GL 远尾精度）、F2（M0 读取 Test 做相关性审计）、F3（结果未绑定到代码 commit）、F4（PROTOCOL 中 D 记号歧义）、F5（informative mask 估计器未冻结）建议在 M1/M3 相应节点前闭环。允许进入 M1；本数学评审对 M0 的数学基础**放行**。

以上判断与并行进行的协议评审 `reviews/M0_protocol_review.md` 独立得出，两者在"无 blocking、若干 minor"上一致；本评审侧重数学与数值验证，不依赖该文件。

---

## 1. 审阅对象、方法与工作树状态

### 1.1 审阅对象与范围

M0 任务书要求：项目基础目录；Gaussian / Mixture / Student-t DGP；独立 Train/Calibration/Validation/Test 划分；Oracle Score / Jacobian；数学单元测试。硬约束：$y_\sigma=\alpha y_0+\sigma\varepsilon$（$\alpha^2+\sigma^2=1$）；$s_\theta=-\varepsilon_\theta/\sigma$；$J=\partial s/\partial c$；三族共享真值图但依赖机制不同；不得静默改变 DGP/评价定义；不得用 Test 做选择。

本评审逐项覆盖任务书第 1–8 条（对应 §3.1–§3.10）。M1–M3 的模型/损失代码在 M0 冻结状态下**尚不存在**（见 §4"未能验证"），因此 DSM/Jacobian 损失的"可比较性约束"只能验证到 Oracle side，不能验证 loss 实现。

### 1.2 工作树状态（重要）

- 本评审开始时 `phase2/` 工作树与 commit `43852da` 完全一致（`git status` 无 `phase2/` 条目）；全部数值验证是对**已提交 M0 状态**做的。
- 约 02:16 之后，其他成员为 M1 在**未提交工作树**上改动了 M0 文件：`configs/base.yaml`（新增 `eval.n_probe`、`eval.informative_rms_threshold`）、`src/sadiff/data/oracle.py`（新增 batch log-prob 接口）、`src/sadiff/data/splits.py`（新增 `allow_test` 守卫）、`src/sadiff/experiments/m0.py`（threshold 改读 `cfg["eval"]`）、`src/sadiff/reproducibility.py`（修正 `repo_root` 回退、新增 `dirty_paths`）、`src/sadiff/models/__init__.py`、`src/sadiff/evaluation/__init__.py`，并新增 `models/mdn.py`、`losses/`、`trainers/`、`experiments/m1.py`、`scripts/run_m1.py`、若干测试等。评审完成时还在改动中的文件包括 `docs/PROTOCOL.md` 与 `configs/m3_jacobian.yaml`。**本评审的结论与行号一律针对已提交的 M0 状态（`43852da`/`5460f12`）**；对工作树的 M1 改动未做评审。
- **工作树告警**：当前 dirty 工作树 `pytest` 为 **1 failed, 75 passed**——`tests/test_splits.py::test_sample_conditions_fixed_target` 使用 `split="test"`，被新增的 `allow_test=False` 守卫拒绝（`PermissionError`，`src/sadiff/data/splits.py` dirty 版第 63 行）。这是 M1 准备的合并阻塞项（不是 M0 缺陷）：把该测试改用 `val`/`cal`，或在"仅测试 M3 语义"的测试里显式 `allow_test=True` 即可。
- 为排除工作树污染，我把 commit `43852da` 用 `git archive` 导出到临时目录重跑测试：**59 passed**（见 §3.9）。下文所有"committed 行号"均指 `43852da` 中的行号。

### 1.3 复现命令

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH='src'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -m pytest tests -q -p no:cacheprovider                    # 59 passed（committed 状态，6.8s）
# 独立验证脚本（仓库外）：
cd C:\Users\admin\AppData\Local\Temp\m0_math_review
python rev_setup.py        # 建立三种族的 split 缓存 + 独立审计（产出 rev_splits.json）
python rev_dgp.py          # 混合矩匹配代数 / w 权重 / 依赖机制大样本统计
python rev_density2.py     # 加噪密度 & score 对独立数值参考（5 节点×20 尺度，含两端极值）
python rev_t_score.py      # Student-t score 的无 FD 独立参考（覆盖全 20 尺度）
python rev_jacobian.py     # J：独立实现 vs 代码 vs FD；解析式；非边/真边；batch
python rev_sensitivity.py  # 复现报告敏感性数字 & informative mask 稳定性 & alpha 衰减指数
python rev_transform.py    # 标准化仿射变换的精确性（原始空间密度×std_i）
python rev_dsm.py          # DSM 最优 ε 与 score 的一致性（Tweedie 恒等式）
python rev_config.py       # PROTOCOL/MATH/config/code 冻结参数交叉核对
python rev_rerun_m0.py     # 重跑 M0 全流程（输出重定向到临时目录）并与已提交 JSON/CSV 比对
```

---

## 2. Findings

严重度约定：**blocking** = 数学错误或无法验证的核心声明，进 M1 前必须修；**major** = 影响后续里程碑结论、需在对应里程碑前修；**minor** = 不影响 M0 数值结论但应闭环；**nit** = 文档/报告瑕疵。

| ID | 严重度 | 位置 | 问题 | 最小修复 |
|---|---|---|---|---|
| **F1** | minor | `docs/MATH.md:101-103`；`src/sadiff/data/conditionals.py:118-127,151-162`；`src/sadiff/experiments/m0.py:149-170` | **Student-t 128 点 Gauss–Laguerre 精度在远离中心的尾部不满足 MATH 声称的 $<10^{-4}$（密度）/$<10^{-3}$（Score）。** 独立参考显示：典型样本密度误差 1e-13–2e-6，但在"真实会出现的尾部样本"上（如 level 10、node 2、$u=5.50$，密度 $\approx1.2\times10^{-5}$）相对密度误差 8.7e-3（log p 偏差 8.7e-3）、Score 绝对误差 1.8e-2；$|u|$ 更大时（level 19/$\alpha=0.075$ 的 $u=7$）log p 偏差可达 1.9。M0 的 t 积分检查只抽了 36 个点（3 节点×3 尺度×4 样本，`m0.py:149-170`），未覆盖这些尾部样本，故报告值 1.28e-6 虽真但非全局上界。**对 M1–M3 的影响可忽略**（2048 样本平均后 Score RMSE 贡献 ≤2e-4，NLL 偏差 ~1e-6），故不 blocking。 | ① 把 MATH §3.3 的精度声明限定到"典型样本范围/最近尾"并注明 GL128 远尾局限；② 增加一个 t 密度/Score 测试：每尺度取 $|u|$ 最大的真实样本，容差放宽到 1e-2（或对尾部用更高节点/W 空间积分）；③ 可选：把 GL 权重归一化（见 F11），消除高噪声端 ~4e-7 的密度系统偏差。 |
| **F2** | minor | `src/sadiff/experiments/m0.py:47-55`；`docs/PROTOCOL.md:94`；`reports/M0_report.md:99` | **协议字面违规：M0 读取了 Test 划分。** `_split_audit` 对 `("cal","val","test")` 与 Train 计算逐节点相关系数并写入报告（gaussian test 0.0283 / mixture 0.0372 / student_t 0.0626）。PROTOCOL §1.3 明文"Test 只在 M3 最终评价阶段被读取；M0/M1/M2 的报告只使用 Val"。经查**没有自适应选择/泄漏**（该相关性不参与任何选择），仅描述性读取；数值无影响。 | 审计只保留 cal/val；或在 PROTOCOL v1.2 amendment 中显式允许"不含标签的独立性审计"，并注明不用于选择。当前 M1 的 WIP 已给 sampler 加 Test 守卫，但 `_split_audit` 直接读 `splits.raw["test"]`，仍会读取。 |
| **F3** | minor | `reports/results/m0_foundation.json:401-407`；`reports/M0_report.md:3-5`；`src/sadiff/reproducibility.py:49-63` | **结果未绑定到代码 commit。** 报告写"代码提交 43852da"，但 JSON 记录 `git.commit=21de5b2`、`dirty=yes`（运行发生在 M0 提交之前；结果与报告随后一起进入 43852da/5460f12）。且 `repo_root` 指向父仓库 `D:\第三篇论文`，`dirty` 因无关文件恒为 yes，失去溯源意义。**重跑证明数值不受影响**：从 committed 状态重跑 M0，JSON 家族块与 CSV 逐位一致。 | 提交代码后重跑 M0 并提交新结果（JSON `commit` 将等于代码 commit）；或记录"仅 phase2 子树的 dirty 状态"与源码树哈希。当前 M1 WIP 已加 `dirty_paths`（部分修复）。 |
| **F4** | minor | `docs/PROTOCOL.md:122-123` vs `docs/MATH.md:179-181`；`src/sadiff/experiments/m0.py:205` | **依赖统计量 $D_{j\to i}$ 记号歧义**：PROTOCOL 写 $D=\mathbb E[J]^2$（读作 (E[J])²），MATH §7 明确为"平方的均值" $\frac1{|S||\mathcal K|}\sum J^2$，代码实现后者。MATH 是"判定依据"且实现与之一致，故 M0 无错；但 PROTOCOL 是"唯一实验协议来源"，M3 的依赖 AUROC 若按 (E[J])² 实现会改变排序。 | 修订 PROTOCOL §2 为带求和号的 $D=\mathbb E[J^2]$（升 v1.2 + amendment 记录），或显式写"MATH §7 为准"。 |
| **F5** | minor | `docs/PROTOCOL.md:199-205`；`src/sadiff/experiments/m0.py:194-196`；`configs/m0_foundation.yaml:17` | **informative mask 的估计器未冻结。** 协议只给阈值规则，未指定 mask 估计的样本数/RNG；实现用 `n_pairs=2000` 与硬编码 RNG 种子（`1000+target`/`2000+target`）。M3 若各写一套重算，可能得到不同 mask。实测 mask 很稳（见 §3.8：5 次独立 Val 抽样 + 全 Val 轨迹均为 gaussian 20 / mixture 15 / student_t 19 个尺度），风险低但应冻结。 | 把 mask 作为冻结产物写入 config（如 `eval.informative_levels: {gaussian:[0..19], mixture:[0..14], student_t:[0..18]}`）或提交的 JSON，M3 只读取不重算；并在 PROTOCOL 注明估计样本数/种子。 |
| **F6** | minor | `configs/m3_jacobian.yaml:13` | **λ_J 预填了 0.03（pilot 之前）。** 注释说"pilot 冻结后写回"，但在 §4 规定 pilot 之前配置中已存在一个有效值；若有人直接 `run_m3.py` 就会跳过预注册的 Val-only pilot。 | 设为 `null`，runner 在 `lambda_J is None` 时强制先跑 pilot 并写回；或从模板中移除该行。 |
| **F7** | nit | `reports/M0_report.md:100` | "Train 标准化后逐节点均值最大偏差 ≤3e-2（浮点）"与 JSON 记录（1.87e-16 / 8.31e-17 / 2.15e-16，std 偏差 ≤5.1e-15）不符，疑似 3e-16 笔误（数值上"≤3e-2"成立但无信息量）。 | 改为"≤1e-15"（或直接引用 JSON 值）。 |
| **F8** | nit | `reports/M0_report.md:107-108` | §5.3 表两处舍入/转写错误：gaussian 0→2 低带报告 `35.3`，CSV `0.35246098×100 = 35.246` → 应为 **35.2**；mixture 1→3 低带报告 `17.6`，CSV `0.17549519×100 = 17.5495` → 应为 **17.5**。其余 34 个数字均一致。 | 更正两个数字。 |
| **F9** | nit | `reports/M0_report.md:72-78` | 每文件测试数写错：`test_dgp.py (14)` 实为 16；`test_oracle.py (18)` 实为 16（总数 59 正确）。 | 更正为 16/16。 |
| **F10** | nit | `docs/MATH.md:207` vs `src/sadiff/data/conditionals.py:31-32` | MATH §9 说 GL 节点"禁止 ≥256"，代码实际拒绝 `n>128`（`if n < 2 or n > 128: raise`）。两者都只用 128，无功能影响，但文档与代码不一致。 | 统一为"允许 2–128，固定用 128；≥256 数值不可靠"（或按实际实现改文档）。 |
| **F11** | nit | `src/sadiff/data/conditionals.py:72-75`；`docs/MATH.md:99-100` | GL 权重 $\sum_iW_i-1=-3.36\times10^{-7}$（numpy `laggauss(128)`；scipy `roots_genlaguerre(128)` 相同，属 $\Gamma$ 密度在 $x^{a-1}$ 上非多项式导致的固有误差）。后果：高噪声端加噪密度有 ~4e-7 系统相对偏差；Score 因 softmax 归一化不受影响。MATH"相对误差 <1e-6"成立。 | 可选：$\log W_i \leftarrow \log W_i-\log\sum e^{\log W}$，高噪声端密度即可达机器精度（不影响其他结论）。 |
| **F12** | nit | `configs/m0_foundation.yaml:18`；`src/sadiff/experiments/m0.py:94,195` | 配置项 `m0.val_split: val` 未被使用（代码硬编码 `"val"`），违反"所有关键参数只来自 YAML"的项目规则（README 硬性规则 1）。 | 用 `cfg["m0"]["val_split"]`，或删除该配置项。 |
| **F13** | nit | `src/sadiff/reproducibility.py:143`（committed 版） | `RunContext.create` 在 `repo_root=None` 时回退 `Path(__file__).resolve().parents[4]` = `D:\`（错误，应为 `parents[3]` = 仓库根）。M0 显式传入 `repo_root` 故未触发；属未来脚本的潜伏 bug。 | 改为 `parents[3]`（当前 M1 WIP 已修复，与本评审独立发现一致）。 |
| **F14** | nit | `docs/MATH.md:121,135,147,166,199`；`docs/MATH.md:49` | MATH 声称的若干"单元测试"在 M0 不存在或不准确：`tests/test_jacobian_loss.py` 不存在（M3 未来项却未标注）；121 行"原始空间有限差分交叉验证标准化 J"实际没有；135/147 行"DSM 最优性/Score 转换一致性测试"没有；199 行"$\alpha^2+\sigma^2=1$ 单元测试断言"没有（无 schedule 测试，仅 config 测试检查 K=20）；49 行提到的类 `StandardizedConditional` 在代码中不存在（实际为 `Oracle.params_std`）。公式本身正确，是文档-测试对应关系问题。 | 给 MATH 中未来项加"(M3)"标注；补 `tests/test_schedule.py`（$\alpha^2+\sigma^2$、网格公式、θ 范围）与一个原始空间↔标准化 J 交叉测试；将 `StandardizedConditional` 改为 `Oracle.params_std`。 |
| **F15** | nit | `docs/PROTOCOL.md:90` vs `src/sadiff/data/splits.py:94-118` | PROTOCOL 要求"生成后断言：四个划分种子互不相同；轨迹逐元素不相同（同 seed 可复现）"。代码只断言了种子不同（`splits.py:103-104`）；"轨迹逐元素不同/可复现"仅由 `tests/test_splits.py:62-70` 覆盖，运行时不断言。 | 在 `build_splits` 内加两条断言（成本极低），或注明由测试覆盖。 |
| **F16** | observation | `docs/PROTOCOL.md:46-48`；`src/sadiff/data/dgp.py:125-130` | 设计推论（非 bug）：mixture/student_t 中 $w$ 是父变量等权平均，故对 node 4 的两条真边 $(0\to4),(1\to4)$，$J_0/J_1\equiv\sigma_0^{\text{std}}/\sigma_1^{\text{std}}$ 为常数（只有 $w$ 进入条件分布）；gaussian 因两父系数相同（0.6,0.6）也近似成比例。因此这两条边在 J 空间**不是独立可识别的**；不影响 M3 计划指标（Pearson/NRMSE/AUROC），但解释"依赖发现"时不应声称能区分两个父节点。 | 在 M3 报告中注明该设计限制即可，无需改代码。 |
| **F17** | observation | `docs/PROTOCOL.md:199-205`；本评审 §3.8 | informative 规则用同一阈值 $10^{-3}$，但三族 J 随 $\alpha$ 的衰减幂次不同（gaussian $\propto\alpha^1$、student_t $\propto\alpha^2$、mixture $\propto\alpha^3$，实测 1.05/1.93/3.08），故同一阈值对应的截断噪声区间随族不同（排除 0 / 5 / 1 个尺度）。这是协议已预注册的"逐族 mask"，但 headline 的跨族平均实际上是在不同噪声区间上平均，解释时须谨慎。 | M3 报告同时给逐族结论（协议 §6 已要求）。 |

> 备注：F1–F14 中没有任何一条改变 M0 已提交的数值结论；重跑与独立参考均支持报告的定量结果。

---

## 3. 独立推导与数值证据

### 3.1 DGP 与混合分布矩匹配代数（对应审查任务 1、4 的一部分）

**独立推导（从 PROTOCOL §1.2 出发，未看实现）**

混合创新 $\eta=\varsigma\left[\mu_c+\sqrt{v}\,\xi\right]$，其中 $\pi=\sigma(c_m\tanh w)=1/(1+e^{-c_m\tanh w})$，$\mu_1=M(1-\pi)$，$\mu_2=-M\pi$，$v=1-M^2\pi(1-\pi)$。则

- 均值：$\pi\mu_1+(1-\pi)\mu_2=\pi M(1-\pi)-(1-\pi)M\pi=0$；
- 二阶：$\pi(\mu_1^2+v)+(1-\pi)(\mu_2^2+v)=\pi(1-\pi)M^2+v=1$；
- 三阶中心矩：$\pi\mu_1^3+(1-\pi)\mu_2^3=M^3\pi(1-\pi)(1-2\pi)$ ⇒ 偏度 $\gamma_3=M^3\pi(1-\pi)(1-2\pi)$（依赖 $w$，在 $\pi=1/2$ 处为 0，符号随 $w$ 翻转）；
- 四阶：$\mathbb E[\eta^4]=M^4\pi(1-\pi)[1-3\pi(1-\pi)]+6vM^2\pi(1-\pi)+3v^2$（峰度亦依赖 $w$）；
- 合法性：$v\ge 1-M^2/4=0.4375>0$。

**数值核对（`rev_dgp.py`）**

- 代数层：$w\in[-3,3]$ 共 9 点，$\max|\mathbb E[\eta]|=2.8\times10^{-17}$，$\max|\mathrm{Var}-1|=0.0$，$\min v=0.4375$。
- 代码采样层（`SyntheticDGP._innovation`，每点 $2\times10^5$ 抽样）与解析式对比（示例）：

| $w$ | $\pi$ | 偏度 MC / 解析 | 峰度 MC / 解析 | 均值 MC | 方差 MC |
|---:|---:|---:|---:|---:|---:|
| −3 | 0.1202 | +0.2605 / +0.2712 | 3.2069 / 3.1956 | +0.0020 | 1.0067 |
| −1 | 0.1790 | +0.3204 / +0.3184 | 3.0958 / 3.0880 | +0.0012 | 0.9981 |
| 0 | 0.5 | +0.0024 / 0 | 2.3674 / 2.3672 | +0.0041 | 0.9983 |
| +1 | 0.8210 | −0.3234 / −0.3184 | 3.0850 / 3.0880 | +0.0000 | 1.0019 |
| +3 | 0.8798 | −0.2733 / −0.2712 | 3.2050 / 3.1956 | −0.0005 | 0.9975 |

（MC 偏差均在 $n=2\times10^5$ 的抽样误差内；均值/方差与 $w$ 无关成立。）

**父加权 $w$（PROTOCOL §1.1，`dgp.py:125-130`）**：独立核对 `w_weights` 矩阵——node 2：`{0:1.0}`；node 3：`{1:1.0}`；node 4：`{0:1/√2, 1:1/√2}`（=0.70710678…）；source 0/1 行全 0。与 PROTOCOL "单父节点即 $w=x_{t-1,j}$；无父取 0" 完全一致。

**族别位置映射（`dgp.py:74-90`、`oracle.py:66-97`）**：gaussian 的条件位置含父线性项（$b$ 系数）；mixture/student_t 的标准空间位置只含 $\phi\,y_{\text{own}}$，父依赖只进入 $w$（高阶矩/尺度）。逐行核对一致；标准化变换的精确性见 §3.2。

### 3.2 标准化空间的精确性（任务 1、5、8）

对三种族、5 个目标节点、每节点 3 个随机条件、每条件 33 个 $y_{\text{std}}\in[-4,4]$，我按 PROTOCOL §1.2 直接实现**原始空间**条件密度 $p_{\text{raw}}(y_{\text{raw}}|c_{\text{raw}})$，然后用 Train 拟合的 $(\mu_i,\varsigma_i^{\text{std}})$ 变换，比较

$$
\log p_{\text{std}}^{\text{code}}(\tilde y|\tilde c)\quad\text{vs}\quad \log p_{\text{raw}}^{\text{mine}}(\mu_i+\varsigma_i^{\text{std}}\tilde y\;|\;\mu+\varsigma^{\text{std}}\odot\tilde c)+\log\varsigma_i^{\text{std}} .
$$

结果（`rev_transform.py`，最大绝对差）：gaussian **1.07e-14**；mixture **2.13e-14**；student_t **3.55e-15**。即 Oracle 的标准化参数（loc/scale、π/μ/var、尺度 $\varsigma e^{a\tanh w}/\varsigma_i^{\text{std}}$）与理论仿射变换一致到浮点精度，不存在"参数变换错误"。

矩的 Monte-Carlo 复核（原始空间抽 400k、变换到标准空间）：均值/方差与 `params_std` 解析矩差 ≤ 4e-3 / 1.2e-2（抽样误差）；student_t 的偏度 MC 噪声达 0.2（$t_5$ 三阶矩存在但三阶矩的方差无穷，属预期，不是变换错误；其密度已由上面的 1e-14 级精确性验证）。

### 3.3 加噪密度 $p_\sigma(u|c)$ 与 Score（任务 2）

对三种族、**全部 5 个目标节点 × 全部 20 个冻结噪声尺度**、每个 (节点,尺度) 取 2–3 个 Val 真实条件与真实前向样本 $u=\alpha y+\sigma\varepsilon$，分别计算：

- **reference-gauss**：解析卷积 $\mathcal N(u;\alpha loc,\alpha^2\varsigma^2+\sigma^2)$（独立实现）；
- **reference-mixture**：逐分量直接数值卷积 $\int\sum_k\pi_k\mathcal N(y;\mu_k,v_k)\,\mathcal N(u;\alpha y,\sigma^2)\,dy$（`quad`，不以代码闭式为参考）；
- **reference-tvar**：直接对 $t$ 变量积分 $\int f_\nu(t)\,\mathcal N(u;\alpha(loc+\varsigma t),\sigma^2)\,dt$（区间按高斯因子宽度自适应选取，且与下面的 g 积分互为独立校验）；
- **reference-gvar / Wvar**：对潜变量 $G\sim\Gamma(\nu/2,1)$ 的尺度混合积分 $\int\Gamma(g)\mathcal N(u;\alpha loc,\alpha^2\varsigma^2\nu/(2g)+\sigma^2)dg$，以及在 $W=\nu/(2G)$（逆 Gamma）空间里的独立积分。
- Score 参考：gaussian/mixture 用独立参考密度的中心差分（$h=10^{-4}$）；student_t 另用**无 FD** 写法 $s=\left[\int f(y)\mathcal N'(\cdot)dy\right]/\left[\int f(y)\mathcal N(\cdot)dy\right]$。

**结果（全 5 节点 × 20 尺度）**

| 族 | 加噪密度最大相对误差 | Score 最大绝对误差（独立参考） | 备注 |
|---|---:|---:|---|
| gaussian | **8.1e-16** | **7.7e-12** | FD 参考本身受 $h$ 限制 |
| mixture | **9.3e-16** | **1.1e-8** | FD 参考限制 |
| student_t | **1.9e-6**（3 样本/节点/尺度时为 3.3e-6） | **1.3e-6**（3 样本口径 3.3e-6） | 见 F1 的尾部例外 |

- **Student-t 两种独立积分互相印证**：t 变量积分 vs Gamma 尺度混合积分（同一参数）最大相对差 **9.1e-16**；Gauss–Laguerre(64) 与 128 的相对差 **7.5e-6**，与"128 点误差 ~1e-6"一致。MATH §3.3 的 128 节点公式 $V_i=\alpha^2\varsigma^2\nu/(2x_i)+\sigma^2$、$W_i=w_ix_i^{a-1}/\Gamma(a)$ 与代码完全一致。
- **GL 权重归一**：$\sum_iW_i-1=-3.36\times10^{-7}$（128 点）；64/200 点分别为 $-1.9\times10^{-6}$/$-1.1\times10^{-7}$；这正是高噪声端（$\alpha\to0$）密度相对偏差 $\approx4\times10^{-7}$ 的来源（Score 因 softmax 归一化不受影响）——符合 MATH "<1e-6" 的表述。
- **极端噪声尺度**（任务要求）：$k=0$（$\alpha=0.997204,\sigma=0.074730$）与 $k=19$（$\alpha=0.074730,\sigma=0.997204$）均包含在上表统计中；两族的闭式在此精度不变，student_t 在 $k=0$ 端误差 ~1e-13 级、$k=19$ 端 ~4e-7 级（典型样本；尾部样本见 F1）。
- **任意参数**（模拟 M1 Teacher 可能产生的 4 分量混合、无关 $\pi/\mu/v$）：gaussian 5.6e-16 / mixture 1.8e-14 / student_t 2.0e-6（密度），Score 4.0e-11 / 1.2e-10 / 3.1e-6——代码的混合/高斯/GL 通用路径没有"只对 DGP 特例成立"的隐患。
- **MATH §3 卷积恒等式** $p_\sigma(u|c)=\frac1\alpha\mathbb E_{z\sim\mathcal N(0,1)}[p((u-\sigma z)/\alpha|c)]$：数值最大相对误差 **6.2e-16**。
- **Score 自洽（M0 报告口径）**：我重跑 M0 得到 `score_fd_max_abs_err` = 1.61e-10 / 1.31e-10 / 1.06e-9（与报告/JSON 完全一致）。
- **Score 参数化与 DSM 最优性（任务 2 的"可比较性"数学基础）**：独立计算 Tweedie 恒等式 $\varepsilon^*(u,c,\sigma)=-\sigma s(u;\sigma,c)$，三种族最大偏差：gaussian **2.2e-16**、mixture **1.4e-15**、student_t **8.8e-7**（后者来自 GL 数值误差）。即"$- \varepsilon/\sigma$ 参数化的最优解 = Oracle Score"在 M0 定义的分布族上成立（`rev_dsm.py`）。

**F1 的尾部证据**（`rev_final_checks.py`、`rev_t_worst2.py`；参考值同时由 t 变量积分与 W 空间积分给出，二者差 1e-16 级）：

| 位置 | $u$ | 代码 log p | 独立参考 log p | 差 | Score 差 | GL128 相对密度误差 | GL256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| level 10, node2（真实样例） | +5.504 | −11.35 | −11.34 | 8.7e-3 | 1.8e-2 | 8.7e-3 | 3.9e-5 |
| level 17, node1（真实样例） | −4.185 | −10.41 | −10.40 | 1.4e-3 | 9.4e-3 | 1.4e-3 | 8e-4 |
| level 14, node0（真实样例） | −4.220 | −9.45 | −9.44 | 1.6e-3 | 5.8e-3 | 1.6e-3 | 2.3e-5 |
| level 19（$\alpha$=0.075）, 任意参数 probe | −8 | — | — | 8.3 | 7.1 | — | — |
| level 0, 任意参数 probe | −8 | −12.17 | −12.15 | 1.5e-2 | 2.4e-2 | — | — |

实际 M3 式评价抽样（每节点/尺度 2048 个 val 样本）中 $\max|u|$：gaussian 4.78、mixture 4.28、student_t 6.91；最坏样本的密度/Score 误差见上表——影响在平均指标中可忽略（见 F1）。

### 3.4 Score Jacobian（任务 3）

**独立实现**：从 PROTOCOL/MATH 公式自行实现标准空间条件参数与加噪 Score（GL 节点用 scipy `roots_genlaguerre(128)`，与代码的 numpy `laggauss` 不同源），对 $c$ 做 autograd 得 $J$；并与中心差分（$h=10^{-6}$）比较。**全部 5 目标节点、全部 20 尺度。**

| 族 | 代码 $J$ vs 独立实现 $\max|\Delta J|$ | 独立实现 $J$ vs FD$\max|\Delta J|$ | Gaussian 解析式 $\max|\Delta J|$ | 非边 $\max|J|$ | 真边列 $\max|J|$ 范围（20 尺度×5 节点） | own-lag $\overline{|J|}$ 范围 |
|---|---:|---:|---:|---:|---:|---:|
| gaussian | 1.1e-16 | 4.1e-10 | 1.1e-16 | **0.0**（逐位） | 1.84e-2 – 0.672 | 3.0e-2 – 0.963 |
| mixture | **0.0**（逐位） | 6.4e-10 | — | **0.0**（逐位） | 1.42e-4 – 1.792 | 3.0e-2 – 1.179 |
| student_t | 1.4e-13 | 5.7e-10 | — | **0.0**（逐位） | 7.72e-3 – 3.046 | 3.0e-2 – 2.225 |

- **Gaussian 解析式**（独立重推）：$s=- (u-\alpha\,loc_{\text{std}})/V$，$loc_{\text{std}}=\sum_jW_{ij}(\mu_j+\varsigma_j^{\text{std}}c_j-\mu_i)/\varsigma_i^{\text{std}}$，$V=\alpha^2(\varsigma_i/\varsigma_i^{\text{std}})^2+\sigma^2$，故
  $$J_j=\frac{\alpha}{\alpha^2(\varsigma_i/\varsigma_i^{\text{std}})^2+\sigma^2}\cdot W_{ij}\frac{\varsigma_j^{\text{std}}}{\varsigma_i^{\text{std}}},\qquad W_{ij}=b_{j\to i}\ \text{或}\ \phi_i.$$
  代码与解析式最大差 1.1e-16（`rev_jacobian.py`）。
- **非边为精确零的数学原因**（任务要求解释）：条件密度 $p(y|c)$ 只通过 (i) 目标自身滞后 $c_i$、(ii) 父加权 $w=\sum_{j\in Pa(i)}c_j/\sqrt{|Pa|}$（mixture/student_t）、(iii) 父线性组合（gaussian）依赖 $c$；对其它 $c_j$，$p_\sigma(u|c)$ 与 $s$ 在解析上恒等不变，故 $\partial s/\partial c_j\equiv0$。autograd 依赖图中该维度无路径，返回**逐位 0.0**（实测 0.0，非"小量"）。
- **真边非零**：mixture 通过 $\partial s/\partial\pi\cdot\pi'(w)$，student_t 通过 $\partial s/\partial\varsigma\cdot\varsigma'(w)$，gaussian 通过 $\partial s/\partial loc\cdot b$。实测在**所有** 20 个尺度上真边列 $\max|J|>0$；高噪声端 mixture 最小（1.42e-4，$\alpha=0.075$ 时），故 M0 的"真边非零"检查锚定在低噪声端、并把高噪声端作为诊断（`m0.py:137-146`）是合理的。另做**非退化性**检查：即使 $w=0$（$\pi=0.5$ 对称点），mixture 的父 Jacobian 仍非零（level 0 平均 1.24；level 19 平均 7.5e-5）。
- **batch vs 逐目标**：`batch_noised_score_and_jacobian` 与逐节点循环完全一致（$\Delta S=\Delta J=0$，mixed targets）；**逐样本** $\alpha,\sigma$（1-D 与 (B,1) 两种形状）也与循环完全一致（0 差异）——M3 若按样本给噪声尺度可放心使用。
- **float32 条件输入**：`Oracle.params_std` 内部上采样到 float64；用 float32 输入的条件与 float64 条件相比 Score 差 ≤1.1e-8、$J$ 差 ≤2.5e-9（可接受；M0 数学测试强制 float64）。
- **报告数字复现**：用独立 J 在同样 Val 样本上重算 M0 的 `level_rms_cross`，与已提交 JSON 的相对差 gaussian 1.4e-16 / mixture 0.0 / student_t 2.7e-13；AUROC 均 1.0000，`min_true_edge_D` 等一致（`rev_sensitivity.py`）。

### 3.5 "依赖机制"统计结论（任务 4）

大样本轨迹（每族 100k 步，burn-in 200；`rev_dgp.py`）：对目标节点 2（父 = 节点 0）按父值分 8 箱，计算去自滞后残差 $r=x_{t,2}-0.5x_{t-1,2}$：

| 族 | $\mathbb E[r\mid\text{父}]$ 实测 vs 预测 | $\mathrm{Var}(r\mid\text{父})$ | 偏度随父变化 | $\mathrm{corr}(w,r)$ | $\mathrm{corr}(w,r^2)$ |
|---|---|---|---:|---:|---:|
| gaussian | −0.815…+0.849 vs 0.8×父（预测 −0.824…+0.829） | 0.987–1.059（恒定） | ≈0（±0.05） | **+0.456** | −0.000 |
| mixture | ≤0.015（与父无关） | 0.979–1.012（与父无关） | **+0.322 → −0.299**，与解析 $M^3\pi(1-\pi)(1-2\pi)$ 吻合 | +0.001 | −0.003 |
| student_t | ≤0.026（与父无关） | **0.306 → 8.893**，与 $\exp(2a\tanh w)\cdot\nu/(\nu-2)$ 预测 0.317→8.893 吻合 | ≈0（±0.1，噪声） | +0.004 | **+0.259** |

节点 4（两个父，$w=(x_0+x_1)/\sqrt2$）重复同样检验，结论相同：gaussian 均值线性于 $0.6(x_0+x_1)$；mixture 均值/方差不随 $w$ 变、偏度 ±0.31；student_t 均值不变、方差 0.35→7.85（预测 0.356→8.13 量级一致）。**PROTOCOL §1.2 与 M0 报告的三条机制声明全部成立**，且"低阶统计量（均值/方差/相关）看不出 mixture 依赖、student_t 只能靠二阶看出"这一设计意图成立（mixture 的 $\mathrm{corr}(w,r^2)\approx0$，student_t 为 0.26）。未发现文档与代码的不一致；报告 §3 用词"等权平均（除以 √|Pa|）"严格说是"求和后除以 √|Pa|"（与 PROTOCOL 公式一致），仅措辞可更精确，不计入 findings。

### 3.6 划分与标准化（任务 5）

- 四个划分种子：`{train:10001, cal:20001, val:30001, test:40001}`（+实验 seed），互不相同；形状 12000/4000/4000/4000 × 5，与 `base.yaml` 一致。
- 标准化：`Standardizer.fit(train)` 与 `raw["train"].mean(axis=0)`/`std(axis=0)`（ddof=0）逐位相等（Δ=0.0）；四个划分都用同一组 Train 统计量变换；标准化后 train 逐节点均值 |·|≤2.2e-16、std 偏差 ≤5.1e-15（gaussian/mixture/student_t 与已提交 JSON 一致）。**无 val/test 统计量泄漏**。
- 对齐：`sample_conditions`/`sample_batch` 的 `cond = x[t-1]`、`values = x[t, target]` 用直接数组索引逐元素核对，完全一致；$t\in[1,T-1]$。
- 划分独立性（轨迹层面）：Train 与 cal/val/test 的最大 |Pearson| 0.028–0.063（3 族），且不同划分种子产生不同轨迹；`build_splits` 对重复种子会报错。**Calibration 在 M0 只生成未使用**，符合协议。
- 同 seed 可复现：`build_splits` 两次结果逐位相同（由测试与我的独立运行确认）。

### 3.7 冻结参数一致性（任务 6）

用脚本从 `docs/PROTOCOL.md` **解析** DGP 表与划分表（而非手抄），与 `configs/base.yaml`、`docs/MATH.md`、`src/` 常量逐项比较（`rev_config.py`）：

- DGP：节点 5；$\phi=(0.6,0.5,0.5,0.4,0.5)$；scale $=(0.5,0.5,1,1,1)$；边 $(0\to2,0.8),(1\to3,0.9),(0\to4,0.6),(1\to4,0.6)$；mixture $c_m=2.0,M=1.5$；student $\nu=5,a=1$ —— **全部一致**。
- 划分：12000/4000/4000/4000，seed_base 10001/20001/30001/40001，burn-in 200 —— **一致**。
- VP：$K=20$，$\theta_k=(k+1)\pi/42$，$\sigma_k=\sin\theta_k$，$\alpha_k=\cos\theta_k$；$\sigma\in[0.0747300936,0.9972037972]$，$\alpha$ 同区间；$\alpha^2+\sigma^2-1$ 最大偏差 1.1e-16 —— **与 PROTOCOL §2/§9、MATH §8 一致**；代码 `VPSchedule` 网格与公式逐点一致（差 0）。
- Teacher（4 分量、[128,128] SiLU、2000 步、batch 512、lr 2e-3、wd 1e-4、clip 5.0、logς∈[−8,3]）、Diffusion（[128,128]、σ-Fourier 8、node embedding 8、3000 步、batch 512、lr 2e-3、wd 1e-4、clip 5.0、DSM 权重 1、$W=I$）、eval（2048 样本、headline 尺度 {2,9,16}、噪声带 [0,7)/[7,14)/[14,20)）、M3 λ 网格 {1e-3,3e-3,1e-2,3e-2,1e-1} 与 ≤5% 退化、A/B/C/D 臂映射 —— **全部一致（0 处不匹配）**。
- 代码常量：`GL_NODES=128`、`m0.fd_h=1e-5`、`tol_fd_score=1e-6`、`tol_fd_jac=1e-5`、`tol_t_density=1e-4`、`n_pairs=2000`、threshold=1e-3 —— 与配置/协议一致。
- 配置哈希：对已提交 `configs/m0_foundation.yaml` 重算 SHA-256 = `1360aadaca8db7aefe32d8a53f00d375ca02da8e7e8be006835e8434cd80bfd5`，与报告/JSON 一致。
- **所有"不一致"集中在文档/报告层**（见 F4/F7/F8/F9/F10/F12/F14），不存在 DGP 参数或评价定义被静默改动的情况：`git` 中 `base.yaml`、`m0_foundation.yaml` 在 M0 提交后到工作树变化前无改动。

### 3.8 informative 噪声尺度规则（任务 7）

- **定义时点**：PROTOCOL v1.1 §6 预注册；M0 阶段没有任何模型 Test 结果（M1–M3 代码尚不存在），因此不存在"用 Test 结果定义 mask"的可能；mask 只使用 Val 的 Oracle $J$。由于 PROTOCOL、代码、M0 结果首次出现在同一 commit（`43852da`），git 无法证明"协议条文早于结果值"的时间先后；但逻辑上无选择机会（无 Test 指标可供选择），可判为满足"预注册在 Test 使用之前"。
- **实现与文档一致**：`m0.py:198-217` 的 $\mathrm{RMS}_k=\sqrt{\mathbb E_{\text{样本},i}\sum_{j\ne i}J_j^{\ast2}}$ 与 PROTOCOL §6 公式一致（我另行实现该公式，与 JSON 的 `level_rms_cross` 相对差 ≤2.7e-13）。
- **实现结果**：gaussian 全部 20 个尺度 informative；mixture 0–14（15–19 排除）；student_t 0–18（19 排除）——与 JSON/报告 §7.2 一致。
- **稳定性**（协议未规定估计样本量/种子，故必须检验）：5 次独立 Val 抽样（每次每节点 2000 样本）与"全 Val 轨迹（每节点 3999 时间点）"估计，得到的 mask **完全相同**（20/15/19）；接近阈值的尺度：mixture level 14 = 1.22e-3（5 次抽样均值；已提交报告的固定抽样为 1.243e-3；比阈值高 ~22%，多次抽样相对 std 1.7%）、level 15 = 6.8e-4；student_t level 18 = 1.75e-3、level 19 = 4.4e-4。**mask 对抽样波动稳健**，不存在"临界翻转"风险。
- **方法学评价**：用 Oracle 的 cross-RMS 排除"理论上条件敏感性已可忽略"的尺度是自洽的；但阈值 1e-3 是任意但已预注册的量纲阈值，且三族 $J$ 随 $\alpha$ 的衰减幂次不同（见下），同一阈值对应不同噪声截断，故 headline 的跨族平均是在不同噪声区间上平均——这一点应在 M3 报告中显式说明（非阻塞，见 F17）。
- **衰减幂次验证**（任务 2 的"$\alpha$ 幂次"声明）：对 levels 14–19 拟合 $\log\mathrm{RMS}$ vs $\log\alpha$，斜率 gaussian **1.045**、mixture **3.082**、student_t **1.926**，与解析预期 1、3、2 完全吻合（gaussian：$\alpha\,m_1'/\sigma^2$；mixture：$\alpha^2m_2'=0$ 故从三阶矩 $\alpha^3u^2m_3'$ 起；student_t：$\alpha^2u\,m_2'$）。这既验证了"按 $\alpha$ 幂次衰减"，也解释了 mask 的族间差异。

### 3.9 可复现性与全流程重跑（任务 6、7 的证据链）

- 从 committed 状态导出（`git archive 43852da`）到临时目录：`pytest` **59 passed in 6.79s**；配置哈希与报告一致。
- 用**当前代码**重跑 `experiments.m0.run`（输出重定向到 `C:\...\Temp\m0_math_review\rerun\`，不触碰仓库）：与已提交 `reports/results/m0_foundation.json` 的 `families` 全部字段 **0 差异**；`m0_oracle_sensitivity.csv` 60 行 × 9 列 **0 差异**；逐族 AUROC=1.0，`all_pass=true`（`rev_rerun_m0.py`）。
- 结论：报告 §5 的数字与当前代码严格对应；F3 的 commit 记录问题不影响数值可信度。

### 3.10 单元测试未覆盖路径的 bug 排查（任务 8）

- **形状/广播**：逐样本 alpha/sigma 为 `(B,)`、`(B,1)` 时 batch 接口与逐节点循环逐位一致；u/cond 的 `.view(-1,1)`/`.squeeze(-1)` 路径在 B=1、混合 target 下无广播错误；`_col` 对标量、`(B,)`、0-dim tensor 均正确。
- **dtype**：M0 数学路径强制 float64；float32 条件输入被 `params_std` 上采样，误差 ~1e-8（可接受）。未发现 dtype 泄漏。
- **归一化**：mixture 的 $\pi$（sigmoid 或 softmax）恒和为 1；`conditional_log_prob` 的 mixture `logsumexp` 与 score 的 `softmax` 使用同一 log 权重，无归一化不一致；`log(pi+1e-30)` 仅在极端 0 权重时生效，无实际影响。
- **logsumexp/下溢**：student_t 在全 20 尺度、$u$ 到 ±8 的范围内无 NaN/Inf；log-domain 实现正确；尾部精度问题见 F1（是精度而非溢出）。
- **`_math_checks`**：FD 检查覆盖 4 个尺度 × 5 节点 × 64 样本；`nonedge_zero_pass` 实际为逐位 0；`true_edge_nonzero_pass` 的锚点选择（level 0 最大 + 全尺度最大）合理；未发现自洽性测试之外的隐藏错误。
- **其他**：`_split_audit` 的 test 读取（F2）；`m0.val_split` 未使用（F12）；`RunContext` 回退路径（F13）；`build_splits` 未做"轨迹逐元素不同"运行时断言（F15）；`noised_score` 只接受 Tensor（列表输入报 `AttributeError`，属文档约定，非 bug）。
- **未发现**：错误的混合权重归一化、logsumexp 误用、标准化下的错误参数变换、Jacobian chain-rule 符号错误、batch/逐样本身份混淆。

---

## 4. 未能验证的内容与原因

1. **M1–M3 的模型/损失实现**：M0 冻结状态只有 `models/schedule.py`；`losses/`、`targets/`、`trainers/`、`diagnostics/` 不存在。因此任务书中"DSM 与 Jacobian 损失在同一 target/condition/noise-scale/score 参数化下可比"这一**核心约束无法在 M0 验证**（只能验证 Oracle 侧：见 §3.3 的 Tweedie 一致性与 $s=-\varepsilon/\sigma$ 定义）。这应在 M2/M3 用"同一 $(i,c,\sigma,\varepsilon,u)$ 下 $J_\theta=-\frac1\sigma\partial_c\varepsilon_\theta$ 与 $J_{\text{target}}$ 同口径"的单元测试闭环（MATH §4.3、§6.1 已写出公式）。
2. **λ_J pilot、A/B/C/D 臂、Teacher/checkpoint 选择（Val-only）、mask 的 M3 使用**：代码不存在，无法验证；只能确认协议/配置中的定义没有自相矛盾（F4/F5/F6 为相关风险）。
3. **PROTOCOL v1.1 条文与 M0 结果的时间先后**：二者在同一 commit；git 无法证明预注册时间。但 M0 无任何模型 Test 指标，故不存在"用 Test 结果反推 mask"的实际机会。
4. **Student-t GL 的"全局"精度**：只能给出真实样本范围（Val 抽样、20 尺度）内的经验上界与尾部反例；无法对任意 $u$ 给出统一误差界（F1 已给出边界特征）。
5. **GPU/float32 训练数值**：M0 不涉及；训练期 float32 下 Oracle 目标是否需要 float64 计算，属 M2/M3 的工程细节，未评审。
6. **Calibration 划分的用途**：协议只说"预留给后续 Null 校准"；M0–M3 是否真的用不到，需 M3 结束后回看（M0 未使用，已核实）。

---

## 5. 放行建议

- **对 M1 的 gate**：数学基础**放行**（PASS-WITH-MINOR）。M1 可以启动；建议在 M1 报告中顺带闭环 F7–F9（报告数字）、F12/F14（配置/文档与测试对应关系）这类低成本项。
- **进入 M2 前**：确认 M1 的 Teacher 加噪 Score 与 Jacobian 在 M0 定义的同一口径下实现，并补"loss 可比较性"单元测试（§4.1）。
- **进入 M3 前必须闭环**：F1（精度声明与尾部测试）、F2（Test 读取）、F3（结果绑定 commit）、F4（$D$ 记号）、F5（mask 冻结）、F6（λ 占位符）——这些都直接关系到 M3 headline 的可信度/可追溯性。
- **工作树合并前**：修复 M1 WIP 引入的 `tests/test_splits.py::test_sample_conditions_fixed_target` 失败（改用 val/cal 或显式 `allow_test=True`），并注意 `m0.py` 的 threshold 配置源改动（`m0_foundation.yaml` 仍写 `m0.informative_rms_threshold`，代码已改读 `eval.informative_rms_threshold`；数值同为 1e-3，但配置哈希会变，若重跑 M0 需同步更新报告哈希/结果）。

---

## 附录 A：证据脚本与输出

全部在 `C:\Users\admin\AppData\Local\Temp\m0_math_review\`（仓库外，未修改仓库源码/测试/文档/报告）：

| 脚本 | 内容 | 关键输出文件 |
|---|---|---|
| `rev_setup.py` | 三种族 split 构建/审计、缓存、配置哈希 | `rev_splits.json`、`splits_cache/` |
| `rev_dgp.py` | 混合矩代数、w 权重、100k 步依赖机制统计 | `rev_dgp.json` |
| `rev_density2.py` | 加噪密度/Score vs 独立参考（5 节点×20 尺度；含 generic 参数） | `rev_density2.json` |
| `rev_t_score.py` | Student-t 无 FD Score 参考、全 20 尺度误差分布 | `rev_t_score.json` |
| `rev_gl_diag.py` / `rev_t_worst2.py` | GL 权重归一、t/W 空间交叉参考、尾部反例 | 终端输出 |
| `rev_jacobian.py` | J 三方差分/解析/结构零/真边/batch | `rev_jacobian.json` |
| `rev_sensitivity.py` | 报告数字复现、mask 稳定性、$\alpha$ 衰减指数 | `rev_sensitivity.json` |
| `rev_transform.py` | 标准化仿射的密度精确性、矩 MC 复核 | `rev_transform.json` |
| `rev_dsm.py` | Tweedie/DSM 一致性与 $w=0$ 非退化 | `rev_dsm.json` |
| `rev_config.py` | PROTOCOL/MATH/config/code 冻结参数交叉核对 | `rev_config.json` |
| `rev_rerun_m0.py` | 全流程重跑 vs 已提交 JSON/CSV | 终端输出 |
| `rev_edge.py`、`rev_final_checks.py` | 逐样本尺度、float32、尾部边界、实际 $u$ 范围 | 终端输出 |

## 附录 B：关键数字速查

- 独立实现 vs 代码：Score max |Δ| 8.2e-14（三族）；$J$ max |Δ| 1.4e-13。
- 密度：gaussian 8.1e-16、mixture 9.3e-16、student_t 1.9e-6（典型样本）；Score：7.7e-12 / 1.1e-8 / 1.3e-6。
- 非边 $J$：**0.0（逐位）**；真边列 max：gaussian ≥1.84e-2、mixture ≥1.42e-4、student_t ≥7.72e-3（全部 20 尺度）。
- batch vs 循环：Δ=0.0；逐样本 $\alpha,\sigma$：Δ=0.0。
- 混合矩：均值 0（2.8e-17）、方差 1（0.0）；偏度/峰度与解析差 ≤0.01（20 万抽样）。
- 机制：mixture $\mathrm{corr}(w,r^2)\approx0$ / student_t 0.259；gaussian 残差均值斜率 0.8；student_t 方差 0.306→8.893（预测 0.317→8.893）。
- mask：20/15/19 个尺度（gaussian/mixture/student_t），5 次抽样 + 全 Val 均一致。
- 重跑：JSON 家族块 0 差异、CSV 0 差异、committed 测试 59 passed、config hash `1360aad…`。

# Phase II — Sensitivity-Aware Conditional Diffusion (M0–M3)

**状态**：M0–M3 开发与实验框架（不进入因果图阶段）。
**依据**：项目任务书（Sensitivity-Aware Conditional Diffusion for Causal Anomaly Detection，
M0–M3 阶段）+ 本目录 `docs/PROTOCOL.md`（本阶段冻结协议）与 `docs/MATH.md`（数学定义与推导）。
**与仓库其它内容的关系**：本目录是独立、干净实现的新框架（不从 `code/`、`phase1/` 直接 import），
只沿用 Phase-I 已冻结的 DGP 思想与"条件敏感性 → 依赖"研究问题。

## 里程碑

| 里程碑 | 内容 | 报告 |
|---|---|---|
| M0 | 基础目录；Gaussian / Mixture / Student-t DGP；Train/Cal/Val/Test 独立轨迹划分；Oracle Score 与 Score Jacobian；数学单元测试 | `reports/M0_report.md` |
| M1 | MDN Teacher；条件密度；加噪条件 Score；Score Jacobian；Teacher vs Oracle 对照 | `reports/M1_report.md` |
| M2 | VP Conditional Diffusion；ε prediction；正确的 Score 转换；DSM Loss；Standard Diffusion Trainer | `reports/M2_report.md` |
| M3 | Jacobian-aware Loss；Oracle-JA；Non-Oracle-JA（Data-driven Teacher）；Jacobian 自动微分；梯度诊断；多噪声尺度评价 | `reports/M3_report.md` |

独立评审记录见 `reviews/`。

## 目录结构

```
phase2/
├── configs/            # YAML 配置（唯一参数来源，含冻结超参）
├── docs/               # PROTOCOL.md（冻结协议）与 MATH.md（数学推导）
├── src/sadiff/         # 实现包
│   ├── data/           # DGP、划分、标准化、Oracle 条件密度/Score/Jacobian
│   ├── models/         # MDN Teacher、VP schedule、ε score network
│   ├── losses/         # NLL、DSM、Jacobian loss
│   ├── targets/        # Oracle-JA / Teacher-JA 伪目标
│   ├── trainers/       # Teacher / Diffusion 训练器（含 checkpoint 选择）
│   ├── diagnostics/    # 梯度诊断、Jacobian 指标
│   ├── evaluation/     # 多噪声尺度评价、依赖矩阵与 AUROC
│   └── experiments/    # M0–M3 实验编排
├── scripts/            # 命令行入口（run_m0.py ... run_m3.py）
├── tests/              # pytest 数学与协议单元测试
├── reports/            # 每个里程碑的报告、运行日志、结果表（入库）
├── reviews/            # 独立评审记录（入库）
└── artifacts/          # checkpoint / 运行 manifest（不入库，可复现）
```

## 复现命令

```powershell
cd D:\第三篇论文\phase2
$env:PYTHONPATH = "src"
python -m pytest tests -q                                  # 全部单元测试
python scripts/run_m0.py --config configs/m0_foundation.yaml
python scripts/run_m1.py --config configs/m1_teacher.yaml --families gaussian mixture student_t --seeds 0 1 2
python scripts/run_m2.py --config configs/m2_diffusion.yaml --families gaussian mixture student_t --seeds 0 1 2
python scripts/run_m3.py --config configs/m3_jacobian.yaml --families gaussian mixture student_t --seeds 0 1 2
```

每次运行都会在 `artifacts/runs/<run_id>/` 保存：解析后的完整配置、Git commit、seed、
checkpoint、训练日志与指标；`reports/` 下保存人类可读汇总。

## 硬性规则（本阶段）

1. 所有关键参数只来自 YAML；运行产物记录配置哈希与 Git commit。
2. 模型 / 损失 / Jacobian / 训练器 / 评价模块解耦，禁止单文件堆叠逻辑。
3. 所有核心数学模块必须有 pytest；关键公式有有限差分/数值积分交叉验证。
4. Train / Cal / Val / Test 为**独立轨迹**；标准化统计量只用 Train 拟合。
5. **不得用 Test 选择 checkpoint、λ 或任何超参数**；Test 只在 M3 最终评价使用一次。
6. 不得静默修改 DGP 参数或评价定义；任何变更必须写入 PROTOCOL 并留下 commit。
7. Non-Oracle 方案中 Teacher 只使用 Train 数据，不使用真实依赖矩阵/边标签，不接触 Test。

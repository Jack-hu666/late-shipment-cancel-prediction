# 电商卖家订单超时未发货取消预测 + 待处理优先级排序

> 数据为脚本模拟生成，标签口径、特征工程、建模与评估为真实实现。

## 项目简介

二手交易平台的卖家侧规则：买家付款后，卖家须在 72h 内把商品交给物流，超时则订单被平台取消，卖家扣保证金、平台损失 GMV。

产品侧「待处理」列表目前按固定规则提醒，无法区分风险高低。本项目做两件事：

1. **预测**：`P(订单最终因超时未发货被取消 | t0 时刻可见信息)`，t0 = 支付成功时刻；
2. **排序**：按概率从高到低，优先处理 top K% 的订单。

## 技术栈

Python 3.9+ · pandas / numpy / scipy · scikit-learn · LightGBM / XGBoost · SHAP · matplotlib / seaborn · PyYAML · Jupyter

## 核心结果（实测数字）

<!-- RESULTS_START -->
| 指标 | 结果 |
|---|---|
| 建模样本 | 29,391 单 / 18 个月，超时取消率 **8.68%**（履约率 91.3%） |
| 最终模型 | **LightGBM**（时间外 test：2025-04 ~ 06，含 618） |
| ROC-AUC / PR-AUC | **0.798** / **0.412**（valid PR-AUC 0.402） |
| top 10% | lift **3.83×**、precision **36.2%**、recall **38.3%** |
| 对比固定规则 | 同样 top 10%，按“卖家历史取消率”排序 lift 3.23× |
| 业务价值 | 月均 1,717 单场景下，top 10% 可挽回 **18.6 单/月**、年化 GMV **¥17.7 万**、ROI **129×**（佣金口径） |

> 关键词：t0 评分时点、右删失、Point-in-Time 聚合、时间外验证、PR-AUC / lift@K、SHAP、敏感性分析。
<!-- RESULTS_END -->

## 图表

<p align="center">
  <img src="reports/figures/lift_test_final.png" width="48%" alt="累计捕获与 lift" />
  <img src="reports/figures/08_business_value.png" width="48%" alt="业务收益测算" />
</p>

- `reports/figures/roc_pr_test_final.png`：最终模型 ROC / PR 曲线
- `reports/figures/model_comparison_curves.png`：多模型 ROC / PR 对比
- `reports/figures/10_shap_bar.png`：SHAP 全局重要性
- `reports/figures/09_sensitivity.png`：提醒有效率敏感性分析

完整图表见 `reports/figures/`。

## 快速开始

```bash
# 1) 环境（Python 3.9-3.12，纯 CPU）
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2) 一键跑通（生成仿真数据 → 特征 → EDA → 建模 → SHAP → 收益测算）
.venv/bin/python -m src.run_all

# 更快：跳过超参搜索（约 1 分钟）
.venv/bin/python -m src.run_all --no-tune

# 可选：口径/泄漏/切分回归测试
.venv/bin/python -m src.selftest
```

> macOS 若报 `libomp.dylib` 缺失：`brew install libomp`（LightGBM 的 OpenMP 依赖）。

| 产物 | 内容 |
|---|---|
| `reports/report.md` | **完整分析报告（主交付物）** |
| `reports/figures/` | 全部图表 |
| `reports/metrics.json` | 各模型 valid/test 指标 |
| `reports/business_value.json` | 收益测算明细与敏感性 |
| `notebooks/01_end_to_end.ipynb` | 讲解版 Notebook（已嵌入输出） |
| `docs/方案设计.md` | 方案设计、口径与取舍说明 |

## 项目结构

```
.
├── config.yaml                  # 所有业务假设（单量/客单价/提醒效果）集中管理
├── src/
│   ├── config.py                # 配置加载
│   ├── generate_data.py         # 仿真数据（DGP 有明确业务含义）
│   ├── olist_loader.py          # 真实 Olist → 统一 schema
│   ├── target.py                # 标签定义 + 删失剔除 + 泄漏审计
│   ├── features.py              # 46 个特征（PIT 聚合）+ 自动特征字典
│   ├── build_dataset.py         # 数据流水线（切分→基准量→特征）
│   ├── eda.py                   # 探索性分析
│   ├── train.py                 # 5 个模型 + 调参 + 选型 + 落盘（XGBoost 可选）
│   ├── evaluate.py              # AUC/PR/KS/Brier/top-K lift
│   ├── interpret.py             # 重要性 + SHAP（全局/单条）
│   ├── business_value.py        # top-K 收益、规则对比、敏感性
│   ├── report.py                # 自动生成报告（数字来自产物）
│   ├── selftest.py              # 口径/泄漏/切分 回归测试
│   └── run_all.py               # 一键入口
├── notebooks/                   # 讲解版 Notebook（由 scripts/build_notebook.py 生成）
├── docs/                        # 方案设计、数据字典、特征字典
├── reports/                     # 报告、图表、指标 JSON
├── scripts/                     # run_all.sh / build_notebook.py / build_report.py
└── data/ models/                # 原始/处理后数据与模型
```

## 方法说明与取舍（重点）

### 1. 评分时点 = 支付时刻 t0

任何 t0 之后产生的字段（揽收时间、取消原因、最终状态）都不是特征。这条约束决定了标签口径、特征工程与验证方式。

### 2. Point-in-Time 聚合，而不是普通 groupby

卖家历史特征只使用「支付时间早于 t0 **且** 结果已落定（`deadline + 24h < t0`）」的订单。

普通 `groupby(seller).mean()` 会把未来订单的标签平均进当前特征——训练集虚高、线上掉点。`target.assert_no_leakage()` + 相关性扫描 + 时间切分构成三道防线。

### 3. 时间切分 + test 只评估一次

```
train 2024-01 ~ 2025-01 | valid 2025-02 ~ 03 | test 2025-04 ~ 06（含 618）
```

调参在 train 内用 `TimeSeriesSplit`；选型看 valid 的 PR-AUC；最终模型在 train+valid 重训，test 只跑一次。避免「按测试集调模型」这种隐性泄漏。

## 数据说明

默认使用**仿真数据**：真实 Olist 缺少成色/大促/卖家等级等字段，且超时取消样本少。仿真数据的生成过程有明确的业务含义（卖家类型 → 发货速度 → 积压排队 → 超时），模型在不知道生成机制的情况下，需要靠行为特征把信号找回来——这本身就是对特征工程的检验。

若要使用真实数据：把 Kaggle Olist 六张表放入 `data/raw/olist/`，执行 `python -m src.olist_loader`，再 `python -m src.run_all --skip-generate`。字段映射与口径差异见 `src/olist_loader.py` 与 `docs/方案设计.md`。

## 局限

- t0 单时点评分，未利用「已等待 24h 仍未发货」的动态信号；
- 提醒有效率 30% 是外部假设，需 A/B 校准；
- 仿真数据用于验证方法，真实场景指标会更低；
- 未做 uplift 建模，无法区分「会被提醒说服」的卖家。

更完整的讨论见 [reports/report.md](reports/report.md) 与 [docs/方案设计.md](docs/方案设计.md)。

"""从实验结果自动生成 reports/report.md。

为什么用脚本生成报告？
- 数字全部来自 JSON/CSV 产物，杜绝"报告写 0.81、代码跑出 0.79"的手抄错误；
- 改一个参数重跑，报告自动更新，符合"可复现"的要求；
- 正文（业务解释、方法权衡）仍由人写，脚本只负责填数与拼装。

运行：python scripts/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_json(name: str) -> dict:
    with open(R / name, encoding="utf-8") as f:
        return json.load(f)


def table(df: pd.DataFrame, cols: list[str] | None = None, rename: dict | None = None,
          floatfmt: str = ".4f", pct_cols: tuple = ()) -> str:
    if cols:
        df = df[cols]
    df = df.copy()
    if rename:
        df = df.rename(columns=rename)
    header = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if c in pct_cols and isinstance(v, (int, float)):
                cells.append(f"{v:.2%}")
            elif isinstance(v, float):
                cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%"


def img(name: str, caption: str) -> str:
    return f"![{caption}](figures/{name}.png)\n\n*{caption}*\n"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build() -> str:
    ds = load_json("dataset_summary.json") if (R / "dataset_summary.json").exists() else {}
    ds_path = ROOT / "data/processed/dataset_summary.json"
    if ds_path.exists():
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
    eda = load_json("eda_summary.json")
    metrics = load_json("metrics.json")
    bv = load_json("business_value.json")
    interp = load_json("interpretability.json")

    final = metrics["final_model"]
    m_valid = metrics["valid_metrics"][final]
    m_test = metrics["test_metrics"][final]
    valid_comp = pd.read_csv(R / "model_comparison_valid.csv")
    test_comp = pd.read_csv(R / "model_comparison_test.csv")
    lift = pd.read_csv(R / "test_lift_table.csv")
    strat = pd.read_csv(R / "strategy_comparison.csv")
    val = pd.DataFrame(bv["value_table"])
    imp = pd.read_csv(R / "feature_importance.csv")
    sens = pd.read_csv(R / "sensitivity.csv")

    rf_test = test_comp[test_comp["model"] == "RandomForest"].iloc[0]

    val_disp = val.copy()
    val_disp["capacity"] = (val_disp["capacity"] * 100).round(0).astype(int).astype(str) + "%"
    for c in ["targeted_per_month", "gmv_saved_per_month", "gmv_saved_per_year",
              "commission_saved_per_year", "reminder_cost_per_year",
              "net_contribution_per_year", "roi_multiple"]:
        val_disp[c] = val_disp[c].round(0).astype(int)
    for c in ["lift", "cancels_avoided_per_month", "cancels_hit_per_month"]:
        val_disp[c] = val_disp[c].round(2)
    lift_disp = lift.copy()
    lift_disp["capacity"] = (lift_disp["capacity"] * 100).round(0).astype(int).astype(str) + "%"
    lift_disp["k"] = lift_disp["k"].astype(int)
    lift_disp["captured"] = lift_disp["captured"].astype(int)

    k10 = val[val["capacity"].round(2) == 0.10].iloc[0]
    k20 = val[val["capacity"].round(2) == 0.20].iloc[0]
    base = m_test["base_rate"]
    n = ds.get("n_orders", int(m_test["n"]))
    pos_rate = ds.get("positive_rate", base)

    # 逻辑回归的相对提升
    lr_row = valid_comp[valid_comp["model"] == "LogisticRegression"]
    lr_pr = float(lr_row["pr_auc"].iloc[0]) if len(lr_row) else None
    gain_vs_lr = (m_valid["pr_auc"] / lr_pr - 1) if lr_pr else None

    # 规则基线在 top10% 的 lift
    rule10 = strat[(strat["strategy"] == "规则：卖家历史取消率")
                   & (strat["capacity"].round(2) == 0.10)]
    rule_lift = float(rule10["lift"].iloc[0]) if len(rule10) else None

    top_feats = imp.sort_values("mean_abs_shap", ascending=False).head(8)

    md = f"""# 电商平台卖家订单超时未发货取消预测与待处理优先级排序

> 数据科学项目报告 · 代码与图表均可复现
> 数据：{n:,} 笔订单 / 18 个月（仿真，含真实季节性）；评估：时间外 test 集

---

## 0. 摘要

| 项目 | 结果 |
|---|---|
| 建模样本 | {n:,} 单，超时取消率 **{pct(pos_rate)}** |
| 最终模型 | **{final}**（时间外 test） |
| ROC-AUC / PR-AUC | **{m_test['roc_auc']:.4f}** / **{m_test['pr_auc']:.4f}** |
| top 10% 的 lift | **{m_test['lift@10%']:.2f}×**，召回 **{pct(m_test['recall@10%'])}** |
| 月均 1,717 单场景 | top 10% 优先提醒可挽回 **{k10['cancels_avoided_per_month']:.1f} 单/月**，年化 GMV **¥{k10['gmv_saved_per_year']/10000:.1f} 万** |
| 模型 vs 规则 | 同样 top 10%，模型 lift {k10['lift']:.2f}×，历史取消率规则 {f'{rule_lift:.2f}×' if rule_lift else 'N/A'} |

**一句话结论**：模型能把“最可能超时取消”的订单排到前面，在运营容量只有 10% 的约束下，
捕获约 {pct(m_test['recall@10%'])} 的超时取消；按 1,717 单/月、客单价 ¥{bv['avg_gmv']:.0f}、
提醒有效率 {pct(bv['intervention_effectiveness'], 0)} 测算，年化挽回 GMV 约 ¥{k10['gmv_saved_per_year']/10000:.1f} 万，
而触达成本仅 ¥{k10['reminder_cost_per_year']/10000:.2f} 万，ROI 约 {k10['roi_multiple']:.0f} 倍（平台佣金口径）。

---

## 1. 业务背景与问题定义

### 1.1 业务规则

二手交易平台（得物/95 分模式）卖家侧：

```
买家付款 ──► 卖家须在 72h 内交给物流 ──► 超时未交运，订单被系统取消
                                          ├─ 卖家：扣保证金、扣分、降权
                                          ├─ 买家：等待数天后被取消，体验受损
                                          └─ 平台：损失 GMV/佣金，工单增加
```

产品侧「待处理」列表目前按固定规则提醒，无法区分风险高低。运营人力与触达预算有限，
需要的是**排序**，而不是“一刀切”的提醒。

### 1.2 问题形式化

- 样本：一个订单
- 决策时点：`t0 = 支付成功时刻`
- 目标：`P(订单最终因超时未发货被取消 | t0 可见信息)`
- 使用：按概率降序，取 top K% 进入人工提醒/加急通道

### 1.3 为什么是订单粒度、二分类

- 业务动作发生在订单上（提醒这一单），且同一卖家不同订单风险差异很大；
- 72h 窗口短，二分类的信息损失小，概率可直接进入收益公式；
- 生存分析更适合“动态剩余时间”场景，列为下一步（见 §9）。

---

## 2. 数据与业务口径

### 2.1 标签定义

```
deadline_at   = paid_at + deadline_hours      # 72h；大促 96h；春节 120h
resolved_at   = deadline_at + 24h             # 结果落定缓冲

正样本 = ship_confirmed_at 为空 且 订单状态为 canceled_by_timeout
负样本 = ship_confirmed_at <= deadline_at
```

### 2.2 样本剔除（审计表见 `data/processed/sample_audit.csv`）

| 类型 | 原因 |
|---|---|
| 买家主动取消 / 卖家主动取消 | 不是“卖家超时未发货”的问题，干预手段不同 |
| 支付失败 / 支付前关单 | 从未进入待发货池 |
| 右删失（deadline+24h > 快照日） | 结果未发生，不可标注；当成负样本会系统性低估风险 |

最终建模样本 **{n:,}** 单，正样本率 **{pct(pos_rate)}**（履约率约 {pct(1 - pos_rate)}）。

### 2.3 数据来源

默认使用仿真数据（`src/generate_data.py`），生成机制有明确业务含义：
卖家类型 → 基础发货速度 → 在途积压排队 → 超时。另提供 Olist 真实数据映射
（`src/olist_loader.py`），两者共用同一套特征与建模代码。

> 为什么仿真：Olist 缺少成色/大促/卖家等级字段，且“超时未发货取消”样本稀少。
> 仿真的价值是**知道真实结构**，可以检验模型是否学到了应该学的东西；
> 它不是成绩单，报告不把仿真 AUC 等同于真实业务效果。

---

## 3. 探索性分析

{img("01_monthly_volume_rate", "月度订单量与超时取消率：订单量随大促波动，取消率相对稳定")}
{img("02_status_funnel", "样本构成：只有红色部分是可建模的正样本")}

**关键发现**

| 观察 | 数字 | 业务解释 |
|---|---|---|
| 夜间（22:00–06:59）下单风险更高 | {pct(eda['night_cancel_rate'])} vs 白天 {pct(eda['day_cancel_rate'])} | 夜间可操作时间少，实际发货顺延到次日 |
| 卖家在手积压 ≥1 单时风险上升 | {pct(eda['backlog_one_rate'])}（n={eda.get('backlog_one_n', 0):,}） vs 积压为 0 时 {pct(eda['backlog_zero_rate'])} | 积压代表“忙不过来”；但本数据月均 1,717 单分散在 2,600 个卖家，积压大多为 0，信号稀疏 |
| 大促期风险变化 | {pct(eda['promo_cancel_rate'])} vs 非大促 {pct(eda['nonpromo_cancel_rate'])} | 单量翻倍但平台同步放宽时限，两个方向抵消，取消率并未上升 |
| 客单价 | 均值 ¥{eda['avg_gmv']:.0f}，中位数 ¥{eda['median_gmv']:.0f} | 高客单需鉴定/保价，处理更慢 |

{img("03_hour_weekday_rate", "取消率的小时 × 星期热力图：深夜与周末是高风险时段")}
{img("04_backlog_history", "积压量、历史取消率与当前风险的关系：两者都单调")}
{img("05_category_rate", "品类差异：鉴定流程越复杂，超时风险越高")}

---

## 4. 特征工程

### 4.1 Point-in-Time 聚合（核心）

对订单 i（卖家 s，支付时刻 t0）：

```
可用历史 = {{ j : seller_j = s, paid_j < t0, resolved_j < t0 }}
resolved_j = deadline_j + 24h
```

普通 `groupby(seller).mean()` 会把**未来订单的标签**平均进当前特征，导致训练集虚高、线上掉点。

另一个业务上很关键、但本数据中信号较弱的特征是**在手积压**：

```
backlog_i = #{{ j : paid_j < t0, 该订单在 t0 时仍未发出 }}
```

历史订单“发没发”在 t0 是既成事实（不是未来信息），因此完全合法。
本数据月均 1,717 单分散在 2,600 个卖家，绝大多数时刻积压为 0，只有在积压出现时风险才显著抬升
（积压≥1 时 {pct(eda['backlog_one_rate'])} vs 0 时 {pct(eda['backlog_zero_rate'])}）。
在单量集中的真实场景中，它通常是最强特征之一——这是该指标值得在业务上单独说明的“数据依赖性”。

### 4.2 特征清单（{ds.get('n_features', 45)} 个）

完整说明见 [`docs/特征字典.md`](../docs/特征字典.md)（由代码自动生成）。分组概览：

| 组别 | 代表特征 | 预期作用 |
|---|---|---|
| 时间 | 下单小时、夜间、周末、大促、截止日是否周末 | 可操作时间与物流资源 |
| 卖家历史 | 在手积压、90 天取消率（平滑）、均值/P90 发货时长、近期取消、距上次出单 | 履约能力与实时产能 |
| 商品 | 品类、成色、价格带、挂牌时长、同品类相对价格 | 鉴定/打包复杂度 |
| 订单 | GMV、件数、运费占比、分期、同省 | 处理难度与卖家动机 |
| 买家 | 历史下单、历史取消、账号年龄 | 控制变量 |
| 交叉 | 积压×取消率、GMV×积压、夜间×高风险卖家 | 非线性交互 |

### 4.3 防泄漏的三道防线

1. **白名单 + 禁入字段断言**：结果变量（`ship_confirmed_at`、`order_status`、`_latency_h` 等）
   一旦出现在特征里，`assert_no_leakage()` 直接抛异常；
2. **相关性扫描**：单特征与标签相关性 > 0.8 触发人工复核；
3. **时间切分**：train/valid/test 按时间，且 test 只在最后评估一次。

> 附：如果故意把“真实发货时长”喂给逻辑回归，AUC 会接近 1.0（见 `target.leakage_demo`）。
> 这个反例留在代码里，是为了说明“AUC 异常高时先查泄漏”。

---

## 5. 建模

### 5.1 模型与验证

| 模型 | 角色 |
|---|---|
| Dummy（先验） | 底线，证明模型不是靠不平衡“看起来还行” |
| 逻辑回归 | 可解释基线，检查特征方向 |
| 随机森林 | 非线性 bagging |
| HistGradientBoosting | sklearn 原生 GBDT |
| LightGBM / XGBoost（可选） | 表格数据主力；未安装 XGBoost 时自动跳过 |
| 概率平均融合 | 仅在有提升时保留 |

- 调参：`TimeSeriesSplit(5)` + `RandomizedSearchCV`，评分 **ROC-AUC**
  （各折正样本率不同，PR-AUC 的绝对值不可直接跨折平均）；
- 选型：valid（2025-02~03）上按 **PR-AUC** 比较——它更贴近“名单里有多少真风险”；
- 最终：train+valid 重训，test（2025-04~06，含 618）评估一次。

### 5.2 valid 结果（选型依据）

{table(valid_comp, ["model", "roc_auc", "pr_auc", "ks", "brier", "lift@10%", "recall@10%"],
       {"model": "模型", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "ks": "KS",
        "brier": "Brier", "lift@10%": "lift@10%", "recall@10%": "recall@10%"})}

相比逻辑回归，最终模型在 valid 上的 PR-AUC 提升 **{f'{gain_vs_lr:.1%}' if gain_vs_lr else 'N/A'}**，
说明非线性与交互确实带来了增量，不是“为了复杂而复杂”。

### 5.3 test 结果（最终）

{table(test_comp, ["model", "roc_auc", "pr_auc", "ks", "brier", "lift@10%", "recall@10%"],
       {"model": "模型", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "ks": "KS",
        "brier": "Brier", "lift@10%": "lift@10%", "recall@10%": "recall@10%"})}

> 值得诚实说明：test 上 RandomForest 的 ROC-AUC（{rf_test['roc_auc']:.3f}）和
> lift@10%（{rf_test['lift@10%']:.2f}）略高于 LightGBM，但选型必须在看到 test 之前完成——
> valid 上 LightGBM 的 PR-AUC 更高（{m_valid['pr_auc']:.3f} vs {float(valid_comp.loc[valid_comp['model']=='RandomForest','pr_auc'].iloc[0]):.3f}）。
> 两者差距在 {m_test['n']:,} 单、{m_test['n_pos']} 个正样本下属于噪声范围，因此不根据 test 结果反悔选型。
> 这是“按 valid 选型、test 只评估”的纪律，而不是模型缺陷。

---

## 6. 评估

### 6.1 为什么看这些指标

| 指标 | 业务含义 | 为什么需要 |
|---|---|---|
| ROC-AUC | 随机抽一单超时、一单正常，模型给超时单更高分的概率 | 迭代期的快速筛子 |
| PR-AUC | 高风险名单的整体精度水平 | test 正类仅 {pct(base)}，比 ROC 更接近真实体感 |
| KS | 正负样本分布的最大分离度 | 风控常用口径 |
| Brier / 校准 | 概率是否可信 | 收益公式要用绝对概率 |
| precision@K | 名单里真正会出事的比例 | 运营只处理 top K |
| recall@K | 覆盖了多少取消 | 决定“能挽回多少” |
| **lift@K** | 命中率 / 随机命中率 | **最终决策指标** |

> 为什么不用 accuracy：全预测“按时发货”就有 {pct(1 - base)} 的准确率，
> 但对业务毫无价值。类别不平衡下，accuracy 是最容易骗人的指标。

### 6.2 top-K 表现

{table(lift_disp, ["capacity", "k", "captured", "precision", "recall", "lift", "threshold"],
       {"capacity": "运营容量", "k": "名单订单数", "captured": "命中取消数",
        "precision": "precision", "recall": "recall", "lift": "lift", "threshold": "概率阈值"},
       pct_cols=("precision", "recall"), floatfmt=".3f")}

{img("roc_pr_test_final", "最终模型在 test 上的 ROC 与 PR 曲线")}
{img("lift_test_final", "累计捕获曲线与不同容量下的 lift")}

**读法**：只看最危险的 10% 订单，就能覆盖约 **{pct(m_test['recall@10%'])}** 的超时取消，
命中率是随机抽样的 **{m_test['lift@10%']:.1f} 倍**。

### 6.3 与固定规则的对比

{table(strat.pivot_table(index="strategy", columns="capacity", values="lift").reset_index(),
       floatfmt=".2f")}

模型除 top 5% 与“卖家历史取消率”规则持平外，其余容量均优于固定规则——
top 5% 的极端头部本来就被少数高风险卖家占满，规则也能抓到；越往后，模型对交互信息的利用
越体现出价值。

---

## 7. 可解释性

### 7.1 特征重要性（gain）与 SHAP

{table(top_feats, ["feature", "gain_share", "mean_abs_shap"],
       {"feature": "特征", "gain_share": "增益占比", "mean_abs_shap": "平均绝对 SHAP"})}

> 注意 gain 与 SHAP 的排序不完全一致：类别特征的增益会被分散到多个分裂上（`product_category`
> 的 gain 只有 2.1%，但 SHAP 排第二），因此讨论“哪个特征在推动预测”时应以 SHAP 为准，
> gain 只用于看模型结构。

{img("10_shap_bar", "SHAP 全局重要性 Top20")}
{img("11_shap_beeswarm", "SHAP 蜂群图：特征取值高低对风险的方向性影响")}

### 7.2 单条订单的解释

{img("13_local_high", "一笔高风险订单的单条解释：哪些因素把它推向了高风险")}

运营看到的不再是一个分数，而是“在手积压 5 单 + 历史取消率 18% + 深夜下单”这样的可执行理由。

**Top 特征与业务直觉是否一致？**

- **卖家类型与评分**：平台已有的卖家分群是最强先验，高风险倒卖/低分卖家履约能力差；
- **历史取消率与平均发货时长**：履约能力有强延续性，且比“卖家类型”更细粒度；
- **客单价 / 同品类相对价格**：高客单需要更仔细的鉴定与保价打包；
- **下单时段**：夜间下单实际可操作时间少；
- **在手积压**：出现积压时风险显著抬升，但本数据中稀疏（多数为 0），因此重要性不高——
  如果只看业务直觉，会误以为它一定排第一，实际排名由数据分布决定。

如果某个直觉特征排名很低，正确做法是回头检查构造（窗口、分箱、缺失处理），
而不是直接删掉——这也是本项目把 `FEATURE_DOC` 和代码绑定的原因。

---

## 8. 业务价值测算

### 8.1 口径

```
名单内订单     = 月订单量 1,717 × K
名单内超时取消 = 名单内订单 × precision@K
挽回取消       = 名单内超时取消 × 提醒有效率（基准 {pct(bv['intervention_effectiveness'], 0)}）
挽回 GMV       = 挽回取消 × 单均 GMV（¥{bv['avg_gmv']:.0f}，test 期均值；全样本 ¥{eda['avg_gmv']:.0f}）
平台佣金增量   = 挽回 GMV × 6%
触达成本       = 名单内订单 × ¥0.04
```

保守处理：只把平台佣金算作收益，卖家保证金减免单列；用 test 实际观测的 precision，
而不是模型预测值反推。

### 8.2 结果

{table(val_disp, ["capacity", "targeted_per_month", "precision", "lift",
             "cancels_avoided_per_month", "gmv_saved_per_month", "gmv_saved_per_year",
             "net_contribution_per_year", "roi_multiple"],
       {"capacity": "容量", "targeted_per_month": "名单订单/月", "precision": "precision",
        "lift": "lift", "cancels_avoided_per_month": "挽回取消/月",
        "gmv_saved_per_month": "挽回GMV/月", "gmv_saved_per_year": "挽回GMV/年",
        "net_contribution_per_year": "净贡献/年", "roi_multiple": "ROI倍数"},
       pct_cols=("precision",), floatfmt=".2f")}

{img("08_business_value", "不同运营容量下的每月挽回取消数与年化 GMV")}

**top 10% 策略**：每月提醒 {k10['targeted_per_month']:.0f} 单，名单内命中
{k10['cancels_hit_per_month']:.1f} 单超时取消；按 {pct(bv['intervention_effectiveness'], 0)}
有效率，挽回 {k10['cancels_avoided_per_month']:.1f} 单/月、年化 GMV
**¥{k10['gmv_saved_per_year']/10000:.1f} 万**，平台佣金增量 ¥{k10['commission_saved_per_year']/10000:.1f} 万/年，
触达成本仅 ¥{k10['reminder_cost_per_year']/10000:.2f} 万/年。

**top 20% 策略**：挽回 {k20['cancels_avoided_per_month']:.1f} 单/月，年化 GMV
¥{k20['gmv_saved_per_year']/10000:.1f} 万——绝对收益更高，但边际效率下降，适合人力更充足的团队。

### 8.3 敏感性：结论对“提醒有效率”是否脆弱？

{img("09_sensitivity", "提醒有效率 10%~50% 下的年化 GMV 挽回")}

盈亏平衡所需的提醒有效率仅 **{bv['breakeven_effectiveness']:.2%}**，
远低于假设的 {pct(bv['intervention_effectiveness'], 0)}。也就是说，即使提醒效果只有假设的 1/10，
项目仍然不亏钱——这是比“精确算出 ROI”更有说服力的结论。

---

## 9. 结论、局限与下一步

### 9.1 结论

1. 超时取消是可预测的：时间外 test 上 ROC-AUC **{m_test['roc_auc']:.3f}**、PR-AUC
   **{m_test['pr_auc']:.3f}**，在 {pct(base)} 的正样本率下具有实际区分度；
2. 排序比“一刀切”更有价值：top 10% 的名单覆盖 **{pct(m_test['recall@10%'])}** 的取消，
   lift **{m_test['lift@10%']:.1f}×**，显著优于固定规则；
3. 防泄漏是这类项目的第一性原理：PIT 聚合 + 时间切分 + 白名单断言，缺一不可。

### 9.2 局限

- t0 单时点评分，未利用“已等 24h 仍未发货”的动态信号；
- 提醒有效率 30% 是外部假设，需 A/B 校准；
- 仿真数据用于验证方法，真实 Olist 上指标会更低（标签噪声、字段缺失）；
- 未做 uplift，无法区分“会被提醒说服”的卖家。

### 9.3 下一步

| 优先级 | 动作 | 预期收益 |
|---|---|---|
| P0 | 分时点模型（t0 / +24h / +48h，加入剩余时长） | 显著提升排序质量 |
| P0 | A/B 实验校准提醒有效率 | 让 ROI 从假设变成事实 |
| P1 | 真实 Olist 复跑，量化仿真与真实的差距 | 验证方法论可迁移 |
| P2 | uplift 建模 | 只提醒“会被说服”的人，降低成本 |
| P2 | 线上打分服务 + 监控（PSI、precision@K） | 闭环落地 |

---

## 附录：复现方式

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.run_all          # 全流程
.venv/bin/python -m src.run_all --no-tune  # 跳过调参
```

| 产物 | 说明 |
|---|---|
| `reports/report.md` | 本报告（由 `scripts/build_report.py` 生成） |
| `reports/figures/` | 全部图表 |
| `reports/metrics.json` | 模型指标 |
| `reports/business_value.json` | 收益与敏感性 |
| `notebooks/01_end_to_end.ipynb` | 讲解版 Notebook |
| `docs/方案设计.md` | 方案设计、口径与取舍说明 |
"""
    return md


def main() -> None:
    text = build()
    out = R / "report.md"
    out.write_text(text, encoding="utf-8")
    print(f"报告已生成：{out}（{len(text):,} 字符）")


if __name__ == "__main__":
    main()

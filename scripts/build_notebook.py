"""生成并执行讲解版 Notebook（notebooks/01_end_to_end.ipynb）。

为什么用脚本生成而不是手写 ipynb？
- ipynb 是 JSON，手写易错、diff 不可读；
- 生成脚本让 Notebook 的结构可版本化；
- 执行后会把真实输出（表格、数字）嵌进去，打开即见结果。

运行：python scripts/build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_end_to_end.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip())


def build() -> nbf.NotebookNode:
    cells = [
        md("""
# 卖家超时未发货取消预测 + 待处理优先级排序

**一句话**：在买家付款的那一刻，预测这笔订单最终会不会因为卖家超时未发货而被取消，
并用这个概率给运营的“待处理”列表排序。

这个 Notebook 是**讲解版**：每个模块先讲“这一步在解决什么问题”，再跑代码、看输出。
完整的工程代码在 `src/`，一键复现命令见文末。
"""),
        code("""
import json, warnings
warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
from src.config import CFG, ROOT
from src.data import load_raw, load_splits

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
print("项目根目录:", ROOT)
print("业务假设:", json.dumps(CFG["business"], ensure_ascii=False))
"""),
        md("""
---
## 1. 业务问题与评分时点

平台规则：买家付款后，卖家须在 **72 小时**内把货交给物流（大促 96h、春节 120h）。
超时 → 订单被系统取消 → 卖家扣保证金、平台损失 GMV。

模型必须在“订单进入待发货池”的那一刻打分：

```
t0 = paid_at ───────────── deadline = t0 + 72h ────────── 结果确定
      ↑ 只能使用这一刻已知的信息              ↑ 超时未交运 = 正样本
```

这决定了后面所有特征的做法：**任何 t0 之后才产生的信息都不能用**。
"""),
        code("""
raw = load_raw()
print(f"原始订单 {len(raw):,} 单，时间范围 {raw.paid_at.min().date()} ~ {raw.paid_at.max().date()}")
display(raw[["order_id", "paid_at", "deadline_hours", "gmv",
             "product_category", "order_status"]].head())
display(raw["order_status"].value_counts().to_frame("订单数"))
"""),
        md("""
## 2. 标签构造：什么才算“超时未发货取消”

规则（`src/target.py`）：

- **正样本**：`ship_confirmed_at` 为空，且订单被系统因超时取消；
- **负样本**：在 `deadline_at` 之前有揽收记录；
- **剔除**：买家取消、卖家主动取消、支付失败，以及 **右删失**（结果窗口还没走完）。

右删失是最容易被忽略的一步：数据最后几天支付的订单，72h 还没走完，结果未知。
把它们当负样本，等于默认“它们会按时发货”，会系统性低估风险。
"""),
        code("""
from src.target import build_target, LABEL_COL

labeled, audit = build_target(raw)
display(audit)
print(f"建模样本 {len(labeled):,} 单，超时取消率 {labeled[LABEL_COL].mean():.2%}")
print("负样本全部有揽收记录:", labeled.loc[labeled[LABEL_COL]==0, "ship_confirmed_at"].notna().all())
"""),
        md("""
### 泄漏长什么样？

把“真实发货时长”直接喂给模型，AUC 会接近 1.0——这不是模型强，是作弊。
我把它做成一个可执行的检查，时刻提醒自己：**AUC 异常高，第一反应应该是查泄漏**。
"""),
        code("""
from src.target import leakage_demo
display(leakage_demo(labeled))
"""),
        md("""
---
## 3. EDA：先建立业务直觉

四个必须回答的问题：

1. 目标分布是否稳定？（决定评估指标与切分）
2. 缺失是否有信息？（决定填充策略）
3. 哪些变量与超时取消有单调关系？（验证特征假设）
4. 业务规则（大促、时限）在数据里是否可见？
"""),
        code("""
for f in ["01_monthly_volume_rate", "02_status_funnel", "03_hour_weekday_rate"]:
    display(Image(filename=str(ROOT / "reports/figures" / f"{f}.png")))
"""),
        code("""
import json
eda = json.load(open(ROOT / "reports/eda_summary.json", encoding="utf-8"))
print(f"夜间下单取消率 {eda['night_cancel_rate']:.2%} vs 白天 {eda['day_cancel_rate']:.2%}")
print(f"积压=0 时取消率 {eda['backlog_zero_rate']:.2%} vs 积压>=5 时 {eda['backlog_high_rate']:.2%}")
print(f"大促期 {eda['promo_cancel_rate']:.2%} vs 非大促 {eda['nonpromo_cancel_rate']:.2%}")
for f in ["04_backlog_history", "05_category_rate"]:
    display(Image(filename=str(ROOT / "reports/figures" / f"{f}.png")))
"""),
        md("""
---
## 4. 特征工程：46 个特征，每一条都有“为什么”

核心是 **Point-in-Time（PIT）聚合**：

```
对订单 i（卖家 s，t0）：
    可用历史 = { j : paid_j < t0 且 resolved_j < t0 }
    resolved_j = deadline_j + 24h        # 结果落定的时刻
```

普通 `groupby(seller).mean()` 会把未来订单的标签平均进当前特征，训练集虚高、线上掉点。
另一个关键特征是 **在手积压**：t0 时该卖家还有多少历史订单没发出去。
历史订单“发没发”在 t0 已经是既成事实，因此完全合法，且最能代表“此刻忙不过来”。
"""),
        code("""
from src.features import FEATURE_DOC
import pandas as pd

doc = pd.DataFrame(
    [(k, v[0], v[2]) for k, v in FEATURE_DOC.items()],
    columns=["特征", "组别", "预期作用"],
)
print(f"共 {len(doc)} 个特征：" , doc.groupby("组别").size().to_dict())
display(doc.head(18))
"""),
        code("""
splits = load_splits()
train = splits["train"]
t = train.groupby(pd.cut(train.seller_open_backlog, [-1,0,1,2,4,8,100],
                         labels=["0","1","2","3-4","5-8","9+"]), observed=True)[LABEL_COL].agg(["mean","size"])
t["mean"] = (t["mean"]*100).round(2)
display(t.rename(columns={"mean":"超时取消率%","size":"订单数"}))
"""),
        md("""
---
## 5. 建模：从基线到 GBDT

| 模型 | 角色 |
|---|---|
| Dummy | 只输出先验，任何“还行”的指标都要先赢它 |
| 逻辑回归 | 可解释基线，检查特征方向 |
| 随机森林 | 非线性 bagging |
| HistGB / LightGBM / XGBoost | 表格数据主力 |
| 概率平均融合 | 只在有提升时保留 |

调参用 `TimeSeriesSplit(5)` + 随机搜索，评分 **PR-AUC**；
最终模型在 train+valid 上重训，test 只评估一次。
"""),
        code("""
valid_comp = pd.read_csv(ROOT / "reports/model_comparison_valid.csv")
test_comp = pd.read_csv(ROOT / "reports/model_comparison_test.csv")
print("=== valid（选型）===")
display(valid_comp.round(4))
print("=== test（最终评估，含 618 大促）===")
display(test_comp.round(4))
"""),
        code("""
display(Image(filename=str(ROOT / "reports/figures/model_comparison_curves.png")))
"""),
        md("""
---
## 6. 评估：统计指标 + 业务语言

- **ROC-AUC**：随机抽一单超时、一单正常，模型给超时单更高分的概率；
- **PR-AUC**：正类只占约 8%，PR 比 ROC 更接近真实体感；
- **lift@K**：运营只处理最危险的 K%，命中率是随机抽的几倍——**这才是决策指标**。
"""),
        code("""
metrics = json.load(open(ROOT / "reports/metrics.json", encoding="utf-8"))
final = metrics["final_model"]
rows = []
for split in ["valid_metrics", "test_metrics"]:
    m = metrics[split][final]
    rows.append({
        "数据": split.replace("_metrics",""),
        "ROC-AUC": round(m["roc_auc"],4),
        "PR-AUC": round(m["pr_auc"],4),
        "KS": round(m["ks"],4),
        "Brier": round(m["brier"],4),
        "lift@10%": round(m["lift@10%"],2),
        "recall@10%": round(m["recall@10%"],4),
    })
display(pd.DataFrame(rows))
display(pd.read_csv(ROOT / "reports/test_lift_table.csv").round(4))
"""),
        code("""
for f in ["roc_pr_test_final", "lift_test_final"]:
    display(Image(filename=str(ROOT / "reports/figures" / f"{f}.png")))
"""),
        md("""
---
## 7. 可解释性：SHAP

- 全局：哪些特征在推动风险？（可干预的抓手）
- 单条：这单为什么危险？（运营可以直接照着说）

SHAP 有方向、可加、可到单条样本，这是 feature importance 做不到的。
"""),
        code("""
for f in ["10_shap_bar", "11_shap_beeswarm", "13_local_high"]:
    display(Image(filename=str(ROOT / "reports/figures" / f"{f}.png")))
imp = pd.read_csv(ROOT / "reports/feature_importance.csv")
display(imp.head(12)[["feature","gain_share","mean_abs_shap"]].round(4))
"""),
        md("""
---
## 8. 业务价值：把概率换算成钱

口径（全部在 `config.yaml`，可改）：

```
名单内订单     = 月订单量 1,717 × K
名单内取消     = 名单内订单 × precision@K
挽回取消       = 名单内取消 × 提醒有效率（基准 30%，10%~50% 敏感性）
挽回 GMV       = 挽回取消 × 单均 GMV
平台佣金增量   = 挽回 GMV × 6%
触达成本       = 名单内订单 × ¥0.04
```

同时与“随机/固定规则”对比，避免把“本来就会发货的单”算成模型功劳。
"""),
        code("""
bv = json.load(open(ROOT / "reports/business_value.json", encoding="utf-8"))
val = pd.DataFrame(bv["value_table"])
display(val[["capacity","targeted_per_month","precision","lift",
             "cancels_avoided_per_month","gmv_saved_per_year",
             "net_contribution_per_year","roi_multiple"]].round(2))
print(f"盈亏平衡所需提醒有效率：{bv['breakeven_effectiveness']:.4%}")
comp = pd.read_csv(ROOT / "reports/strategy_comparison.csv")
display(comp.pivot_table(index="strategy", columns="capacity", values="lift").round(2))
"""),
        code("""
for f in ["08_business_value", "09_sensitivity"]:
    display(Image(filename=str(ROOT / "reports/figures" / f"{f}.png")))
"""),
        md("""
---
## 9. 结论与局限

### 做了什么
1. 用业务规则定义了“超时未发货取消”，并系统剔除买家取消、支付失败与右删失样本；
2. 用 PIT 聚合构造卖家历史特征，从机制上杜绝最常见的聚合泄漏；
3. 时间切分 + 多模型对比 + PR-AUC/lift 选型，最终模型在独立 test 上评估；
4. SHAP 解释与业务收益测算，把分数翻译成“少取消多少单、挽回多少 GMV”。

### 局限（主动说）
- t0 单时点评分，没有利用“已等 24h 仍未发货”的更强信号；
- 提醒有效率 30% 是外部假设，需 A/B 校准；
- 仿真数据用于验证方法，真实 Olist 上指标会更低（标签噪声、字段缺失）；
- 未做 uplift 建模，无法区分“会被提醒说服”的卖家。

### 下一步
分时点模型 → 真实数据复跑 → uplift / A-B → 线上打分服务。

---

**复现**：

```bash
python -m src.run_all              # 全流程
python -m src.run_all --no-tune    # 跳过调参，约 1 分钟
```

完整报告：[`reports/report.md`](../reports/report.md) ·
方案设计：[`docs/方案设计.md`](../docs/方案设计.md)
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata.language_info = {"name": "python", "version": "3"}
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, str(OUT))
    print(f"已生成 {OUT}，开始执行……")
    client = NotebookClient(
        nb, timeout=900, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbf.write(nb, str(OUT))
    print("Notebook 执行完成，输出已嵌入。")


if __name__ == "__main__":
    main()

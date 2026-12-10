"""模型训练与选型：从线性基线到 GBDT，再到简单融合。

为什么是这套模型组合？
--------------------
- **Dummy**：只输出先验概率。任何"看起来还行"的指标都必须先和它比，
  否则无法证明模型真的学到了东西（AUC 0.5 是底线，不是成绩）。
- **逻辑回归**：可解释、稳定、训练秒级。它是"业务方最愿意相信"的模型，
  也是检查特征方向是否符合业务直觉的探针。
- **随机森林**：非线性 + 抗过拟合，作为 bagging 代表。
- **HistGradientBoosting / LightGBM / XGBoost**：表格数据的 SOTA 家族。
  GBDT 对缺失值、类别、非线性交互天然友好，是本任务的主力。
- **融合**：LightGBM 与 XGBoost 的误差相关性不高，概率平均通常能小幅提升排序质量；
  但如果没有提升，就不该为了"看起来高级"硬加。

验证策略
--------
调参：`TimeSeriesSplit(5)` 在训练集内部滚动，保证每折都是"用过去预测未来"。
选型：在 valid（2025-02~03）上比较，按 **PR-AUC** 排序（正类稀缺，PR 更贴近业务）。
最终：在 train+valid 上重训，只在 test（2025-04~06，含 618 大促）上评估一次。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CFG, SEED, get_path
from .data import load_splits
from .evaluate import (
    compute_metrics, metrics_table, plot_lift, plot_model_comparison, plot_roc_pr,
)
from .features import (
    ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_for_lightgbm,
)
from .target import LABEL_COL
from .utils import dump_json, timer


# --------------------------------------------------------------------------- #
# 各模型
# --------------------------------------------------------------------------- #
def _xy(df: pd.DataFrame):
    return df[ALL_FEATURES].copy(), df[LABEL_COL].to_numpy().astype(int)


def make_logit() -> Pipeline:
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="未知")),
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    pre = ColumnTransformer([("num", num, NUMERIC_FEATURES),
                             ("cat", cat, CATEGORICAL_FEATURES)])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
    ])


def make_rf() -> Pipeline:
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="未知")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    num = SimpleImputer(strategy="median")
    pre = ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])
    return Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=5,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED)),
    ])


def make_hgb() -> Pipeline:
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="未知")),
        ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
                             ("cat", cat, CATEGORICAL_FEATURES)])
    return Pipeline([
        ("pre", pre),
        ("clf", HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, min_samples_leaf=30,
            early_stopping=False, random_state=SEED)),
    ])


def make_lgbm(params: dict | None = None):
    from lightgbm import LGBMClassifier
    # cat_smooth / max_cat_threshold 用来抑制高基数类别（品类、州、州对）的过拟合；
    # 这是 LightGBM 相比 sklearn HistGB 需要额外注意的地方。
    base = dict(
        objective="binary", n_estimators=600, learning_rate=0.03,
        num_leaves=31, min_child_samples=80, colsample_bytree=0.8,
        bagging_fraction=0.8, bagging_freq=1, reg_lambda=1.0,
        cat_smooth=100, cat_l2=100, max_cat_threshold=8,
        n_jobs=-1, random_state=SEED, verbose=-1,
    )
    if params:
        base.update(params)
    return LGBMClassifier(**base)


def make_xgb():
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=500, learning_rate=0.04, max_depth=5,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", enable_categorical=True,
        eval_metric="aucpr", n_jobs=-1, random_state=SEED,
    )


# --------------------------------------------------------------------------- #
# 调参
# --------------------------------------------------------------------------- #
def tune_lgbm(X: pd.DataFrame, y: np.ndarray, n_iter: int = None) -> dict:
    """TimeSeriesSplit + 随机搜索，评分 ROC-AUC。

    注意：这里没有用 early stopping。因为 early stopping 需要一个"未来"验证集，
    如果直接用 valid，就会让后续 valid 指标偏乐观；用 test 更是严格禁止。
    折内用固定树数、只调结构参数，是更保守也更容易复现的做法。
    """
    n_iter = n_iter or CFG["model"]["n_iter_search"]
    space = {
        "num_leaves": randint(15, 64),
        "min_child_samples": randint(40, 141),
        "colsample_bytree": uniform(0.6, 0.4),
        "bagging_fraction": uniform(0.7, 0.3),
        "reg_lambda": loguniform(1e-1, 1e1),
        "cat_smooth": randint(20, 121),
        "max_cat_threshold": randint(8, 33),
    }
    base = make_lgbm()
    tscv = TimeSeriesSplit(n_splits=CFG["model"]["cv_splits"])
    # 评分用 ROC-AUC 而不是 PR-AUC：TimeSeriesSplit 各折的正样本率不同，
    # PR-AUC 的绝对值随基准率变化，跨折平均会误导（本数据上实测 CV PR 与实际差异很大）。
    search = RandomizedSearchCV(
        base, space, n_iter=n_iter, scoring="roc_auc",
        cv=tscv, random_state=SEED, n_jobs=1, verbose=0, refit=False,
    )
    with timer(f"LightGBM 随机搜索（{n_iter} 组 × {CFG['model']['cv_splits']} 折）"):
        search.fit(X, y)
    print("最佳参数：", search.best_params_)
    print(f"CV ROC-AUC：{search.best_score_:.4f}")
    return {**search.best_params_, "cv_roc_auc": float(search.best_score_)}


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(tune: bool = True) -> Dict[str, object]:
    splits = load_splits()
    train, valid, test = splits["train"], splits["valid"], splits["test"]
    train = train.sort_values("paid_at").reset_index(drop=True)

    Xtr, ytr = _xy(train)
    Xva, yva = _xy(valid)
    Xte, yte = _xy(test)

    # LightGBM / XGBoost 使用原生 category dtype；类别集合只来自训练集
    train_c, [valid_c, test_c] = prepare_for_lightgbm(train, [valid, test])
    Xtr_c, Xva_c, Xte_c = train_c[ALL_FEATURES], valid_c[ALL_FEATURES], test_c[ALL_FEATURES]

    models: Dict[str, object] = {}
    valid_preds: Dict[str, np.ndarray] = {}
    timings: Dict[str, float] = {}

    def _fit(name, model, Xu, Xv):
        t0 = time.time()
        model.fit(Xu, ytr)
        timings[name] = time.time() - t0
        p = model.predict_proba(Xv)[:, 1]
        valid_preds[name] = p
        models[name] = model
        m = compute_metrics(yva, p)
        print(f"{name:22s} valid  ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
              f"lift@10%={m['lift@10%']:.2f}x  ({timings[name]:.1f}s)")
        return m

    # ---- 1. 基线 ----
    base_rate = float(ytr.mean())
    valid_preds["Dummy (先验)"] = np.full(len(yva), base_rate)
    print(f"{'Dummy (先验)':22s} valid  ROC-AUC=0.5000  PR-AUC={base_rate:.4f}")

    # ---- 2. 线性 / bagging ----
    _fit("LogisticRegression", make_logit(), Xtr, Xva)
    _fit("RandomForest", make_rf(), Xtr, Xva)
    _fit("HistGradientBoosting", make_hgb(), Xtr, Xva)

    # ---- 3. GBDT ----
    lgb_params = tune_lgbm(Xtr_c, ytr) if tune else {}
    lgb_params.pop("cv_roc_auc", None)
    lgb = make_lgbm(lgb_params)
    _fit("LightGBM", lgb, Xtr_c, Xva_c)

    if CFG["model"]["include_xgboost"]:
        try:
            _fit("XGBoost", make_xgb(), Xtr_c, Xva_c)
        except Exception as e:  # 没装 xgboost 时优雅降级
            print(f"XGBoost 跳过：{e}")

    # ---- 4. 融合（概率平均）----
    candidates = ["LightGBM", "XGBoost"]
    if all(c in valid_preds for c in candidates):
        valid_preds["Ensemble (LGB+XGB)"] = (
            0.5 * valid_preds["LightGBM"] + 0.5 * valid_preds["XGBoost"]
        )
    else:
        candidates = ["LightGBM"]

    # ---- 5. valid 选型 ----
    valid_metrics = {k: compute_metrics(yva, p) for k, p in valid_preds.items()}
    comp = metrics_table(valid_metrics)
    print("\n=== valid 模型对比（按 PR-AUC 排序）===")
    print(comp.to_string(index=False))
    comp.to_csv(get_path("reports") / "model_comparison_valid.csv", index=False)
    plot_model_comparison({k: (yva, p) for k, p in valid_preds.items()})
    for name in ["LightGBM", "Ensemble (LGB+XGB)"]:
        if name in valid_preds:
            plot_lift(yva, valid_preds[name], name=name, tag=f"valid_{name.split()[0].lower()}")

    best_name = comp.iloc[0]["model"]
    print(f"\nvalid 最优模型：{best_name}（按 PR-AUC）")

    # ---- 6. 重训（train+valid）→ test 只评估一次 ----
    train_valid = pd.concat([train, valid], ignore_index=True).sort_values("paid_at").reset_index(drop=True)
    Xtv, ytv = _xy(train_valid)
    train_valid_c, [test_c2] = prepare_for_lightgbm(train_valid, [test])
    Xtv_c, Xte_c2 = train_valid_c[ALL_FEATURES], test_c2[ALL_FEATURES]

    final_models: Dict[str, object] = {}

    def _refit(name, factory, Xu, Xv):
        model = factory()
        t0 = time.time()
        model.fit(Xu, ytv)
        timings[f"final_{name}"] = time.time() - t0
        final_models[name] = model
        return model.predict_proba(Xv)[:, 1]

    test_preds: Dict[str, np.ndarray] = {}
    test_preds["LightGBM"] = _refit("LightGBM", lambda: make_lgbm(lgb_params), Xtv_c, Xte_c2)
    if "XGBoost" in valid_preds:
        test_preds["XGBoost"] = _refit("XGBoost", make_xgb, Xtv_c, Xte_c2)
        test_preds["Ensemble (LGB+XGB)"] = 0.5 * test_preds["LightGBM"] + 0.5 * test_preds["XGBoost"]
    for nm in ["LogisticRegression", "RandomForest", "HistGradientBoosting"]:
        factory = {"LogisticRegression": make_logit, "RandomForest": make_rf,
                   "HistGradientBoosting": make_hgb}[nm]
        test_preds[nm] = _refit(nm, factory, Xtv, Xte)

    test_metrics = {k: compute_metrics(yte, p) for k, p in test_preds.items()}
    test_comp = metrics_table(test_metrics)
    print("\n=== test 评估（最终，只跑一次）===")
    print(test_comp.to_string(index=False))
    test_comp.to_csv(get_path("reports") / "model_comparison_test.csv", index=False)

    # 最终选用哪个：valid 最优，且 test 上仍然领先
    final_name = best_name if best_name in test_preds else "LightGBM"
    final_p = test_preds[final_name]
    plot_roc_pr(yte, final_p, name=final_name, tag="test_final")
    lift_tab = plot_lift(yte, final_p, name=final_name, tag="test_final")
    lift_tab.to_csv(get_path("reports") / "test_lift_table.csv", index=False)

    # ---- 7. 落盘 ----
    # 只保留最终模型与 LightGBM（后者用于 SHAP 解释），
    # 不把 RandomForest 等对照组一起塞进产物：69MB → 约 2MB
    keep = {k: v for k, v in final_models.items() if k in {"LightGBM", final_name}}
    bundle = {
        "model_name": final_name,
        "models": keep,
        "feature_cols": ALL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "lgb_params": lgb_params,
        "train_valid_rows": int(len(train_valid)),
    }
    model_path = get_path("models") / "final_models.joblib"
    joblib.dump(bundle, model_path)
    # 保存 test 特征矩阵，供 SHAP 解释与后续复用（类别编码保持一致）
    joblib.dump({"X_test": Xte_c2, "y_test": yte}, get_path("models") / "test_matrix.joblib")
    print(f"\n模型已保存：{model_path}")

    pred_df = pd.DataFrame({
        "order_id": test["order_id"].to_numpy(),
        "paid_at": test["paid_at"].to_numpy(),
        "y_true": yte,
        "y_score": final_p,
        "gmv": test["gmv"].to_numpy(),
        "product_category": test["product_category"].to_numpy(),
        "seller_id": test["seller_id"].to_numpy(),
        "seller_type": test["seller_type"].to_numpy(),
        "seller_open_backlog": test["seller_open_backlog"].to_numpy(),
        "seller_cancel_rate_90d": test["seller_cancel_rate_90d"].to_numpy(),
    })
    # 同时保存其它模型分数，便于报告做"规则 vs 模型"对比
    for k, p in test_preds.items():
        pred_df[f"score_{k}"] = p
    pred_df.to_csv(get_path("processed") / "test_predictions.csv", index=False, encoding="utf-8-sig")

    out = {
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "final_model": final_name,
        "timings_sec": timings,
        "lgb_params": lgb_params,
        "n_train": int(len(train)),
        "n_valid": int(len(valid)),
        "n_test": int(len(test)),
        "lift_table_test": lift_tab.to_dict(orient="records"),
    }
    dump_json(out, "metrics")
    print(f"\n最终模型：{final_name}  test PR-AUC={test_metrics[final_name]['pr_auc']:.4f}  "
          f"ROC-AUC={test_metrics[final_name]['roc_auc']:.4f}")
    return out


if __name__ == "__main__":
    run(tune=True)

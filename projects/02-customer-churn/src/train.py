"""
客户流失预测 · 建模主脚本
--------------------------
完整机器学习流程：
  1. 数据探索（EDA）
  2. 特征工程（类别编码、数值标准化、新特征构造）
  3. 四模型对比：逻辑回归 / 随机森林 / 梯度提升树 / XGBoost
  4. 模型评估：ROC-AUC、Precision/Recall/F1、混淆矩阵、5 折交叉验证
  5. 可解释性：SHAP（beeswarm 蜂群图 + 特征重要性条形图），附 permutation importance 兜底

产物：
  - output/eda.png, roc_curve.png, confusion_matrix.png
  - output/shap_beeswarm.png, shap_importance.png, feature_importance.png
  - output/metrics.json（供展示网站渲染）
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(BASE, "data", "telecom_churn.csv")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

C_PRIMARY = "#4F6BED"
C_ACCENT = "#FF7A59"


def load():
    return pd.read_csv(DATA)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 新特征：单位月费、是否新客户
    df["charge_per_month"] = df["total_charges"] / (df["tenure_months"] + 1)
    df["is_new_customer"] = (df["tenure_months"] <= 6).astype(int)
    return df


def eda(df: pd.DataFrame):
    """探索性分析图表。"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("客户流失探索性分析（EDA）", fontsize=17, fontweight="bold", color="#1E293B")

    churn_counts = df["churn"].value_counts().sort_index()
    axes[0, 0].pie(churn_counts, labels=["未流失", "流失"], autopct="%1.1f%%",
                   colors=[C_PRIMARY, C_ACCENT], startangle=90)
    axes[0, 0].set_title("流失客户占比")

    for label, color in [(0, C_PRIMARY), (1, C_ACCENT)]:
        axes[0, 1].hist(df[df["churn"] == label]["tenure_months"], bins=20,
                        alpha=0.6, label=["未流失", "流失"][label], color=color)
    axes[0, 1].set_title("在网时长分布")
    axes[0, 1].set_xlabel("月")
    axes[0, 1].legend()

    cr = df.groupby("contract_type")["churn"].mean().sort_values()
    axes[1, 0].barh(cr.index, cr.values, color=C_PRIMARY, alpha=0.85)
    axes[1, 0].set_title("不同合约类型流失率")
    axes[1, 0].set_xlabel("流失率")
    for i, v in enumerate(cr.values):
        axes[1, 0].text(v, i, f" {v:.1%}", va="center", fontsize=9)

    for label, color in [(0, C_PRIMARY), (1, C_ACCENT)]:
        axes[1, 1].hist(df[df["churn"] == label]["monthly_charges"], bins=20,
                        alpha=0.6, label=["未流失", "流失"][label], color=color)
    axes[1, 1].set_title("月费分布")
    axes[1, 1].set_xlabel("元/月")
    axes[1, 1].legend()

    for ax in axes.flat:
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "eda.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_pipeline(model) -> Pipeline:
    categorical = [
        "gender", "contract_type", "internet_service",
        "payment_method", "tech_support", "streaming_tv",
    ]
    numeric = [
        "senior_citizen", "partner", "dependents", "tenure_months",
        "monthly_charges", "total_charges", "charge_per_month", "is_new_customer",
    ]
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return Pipeline([("prep", preprocess), ("model", model)])


def shap_analysis(best_pipe, X_test, y_test):
    """对最佳树模型做 SHAP 分析。返回特征重要性 dict，失败则回退。"""
    import shap

    model = best_pipe.named_steps["model"]
    # 只有树模型能用 TreeExplainer；线性模型走 permutation importance
    if not hasattr(model, "get_booster") and not hasattr(model, "estimators_"):
        return None

    prep = best_pipe.named_steps["prep"]
    Xt = prep.transform(X_test)
    names = prep.get_feature_names_out()

    # 把 OneHot 后的英文特征名映射成中文，面向面试官更易读
    name_map = {
        "num__senior_citizen": "老年人", "num__partner": "有伴侣", "num__dependents": "有家属",
        "num__tenure_months": "在网时长", "num__monthly_charges": "月费",
        "num__total_charges": "总费用", "num__charge_per_month": "单位月费",
        "num__is_new_customer": "是否新客户",
        "cat__gender_": "性别", "cat__contract_type_": "合约类型",
        "cat__internet_service_": "网络服务", "cat__payment_method_": "付费方式",
        "cat__tech_support_": "技术支持", "cat__streaming_tv_": "Streaming",
    }
    categorical_values = {
        "Month-to-month": "月付", "One year": "一年", "Two year": "两年",
        "Fiber optic": "光纤", "DSL": "DSL", "No": "无", "Yes": "有",
        "Electronic check": "电子支票", "Mailed check": "邮寄支票",
        "Bank transfer": "银行转账", "Credit card": "信用卡",
        "Male": "男", "Female": "女", "No internet": "无网络",
    }
    def pretty(n):
        cleaned = n.replace("num__", "").replace("cat__", "")
        for prefix, cn in name_map.items():
            if n.startswith(prefix):
                if prefix.endswith("_"):
                    val = cleaned[len(prefix.replace("cat__", "")):]
                    return cn + "(" + categorical_values.get(val, val) + ")"
                return cn
        return cleaned
    pretty_names = [pretty(n) for n in names]
    Xt_df = pd.DataFrame(Xt, columns=pretty_names, index=X_test.index)

    explainer = shap.TreeExplainer(model)
    sv = explainer(Xt_df)
    # 二分类 XGBoost 输出 (n, features, 2)，取正类
    if hasattr(sv, "values") and sv.values.ndim == 3:
        sv = sv[..., 1]

    # beeswarm 蜂群图
    plt.figure()
    shap.plots.beeswarm(sv, max_display=12, show=False)
    plt.title("SHAP 特征影响蜂群图", fontsize=14, fontweight="bold", color="#1E293B")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "shap_beeswarm.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    # 特征重要性条形图（平均 |SHAP|）
    mean_abs = np.abs(sv.values).mean(axis=0)
    disp_names = list(getattr(sv, "feature_names", pretty_names))
    imp = pd.Series(mean_abs, index=disp_names).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(imp.index[::-1][:12], imp.values[::-1][:12], color=C_ACCENT, alpha=0.85)
    ax.set_title("SHAP 特征重要性（平均|SHAP值|）", fontsize=14, fontweight="bold", color="#1E293B")
    ax.set_xlabel("平均 |SHAP value|（对流失概率的影响）")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "shap_importance.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 清洗特征名用于导出
    clean = {n.replace("num__", "").replace("cat__", ""): round(float(v), 4)
             for n, v in imp.head(10).items()}
    return clean


def main():
    df = load()
    eda(df)
    df = engineer(df)

    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "逻辑回归": LogisticRegression(max_iter=2000, random_state=42),
        "随机森林": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "梯度提升树": GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
    }

    results = {}
    fitted = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        results[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
            "cv_auc": round(float(cv_auc), 4),
        }
        print(f"[模型] {name}: {results[name]}")

    # 按测试集 AUC 选最佳模型
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe = fitted[best_name]
    print(f"\n最佳模型: {best_name}")

    # ROC 曲线对比
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, pipe in fitted.items():
        prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("模型 ROC 曲线对比", fontsize=14, fontweight="bold", color="#1E293B")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roc_curve.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 混淆矩阵（最佳模型）
    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["未流失", "流失"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"混淆矩阵 · {best_name}", fontsize=14, fontweight="bold", color="#1E293B")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # SHAP 可解释性：针对 XGBoost 树模型（TreeExplainer 只支持树模型，蜂群图展示价值最高）
    # 即使最佳模型是线性的逻辑回归，也固定用 XGBoost 做 SHAP 归因展示
    shap_importance = None
    shap_model_name = "XGBoost"
    try:
        shap_importance = shap_analysis(fitted[shap_model_name], X_test, y_test)
        if shap_importance:
            print(f"[SHAP] 分析完成（基于 {shap_model_name}）")
    except Exception as e:
        print(f"[SHAP] 回退到 permutation importance（{e}）")

    if shap_importance is None:
        imp = permutation_importance(
            best_pipe, X_test, y_test, n_repeats=8, random_state=42, scoring="roc_auc", n_jobs=-1
        )
        imp_df = pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean}) \
            .sort_values("importance", ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color=C_ACCENT, alpha=0.85)
        ax.set_title(f"特征重要性（Permutation）· {best_name}", fontsize=13, fontweight="bold", color="#1E293B")
        ax.set_xlabel("AUC 下降幅度")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        shap_importance = dict(zip(imp_df["feature"], imp_df["importance"].round(4)))

    payload = {
        "best_model": best_name,
        "model_comparison": results,
        "test_size": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "top_features": shap_importance,
        "shap_enabled": os.path.exists(os.path.join(OUT, "shap_importance.png")),
        "shap_model": shap_model_name,
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n========== 建模完成 ==========")
    print(f"最佳模型: {best_name}, AUC: {results[best_name]['roc_auc']}")
    print(f"SHAP Top 特征: {list(shap_importance.keys())[:5]}")


if __name__ == "__main__":
    main()

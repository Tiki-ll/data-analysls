"""
电商用户行为分析 · 主分析脚本
-----------------------------
分析模块：
  1. 数据概览与质量检查
  2. 转化漏斗（浏览 -> 加购/收藏 -> 购买）
  3. 用户活跃度时间趋势（按小时 / 星期）
  4. RFM 用户价值分群
  5. 复购与客单价分析
  6. 类目 / 地区 / 设备维度分析

产物：
  - output/*.png       静态图表（供展示网站引用）
  - output/dashboard.html  Plotly 交互式看板
  - output/metrics.json   关键指标（供展示网站动态渲染）
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

# ---------- 中文字体 ----------
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(BASE, "data", "user_behavior.csv")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# 品牌配色
C_PRIMARY = "#4F6BED"
C_ACCENT = "#FF7A59"
C_GREEN = "#2BB673"
C_GRAY = "#94A3B8"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    # 数据质量：去重、过滤异常金额
    before = len(df)
    df = df.drop_duplicates()
    df = df[df["amount"] >= 0]
    print(f"[数据] 载入 {before:,} 行，清洗后 {len(df):,} 行，去重 {before - len(df)} 行")
    return df


def overview(df: pd.DataFrame) -> dict:
    n_users = df["user_id"].nunique()
    n_sessions = df["session_id"].nunique()
    n_purchases = (df["behavior_type"] == "purchase").sum()
    gmv = df.loc[df["behavior_type"] == "purchase", "amount"].sum()
    date_min, date_max = df["timestamp"].min(), df["timestamp"].max()
    metrics = {
        "total_events": int(len(df)),
        "total_users": int(n_users),
        "total_sessions": int(n_sessions),
        "total_orders": int(n_purchases),
        "gmv": round(float(gmv), 2),
        "date_range": f"{date_min:%Y-%m-%d} ~ {date_max:%Y-%m-%d}",
        "avg_order_value": round(float(gmv / n_purchases), 2) if n_purchases else 0,
        "conversion_rate": round(n_purchases / n_sessions * 100, 2) if n_sessions else 0,
    }
    return metrics


def funnel_analysis(df: pd.DataFrame) -> dict:
    """会话级漏斗：一个 session 是否发生了某类行为。"""
    session_behavior = df.groupby("session_id")["behavior_type"].apply(set)
    n_sessions = len(session_behavior)
    n_view = session_behavior.apply(lambda s: "pv" in s).sum()
    n_cart = session_behavior.apply(lambda s: "cart" in s or "fav" in s).sum()
    n_buy = session_behavior.apply(lambda s: "purchase" in s).sum()
    funnel = {
        "浏览会话": int(n_view),
        "加购/收藏会话": int(n_cart),
        "下单会话": int(n_buy),
    }
    rates = {
        "浏览→加购": round(n_cart / n_view * 100, 2),
        "加购→下单": round(n_buy / n_cart * 100, 2),
        "整体转化": round(n_buy / n_sessions * 100, 2),
    }
    return {"counts": funnel, "rates": rates}


def plot_funnel(funnel: dict, path: str):
    labels = list(funnel["counts"].keys())
    values = list(funnel["counts"].values())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [C_PRIMARY, "#7C8FF0", C_ACCENT]
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.6)
    for bar, val in zip(bars, values[::-1]):
        ax.text(val + max(values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=11, fontweight="bold", color="#334155")
    ax.set_title("用户行为转化漏斗（会话级）", fontsize=15, fontweight="bold", color="#1E293B", pad=15)
    ax.set_xlabel("会话数", color="#64748B")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def activity_trend(df: pd.DataFrame):
    """按小时和星期的活跃度。"""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.dayofweek
    hourly = df.groupby("hour").size()
    weekday = df.groupby("weekday").size()
    return hourly, weekday


def plot_activity(hourly, weekday, path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ax1.bar(hourly.index, hourly.values, color=C_PRIMARY, alpha=0.85)
    ax1.set_title("24 小时活跃分布", fontsize=13, fontweight="bold", color="#1E293B")
    ax1.set_xlabel("小时")
    ax1.set_ylabel("行为数")
    ax1.set_xticks(range(0, 24, 3))

    wd_labels = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    ax2.bar(range(7), weekday.values, color=C_GREEN, alpha=0.85)
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(wd_labels)
    ax2.set_title("星期活跃分布", fontsize=13, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("行为数")

    for ax in (ax1, ax2):
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rfm_analysis(df: pd.DataFrame):
    """RFM 用户价值分群。"""
    snapshot = df["timestamp"].max()
    purchase = df[df["behavior_type"] == "purchase"]
    rfm = purchase.groupby("user_id").agg(
        recency=("timestamp", lambda x: (snapshot - x.max()).days),
        frequency=("session_id", "nunique"),
        monetary=("amount", "sum"),
    )
    # 打分（五分位）
    rfm["R"] = pd.qcut(rfm["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM"] = rfm["R"] * 100 + rfm["F"] * 10 + rfm["M"]

    def segment(row):
        if row["R"] >= 4 and row["F"] >= 4:
            return "高价值客户"
        if row["R"] >= 4 and row["F"] <= 2:
            return "新客户"
        if row["R"] <= 2 and row["F"] >= 4:
            return "流失预警客户"
        if row["R"] <= 2:
            return "沉睡客户"
        return "一般客户"

    rfm["segment"] = rfm.apply(segment, axis=1)
    seg_counts = rfm["segment"].value_counts()
    seg_money = rfm.groupby("segment")["monetary"].sum()
    return rfm, seg_counts, seg_money


def plot_rfm(seg_counts, seg_money, path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    order = ["高价值客户", "新客户", "一般客户", "流失预警客户", "沉睡客户"]
    colors = [C_ACCENT, C_GREEN, C_PRIMARY, "#F5B841", C_GRAY]
    counts = [seg_counts.get(o, 0) for o in order]
    ax1.pie(counts, labels=order, autopct="%1.1f%%", colors=colors,
            startangle=140, textprops={"fontsize": 10})
    ax1.set_title("用户分群占比", fontsize=13, fontweight="bold", color="#1E293B")

    money = [seg_money.get(o, 0) for o in order]
    bars = ax2.bar(range(len(order)), money, color=colors)
    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels(order, rotation=20, ha="right", fontsize=10)
    ax2.set_title("各分群贡献 GMV（元）", fontsize=13, fontweight="bold", color="#1E293B")
    for bar, val in zip(bars, money):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val / 1000:.0f}k",
                 ha="center", va="bottom", fontsize=9, color="#334155")
    ax2.grid(axis="y", alpha=0.2)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def category_analysis(df: pd.DataFrame):
    purchase = df[df["behavior_type"] == "purchase"]
    cat_gmv = purchase.groupby("category")["amount"].sum().sort_values(ascending=False)
    cat_orders = purchase.groupby("category").size().sort_values(ascending=False)
    return cat_gmv, cat_orders


def plot_category(cat_gmv, path: str):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(cat_gmv.index, cat_gmv.values / 1000,
                  color=C_PRIMARY, alpha=0.85)
    ax.set_title("各品类 GMV 贡献（千元）", fontsize=14, fontweight="bold", color="#1E293B")
    ax.set_ylabel("GMV（千元）")
    for bar, val in zip(bars, cat_gmv.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val / 1000,
                f"{val / 1000:.1f}", ha="center", va="bottom", fontsize=9, color="#334155")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_plotly_dashboard(df: pd.DataFrame, funnel: dict, metrics: dict, path: str):
    """生成交互式 Plotly 看板（单文件 HTML，无需服务器即可打开）。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    purchase = df[df["behavior_type"] == "purchase"]
    daily = purchase.groupby(purchase["timestamp"].dt.date)["amount"].sum()

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("每日 GMV 趋势", "转化漏斗", "品类 GMV 占比", "RFM 客户价值分布"),
        specs=[[{"type": "scatter"}, {"type": "bar"}],
               [{"type": "pie"}, {"type": "bar"}]],
        vertical_spacing=0.15, horizontal_spacing=0.12,
    )

    fig.add_trace(go.Scatter(x=list(daily.index), y=daily.values, mode="lines+markers",
                             line=dict(color=C_PRIMARY, width=2), name="GMV"), row=1, col=1)

    f_labels = list(funnel["counts"].keys())
    f_vals = list(funnel["counts"].values())
    fig.add_trace(go.Bar(y=f_labels, x=f_vals, orientation="h",
                         marker_color=[C_PRIMARY, "#7C8FF0", C_ACCENT], name="会话数"), row=1, col=2)

    cat_gmv = purchase.groupby("category")["amount"].sum()
    fig.add_trace(go.Pie(labels=cat_gmv.index, values=cat_gmv.values, hole=0.4), row=2, col=1)

    seg = rfm_analysis(df)[1]
    fig.add_trace(go.Bar(x=seg.index, y=seg.values, marker_color=C_GREEN, name="客户数"), row=2, col=2)

    fig.update_layout(
        title_text="电商用户行为分析看板",
        title_font_size=22, height=850, showlegend=False,
        template="plotly_white", font=dict(family="Microsoft YaHei", size=12),
    )
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"[看板] Plotly 交互看板 -> {path}")


def main():
    df = load_data()
    metrics = overview(df)
    funnel = funnel_analysis(df)
    hourly, weekday = activity_trend(df)
    rfm, seg_counts, seg_money = rfm_analysis(df)
    cat_gmv, cat_orders = category_analysis(df)

    # 图表
    plot_funnel(funnel, os.path.join(OUT, "funnel.png"))
    plot_activity(hourly, weekday, os.path.join(OUT, "activity.png"))
    plot_rfm(seg_counts, seg_money, os.path.join(OUT, "rfm.png"))
    plot_category(cat_gmv, os.path.join(OUT, "category.png"))
    build_plotly_dashboard(df, funnel, metrics, os.path.join(OUT, "dashboard.html"))

    # 指标导出（供展示网站使用）
    result = {
        "metrics": metrics,
        "funnel": funnel,
        "rfm_segments": {k: int(v) for k, v in seg_counts.items()},
        "top_categories": {k: round(float(v), 2) for k, v in cat_gmv.items()},
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n========== 分析完成 ==========")
    for k, v in metrics.items():
        print(f"  {k:>20}: {v}")
    print(f"  漏斗转化: {funnel['rates']}")
    print(f"  用户分群: {result['rfm_segments']}")


if __name__ == "__main__":
    main()

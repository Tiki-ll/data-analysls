"""
Web 日志分析 · 本地降级版（pandas 实现）
=========================================
与 spark_pipeline.py 是"同一分析逻辑的两种实现"：
  - spark_pipeline.py：生产级，PySpark + Parquet，展示大数据工程能力
  - local_analysis.py ：本地运行版，pandas 实现，保证在没有 Spark 的环境也能跑通并产出图表

两者分析口径完全一致（PV/UV、状态码、热门资源、小时流量、地区分布、会话分析）。
这样面试官无论用哪种环境，都能看到真实的分析结果。

产物：
  - output/*.png
  - output/metrics.json
"""

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(BASE, "data", "access_log.csv")
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

C_PRIMARY = "#4F6BED"
C_ACCENT = "#FF7A59"
C_GREEN = "#2BB673"


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    df = df.drop_duplicates(subset=["ip", "timestamp", "url"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["is_error"] = (df["status"] >= 400).astype(int)
    df["is_bot"] = df["user_agent"].str.lower().str.contains("bot").astype(int)
    print(f"[清洗] {len(df):,} 条日志，去重与派生字段完成")
    return df


def plot_hourly(df, path):
    hourly = df.groupby("hour").size()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(hourly.index, hourly.values, color=C_PRIMARY, alpha=0.85)
    ax.set_title("24 小时请求量分布（流量高峰识别）", fontsize=14, fontweight="bold", color="#1E293B")
    ax.set_xlabel("小时")
    ax.set_ylabel("请求数 PV")
    ax.grid(axis="y", alpha=0.2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_top_urls(df, path):
    top = df["url"].value_counts().head(10)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top.index, top.values, color=C_ACCENT, alpha=0.85)
    ax.set_title("TOP 10 热门访问资源", fontsize=14, fontweight="bold", color="#1E293B")
    ax.set_xlabel("请求数")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_status(df, path):
    sc = df["status"].value_counts().sort_index()
    colors = [C_GREEN if s == 200 else C_ACCENT for s in sc.index]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([str(s) for s in sc.index], sc.values, color=colors, alpha=0.9)
    ax.set_title("HTTP 状态码分布", fontsize=14, fontweight="bold", color="#1E293B")
    ax.set_ylabel("请求数")
    for bar, v in zip(bars, sc.values):
        ax.text(bar.get_x() + bar.get_width()/2, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_region(df, path):
    rc = df.groupby("region").agg(pv=("ip", "size"), uv=("ip", "nunique")).sort_values("pv", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(rc))
    ax.bar([i - 0.2 for i in x], rc["pv"], width=0.4, label="PV", color=C_PRIMARY, alpha=0.85)
    ax.bar([i + 0.2 for i in x], rc["uv"], width=0.4, label="UV", color=C_GREEN, alpha=0.85)
    ax.set_xticks(list(x))
    ax.set_xticklabels(rc.index)
    ax.set_title("各地区 PV / UV 对比", fontsize=14, fontweight="bold", color="#1E293B")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    df = load_and_clean()

    pv = len(df)
    uv = df["ip"].nunique()
    err_rate = df["is_error"].mean()
    avg_bytes = df["bytes_sent"].mean()
    bot_rate = df["is_bot"].mean()

    # 会话分析：按 ip 排序，相邻请求间隔 > 30 分钟视为新会话
    d = df.sort_values(["ip", "timestamp"]).copy()
    d["new_session"] = (d.groupby("ip")["timestamp"].diff().dt.total_seconds() > 1800) | (d.groupby("ip").cumcount() == 0)
    d["session_id"] = d.groupby("ip")["new_session"].cumsum().astype(str) + "_" + d["ip"]
    n_sessions = d["session_id"].nunique()
    avg_session_len = d.groupby("session_id").size().mean()

    plot_hourly(df, os.path.join(OUT, "hourly.png"))
    plot_top_urls(df, os.path.join(OUT, "top_urls.png"))
    plot_status(df, os.path.join(OUT, "status.png"))
    plot_region(df, os.path.join(OUT, "region.png"))

    payload = {
        "total_logs": int(pv),
        "pv": int(pv),
        "uv": int(uv),
        "sessions": int(n_sessions),
        "error_rate": round(float(err_rate) * 100, 2),
        "bot_rate": round(float(bot_rate) * 100, 2),
        "avg_bytes": round(float(avg_bytes), 1),
        "avg_session_length": round(float(avg_session_len), 2),
        "top_urls": df["url"].value_counts().head(5).to_dict(),
        "date_range": f"{df['date'].min()} ~ {df['date'].max()}",
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n========== 分析完成 ==========")
    for k, v in payload.items():
        print(f"  {k:>20}: {v}")


if __name__ == "__main__":
    import json
    main()

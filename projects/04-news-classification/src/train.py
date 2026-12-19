"""
中文新闻文本分类 · 建模主脚本
-----------------------------
完整 NLP 流程：
  1. 中文分词（jieba）+ 停用词过滤
  2. 特征工程：TF-IDF
  3. 多模型对比：朴素贝叶斯 / 逻辑回归 / 线性SVM
  4. 模型评估：准确率、分类报告、混淆矩阵
  5. LDA 主题模型（无监督主题发现）
  6. 词云可视化

数据源（用参数切换）：
  - 默认：合成数据 data/news.csv（5 类，离线可复现）
  - --real：真实数据 data/news_real.csv（THUCNews 子集，10 类 6000 条）
    首次使用请先运行 python src/prepare_real_data.py 生成真实数据

用法：
  python src/train.py          # 合成数据
  python src/train.py --real   # 真实 THUCNews 数据

产物（输出到 output/，真实数据模式额外带 real_ 前缀，互不覆盖）：
  - confusion_matrix.png, lda_topics.png, wordcloud.png, category_dist.png
  - metrics.json
"""

import json
import os
import re
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.decomposition import LatentDirichletAllocation

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

C_PRIMARY = "#4F6BED"
C_ACCENT = "#FF7A59"

STOPWORDS = set([
    "的", "了", "和", "是", "在", "也", "就", "都", "而", "及", "与", "对",
    "近日", "相关", "话题", "受到", "广泛", "关注", "人士", "进行", "深入",
    "讨论", "此外", "成为", "新", "某", "公司", "方面", "表示", "指出",
    "业内人士", "对此", "记者", "报道", "一个", "没有", "可以", "我们", "你们",
])


def find_font():
    """自动查找中文字体路径，跨平台兼容。"""
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def cut(text: str) -> str:
    words = [w for w in jieba.lcut(text) if len(w) > 1 and w not in STOPWORDS and not re.match(r"^\W+$", w)]
    return " ".join(words)


def main():
    use_real = "--real" in sys.argv
    prefix = "real_" if use_real else ""
    data_path = os.path.join(BASE, "data", "news_real.csv" if use_real else "news.csv")

    if not os.path.exists(data_path):
        print(f"[错误] 找不到数据文件 {data_path}")
        if use_real:
            print("请先运行: python src/prepare_real_data.py")
        sys.exit(1)

    df = pd.read_csv(data_path)
    source = "真实 THUCNews 子集" if use_real else "合成数据"
    print(f"[数据] {source}：载入 {len(df)} 条新闻，{df['category'].nunique()} 个类别")

    # 类别分布
    dist = df["category"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(dist.index, dist.values, color=C_PRIMARY, alpha=0.85)
    ax.set_title(f"新闻类别分布（{source}）", fontsize=14, fontweight="bold", color="#1E293B")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(dist.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, prefix + "category_dist.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("[NLP] 正在进行中文分词...")
    corpus = df["content"].apply(cut)
    labels = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        corpus, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # TF-IDF 特征
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    print(f"[特征] TF-IDF 矩阵: {X_train_vec.shape}")

    models = {
        "朴素贝叶斯": MultinomialNB(alpha=0.1),
        "逻辑回归": LogisticRegression(max_iter=2000, random_state=42),
        "线性SVM": LinearSVC(C=1.0, random_state=42),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
        }
        fitted[name] = model
        print(f"[模型] {name}: {results[name]}")

    best_name = max(results, key=lambda k: results[k]["f1_weighted"])
    best_model = fitted[best_name]
    y_pred = best_model.predict(X_test_vec)
    print(f"\n最佳模型: {best_name}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # 混淆矩阵
    labels_order = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    figsize = (11, 9) if len(labels_order) > 6 else (7, 5.5)
    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay(cm, display_labels=labels_order).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"混淆矩阵 · {best_name}（{source}）", fontsize=13, fontweight="bold", color="#1E293B")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, prefix + "confusion_matrix.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # LDA 主题模型（主题数 = 类别数）
    n_topics = df["category"].nunique()
    print(f"[LDA] 正在训练 {n_topics} 个主题...")
    count_vec = CountVectorizer(max_features=2000, min_df=2, token_pattern=r"(?u)\b\w+\b")
    X_count = count_vec.fit_transform(corpus)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch")
    lda.fit(X_count)
    feature_names = count_vec.get_feature_names_out()

    topic_keywords = {}
    n_cols = min(n_topics, 5)
    n_rows = int(np.ceil(n_topics / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols, 3.6 * n_rows), squeeze=False)
    fig.suptitle(f"LDA 主题模型 · 各主题 TOP 关键词（{source}）", fontsize=15, fontweight="bold", color="#1E293B")
    colors = ["#4F6BED", "#FF7A59", "#2BB673", "#F5B841", "#9B6BED", "#06B6D4", "#EC4899", "#8B5CF6", "#14B8A6", "#F43F5E"]
    for t in range(n_topics):
        ax = axes[t // n_cols][t % n_cols]
        top_idx = lda.components_[t].argsort()[-8:][::-1]
        words = [feature_names[i] for i in top_idx]
        scores = lda.components_[t][top_idx]
        topic_keywords[f"主题{t + 1}"] = words[:5]
        ax.barh(words[::-1], scores[::-1], color=colors[t % len(colors)], alpha=0.85)
        ax.set_title(f"主题 {t + 1}", fontsize=11)
        ax.tick_params(labelsize=8)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    # 隐藏多余子图
    for t in range(n_topics, n_rows * n_cols):
        axes[t // n_cols][t % n_cols].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, prefix + "lda_topics.png"), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 词云
    font_path = find_font()
    try:
        from wordcloud import WordCloud
        all_text = " ".join(corpus)
        wc = WordCloud(
            width=900, height=450, background_color="white",
            font_path=font_path, max_words=120, colormap="tab10",
        ).generate(all_text)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"新闻语料词云（{source}）", fontsize=14, fontweight="bold", color="#1E293B")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, prefix + "wordcloud.png"), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("[词云] 生成完成")
    except Exception as e:
        print(f"[词云] 跳过（{e}）")

    payload = {
        "data_source": source,
        "best_model": best_name,
        "model_comparison": results,
        "total_samples": int(len(df)),
        "num_classes": int(df["category"].nunique()),
        "test_size": int(len(X_test)),
        "lda_topics": topic_keywords,
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    with open(os.path.join(OUT, prefix + "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n========== 建模完成 ==========")
    print(f"数据源: {source} | 最佳模型: {best_name} | 准确率: {results[best_name]['accuracy']}")


if __name__ == "__main__":
    main()

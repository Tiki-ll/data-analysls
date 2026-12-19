"""
中文新闻文本数据生成器
----------------------
合成一份带类别标签的中文新闻标题+正文数据，用于文本分类与主题模型演示。

5 个类别：科技 / 体育 / 财经 / 娱乐 / 教育
每个类别用一组主题词按不同权重组合，保证文本有可辨识的类别特征。
固定随机种子，可复现。
"""

import numpy as np
import pandas as pd

SEED = 521
N_PER_CLASS = 300

# 类别 -> 主题词池（带权重，模拟真实语料的词汇分布）
TOPIC_WORDS = {
    "科技": {
        "words": ["人工智能", "芯片", "算法", "大模型", "数据中心", "5G", "云计算",
                  "量子计算", "自动驾驶", "操作系统", "开源", "程序员", "算力", "神经网络"],
        "templates": ["{a}技术取得新突破", "{a}行业迎来快速发展", "专家解读{a}未来趋势",
                      "某公司发布新一代{a}产品", "{a}应用场景持续拓展"],
    },
    "体育": {
        "words": ["球队", "比赛", "冠军", "联赛", "球员", "教练", "进球", "决赛",
                  "奥运会", "训练", "赛季", "转会", "球迷", "体能"],
        "templates": ["{a}在关键比赛中获胜", "{a}赛季表现引人关注", "球迷热议{a}的表现",
                      "{a}宣布加盟新俱乐部", "教练谈{a}的训练计划"],
    },
    "财经": {
        "words": ["股市", "利率", "通胀", "GDP", "投资", "基金", "汇率", "房价",
                  "营收", "利润", "货币政策", "债券", "消费", "出口"],
        "templates": ["{a}数据超出市场预期", "分析师预测{a}走势", "{a}对经济影响几何",
                      "三季度{a}报告发布", "政策调整利好{a}市场"],
    },
    "娱乐": {
        "words": ["电影", "明星", "演唱会", "综艺", "导演", "票房", "新剧", "歌手",
                  "颁奖礼", "粉丝", "影视", "专辑", "演员", "红毯"],
        "templates": ["{a}引发网友热议", "{a}票房再创新高", "粉丝期待{a}新作品",
                      "导演分享{a}幕后故事", "{a}成为热门话题"],
    },
    "教育": {
        "words": ["学生", "高考", "老师", "课程", "大学", "考研", "校园", "教育",
                  "考试", "招生", "培训", "教材", "课堂", "毕业生"],
        "templates": ["{a}政策迎来新调整", "专家谈{a}改革方向", "{a}成为社会焦点",
                      "新学期{a}工作启动", "调查显示{a}现状"],
    },
}


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for label, cfg in TOPIC_WORDS.items():
        words, templates = cfg["words"], cfg["templates"]
        for _ in range(N_PER_CLASS):
            # 组合 3-5 个主题词 + 模板，形成有类别特征的标题
            picked = rng.choice(words, size=rng.integers(3, 6), replace=True)
            title = rng.choice(templates).format(a=picked[0])
            extra = "，".join(picked[1:])
            content = f"{title}。近日，{extra}等相关话题受到广泛关注，业内人士对此进行了深入讨论。"
            rows.append({"category": label, "title": title, "content": content})

    df = pd.DataFrame(rows)
    # 打乱顺序
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "id", [f"N{10000 + i}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(__file__), "..", "data", "news.csv")
    df = generate()
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] 生成 {len(df):,} 条新闻 -> {out}")
    print(df["category"].value_counts().to_string())

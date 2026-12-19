# 项目四：中文新闻文本分类 NLP 实战

> 用 jieba 分词 + TF-IDF + 多分类模型完成中文新闻分类，并用 LDA 做无监督主题发现——**NLP 岗位**的经典入门到进阶案例。
> 项目提供**合成数据**与**真实 THUCNews 数据**两套数据源，真实数据下 10 分类准确率 **93.2%**。

## 一、业务背景与目标

新闻平台需要对海量资讯自动归类，用于推荐、检索与内容运营。本项目目标：

- 构建分类器，将新闻自动归类（合成数据 5 类 / 真实数据 10 类）
- 对比多个分类模型的效果
- 用 LDA 主题模型无监督地发现文本中的潜在主题

## 二、技术栈

| 环节 | 工具 |
|------|------|
| 中文分词 | jieba |
| 文本特征 | TF-IDF（1-2 gram，词表 5000） |
| 分类模型 | 朴素贝叶斯 / 逻辑回归 / 线性 SVM |
| 主题模型 | LDA（隐含狄利克雷分布） |
| 可视化 | Matplotlib / WordCloud 词云 |

## 三、数据集说明（两套数据源）

### 数据源 A：合成数据（`data/news.csv`）
1500 条、5 类（科技/体育/财经/娱乐/教育），按主题词池加权生成，**离线零依赖、完全可复现**。适合快速演示流程。

### 数据源 B：真实数据（`data/news_real.csv`）⭐ 推荐
- **来源**：[THUCNews 数据集](http://thuctc.thunlp.org)（清华大学 NLP 组基于新浪新闻 RSS 构建），经 [PaddleNLP 镜像](https://bj.bcebos.com/paddlenlp/datasets/thucnews.zip) 获取子集
- **规模**：从官方 train 集每类采样 600 条，共 **6000 条、10 个类别**（体育/娱乐/家居/房产/教育/时尚/时政/游戏/科技/财经）
- 保留了真实新闻的长文本、口语化表达与类别边界模糊等特性

> 真实数据的引入让模型准确率从"合成数据的 100%"回落到"真实数据的 93.2%"——这不是退步，而是**可信度的提升**：各类别 F1 出现差异（体育 1.00 / 科技 0.89），真实反映了语义相近类别（如科技↔时政、房产↔家居）的混淆，面试讲解时非常有说服力。

## 四、建模流程

### 1. 文本预处理
jieba 精确模式分词 → 停用词过滤 → 去除单字与标点。

### 2. 特征工程
TF-IDF 向量化，`ngram_range=(1,2)`，`min_df=2`，词表 5000。

### 3. 分类模型对比
朴素贝叶斯 / 逻辑回归 / 线性 SVM，用加权 F1 选最佳模型，输出分类报告与混淆矩阵。

真实数据结果（10 类，测试集 1200）：

| 模型 | 准确率 | 加权 F1 |
|------|--------|---------|
| 朴素贝叶斯 | ~0.90 | ~0.90 |
| 逻辑回归 | **0.9317** | **0.9317** |
| 线性 SVM | 0.9300 | 0.9300 |

### 4. LDA 主题发现
`CountVectorizer + LDA` 拟合与类别数相同的主题数，输出每个主题 TOP 关键词。可观察主题与类别的对应关系（如"赛季/教练/球迷"对应体育主题）。

## 五、项目成果

合成数据产物在 `output/`，真实数据产物带 `real_` 前缀，两套互不覆盖：

| 文件 | 说明 |
|------|------|
| `output/real_confusion_matrix.png` | 真实数据 10 类混淆矩阵 |
| `output/real_lda_topics.png` | 真实数据 LDA 主题关键词 |
| `output/real_wordcloud.png` | 真实语料词云 |
| `output/real_category_dist.png` | 类别分布 |
| `output/real_metrics.json` | 真实数据全部指标 |

## 六、如何运行

```bash
pip install pandas numpy matplotlib scikit-learn jieba wordcloud

# 方式一：合成数据（5 类，秒级）
python src/generate_data.py
python src/train.py

# 方式二：真实 THUCNews 数据（10 类）⭐
python src/prepare_real_data.py   # 首次运行会从百度BOS下载67MB数据并采样，生成 news_real.csv
python src/train.py --real        # 真实数据已随项目附带，可直接跑这步
```

> `news_real.csv`（3.5MB）已随作品集附带，开箱即用；`prepare_real_data.py` 仅在需要重新生成或换种子时运行。



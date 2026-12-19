# 数据科学与大数据技术 · 作品集

## 目录结构

```
portfolio/
├── index.html                      # 展示网站首页
├── README.md                       # 本文件
├── requirements.txt                # 依赖清单
├── assets/
│   ├── css/style.css               # 网站样式
│   ├── js/config.js                # 个人信息配置
│   └── js/main.js                  # 交互脚本（读取各项目指标）
└── projects/
    ├── 01-ecommerce-user-behavior/ # 项目一：电商用户行为分析（数据分析）
    ├── 02-customer-churn/          # 项目二：客户流失预测（机器学习）
    ├── 03-spark-log-pipeline/      # 项目三：日志分析管道（大数据工程）
    └── 04-news-classification/     # 项目四：新闻文本分类（NLP）
```

## 项目一览

| # | 项目 | 方向 | 核心技术 | 亮点产出 |
|---|------|------|----------|------|
| 01 | 电商用户行为分析与可视化看板 | 数据分析 / 可视化 | Pandas · Plotly · RFM | 交互看板 + 4 张图表 |
| 02 | 客户流失预测机器学习模型 | 机器学习 | Scikit-learn · XGBoost · **SHAP** | 4模型对比 + SHAP 蜂群图，AUC 0.859 |
| 03 | 基于 PySpark 的日志分析管道 | 大数据工程 | Spark SQL · 窗口函数 · Parquet | 4 张图表 + 双版本实现 |
| 04 | 中文新闻文本分类 NLP 实战 | 自然语言处理 | jieba · TF-IDF · LDA · **真实THUCNews** | 10类真实数据准确率 **93.2%** + 词云 |


### 1. 安装依赖
```bash
python -m pip install -r requirements.txt
```

### 2. 运行各项目
```bash
# 项目一
cd projects/01-ecommerce-user-behavior
python src/generate_data.py
python src/analysis.py

# 项目二
cd projects/02-customer-churn
python src/generate_data.py
python src/train.py

# 项目三
cd projects/03-spark-log-pipeline
python src/generate_data.py
python src/local_analysis.py

# 项目四
cd projects/04-news-classification
python src/generate_data.py
python src/train.py
```



## ✨ 作品集亮点

1. **端到端闭环**：每个项目都从数据生成 → 处理 → 建模/分析 → 可视化 → 结论，体现完整工程能力。
2. **可复现性**：所有数据用固定种子合成，面试官 clone 后一键复现，体现数据工程规范。
3. **业务导向**：每个 README 都有"业务背景""面试讲解要点""可扩展方向"，展示的不只是代码，而是思考。
4. **双版本实现**：项目三同时提供 PySpark 生产版与 Pandas 本地版，体现对工程落地的理解。
5. **真实产出**：所有图表和指标由脚本真实运行产生。


---

 *用数据说话，让价值可见。*

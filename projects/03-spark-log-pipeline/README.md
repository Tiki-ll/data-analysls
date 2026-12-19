# 项目三：基于 PySpark 的 Web 日志分析大数据管道

> 用 Medallion（Bronze → Silver → Gold）架构处理 5 万条 Web 访问日志，展示**大数据工程**能力：Spark SQL、窗口函数、列式存储。

## 一、业务背景与目标

Web 访问日志是互联网公司最基础的数据资产。本项目模拟搭建一条日志分析管道，回答：

- 站点整体流量健康度如何（PV / UV / 错误率 / 爬虫占比）？
- 哪些资源最热门？流量在一天中如何分布？
- 用户会话质量如何（平均会话长度）？
- 各地区的访问量与安全状况如何？

## 二、技术栈

| 环节 | 工具 |
|------|------|
| 分布式计算 | PySpark（SparkSession / DataFrame API） |
| 数据查询 | Spark SQL |
| 高级分析 | 窗口函数（会话划分） |
| 存储 | Parquet 列式存储（Gold 层落盘） |
| 降级运行 | Pandas（本地无 Spark 环境时） |

## 三、架构设计：Medallion 分层

```
Raw CSV (access_log.csv)
    │
    ▼
[ Bronze 层 ]  原始数据落地，时间戳结构化
    │
    ▼
[ Silver 层 ]  清洗：过滤异常、去重、派生字段(date/hour/is_error/is_bot)
    │
    ▼
[ Gold 层 ]    业务聚合：PV/UV、状态码、热门资源、小时流量、地区、会话
    │
    ▼
  Parquet 文件 + 可视化图表
```

**为什么分层？** 每一层职责单一，便于数据血缘追踪、质量校验与复用——这是企业级数据平台的标准实践。

## 四、关键分析逻辑

1. **会话划分**：按 IP 分组按时间排序，相邻请求间隔 > 30 分钟则视为新会话（`lag` 窗口函数 + 累加求和）。
2. **爬虫识别**：User-Agent 中包含 `bot` 的请求打标，评估干扰流量占比。
3. **错误率监控**：status ≥ 400 标记为错误请求，按地区聚合定位异常。

## 五、双版本实现（重要）

本项目提供**两份实现，分析口径完全一致**：

| 脚本 | 环境 | 用途 |
|------|------|------|
| `src/spark_pipeline.py` | Spark 3.4+ / Python 3.8-3.11 / Java 8+ | 展示生产级大数据能力，输出 Parquet |
| `src/local_analysis.py` | Python + Pandas | 无 Spark 环境时本地跑通，输出图表与指标 |

> 面试提示：可以向面试官展示 Spark 版本说明工程能力，同时用本地版现场演示结果——**"同一逻辑，分布式与单机两种实现"**本身就是加分项。

## 六、如何运行

```bash
# 1. 生成日志数据
python src/generate_data.py

# 2-A. 本地版（无需 Spark，推荐先跑这个看结果）
pip install pandas matplotlib
python src/local_analysis.py

# 2-B. Spark 版（需 Spark 环境）
# 设置 JAVA_HOME 指向 Java 8，安装 pyspark 后：
# python src/spark_pipeline.py
```

## 七、项目成果

`output/` 目录：`hourly.png`（小时流量）、`top_urls.png`（热门资源）、`status.png`（状态码）、`region.png`（地区 PV/UV）、`metrics.json`（指标汇总）。


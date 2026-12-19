"""
Web 日志分析大数据管道 · PySpark 生产版
=========================================
展示企业级大数据处理流程（Medallion 架构：Bronze -> Silver -> Gold）：

  Bronze 层：原始日志落地，字段结构化
  Silver 层：清洗（过滤异常、解析字段、去重）
  Gold  层：业务聚合（PV/UV、状态码、热门资源、小时流量、地区分布、会话分析）

技术点：
  - SparkSession 配置与自适应查询
  - DataFrame API + Spark SQL
  - 窗口函数（会话划分、排名）
  - 分区写出 Parquet（列式存储）

运行环境：Spark 3.4+ / Python 3.8-3.11 / Java 8+
（当前作品集环境 Python 3.13 可能不兼容 PySpark，故另附 local_analysis.py 降级版）
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(BASE, "data", "access_log.csv")
OUT = os.path.join(BASE, "output", "gold")


def build_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("WebLogAnalytics")
        .master("local[*]")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )


def bronze(spark: SparkSession):
    """Bronze 层：读取原始 CSV，结构化时间戳。"""
    df = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(RAW)
    )
    df = df.withColumn("timestamp", F.to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss"))
    return df


def silver(bronze_df):
    """Silver 层：清洗 + 派生字段。"""
    df = bronze_df.filter(F.col("status").isNotNull())
    df = df.withColumn("date", F.to_date("timestamp"))
    df = df.withColumn("hour", F.hour("timestamp"))
    df = df.withColumn("is_error", (F.col("status") >= 400).cast("int"))
    df = df.withColumn("is_bot", F.lower("user_agent").contains("bot").cast("int"))
    # 去重：相同 ip+时间戳+url 视为重复请求
    df = df.dropDuplicates(["ip", "timestamp", "url"])
    return df


def gold(silver_df):
    """Gold 层：业务聚合，返回多个数据集。"""
    total = silver_df.count()
    uv = silver_df.select("ip").distinct().count()
    errors = silver_df.filter(F.col("is_error") == 1).count()

    # 1. PV / UV / 错误率总览
    overview = silver_df.agg(
        F.count("*").alias("pv"),
        F.countDistinct("ip").alias("uv"),
        F.avg("is_error").alias("error_rate"),
        F.avg("bytes_sent").alias("avg_bytes"),
    )

    # 2. 热门资源 TOP10
    top_urls = (
        silver_df.groupBy("url")
        .agg(F.count("*").alias("pv"))
        .orderBy(F.desc("pv"))
        .limit(10)
    )

    # 3. 状态码分布
    status_dist = silver_df.groupBy("status").count().orderBy("status")

    # 4. 小时流量
    hourly = silver_df.groupBy("hour").count().orderBy("hour")

    # 5. 地区分布 + 各地区错误率
    region = silver_df.groupBy("region").agg(
        F.count("*").alias("pv"),
        F.avg("is_error").alias("error_rate"),
    ).orderBy(F.desc("pv"))

    # 6. 会话分析（窗口函数）：按 ip 划分会话，30 分钟无操作则新会话
    w = Window.partitionBy("ip").orderBy("timestamp")
    sessionized = silver_df.withColumn(
        "session_id",
        F.sum(
            F.when(
                F.unix_timestamp("timestamp") - F.lag("timestamp").over(w).cast("long") > 1800, 1
            ).otherwise(0)
        ).over(Window.partitionBy("ip").orderBy("timestamp").rowsBetween(Window.unboundedPreceding, 0))
    )
    session_stats = sessionized.groupBy("session_id").agg(
        F.first("ip").alias("ip"),
        F.count("*").alias("events"),
        F.min("timestamp").alias("start"),
        F.max("timestamp").alias("end"),
    )

    return {
        "overview": overview,
        "top_urls": top_urls,
        "status_dist": status_dist,
        "hourly": hourly,
        "region": region,
        "session_stats": session_stats,
        "total": total, "uv": uv, "errors": errors,
    }


def main():
    spark = build_session()
    spark.sparkContext.setLogLevel("WARN")

    print("=== Bronze 层 ===")
    bronze_df = bronze(spark)
    bronze_df.printSchema()

    print("=== Silver 层 ===")
    silver_df = silver(bronze_df)
    silver_df.cache()
    print(f"清洗后记录数: {silver_df.count()}")

    print("=== Gold 层 ===")
    results = gold(silver_df)

    # 写出 Gold 层为 Parquet（列式存储，生产常用）
    os.makedirs(OUT, exist_ok=True)
    for name, df in results.items():
        if hasattr(df, "write"):
            df.write.mode("overwrite").parquet(os.path.join(OUT, name))
    print(f"[OK] Gold 层数据已写出 -> {OUT}")

    results["overview"].show()
    results["top_urls"].show(10)
    results["status_dist"].show()
    results["hourly"].show(24)
    results["region"].show()

    spark.stop()


if __name__ == "__main__":
    main()

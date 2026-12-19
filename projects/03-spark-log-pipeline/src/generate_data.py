"""
Web 访问日志生成器
------------------
合成一份 Nginx 风格的 Web 访问日志（CSV 格式，便于 Spark 读取），用于大数据管道演示。

字段：ip, timestamp, method, url, status, bytes_sent, user_agent, region
业务规律：
  - 少数热门 URL 占据大部分流量（长尾分布）
  - 存在一定比例的异常请求（404 / 500）
  - 流量按小时波动（白天高峰）

固定随机种子，可复现。
"""

import csv
import os
import random
from datetime import datetime, timedelta

SEED = 42
N = 50000
START = datetime(2024, 5, 1, 0, 0, 0)
DAYS = 7

URLS = [
    "/", "/product/1001", "/product/1002", "/product/1003", "/cart",
    "/checkout", "/user/login", "/user/register", "/search", "/about",
    "/api/v1/items", "/static/app.js", "/blog/post/88", "/help",
]
URL_WEIGHTS = [30, 15, 12, 10, 8, 5, 6, 3, 5, 2, 2, 1, 1, 1]
REGIONS = ["华东", "华南", "华北", "华中", "西南", "东北"]
UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0) Safari/605.1",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) Safari/605.1",
    "Mozilla/5.0 (Linux; Android 13) Chrome/123.0",
]


def _hour_prob(hour: int) -> float:
    return 0.3 if hour < 6 else (0.7 if hour < 9 else (1.5 if 9 <= hour < 12 else (1.0 if hour < 18 else 2.0)))


def generate(path: str):
    rng = random.Random(SEED)
    hours = list(range(24))
    weights = [_hour_prob(h) for h in hours]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ip", "timestamp", "method", "url", "status", "bytes_sent", "user_agent", "region"])
        for i in range(N):
            day = rng.randint(0, DAYS - 1)
            hour = rng.choices(hours, weights=weights)[0]
            minute, second = rng.randint(0, 59), rng.randint(0, 59)
            ts = START + timedelta(days=day, hours=hour, minutes=minute, seconds=second)
            ip = f"192.168.{rng.randint(0, 20)}.{rng.randint(1, 254)}"
            method = "POST" if rng.random() < 0.15 else "GET"
            url = rng.choices(URLS, weights=URL_WEIGHTS)[0]
            # 异常请求：5% 404，2% 500
            r = rng.random()
            status = 404 if r < 0.05 else (500 if r < 0.07 else 200)
            bytes_sent = rng.randint(200, 5000) if status == 200 else rng.randint(0, 300)
            ua = rng.choice(UA_POOL)
            region = rng.choice(REGIONS)
            w.writerow([ip, ts.strftime("%Y-%m-%d %H:%M:%S"), method, url, status, bytes_sent, ua, region])
    print(f"[OK] 生成 {N:,} 条访问日志 -> {path}")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data", "access_log.csv")
    generate(out)

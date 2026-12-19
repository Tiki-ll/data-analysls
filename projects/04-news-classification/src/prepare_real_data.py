"""
THUCNews 真实数据准备脚本
--------------------------
从 PaddleNLP 提供的 THUCNews 子集（thucnews.zip）中，按类别均衡采样，
生成用于训练的 data/news_real.csv。

数据来源：https://bj.bcebos.com/paddlenlp/datasets/thucnews.zip （百度 BOS 官方镜像）
原始数据集：清华大学 NLP 组 THUCNews，10 个新闻类别。

用法：
  1. 将 thucnews.zip 放到 data/ 目录（脚本也支持自动下载）
  2. python src/prepare_real_data.py
  3. python src/train.py --real
"""

import csv
import os
import random
import urllib.request
import zipfile

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE, "data")
ZIP_PATH = os.path.join(DATA_DIR, "thucnews.zip")
OUT = os.path.join(DATA_DIR, "news_real.csv")
ZIP_URL = "https://bj.bcebos.com/paddlenlp/datasets/thucnews.zip"

PER_CLASS = 600   # 每类采样条数 -> 总计 6000 条
SEED = 42
MAX_LEN = 180     # 正文截断长度，保证训练速度


def ensure_zip():
    if os.path.exists(ZIP_PATH):
        return
    print(f"[下载] 正在下载 THUCNews 数据集（约 67MB）...")
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    print("[下载] 完成")


def main():
    ensure_zip()
    rng = random.Random(SEED)
    z = zipfile.ZipFile(ZIP_PATH)

    labels = z.read("thucnews/label.txt").decode("utf-8").split()
    buckets = {lab: [] for lab in labels}

    with z.open("thucnews/train.txt") as f:
        for raw in f:
            line = raw.decode("utf-8").rstrip("\n")
            if "\t" not in line:
                continue
            label, text = line.split("\t", 1)
            text = text.strip().replace("\n", " ")
            if label in buckets and len(text) > 10:
                buckets[label].append(text[:MAX_LEN])

    rows = []
    for lab in labels:
        pool = buckets[lab]
        rng.shuffle(pool)
        picked = pool[:PER_CLASS]
        for i, text in enumerate(picked):
            rows.append({
                "id": f"R{labels.index(lab):02d}{i:04d}",
                "category": lab,
                "title": text[:40],      # 用正文前 40 字作为标题
                "content": text,
            })
        print(f"  {lab}: 可用 {len(pool)} 条，采样 {len(picked)} 条")

    rng.shuffle(rows)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "category", "title", "content"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n[OK] 生成真实数据集 {len(rows):,} 条 -> {OUT}")


if __name__ == "__main__":
    import csv
    main()

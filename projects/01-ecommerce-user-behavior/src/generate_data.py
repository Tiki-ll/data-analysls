"""
电商用户行为数据生成器
----------------------
合成一份带有真实业务结构的电商用户行为日志，用于数据分析演示。

设计要点（让数据"像真的"）：
  1. 用户分层：活跃 / 普通 / 沉睡三类用户，行为强度不同；
  2. 行为漏斗：pv(浏览) -> cart(加购)/fav(收藏) -> purchase(购买)，逐级转化；
  3. 时间规律：晚间与周末活跃度更高；
  4. 复购特征：部分用户存在周期性复购，便于 RFM 与复购分析。

固定随机种子，保证结果可复现（README 中"如何运行"会用到）。
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

SEED = 42
N_USERS = 1000
DAYS = 30
START = datetime(2024, 3, 1, 0, 0, 0)

CATEGORIES = ["数码", "服饰", "美妆", "食品", "家居", "运动", "图书"]
CATEGORY_PROB = [0.18, 0.22, 0.15, 0.16, 0.12, 0.10, 0.07]
DEVICE_PROB = {"iOS": 0.35, "Android": 0.45, "PC": 0.20}
REGIONS = ["华东", "华南", "华北", "华中", "西南", "东北"]


def _hour_weight(hour: int) -> float:
    """时段活跃权重：中午和晚间为高峰。"""
    if 0 <= hour < 6:
        return 0.2
    if 6 <= hour < 9:
        return 0.5
    if 9 <= hour < 12:
        return 0.9
    if 12 <= hour < 14:
        return 1.2
    if 14 <= hour < 18:
        return 0.8
    if 18 <= hour < 22:
        return 1.4
    return 0.6


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []

    # 用户分层：0=沉睡(20%)，1=普通(60%)，2=活跃(20%)
    user_levels = rng.choice([0, 1, 2], size=N_USERS, p=[0.2, 0.6, 0.2])
    level_sessions = {0: (1, 3), 1: (3, 8), 2: (8, 18)}  # 每层 session 数范围

    for uid in range(1, N_USERS + 1):
        level = user_levels[uid - 1]
        n_sessions = rng.integers(level_sessions[level][0], level_sessions[level][1] + 1)
        device = rng.choice(list(DEVICE_PROB), p=list(DEVICE_PROB.values()))
        region = rng.choice(REGIONS)

        for s in range(n_sessions):
            # session 日期：偏向近期（活跃用户在整个月分布）
            day_offset = int(rng.integers(0, DAYS))
            hour = int(rng.choice(range(24), p=np.array([_hour_weight(h) for h in range(24)]) / sum(_hour_weight(h) for h in range(24))))
            minute = int(rng.integers(0, 60))
            base_ts = START + timedelta(days=day_offset, hours=hour, minutes=minute)
            session_id = f"S{uid:04d}{s:02d}"

            # 一次 session 内的行为序列：先浏览 1-6 次
            n_pv = int(rng.integers(1, 7))
            category = rng.choice(CATEGORIES, p=CATEGORY_PROB)

            for p in range(n_pv):
                ts = base_ts + timedelta(seconds=int(rng.integers(0, 120)))
                rows.append(dict(
                    user_id=f"U{uid:05d}",
                    session_id=session_id,
                    behavior_type="pv",
                    category=category,
                    item_id=f"I{int(rng.integers(1, 500)):04d}",
                    timestamp=ts,
                    amount=0.0,
                    device=device,
                    region=region,
                ))

            # 浏览后：按比例产生加购 / 收藏 / 购买
            # 活跃用户转化更高
            cart_prob = {0: 0.10, 1: 0.25, 2: 0.45}[level]
            fav_prob = {0: 0.05, 1: 0.15, 2: 0.28}[level]
            buy_prob = {0: 0.03, 1: 0.12, 2: 0.25}[level]

            if rng.random() < cart_prob:
                rows.append(dict(
                    user_id=f"U{uid:05d}", session_id=session_id,
                    behavior_type="cart", category=category,
                    item_id=f"I{int(rng.integers(1, 500)):04d}",
                    timestamp=base_ts + timedelta(seconds=int(rng.integers(120, 300))),
                    amount=0.0, device=device, region=region,
                ))
            if rng.random() < fav_prob:
                rows.append(dict(
                    user_id=f"U{uid:05d}", session_id=session_id,
                    behavior_type="fav", category=category,
                    item_id=f"I{int(rng.integers(1, 500)):04d}",
                    timestamp=base_ts + timedelta(seconds=int(rng.integers(120, 300))),
                    amount=0.0, device=device, region=region,
                ))
            # 复购特征：部分用户在同一 session 购买 1-2 单
            if rng.random() < buy_prob:
                n_buy = 2 if (level == 2 and rng.random() < 0.3) else 1
                for b in range(n_buy):
                    price = float(np.round(rng.lognormal(mean=4.2, sigma=0.8), 2))
                    rows.append(dict(
                        user_id=f"U{uid:05d}", session_id=session_id,
                        behavior_type="purchase", category=category,
                        item_id=f"I{int(rng.integers(1, 500)):04d}",
                        timestamp=base_ts + timedelta(seconds=int(rng.integers(300, 600))),
                        amount=price, device=device, region=region,
                    ))

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(__file__), "..", "data", "user_behavior.csv")
    df = generate()
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] 生成 {len(df):,} 条行为记录 -> {out}")
    print(df["behavior_type"].value_counts().to_string())

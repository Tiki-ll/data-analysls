"""
电信客户流失数据生成器
----------------------
合成一份带有真实业务规律的客户流失数据（二分类），用于机器学习建模演示。

流失规律设计（保证模型能学到有意义的模式，而非噪声）：
  - 在网时长 tenure 越短越易流失（新用户风险高）
  - 月付合约（Month-to-month）流失率显著高于年付
  - 高月费 + 无技术支持 的客户更易流失
  - 老年用户、无亲属支持的用户流失率偏高

固定随机种子，结果可复现。
"""

import numpy as np
import pandas as pd

SEED = 2024
N = 6000


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    gender = rng.choice(["Male", "Female"], N)
    senior = (rng.random(N) < 0.16).astype(int)
    partner = (rng.random(N) < 0.48).astype(int)
    dependents = (rng.random(N) < 0.30).astype(int)
    tenure = rng.integers(1, 73, N)  # 1-72 个月

    contract = rng.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N,
                         p=[0.35, 0.18, 0.22, 0.25])
    tech_support = rng.choice(["Yes", "No", "No internet"], N, p=[0.35, 0.45, 0.20])
    streaming = rng.choice(["Yes", "No", "No internet"], N, p=[0.45, 0.40, 0.15])

    # 月费：光纤更贵，随在网时长略升
    base = np.where(internet == "Fiber optic", 75, np.where(internet == "DSL", 55, 25))
    monthly = np.clip(base + rng.normal(0, 8, N) + tenure * 0.12, 18, 120)
    monthly = np.round(monthly, 2)
    total = np.round(monthly * tenure * rng.uniform(0.9, 1.05, N), 2)

    # ---- 用逻辑函数建模流失概率（真实业务规律）----
    logit = (
        -1.2
        - 0.045 * tenure
        + 1.1 * (contract == "Month-to-month")
        - 0.7 * (contract == "Two year")
        + 0.6 * (internet == "Fiber optic")
        + 0.5 * (payment == "Electronic check")
        + 0.8 * (tech_support == "No") * (internet != "No")
        + 0.05 * (monthly - 60)
        + 0.5 * senior
        - 0.35 * partner
        - 0.3 * dependents
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(N) < prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"C{10000 + i}" for i in range(N)],
        "gender": gender,
        "senior_citizen": senior,
        "partner": partner,
        "dependents": dependents,
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": payment,
        "tech_support": tech_support,
        "streaming_tv": streaming,
        "monthly_charges": monthly,
        "total_charges": total,
        "churn": churn,
    })
    return df


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(__file__), "..", "data", "telecom_churn.csv")
    df = generate()
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] 生成 {len(df):,} 条客户记录 -> {out}")
    print(f"流失率: {df['churn'].mean() * 100:.1f}%")
    print(df.groupby("contract_type")["churn"].mean().round(3).to_string())

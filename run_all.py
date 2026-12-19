"""
一键运行所有项目
----------------
用法：python run_all.py
依次生成数据并运行四个项目的分析/训练脚本，全部产物输出到各自 output/ 目录。
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
# 每项：(脚本, [参数])。项目四默认用真实 THUCNews 数据（已随作品集附带）
PROJECTS = [
    ("01-ecommerce-user-behavior", ["src/generate_data.py", "src/analysis.py"]),
    ("02-customer-churn", ["src/generate_data.py", "src/train.py"]),
    ("03-spark-log-pipeline", ["src/generate_data.py", "src/local_analysis.py"]),
    ("04-news-classification", ["src/train.py --real"]),
]


def run(script, cwd):
    print(f"\n{'=' * 60}")
    print(f"▶ 运行 {script}")
    print('=' * 60)
    result = subprocess.run([sys.executable] + script.split(), cwd=cwd)
    if result.returncode != 0:
        print(f"❌ {script} 运行失败（退出码 {result.returncode}）")
        return False
    return True


def main():
    ok = True
    for name, scripts in PROJECTS:
        cwd = os.path.join(ROOT, "projects", name)
        for script in scripts:
            if not run(script, cwd):
                ok = False
                break
    print(f"\n{'=' * 60}")
    if ok:
        print("✅ 全部项目运行完成！产物在各项目 output/ 目录。")
        print("   现在可打开 index.html 查看展示网站。")
    else:
        print("⚠️  部分项目运行失败，请查看上方日志。")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""生成乳品质量预测演示数据。

说明：
1. 本脚本生成的数据是模拟数据，只用于保证项目代码可以直接跑通。
2. 正式课程作业建议替换为公开 Milk Grading / Milk Quality Prediction 数据集。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_demo_dataset(output_path: str | Path = "data/milknew_demo.csv", random_state: int = 42) -> Path:
    """生成三分类乳品质量演示数据。

    生成逻辑尽量接近乳品质量检测的常识：
    - 高质量：pH 接近中性偏弱酸范围，温度适中，口感/气味/脂肪指标较好，浑浊度较低；
    - 中等质量：部分指标略有偏离；
    - 低质量：pH、温度或感官指标明显异常。
    """
    rng = np.random.default_rng(random_state)
    rows = []

    def add_rows(label: str, n: int) -> None:
        for _ in range(n):
            if label == "high":
                ph = rng.normal(6.65, 0.12)
                temp = rng.normal(38, 5)
                taste = rng.choice([1, 0], p=[0.92, 0.08])
                odor = rng.choice([1, 0], p=[0.90, 0.10])
                fat = rng.choice([1, 0], p=[0.88, 0.12])
                turbidity = rng.choice([0, 1], p=[0.85, 0.15])
                colour = rng.normal(250, 4)
            elif label == "medium":
                ph = rng.normal(6.25, 0.35)
                temp = rng.normal(48, 10)
                taste = rng.choice([1, 0], p=[0.62, 0.38])
                odor = rng.choice([1, 0], p=[0.58, 0.42])
                fat = rng.choice([1, 0], p=[0.60, 0.40])
                turbidity = rng.choice([0, 1], p=[0.50, 0.50])
                colour = rng.normal(245, 8)
            else:
                ph = rng.choice([rng.normal(5.4, 0.45), rng.normal(7.8, 0.35)])
                temp = rng.normal(60, 12)
                taste = rng.choice([1, 0], p=[0.25, 0.75])
                odor = rng.choice([1, 0], p=[0.22, 0.78])
                fat = rng.choice([1, 0], p=[0.35, 0.65])
                turbidity = rng.choice([0, 1], p=[0.25, 0.75])
                colour = rng.normal(235, 12)

            rows.append({
                "pH": round(float(np.clip(ph, 3.0, 9.5)), 2),
                "Temperature": round(float(np.clip(temp, 20, 90)), 1),
                "Taste": int(taste),
                "Odor": int(odor),
                "Fat": int(fat),
                "Turbidity": int(turbidity),
                "Colour": int(np.clip(round(colour), 200, 260)),
                "Grade": label,
            })

    add_rows("high", 400)
    add_rows("medium", 400)
    add_rows("low", 400)

    df = pd.DataFrame(rows).sample(frac=1, random_state=random_state).reset_index(drop=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    path = generate_demo_dataset()
    print(f"演示数据已生成：{path}")

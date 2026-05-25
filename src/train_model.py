"""乳品质量等级预测：模型训练与评价主程序。

运行方式：
    python src/train_model.py

数据要求：
    请将真实数据集 milknew.csv 放到 data/milknew.csv。
    本项目已经在 data/milknew.csv 中放入真实公开数据。

说明：
    默认保留 milknew.csv 的全部原始样本；如果想进行更严格的去重实验，
    可以运行：python src/train_model.py --drop-duplicates
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from model_wrappers import LabelEncodedClassifier

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FEATURES = ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]
TARGET = "Grade"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_demo_data_if_needed() -> Path:
    """当真实数据不存在时，生成演示数据，保证代码可以跑通。"""
    script_dir = PROJECT_ROOT / "scripts"
    sys.path.insert(0, str(script_dir))
    from make_demo_data import generate_demo_dataset

    demo_path = DATA_DIR / "milknew_demo.csv"
    if not demo_path.exists():
        generate_demo_dataset(demo_path)
    return demo_path


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """统一不同数据源中可能出现的列名写法。"""
    rename_map = {}
    normalized_to_original = {c.strip().lower().replace(" ", ""): c for c in df.columns}

    candidates = {
        "pH": ["ph", "pH"],
        "Temperature": ["temperature", "temprature", "temp"],
        "Taste": ["taste"],
        "Odor": ["odor", "odour"],
        "Fat": ["fat", "fat_", "fat1"],
        "Turbidity": ["turbidity"],
        "Colour": ["colour", "color"],
        "Grade": ["grade", "quality", "target", "label"],
    }

    for std_name, possible_names in candidates.items():
        for name in possible_names:
            key = name.strip().lower().replace(" ", "")
            if key in normalized_to_original:
                rename_map[normalized_to_original[key]] = std_name
                break

    df = df.rename(columns=rename_map)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(
            f"数据集中缺少必要字段：{missing}。请检查 CSV 列名是否包含 {FEATURES + [TARGET]}。"
        )
    return df[FEATURES + [TARGET]].copy()


def load_dataset(data_path: Path, drop_duplicates: bool = False) -> Tuple[pd.DataFrame, str, dict]:
    """加载数据。优先使用真实数据，缺失时使用演示数据。"""
    if data_path.exists():
        actual_path = data_path
        data_source = "真实公开数据文件 data/milknew.csv"
    else:
        actual_path = generate_demo_data_if_needed()
        data_source = "演示数据文件 data/milknew_demo.csv（正式作业建议替换为真实 milknew.csv）"

    raw_df = pd.read_csv(actual_path)
    raw_rows = int(len(raw_df))

    df = canonicalize_columns(raw_df)

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    df = df.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    rows_after_missing = int(len(df))
    duplicate_rows = int(df.duplicated().sum())
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
        data_source += "；已启用去重实验模式"

    if df.empty:
        raise ValueError("清洗后数据为空，请检查数据文件。")

    summary = {
        "raw_rows": raw_rows,
        "rows_after_missing": rows_after_missing,
        "duplicate_rows": duplicate_rows,
        "final_rows": int(len(df)),
        "drop_duplicates": bool(drop_duplicates),
    }
    return df, data_source, summary


def add_optional_models(models: Dict[str, Pipeline]) -> Dict[str, Pipeline]:
    """如果本机安装了 XGBoost / LightGBM，就加入模型对比；未安装则自动跳过。"""
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = Pipeline([
            ("model", LabelEncodedClassifier(
                XGBClassifier(
                    n_estimators=80,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    tree_method="hist",
                    random_state=42,
                    n_jobs=1,
                )
            )),
        ])
    except Exception as exc:
        print(f"提示：未启用 XGBoost，原因：{exc}")

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = Pipeline([
            ("model", LabelEncodedClassifier(
                LGBMClassifier(
                    n_estimators=120,
                    max_depth=-1,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    objective="multiclass",
                    random_state=42,
                    n_jobs=1,
                    verbose=-1,
                )
            )),
        ])
    except Exception as exc:
        print(f"提示：未启用 LightGBM，原因：{exc}")

    return models


def build_models() -> Dict[str, Pipeline]:
    """构建多个机器学习模型。"""
    scaler = ColumnTransformer(
        transformers=[("num", StandardScaler(), FEATURES)],
        remainder="drop",
    )

    models: Dict[str, Pipeline] = {
        "Logistic Regression": Pipeline([
            ("scaler", scaler),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(random_state=42, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ]),
        "SVM-RBF": Pipeline([
            ("scaler", scaler),
            ("model", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        ]),
        "KNN": Pipeline([
            ("scaler", scaler),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "GBDT": Pipeline([
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
    }
    return add_optional_models(models)


def evaluate_models(X_train, X_test, y_train, y_test):
    """训练并评价模型，返回模型对比结果、最优模型和所有已训练模型。"""
    rows = []
    best_name = None
    best_model = None
    best_score = -1.0
    best_pred = None
    trained_models = {}

    for name, model in build_models().items():
        print(f"正在训练模型：{name}")
        model.fit(X_train, y_train)
        trained_models[name] = model
        y_pred = model.predict(X_test)

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        }
        rows.append(metrics)

        if metrics["f1_macro"] > best_score:
            best_score = metrics["f1_macro"]
            best_name = name
            best_model = model
            best_pred = y_pred

    results = pd.DataFrame(rows).sort_values(by="f1_macro", ascending=False).reset_index(drop=True)
    assert best_name is not None and best_model is not None and best_pred is not None
    return results, best_name, best_model, best_pred, trained_models


def get_inner_estimator(pipeline: Pipeline):
    """从 Pipeline 中取出真正的模型对象。"""
    if "model" in pipeline.named_steps:
        return pipeline.named_steps["model"]
    return pipeline


def plot_label_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df[TARGET].value_counts().reindex(["low", "medium", "high"]).dropna()
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.bar(counts.index, counts.values)
    ax.set_title("Label Distribution")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(int(v)), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_model_results(results: pd.DataFrame, output_path: Path) -> None:
    plot_df = results.sort_values(by="f1_macro", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.barh(plot_df["model"], plot_df["f1_macro"])
    ax.set_title("Model Comparison by Macro F1-score")
    ax.set_xlabel("Macro F1-score")
    ax.set_xlim(0, 1.05)
    for y, v in enumerate(plot_df["f1_macro"]):
        ax.text(v + 0.01, y, f"{v:.4f}", va="center")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, labels, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_feature_importance(model: Pipeline, output_path: Path) -> None:
    estimator = get_inner_estimator(model)
    importance = None

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        importance = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if importance is None:
        return

    imp = pd.DataFrame({"feature": FEATURES, "importance": importance})
    imp = imp.sort_values(by="importance", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.barh(imp["feature"], imp["importance"])
    ax.set_title("Feature Importance")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_artifacts(
    best_model,
    best_name,
    results,
    y_test,
    y_pred,
    data_source: str,
    df: pd.DataFrame,
    data_summary: dict,
    test_size: float,
    trained_models: dict | None = None,
) -> None:
    labels = [x for x in ["low", "medium", "high"] if x in set(df[TARGET].unique())]

    results_path = OUTPUT_DIR / "model_results.csv"
    results.to_csv(results_path, index=False, encoding="utf-8-sig")

    data_summary_table = pd.DataFrame([
        {"item": "原始样本数", "value": data_summary["raw_rows"]},
        {"item": "缺失值处理后样本数", "value": data_summary["rows_after_missing"]},
        {"item": "重复样本数", "value": data_summary["duplicate_rows"]},
        {"item": "最终建模样本数", "value": data_summary["final_rows"]},
        {"item": "是否去重", "value": data_summary["drop_duplicates"]},
        {"item": "测试集比例", "value": test_size},
    ])
    data_summary_table.to_csv(OUTPUT_DIR / "data_summary.csv", index=False, encoding="utf-8-sig")

    label_dist = df[TARGET].value_counts().rename_axis("Grade").reset_index(name="count")
    label_dist.to_csv(OUTPUT_DIR / "label_distribution.csv", index=False, encoding="utf-8-sig")

    report_text = classification_report(y_test, y_pred, labels=labels, zero_division=0)
    (OUTPUT_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")

    plot_label_distribution(df, OUTPUT_DIR / "label_distribution.png")
    plot_model_results(results, OUTPUT_DIR / "model_results.png")
    plot_confusion_matrix(y_test, y_pred, labels, OUTPUT_DIR / "confusion_matrix.png")

    # KNN / SVM 等模型没有内置特征重要性。为了报告可解释性，
    # 优先用最优模型绘图；如果最优模型不可解释，则退回使用随机森林绘制特征重要性。
    feature_importance_model_name = best_name
    feature_importance_model = best_model
    if trained_models is not None:
        try:
            estimator = get_inner_estimator(feature_importance_model)
            _ = estimator.feature_importances_ if hasattr(estimator, "feature_importances_") else estimator.coef_
        except Exception:
            if "Random Forest" in trained_models:
                feature_importance_model_name = "Random Forest"
                feature_importance_model = trained_models["Random Forest"]
    plot_feature_importance(feature_importance_model, OUTPUT_DIR / "feature_importance.png")

    metadata = {
        "best_model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "labels": labels,
        "data_source": data_source,
        "n_samples": int(len(df)),
        "test_size": test_size,
        "data_summary": data_summary,
        "model_results": results.to_dict(orient="records"),
        "feature_importance_model": feature_importance_model_name,
    }

    bundle = {
        "model": best_model,
        "metadata": metadata,
    }
    joblib.dump(bundle, MODEL_DIR / "best_model.joblib")
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="乳品质量等级预测模型训练程序")
    parser.add_argument("--data", type=str, default=str(DATA_DIR / "milknew.csv"), help="CSV 数据文件路径")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--drop-duplicates", action="store_true", help="是否删除重复样本，适合做更严格的补充实验")
    args = parser.parse_args()

    ensure_dirs()
    df, data_source, data_summary = load_dataset(Path(args.data), drop_duplicates=args.drop_duplicates)

    print("=" * 60)
    print(f"数据来源：{data_source}")
    print(f"原始样本数：{data_summary['raw_rows']}")
    print(f"重复样本数：{data_summary['duplicate_rows']}")
    print(f"最终建模样本数：{len(df)}")
    print("标签分布：")
    print(df[TARGET].value_counts())
    print("=" * 60)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    results, best_name, best_model, best_pred, trained_models = evaluate_models(X_train, X_test, y_train, y_test)
    save_artifacts(best_model, best_name, results, y_test, best_pred, data_source, df, data_summary, args.test_size, trained_models)

    print("\n模型对比结果：")
    print(results.to_string(index=False))
    print(f"\n最优模型：{best_name}")
    print(f"模型已保存：{MODEL_DIR / 'best_model.joblib'}")
    print(f"结果已保存：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()

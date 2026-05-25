"""四项优化实验脚本：
1. 5 折交叉验证
2. 重复样本影响分析
3. 混淆矩阵错误分析
4. 特征重要性解释

运行方式：
    python src/advanced_experiments.py

说明：
    本脚本默认使用 data/milknew.csv 真实公开数据；
    主实验采用删除重复样本后的数据，以更严格地验证模型泛化能力。
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from train_model import (
    DATA_DIR,
    FEATURES,
    MODEL_DIR,
    OUTPUT_DIR,
    TARGET,
    build_models,
    ensure_dirs,
    get_inner_estimator,
    load_dataset,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_label_distribution,
    plot_model_results,
    save_artifacts,
)

warnings.filterwarnings("ignore")

ADV_DIR = OUTPUT_DIR / "advanced_experiments"
LABEL_ORDER = ["low", "medium", "high"]
FEATURE_CN = {
    "pH": "酸碱度",
    "Temperature": "温度",
    "Taste": "口感是否正常",
    "Odor": "气味是否正常",
    "Fat": "脂肪指标是否合格",
    "Turbidity": "浑浊度",
    "Colour": "颜色指标",
}


def ensure_advanced_dirs() -> None:
    ensure_dirs()
    ADV_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_on_split(df: pd.DataFrame, scenario_name: str, data_summary: dict, test_size: float = 0.2):
    """在固定训练集/测试集划分下训练所有模型，并返回最优模型及预测结果。"""
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    rows = []
    trained_models = {}
    best_name = None
    best_model = None
    best_pred = None
    best_f1 = -1

    for name, model in build_models().items():
        print(f"[{scenario_name}] 正在训练：{name}")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        trained_models[name] = model
        row = {
            "scenario": scenario_name,
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "final_rows": len(df),
            "duplicate_rows": data_summary.get("duplicate_rows", 0),
        }
        rows.append(row)
        if row["f1_macro"] > best_f1:
            best_f1 = row["f1_macro"]
            best_name = name
            best_model = model
            best_pred = pred

    results = pd.DataFrame(rows).sort_values(["scenario", "f1_macro"], ascending=[True, False]).reset_index(drop=True)
    return results, best_name, best_model, best_pred, trained_models, X_train, X_test, y_train, y_test


def run_cross_validation(df: pd.DataFrame, n_splits: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """分层 K 折交叉验证：输出每折结果和均值/标准差。"""
    print("\n========== 1. 5 折交叉验证 ==========")
    X = df[FEATURES]
    y = df[TARGET]
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rows = []

    for model_name, model_template in build_models().items():
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            model = clone(model_template)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            rows.append({
                "model": model_name,
                "fold": fold,
                "accuracy": accuracy_score(y_test, pred),
                "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
                "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
            })

    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby("model")
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            f1_macro_mean=("f1_macro", "mean"),
            f1_macro_std=("f1_macro", "std"),
            precision_macro_mean=("precision_macro", "mean"),
            recall_macro_mean=("recall_macro", "mean"),
        )
        .reset_index()
        .sort_values("f1_macro_mean", ascending=False)
    )

    detailed.to_csv(ADV_DIR / "cv_5fold_detailed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(ADV_DIR / "cv_5fold_summary.csv", index=False, encoding="utf-8-sig")
    plot_cv_results(summary, ADV_DIR / "cv_5fold_results.png")
    return detailed, summary


def plot_cv_results(summary: pd.DataFrame, output_path: Path) -> None:
    plot_df = summary.sort_values("f1_macro_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.barh(plot_df["model"], plot_df["f1_macro_mean"], xerr=plot_df["f1_macro_std"], capsize=4)
    ax.set_title("5-Fold Cross Validation by Macro F1-score")
    ax.set_xlabel("Macro F1-score Mean ± Std")
    ax.set_xlim(0, 1.05)
    for y, row in enumerate(plot_df.itertuples()):
        label_x = min(row.f1_macro_mean + row.f1_macro_std + 0.02, 1.01)
        ax.text(label_x, y, f"{row.f1_macro_mean:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_duplicate_impact() -> pd.DataFrame:
    """对比保留重复样本与删除重复样本两种实验设置。"""
    print("\n========== 2. 重复样本影响分析 ==========")
    raw_df, raw_source, raw_summary = load_dataset(DATA_DIR / "milknew.csv", drop_duplicates=False)
    dedup_df, dedup_source, dedup_summary = load_dataset(DATA_DIR / "milknew.csv", drop_duplicates=True)

    raw_results, raw_best, _, _, _, _, _, _, _ = evaluate_on_split(raw_df, "保留重复样本", raw_summary)
    dedup_results, dedup_best, _, _, _, _, _, _, _ = evaluate_on_split(dedup_df, "删除重复样本", dedup_summary)

    all_results = pd.concat([raw_results, dedup_results], ignore_index=True)
    all_results.to_csv(ADV_DIR / "duplicate_impact_all_model_results.csv", index=False, encoding="utf-8-sig")

    best_rows = []
    for scenario, summary, best in [
        ("保留重复样本", raw_summary, raw_best),
        ("删除重复样本", dedup_summary, dedup_best),
    ]:
        row = all_results[(all_results["scenario"] == scenario) & (all_results["model"] == best)].iloc[0].to_dict()
        row.update({
            "raw_rows": summary["raw_rows"],
            "rows_after_missing": summary["rows_after_missing"],
            "duplicate_rows": summary["duplicate_rows"],
            "final_rows": summary["final_rows"],
            "drop_duplicates": summary["drop_duplicates"],
        })
        best_rows.append(row)

    impact = pd.DataFrame(best_rows)
    impact.to_csv(ADV_DIR / "duplicate_impact_summary.csv", index=False, encoding="utf-8-sig")
    plot_duplicate_impact(impact, ADV_DIR / "duplicate_impact_comparison.png")
    return impact


def plot_duplicate_impact(impact: pd.DataFrame, output_path: Path) -> None:
    x = np.arange(len(impact))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ax.bar(x - width / 2, impact["accuracy"], width, label="Accuracy")
    ax.bar(x + width / 2, impact["f1_macro"], width, label="Macro F1")
    ax.set_xticks(x)
    display_labels = ["With duplicates" if s == "保留重复样本" else "Deduplicated" for s in impact["scenario"]]
    ax.set_xticklabels(display_labels, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Impact of Duplicate Samples")
    for i, row in impact.iterrows():
        ax.text(i - width / 2, row["accuracy"] + 0.015, f"{row['accuracy']:.4f}", ha="center", fontsize=8)
        ax.text(i + width / 2, row["f1_macro"] + 0.015, f"{row['f1_macro']:.4f}", ha="center", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_confusion_error_analysis(y_test, y_pred, X_test: pd.DataFrame, labels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """混淆矩阵错误分析：输出计数表、归一化图和错分样本。"""
    print("\n========== 3. 混淆矩阵错误分析 ==========")
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"真实_{x}" for x in labels], columns=[f"预测_{x}" for x in labels])
    cm_df.to_csv(ADV_DIR / "confusion_matrix_counts.csv", encoding="utf-8-sig")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)
    cm_norm_df = pd.DataFrame(cm_norm, index=[f"真实_{x}" for x in labels], columns=[f"预测_{x}" for x in labels])
    cm_norm_df.to_csv(ADV_DIR / "confusion_matrix_normalized.csv", encoding="utf-8-sig")
    plot_confusion_matrix_normalized(cm_norm, labels, ADV_DIR / "confusion_matrix_normalized.png")

    error_rows = []
    for i, actual in enumerate(labels):
        for j, predicted in enumerate(labels):
            if i != j and cm[i, j] > 0:
                error_rows.append({"actual": actual, "predicted": predicted, "count": int(cm[i, j])})
    error_df = pd.DataFrame(error_rows)
    if error_df.empty:
        error_df = pd.DataFrame(columns=["actual", "predicted", "count"])
    error_df.to_csv(ADV_DIR / "confusion_error_summary.csv", index=False, encoding="utf-8-sig")

    misclassified = X_test.copy()
    misclassified["actual_grade"] = list(y_test)
    misclassified["predicted_grade"] = list(y_pred)
    misclassified = misclassified[misclassified["actual_grade"] != misclassified["predicted_grade"]]
    misclassified.to_csv(ADV_DIR / "misclassified_samples.csv", index=False, encoding="utf-8-sig")
    return cm_df, error_df


def plot_confusion_matrix_normalized(cm_norm: np.ndarray, labels: list[str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm_norm)
    ax.set_title("Normalized Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_feature_importance_analysis(best_model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """特征重要性解释：模型内置重要性 + 置换重要性。"""
    print("\n========== 4. 特征重要性解释 ==========")
    estimator = get_inner_estimator(best_model)
    builtin = None
    if hasattr(estimator, "feature_importances_"):
        builtin = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = estimator.coef_
        builtin = np.mean(np.abs(coef), axis=0) if getattr(coef, "ndim", 1) > 1 else np.abs(coef)

    if builtin is None:
        builtin = np.full(len(FEATURES), np.nan)

    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=42,
        scoring="f1_macro",
        n_jobs=1,
    )

    detail = pd.DataFrame({
        "feature": FEATURES,
        "feature_cn": [FEATURE_CN[f] for f in FEATURES],
        "model_importance": builtin,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)
    detail.to_csv(ADV_DIR / "feature_importance_detail.csv", index=False, encoding="utf-8-sig")
    plot_permutation_importance(detail, ADV_DIR / "feature_importance_permutation.png")
    write_feature_interpretation(detail, ADV_DIR / "feature_importance_interpretation.txt")
    return detail


def plot_permutation_importance(detail: pd.DataFrame, output_path: Path) -> None:
    plot_df = detail.sort_values("permutation_importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.barh(
        plot_df["feature"],
        plot_df["permutation_importance_mean"],
        xerr=plot_df["permutation_importance_std"],
        capsize=4,
    )
    ax.set_title("Permutation Feature Importance")
    ax.set_xlabel("Decrease in Macro F1-score")
    for y, v in enumerate(plot_df["permutation_importance_mean"]):
        ax.text(v + 0.002, y, f"{v:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def write_feature_interpretation(detail: pd.DataFrame, output_path: Path) -> None:
    top = detail.head(3).copy()
    lines = [
        "特征重要性解释（基于去重后最优模型与测试集置换重要性）",
        "",
        "置换重要性的含义：在测试集上随机打乱某一个特征，如果模型 Macro F1-score 下降越明显，说明模型越依赖该特征。",
        "",
        "本次实验中最重要的前三个特征为：",
    ]
    for _, row in top.iterrows():
        lines.append(
            f"- {row['feature']}（{row['feature_cn']}）：置换重要性均值 {row['permutation_importance_mean']:.4f}，"
            f"说明该指标变化会对乳品质量等级判断产生较明显影响。"
        )
    lines.extend([
        "",
        "解释建议：乳品质量等级不是由单一指标决定的，而是酸碱度、温度、口感、气味、脂肪、浑浊度和颜色等多种指标共同作用的结果。",
        "如果某些特征重要性较低，并不代表其在真实检测中不重要，而是说明在当前公开数据集和当前模型中，它对区分 low、medium、high 三类标签的边际贡献相对较小。",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_advanced_dirs()
    data_path = DATA_DIR / "milknew.csv"

    # 主实验：去重后数据，用于更严格的模型泛化能力验证。
    dedup_df, data_source, data_summary = load_dataset(data_path, drop_duplicates=True)
    labels = [x for x in LABEL_ORDER if x in set(dedup_df[TARGET].unique())]

    # 先重新训练一次去重主实验并保存到根 outputs，保证 Streamlit 加载的模型是最新优化版主模型。
    results, best_name, best_model, best_pred, trained_models, X_train, X_test, y_train, y_test = evaluate_on_split(
        dedup_df, "删除重复样本", data_summary
    )
    save_artifacts(best_model, best_name, results, y_test, best_pred, data_source, dedup_df, data_summary, 0.2, trained_models)

    # 四项优化实验。
    cv_detailed, cv_summary = run_cross_validation(dedup_df, n_splits=5)
    duplicate_impact = run_duplicate_impact()
    cm_df, error_df = run_confusion_error_analysis(y_test, best_pred, X_test, labels)
    importance_detail = run_feature_importance_analysis(best_model, X_test, y_test)

    summary = {
        "data_source": data_source,
        "data_summary": data_summary,
        "best_model": best_name,
        "split_test_accuracy": float(results.iloc[0]["accuracy"]),
        "split_test_f1_macro": float(results.iloc[0]["f1_macro"]),
        "cv_best_model": str(cv_summary.iloc[0]["model"]),
        "cv_best_f1_mean": float(cv_summary.iloc[0]["f1_macro_mean"]),
        "cv_best_f1_std": float(cv_summary.iloc[0]["f1_macro_std"]),
        "duplicate_impact": duplicate_impact.to_dict(orient="records"),
        "confusion_error_summary": error_df.to_dict(orient="records"),
        "top_features_by_permutation": importance_detail.head(5).to_dict(orient="records"),
    }
    (ADV_DIR / "advanced_experiments_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n四项优化实验完成。输出目录：", ADV_DIR)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

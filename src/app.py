"""Streamlit 部署页面：乳品质量等级预测系统。

启动方式：
    streamlit run src/app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# 导入自定义包装器，保证包含 XGBoost/LightGBM 的模型可以被 joblib 正确加载。
from model_wrappers import LabelEncodedClassifier  # noqa: F401

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def grade_to_chinese(label: str) -> str:
    mapping = {
        "low": "低质量",
        "medium": "中等质量",
        "high": "高质量",
    }
    return mapping.get(str(label).lower(), str(label))


def main() -> None:
    st.set_page_config(
        page_title="内蒙古乳品质量等级预测系统",
        page_icon="🥛",
        layout="wide",
    )

    st.title("🥛 基于机器学习的内蒙古乳品质量等级预测系统")
    st.caption("机器学习期末大作业示例：数据预处理 + 多模型训练 + 模型评价 + Streamlit 部署")

    bundle = load_model()
    if bundle is None:
        st.error("尚未找到训练好的模型文件。请先在项目根目录运行：python src/train_model.py")
        st.stop()

    model = bundle["model"]
    metadata = bundle.get("metadata", {})
    features = metadata.get("features", ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"])

    with st.sidebar:
        st.header("模型信息")
        st.write(f"**最优模型：** {metadata.get('best_model_name', '未知')}")
        st.write(f"**训练样本数：** {metadata.get('n_samples', '未知')}")
        st.write(f"**数据来源：** {metadata.get('data_source', '未知')}")
        st.divider()
        st.write("**质量等级说明**")
        st.write("low：低质量")
        st.write("medium：中等质量")
        st.write("high：高质量")

    tab1, tab2, tab3, tab4 = st.tabs(["单条预测", "批量预测", "模型结果", "优化实验"])

    with tab1:
        st.subheader("输入乳品检测指标")
        col1, col2 = st.columns(2)

        with col1:
            ph = st.number_input("pH 酸碱度", min_value=0.0, max_value=14.0, value=6.65, step=0.01)
            temperature = st.number_input("Temperature 温度", min_value=0.0, max_value=100.0, value=38.0, step=0.1)
            colour = st.number_input("Colour 颜色指标", min_value=0, max_value=300, value=250, step=1)

        with col2:
            taste = st.selectbox("Taste 口感是否正常", options=[1, 0], format_func=lambda x: "正常/较好" if x == 1 else "异常/较差")
            odor = st.selectbox("Odor 气味是否正常", options=[1, 0], format_func=lambda x: "正常/较好" if x == 1 else "异常/较差")
            fat = st.selectbox("Fat 脂肪指标是否合格", options=[1, 0], format_func=lambda x: "合格/较好" if x == 1 else "不合格/较差")
            turbidity = st.selectbox("Turbidity 浑浊度", options=[0, 1], format_func=lambda x: "较低/正常" if x == 0 else "较高/异常")

        input_df = pd.DataFrame([{
            "pH": ph,
            "Temperature": temperature,
            "Taste": taste,
            "Odor": odor,
            "Fat": fat,
            "Turbidity": turbidity,
            "Colour": colour,
        }])
        input_df = input_df[features]

        if st.button("开始预测", type="primary"):
            pred = model.predict(input_df)[0]
            st.success(f"预测结果：{grade_to_chinese(pred)}（{pred}）")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]
                labels = metadata.get("labels", [])
                if labels:
                    proba_df = pd.DataFrame({
                        "质量等级": [grade_to_chinese(x) for x in labels],
                        "原始标签": labels,
                        "预测概率": proba,
                    })
                    st.dataframe(proba_df, use_container_width=True)

        st.info("说明：该系统是课程作业级演示系统，预测结果只能作为辅助判断，不能替代真实乳品实验室检测。")

    with tab2:
        st.subheader("上传 CSV 进行批量预测")
        st.write("CSV 文件需要包含以下字段：pH、Temperature、Taste、Odor、Fat、Turbidity、Colour。")
        uploaded = st.file_uploader("上传待预测 CSV 文件", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [c for c in features if c not in batch_df.columns]
            if missing:
                st.error(f"文件缺少字段：{missing}")
            else:
                preds = model.predict(batch_df[features])
                result_df = batch_df.copy()
                result_df["Predicted_Grade"] = preds
                result_df["Predicted_Grade_CN"] = [grade_to_chinese(x) for x in preds]
                st.dataframe(result_df, use_container_width=True)
                st.download_button(
                    "下载预测结果 CSV",
                    data=result_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="milk_quality_predictions.csv",
                    mime="text/csv",
                )

    with tab3:
        st.subheader("模型训练结果")
        results_path = OUTPUT_DIR / "model_results.csv"
        cm_path = OUTPUT_DIR / "confusion_matrix.png"
        fi_path = OUTPUT_DIR / "feature_importance.png"

        if results_path.exists():
            results_df = pd.read_csv(results_path)
            st.dataframe(results_df, use_container_width=True)
        else:
            st.warning("未找到 model_results.csv，请重新运行训练脚本。")

        col1, col2 = st.columns(2)
        with col1:
            if cm_path.exists():
                st.image(str(cm_path), caption="混淆矩阵")
        with col2:
            if fi_path.exists():
                st.image(str(fi_path), caption="特征重要性")


    with tab4:
        st.subheader("四项优化实验结果")
        adv_dir = OUTPUT_DIR / "advanced_experiments"
        st.write("该页面展示 5 折交叉验证、重复样本影响分析、混淆矩阵错误分析和特征重要性解释结果。")

        cv_summary = adv_dir / "cv_5fold_summary.csv"
        duplicate_summary = adv_dir / "duplicate_impact_summary.csv"
        error_summary = adv_dir / "confusion_error_summary.csv"
        importance_detail = adv_dir / "feature_importance_detail.csv"

        if cv_summary.exists():
            st.markdown("#### 1. 5 折交叉验证")
            st.dataframe(pd.read_csv(cv_summary), use_container_width=True)
            cv_img = adv_dir / "cv_5fold_results.png"
            if cv_img.exists():
                st.image(str(cv_img), caption="5 折交叉验证结果")

        if duplicate_summary.exists():
            st.markdown("#### 2. 重复样本影响分析")
            st.dataframe(pd.read_csv(duplicate_summary), use_container_width=True)
            dup_img = adv_dir / "duplicate_impact_comparison.png"
            if dup_img.exists():
                st.image(str(dup_img), caption="保留重复样本与删除重复样本对比")

        if error_summary.exists():
            st.markdown("#### 3. 混淆矩阵错误分析")
            st.dataframe(pd.read_csv(error_summary), use_container_width=True)
            cm_norm_img = adv_dir / "confusion_matrix_normalized.png"
            if cm_norm_img.exists():
                st.image(str(cm_norm_img), caption="归一化混淆矩阵")

        if importance_detail.exists():
            st.markdown("#### 4. 特征重要性解释")
            st.dataframe(pd.read_csv(importance_detail), use_container_width=True)
            perm_img = adv_dir / "feature_importance_permutation.png"
            if perm_img.exists():
                st.image(str(perm_img), caption="置换特征重要性")

        if not adv_dir.exists():
            st.warning("尚未找到优化实验结果。请先运行：python src/advanced_experiments.py")


if __name__ == "__main__":
    main()

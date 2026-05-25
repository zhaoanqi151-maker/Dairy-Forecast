"""Streamlit 部署页面：乳品质量等级预测与交互式分析系统。

启动方式：
    streamlit run src/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
import sqlite3
import streamlit as st
import plotly.express as px

# 导入自定义包装器，保证包含 XGBoost/LightGBM 的模型可以被 joblib 正确加载。
from model_wrappers import LabelEncodedClassifier  # noqa: F401

# 定义全局路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DB_PATH = PROJECT_ROOT / "data" / "dairy_quality.db"

@st.cache_resource
def load_model():
    """加载已训练的机器学习模型"""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_clean_data():
    """从 SQLite 数据库加载清洗后的数据，用于探索性数据分析(EDA)"""
    if not DB_PATH.exists():
        return None
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM clean_dairy_data", conn)
    conn.close()
    # 规范化列名：修复数据文件中的拼写错误和空格问题
    df.columns = df.columns.str.strip().str.replace('Temprature', 'Temperature').str.replace('Fat ', 'Fat')
    return df

def grade_to_chinese(label: str) -> str:
    """标签中文化映射"""
    mapping = {
        "low": "低质量",
        "medium": "中等质量",
        "high": "高质量",
    }
    return mapping.get(str(label).lower(), str(label))

def main() -> None:
    st.set_page_config(
        page_title="内蒙古乳品质量智能分析与预测平台",
        page_icon="🥛",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 隐藏 Streamlit 默认的菜单和 Footer，显得更专业
    hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True)

    # 预加载模型，以备后续预测使用
    bundle = load_model()
    if bundle is not None:
        model = bundle["model"]
        metadata = bundle.get("metadata", {})
        features = metadata.get("features", ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"])
    else:
        model = None
        metadata = {}
        features = ["pH", "Temperature", "Taste", "Odor", "Fat", "Turbidity", "Colour"]

    # ==========================================
    # 侧边栏：系统级导航与状态面板
    # ==========================================
    with st.sidebar:
        st.title("🥛 系统导航")
        st.markdown("---")
        
        # 核心导航菜单
        menu_selection = st.radio(
            "请选择功能模块：",
            ("📊 探索性数据分析 (EDA)", "🔮 单样本在线预测", "📁 批量数据质检", "📈 模型评估与优化实验")
        )
        
        st.markdown("---")
        st.header("模型后台信息")
        if bundle:
            st.write(f"**最优模型：** {metadata.get('best_model_name', '未知')}")
            st.write(f"**训练样本数：** {metadata.get('n_samples', '未知')}")
            st.write(f"**数据来源：** {metadata.get('data_source', '未知')}")
        else:
            st.warning("⚠️ 模型未加载，推理预测功能暂时不可用。")
            
        st.divider()
        st.write("**质量等级说明**")
        st.write("low：低质量")
        st.write("medium：中等质量")
        st.write("high：高质量")

    # ==========================================
    # 模块 A：探索性数据分析 (EDA) 看板
    # ==========================================
    if menu_selection == "📊 探索性数据分析 (EDA)":
        st.title("📊 乳品生化特征交互式探索看板")
        st.markdown("本看板基于**严格去重后**的核心数据集，提供多维度的交互式数据透视与异常值观测功能。")
        
        df = load_clean_data()
        
        if df is None:
            st.warning("⚠️ 找不到数据库文件 `dairy_quality.db`。请先运行 `src/data_preprocessing.py` 生成持久化数据！")
        else:
            # KPI 指标卡
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("有效样本总数", f"{len(df)} 条")
            col2.metric("高品质 (High) 占比", f"{(len(df[df['Grade']=='high'])/len(df)*100):.1f}%")
            col3.metric("平均温度", f"{df['Temperature'].mean():.1f} °C")
            col4.metric("平均 pH 值", f"{df['pH'].mean():.2f}")
            
            st.markdown("---")
            
            # 交互式散点图
            st.subheader("🔍 特征联合分布动态探针")
            st.markdown("请在下方选择 X 轴与 Y 轴的特征变量，系统将实时生成二维聚类图，**鼠标悬停**图中标点可查看具体批次详情。")
            
            feature_options = df.columns.drop('Grade').tolist()
            
            c1, c2 = st.columns(2)
            with c1:
                x_axis = st.selectbox("选择 X 轴特征：", options=feature_options, index=feature_options.index('Temperature'))
            with c2:
                y_axis = st.selectbox("选择 Y 轴特征：", options=feature_options, index=feature_options.index('pH'))
                
            fig_scatter = px.scatter(
                df, 
                x=x_axis, 
                y=y_axis, 
                color="Grade", 
                color_discrete_map={"low": "#E63946", "medium": "#F4A261", "high": "#2A9D8F"},
                hover_data=feature_options,
                size_max=15,
                title=f"{x_axis} 与 {y_axis} 的联合分布聚类",
                template="plotly_white"
            )
            fig_scatter.update_traces(marker=dict(size=12, opacity=0.8, line=dict(width=1, color='DarkSlateGrey')))
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.markdown("---")
            
            # 交互式分布箱线图
            st.subheader("📦 单特征统计学分布洞察")
            selected_dist_feature = st.selectbox("选择需要洞察分布形态的连续型特征：", ['Temperature', 'pH', 'Colour'])
            
            fig_box = px.box(
                df, 
                x="Grade", 
                y=selected_dist_feature, 
                color="Grade",
                color_discrete_map={"low": "#E63946", "medium": "#F4A261", "high": "#2A9D8F"},
                points="all", 
                title=f"各质量等级在 {selected_dist_feature} 上的分布对比",
                template="plotly_white"
            )
            st.plotly_chart(fig_box, use_container_width=True)

    # ==========================================
    # 模块 B：单样本在线预测
    # ==========================================
    elif menu_selection == "🔮 单样本在线预测":
        st.title("🔮 乳品质量在线推理引擎")
        st.caption("基于集成学习算法的端到端交互式单条预测")
        
        if model is None:
            st.error("尚未找到训练好的模型文件。请先在项目根目录运行：python src/train_model.py")
            return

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

    # ==========================================
    # 模块 C：批量数据质检
    # ==========================================
    elif menu_selection == "📁 批量数据质检":
        st.title("📁 多样本批处理与 CSV 质检")
        
        if model is None:
            st.error("尚未找到训练好的模型文件。请先在项目根目录运行：python src/train_model.py")
            return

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

                st.success(f"预测完成！共处理 {len(result_df)} 条数据")
                st.dataframe(result_df, use_container_width=True)

                # 统计预测结果分布
                dist = result_df["Predicted_Grade_CN"].value_counts()
                st.subheader("预测结果分布")
                fig_dist = px.bar(dist, x=dist.index, y=dist.values, 
                                 color=dist.index,
                                 color_discrete_map={"低质量": "#E63946", "中等质量": "#F4A261", "高质量": "#2A9D8F"},
                                 title="预测质量等级分布",
                                 template="plotly_white")
                st.plotly_chart(fig_dist, use_container_width=True)

    # ==========================================
    # 模块 D：模型评估与优化实验
    # ==========================================
    elif menu_selection == "📈 模型评估与优化实验":
        st.title("📈 模型评估与优化实验")
        
        # 加载模型对比结果
        results_path = OUTPUT_DIR / "model_results.csv"
        if results_path.exists():
            results_df = pd.read_csv(results_path)
            st.subheader("模型性能对比")
            st.dataframe(results_df, use_container_width=True)

            # 可视化模型对比
            fig_models = px.bar(results_df, x="model", y="f1_macro", 
                                color="model",
                                title="各模型 Macro F1-score 对比",
                                template="plotly_white")
            st.plotly_chart(fig_models, use_container_width=True)
        else:
            st.warning("未找到模型评估结果，请先运行 `python src/train_model.py`")

        # 显示特征重要性
        st.subheader("特征重要性分析")
        feat_imp_path = OUTPUT_DIR / "advanced_experiments" / "feature_importance_detail.csv"
        if feat_imp_path.exists():
            feat_imp_df = pd.read_csv(feat_imp_path)
            st.dataframe(feat_imp_df, use_container_width=True)
            
            fig_imp = px.bar(feat_imp_df, x="feature_cn", y="permutation_importance_mean",
                            error_y="permutation_importance_std",
                            title="特征重要性（排列重要性）",
                            template="plotly_white")
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("高级实验结果未生成，可运行 `python src/advanced_experiments.py` 生成")

        # 显示混淆矩阵分析
        cm_path = OUTPUT_DIR / "advanced_experiments" / "confusion_error_summary.csv"
        if cm_path.exists():
            cm_df = pd.read_csv(cm_path)
            st.subheader("混淆矩阵错误分析")
            st.dataframe(cm_df, use_container_width=True)

        # 显示去重影响分析
        dup_path = OUTPUT_DIR / "advanced_experiments" / "duplicate_impact_summary.csv"
        if dup_path.exists():
            dup_df = pd.read_csv(dup_path)
            st.subheader("重复样本影响分析")
            st.dataframe(dup_df, use_container_width=True)

        # 显示元数据信息
        if bundle:
            st.subheader("模型元数据")
            st.json(metadata)

if __name__ == "__main__":
    main()
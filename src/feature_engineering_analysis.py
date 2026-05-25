import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# 尝试设置中文字体，防止图表标题中文乱码
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

def load_clean_data(db_path):
    """从 SQLite 数据库中读取去重后的干净数据"""
    conn = sqlite3.connect(db_path)
    df_clean = pd.read_sql("SELECT * FROM clean_dairy_data", conn)
    conn.close()
    # 规范化列名：修复数据文件中的拼写错误和空格问题
    df_clean.columns = df_clean.columns.str.strip().str.replace('Temprature', 'Temperature').str.replace('Fat ', 'Fat')
    return df_clean

def evaluate_feature_engineering(df):
    """
    1. 特征衍生与模型预测能力对比
    构造特征：Temp_pH_Ratio, Temp_Category
    """
    print(">>> [1/2] 正在进行特征工程与模型性能对比实验...")
    
    # 复制数据集，准备标签编码
    df_engineered = df.copy()
    grade_mapping = {'low': 0, 'medium': 1, 'high': 2}
    df_engineered['Grade_Num'] = df_engineered['Grade'].map(grade_mapping)
    y = df_engineered['Grade_Num']
    
    # --- 基础特征集 (Original) ---
    X_original = df_engineered[['pH', 'Temperature', 'Taste', 'Odor', 'Fat', 'Turbidity', 'Colour']]
    
    # --- 特征衍生 (Engineered) ---
    # 1. 连续变量交互：温度与酸碱度比值
    df_engineered['Temp_pH_Ratio'] = df_engineered['Temperature'] / df_engineered['pH']
    
    # 2. 连续变量离散化 (分箱)：划分为低温、常温、高温
    # 根据乳品发酵常识，设置阈值例如 35度和 60度
    bins = [0, 35, 60, 100]
    labels = [0, 1, 2] # 0:低温, 1:中温, 2:高温 (使用数值便于XGBoost直接计算)
    df_engineered['Temp_Category'] = pd.cut(df_engineered['Temperature'], bins=bins, labels=labels)
    df_engineered['Temp_Category'] = df_engineered['Temp_Category'].astype(float) # 确保类型兼容
    
    X_engineered = df_engineered[['pH', 'Temperature', 'Taste', 'Odor', 'Fat', 
                                  'Turbidity', 'Colour', 'Temp_pH_Ratio', 'Temp_Category']]

    # --- 模型评估对比 ---
    # 使用 5 折交叉验证，评价指标为 Macro F1
    model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    scores_original = cross_val_score(model, X_original, y, cv=cv, scoring='f1_macro')
    scores_engineered = cross_val_score(model, X_engineered, y, cv=cv, scoring='f1_macro')
    
    # 绘制对比柱状图
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    
    performance_data = pd.DataFrame({
        'Feature Set': ['原始特征 (7维)', '新增衍生特征 (9维)'],
        'Macro F1 Score': [scores_original.mean(), scores_engineered.mean()],
        'Std Dev': [scores_original.std(), scores_engineered.std()]
    })
    
    ax = sns.barplot(x='Feature Set', y='Macro F1 Score', data=performance_data, 
                     palette=['#7570b3', '#1b9e77'], capsize=.1)
    
    # 添加误差棒
    ax.errorbar(x=performance_data.index, y=performance_data['Macro F1 Score'], 
                yerr=performance_data['Std Dev'], fmt='none', c='black', capsize=5)
    
    # 在柱子上添加具体数值标注
    for index, row in performance_data.iterrows():
        ax.text(index, row['Macro F1 Score'] / 2, f"{row['Macro F1 Score']:.4f}", 
                color='white', ha="center", fontweight='bold', fontsize=12)

    plt.title('特征衍生前后 XGBoost 模型性能 (5折交叉验证 Macro F1)', fontsize=15, fontweight='bold', pad=15)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig('outputs/07_feature_engineering_comparison.png', dpi=300)
    plt.close()
    
    print(f"原始特征 F1均值: {scores_original.mean():.4f}")
    print(f"衍生特征 F1均值: {scores_engineered.mean():.4f}")

def plot_tsne_3d(df):
    """
    2. 降维分类可视化 (t-SNE 3D)
    使用流形学习将 7 维空间降至 3 维并进行空间三维旋转展示
    """
    print(">>> [2/2] 正在生成: t-SNE 3D 流形降维聚类图...")
    
    # 提取特征
    X = df.drop('Grade', axis=1)
    y = df['Grade']
    
    # t-SNE 对数据尺度极其敏感，必须先做标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 运行 t-SNE 降维至 3 维
    # 设置 perplexity 为一个较小的值，因为去重后只有 83 个样本
    tsne = TSNE(n_components=3, perplexity=15, random_state=42, init='pca', learning_rate='auto')
    X_tsne = tsne.fit_transform(X_scaled)
    
    # 绘图
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 定义颜色映射
    color_map = {'low': '#E63946', 'medium': '#F4A261', 'high': '#2A9D8F'}
    
    # 分类别绘制散点
    for grade in ['low', 'medium', 'high']:
        indices = y == grade
        ax.scatter(X_tsne[indices, 0], X_tsne[indices, 1], X_tsne[indices, 2], 
                   c=color_map[grade], label=grade, s=80, alpha=0.8, edgecolors='w')
    
    ax.set_title('乳品 7 维生化特征 t-SNE 3D 降维流形展示', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('t-SNE 维度 1')
    ax.set_ylabel('t-SNE 维度 2')
    ax.set_zlabel('t-SNE 维度 3')
    ax.legend(title='Quality Grade')
    
    # 调整初始视角，使其看起来更具有空间感
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    plt.savefig('outputs/08_tsne_3d_clustering.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_file_path = os.path.join(base_dir, 'data', 'dairy_quality.db')
    
    if not os.path.exists(db_file_path):
        print(f"错误: 找不到数据库文件 {db_file_path}。请先运行 src/data_preprocessing.py！")
    else:
        df_clean = load_clean_data(db_file_path)
        evaluate_feature_engineering(df_clean)
        plot_tsne_3d(df_clean)
        print("--- 特征工程与降维分析执行完毕，结果已保存至 outputs/ 目录 ---")
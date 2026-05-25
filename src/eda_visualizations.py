import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os
import matplotlib.ticker as mtick
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 尝试设置中文字体，防止图表标题中文乱码 (Windows常用SimHei，Mac常用Arial Unicode MS)
try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

def load_data_from_db(db_path):
    """从上一步生成的 SQLite 数据库中读取原始冗余数据与去重后的干净数据"""
    conn = sqlite3.connect(db_path)
    df_raw = pd.read_sql("SELECT * FROM raw_dairy_data", conn)
    df_clean = pd.read_sql("SELECT * FROM clean_dairy_data", conn)
    conn.close()
    return df_raw, df_clean

def plot_kde_distortion(df_raw, df_clean):
    """
    1. 冗余扭曲效应可视化 (核密度估计 KDE)
    对比去重前后 Temperature 和 pH 的分布变化
    """
    print(">>> [1/6] 正在生成: 冗余扭曲效应可视化 (KDE)...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.set_theme(style="whitegrid")

    features_to_compare = ['Temperature', 'pH']
    colors = ['#FF6B6B', '#4ECDC4']

    for i, feature in enumerate(features_to_compare):
        sns.kdeplot(data=df_raw, x=feature, ax=axes[i], color=colors[0], 
                    linestyle="--", fill=True, alpha=0.3, label='含重复样本 (N=1059)')
        
        sns.kdeplot(data=df_clean, x=feature, ax=axes[i], color=colors[1], 
                    linewidth=2.5, label='严格去重后 (N=83)')
        
        axes[i].set_title(f'{feature} 分布: 去重前 vs 去重后', fontsize=14, fontweight='bold')
        axes[i].set_xlabel(feature, fontsize=12)
        axes[i].set_ylabel('密度 (Density)', fontsize=12)
        axes[i].legend()

    plt.tight_layout()
    plt.savefig('outputs/01_kde_distortion_comparison.png', dpi=300)
    plt.close()

def plot_correlation_heatmap(df_clean):
    """
    2. 连续变量相关性热力图 (Spearman 相关系数)
    探索特征之间的共线性以及与质量等级的线性关系
    """
    print(">>> [2/6] 正在生成: 全特征相关性热力图...")
    df_encoded = df_clean.copy()
    grade_mapping = {'low': 0, 'medium': 1, 'high': 2}
    df_encoded['Grade_Num'] = df_encoded['Grade'].map(grade_mapping)
    df_encoded = df_encoded.drop('Grade', axis=1)

    corr_matrix = df_encoded.corr(method='spearman')

    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", 
                cmap="coolwarm", vmin=-1, vmax=1, square=True, 
                linewidths=.5, cbar_kws={"shrink": .8})
    
    plt.title('乳品生化特征 Spearman 相关系数热力图', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('outputs/02_correlation_heatmap.png', dpi=300)
    plt.close()

def plot_multidimensional_pairplot(df_clean):
    """
    3. 多维特征联合分布 (Pairplot)
    观察高质量/中等质量/低质量乳品在核心连续特征上的聚类情况
    """
    print(">>> [3/6] 正在生成: 核心特征多维联合分布成对关系图 (Pairplot)...")
    cols_to_plot = ['pH', 'Temperature', 'Colour', 'Grade']
    df_subset = df_clean[cols_to_plot]
    palette_colors = {'low': '#E63946', 'medium': '#F4A261', 'high': '#2A9D8F'}

    g = sns.pairplot(df_subset, hue='Grade', palette=palette_colors, 
                     diag_kind='kde', plot_kws={'alpha': 0.7, 's': 80, 'edgecolor': 'white'})
    
    g.fig.suptitle('乳品质量等级在 pH、Temperature、Colour 上的联合分布', 
                   y=1.02, fontsize=16, fontweight='bold')
    
    plt.savefig('outputs/03_multidimensional_pairplot.png', dpi=300)
    plt.close()

def plot_pca_clustering(df_clean):
    """
    4. 高维特征降维聚类图 (PCA)
    将 7 维生化特征降维至 2 维，观察不同质量等级的线性可分性
    """
    print(">>> [4/6] 正在生成: PCA 降维二维聚类散点图...")
    X = df_clean.drop('Grade', axis=1)
    y = df_clean['Grade']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    df_pca = pd.DataFrame(data=X_pca, columns=['Principal Component 1', 'Principal Component 2'])
    df_pca['Grade'] = y.values
    
    plt.figure(figsize=(10, 8))
import pandas as pd
import sqlite3
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def persist_data_to_sqlite(csv_path, db_path):
    """
    读取原始CSV数据，进行严格去重，并将两份数据持久化到 SQLite 数据库中。
    """
    print(">>> 开始执行数据持久化...")
    df_raw = pd.read_csv(csv_path)
    print(f"原始数据集形状: {df_raw.shape}")
    
    # 严格去重 (保留有效样本)
    df_dedup = df_raw.drop_duplicates(keep='first').copy()
    print(f"去重后有效数据集形状: {df_dedup.shape}")
    
    # 连接 SQLite 数据库 (如果不存在会自动创建)
    conn = sqlite3.connect(db_path)
    
    try:
        # 将原始数据存入表 'raw_dairy_data'
        df_raw.to_sql(name='raw_dairy_data', con=conn, if_exists='replace', index=False)
        # 将去重后的数据存入表 'clean_dairy_data'
        df_dedup.to_sql(name='clean_dairy_data', con=conn, if_exists='replace', index=False)
        
        print(f"数据已成功持久化至数据库: {db_path}")
        print(" -> 表1: raw_dairy_data (完整冗余版)")
        print(" -> 表2: clean_dairy_data (严格去重版)\n")
        
    except Exception as e:
        print(f"数据库写入失败: {e}")
    finally:
        conn.close()
        
    return df_raw, df_dedup

def detect_and_visualize_outliers(df, continuous_features):
    """
    使用 IQR 法则检测连续特征的异常值，并绘制箱线图。
    """
    print(">>> 开始执行连续特征异常值检测...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(continuous_features), figsize=(15, 5))
    
    outliers_dict = {}
    
    for i, col in enumerate(continuous_features):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outliers_dict[col] = outliers
        
        sns.boxplot(y=df[col], ax=axes[i], color='skyblue', flierprops=dict(markerfacecolor='r', marker='o'))
        axes[i].set_title(f"Boxplot of {col}")
        axes[i].set_ylabel("")
        
        print(f"--- 特征: {col} ---")
        print(f"正常区间: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"检测到异常值数量: {len(outliers)}")
        if len(outliers) > 0:
            print(f"异常样本详情:\n{outliers[[col, 'Grade']]}\n")
            
    plt.tight_layout()
    plt.show()
    
    return outliers_dict

if __name__ == "__main__":
    # 获取项目根目录，确保路径动态适应
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 定义输入输出路径
    # 请确保 data 目录下存在 milknew_demo.csv 或者你实际使用的文件名
    csv_file_path = os.path.join(base_dir, 'data', 'milknew.csv') 
    db_file_path = os.path.join(base_dir, 'data', 'dairy_quality.db')
    
    # 1. 运行数据库持久化
    raw_data, clean_data = persist_data_to_sqlite(csv_file_path, db_file_path)
    
    # 2. 运行异常值检测 (使用清洗后的数据)
    # 定义你需要检测的连续型数值字段
    # 注意：数据文件中列名拼写为 'Temprature'，需要先规范化
    clean_data.columns = clean_data.columns.str.strip().str.replace('Temprature', 'Temperature').str.replace('Fat ', 'Fat')
    numeric_cols = ['pH', 'Temperature', 'Colour']
    outliers_report = detect_and_visualize_outliers(clean_data, numeric_cols)
# 基于机器学习的内蒙古乳品质量等级预测系统（四项优化实验版）

本项目使用真实 `data/milknew.csv` 数据集，完成乳品质量等级预测，并在去重补充实验基础上继续加入四项优化实验：

1. 5 折交叉验证
2. 重复样本影响分析
3. 混淆矩阵错误分析
4. 特征重要性解释

## 1. 项目结构

```text
milk_quality_project/
├─ data/
│  └─ milknew.csv                              # 真实数据集
├─ src/
│  ├─ train_model.py                           # 基础模型训练与评价脚本
│  ├─ advanced_experiments.py                  # 四项优化实验脚本
│  ├─ app.py                                   # Streamlit 部署页面
│  └─ model_wrappers.py                        # 标签编码包装器
├─ models/
│  └─ best_model.joblib                        # 去重后训练得到的最优模型
├─ outputs/
│  ├─ model_results.csv                        # 去重后基础模型对比结果
│  ├─ model_results.png                        # 去重后基础模型对比图
│  ├─ confusion_matrix.png                     # 混淆矩阵
│  ├─ feature_importance.png                   # 模型内置特征重要性图
│  ├─ label_distribution.png                   # 标签分布图
│  ├─ classification_report.txt                # 分类报告
│  ├─ run_log_四项优化实验版.txt                # 四项优化实验运行日志
│  └─ advanced_experiments/
│     ├─ cv_5fold_summary.csv                  # 5 折交叉验证汇总表
│     ├─ cv_5fold_results.png                  # 5 折交叉验证结果图
│     ├─ duplicate_impact_summary.csv          # 重复样本影响汇总表
│     ├─ duplicate_impact_comparison.png       # 重复样本影响对比图
│     ├─ confusion_error_summary.csv           # 错误分类方向统计
│     ├─ confusion_matrix_normalized.png       # 归一化混淆矩阵
│     ├─ misclassified_samples.csv             # 错分样本明细
│     ├─ feature_importance_detail.csv         # 特征重要性明细表
│     ├─ feature_importance_permutation.png    # 置换特征重要性图
│     └─ feature_importance_interpretation.txt # 特征重要性文字解释
├─ requirements.txt
├─ 运行步骤与结果说明_四项优化实验版.txt
└─ 项目报告_四项优化实验版.docx
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 运行基础训练

如果只想运行基础训练和模型对比：

```bash
python src/train_model.py --drop-duplicates
```

## 4. 运行四项优化实验

推荐直接运行下面命令，脚本会自动完成去重训练、5 折交叉验证、重复样本影响分析、混淆矩阵错误分析和特征重要性解释：

```bash
python src/advanced_experiments.py
```

## 5. 启动 Streamlit 部署页面

```bash
streamlit run src/app.py
```

部署页面包含四个标签页：单条预测、批量预测、模型结果、优化实验。

## 6. 本次四项优化实验核心结果

- 原始样本数：1059
- 重复样本数：976
- 删除重复样本后最终建模样本数：83
- 去重后单次划分最优模型：XGBoost
- 去重后单次划分 Accuracy：0.8824
- 去重后单次划分 Macro F1-score：0.8741
- 5 折交叉验证平均表现最优模型：GBDT
- 5 折 Macro F1-score 均值：0.8720
- 5 折 Macro F1-score 标准差：0.0583
- 错分方向：low → high 1 条；high → medium 1 条
- 置换重要性最高特征：Temperature、pH、Odor

## 7. 实验解释

保留重复样本时，模型 Accuracy 接近 0.9953；删除重复样本后，单次测试 Accuracy 降至 0.8824。这说明原始数据中大量重复样本会导致模型评价偏高。去重实验和交叉验证更适合作为泛化能力补充说明。

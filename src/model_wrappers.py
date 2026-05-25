"""项目自定义模型包装器。

作用：让 XGBoost / LightGBM 等模型可以安全处理字符串标签
（high、medium、low），并在保存、加载模型时保持可用。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder


class LabelEncodedClassifier(BaseEstimator, ClassifierMixin):
    """把字符串分类标签自动编码为 0/1/2，再把预测结果还原成原标签。"""

    def __init__(self, estimator: Any):
        self.estimator = estimator

    def fit(self, X, y):
        self.label_encoder_ = LabelEncoder()
        y_encoded = self.label_encoder_.fit_transform(y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_encoded)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, X):
        y_pred_encoded = self.estimator_.predict(X)
        y_pred_encoded = np.asarray(y_pred_encoded, dtype=int)
        return self.label_encoder_.inverse_transform(y_pred_encoded)

    def predict_proba(self, X):
        if hasattr(self.estimator_, "predict_proba"):
            return self.estimator_.predict_proba(X)
        raise AttributeError("The wrapped estimator does not support predict_proba.")

    @property
    def feature_importances_(self):
        if hasattr(self.estimator_, "feature_importances_"):
            return self.estimator_.feature_importances_
        raise AttributeError("The wrapped estimator does not have feature_importances_.")

    @property
    def coef_(self):
        if hasattr(self.estimator_, "coef_"):
            return self.estimator_.coef_
        raise AttributeError("The wrapped estimator does not have coef_.")

import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold

# 1. 加载数据
print("正在加载数据...")
train_df = pd.read_csv('data/train.csv')
X = train_df.drop(columns=['label'])
y = train_df['label']

print(f"训练集形状: {X.shape}")

# 2. 定义 Pipeline
# 变化点：分类器换成了 SVC (Support Vector Classification)
# kernel='linear': 线性核函数，处理高维文本/基因数据最常用，也最不容易过拟合
# probability=True: 让 SVM 可以输出概率值 (predict_proba)，计算 AUC 必须要有这个
pipeline = Pipeline([
    ('selector', VarianceThreshold(threshold=0)), 
    ('scaler', StandardScaler()),
    ('classifier', SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42))
])

# 3. 定义参数网格
# SVM 的 C 含义与逻辑回归类似：
# C 越小 -> 容忍更多误分类点 (软间隔) -> 正则化越强 -> 泛化能力可能更好
# C 越大 -> 强制分类正确 (硬间隔) -> 正则化越弱 -> 可能过拟合
param_grid = {
    'classifier__C': [0.001, 0.01, 0.1, 1, 10]
}

# 4. 定义嵌套交叉验证
print("\n开始嵌套交叉验证 (SVM 模型)...")
print("SVM 训练通常比逻辑回归慢，请耐心等待...")

# 内层：自动调参
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='roc_auc', n_jobs=1, verbose=1)

# 外层：评估
cv_outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scoring = ['accuracy', 'roc_auc']

scores = cross_validate(grid_search, X, y, cv=cv_outer, scoring=scoring, n_jobs=-1, return_train_score=False)

print("\n=== 优化后模型 (GridSearch SVM) 评估结果 ===")
print(f"平均 Accuracy: {scores['test_accuracy'].mean():.4f} (+/- {scores['test_accuracy'].std():.4f})")
print(f"平均 ROC AUC:  {scores['test_roc_auc'].mean():.4f} (+/- {scores['test_roc_auc'].std():.4f})")

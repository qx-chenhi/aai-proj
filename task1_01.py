import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold

# 1. 加载数据
print("正在加载数据...")
train_df = pd.read_csv('data/train.csv')
X = train_df.drop(columns=['label'])
y = train_df['label']

print(f"训练集形状: {X.shape}")
print(f"标签分布:\n{y.value_counts()}")

# 2. 检查缺失值
missing_counts = X.isnull().sum().sum()
print(f"缺失值总数: {missing_counts}")

# 3. 定义基线模型 Pipeline
# 步骤:
# 1. 方差过滤: 删除方差为0的特征 (常量特征)
# 2. 标准化: Z-score
# 3. 分类器: 逻辑回归 (使用 liblinear 求解器支持 L1, C是正则化强度的倒数，C越小正则化越强)
pipeline = Pipeline([
    ('selector', VarianceThreshold(threshold=0)), 
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(penalty='l1', solver='liblinear', C=0.1, class_weight='balanced', max_iter=1000, random_state=42))
])

# 4. 交叉验证评估
print("\n开始交叉验证 (5折, 重复5次)...")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

scoring = ['accuracy', 'roc_auc']
scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)

print("\n=== 基线模型评估结果 ===")
print(f"平均 Accuracy: {scores['test_accuracy'].mean():.4f} (+/- {scores['test_accuracy'].std():.4f})")
print(f"平均 ROC AUC:  {scores['test_roc_auc'].mean():.4f} (+/- {scores['test_roc_auc'].std():.4f})")

import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, GridSearchCV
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

# 2. 定义 Pipeline
# 注意：这里我们不再指定具体的 C 值，而是留给 GridSearchCV 去搜索
pipeline = Pipeline([
    ('selector', VarianceThreshold(threshold=0)), 
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(penalty='l1', solver='liblinear', class_weight='balanced', max_iter=5000, random_state=42))
])

# 3. 定义参数网格
# 我们想尝试不同的正则化强度 C
# C 越小 -> 正则化越强 -> 选出的特征越少
# C 越大 -> 正则化越弱 -> 选出的特征越多
param_grid = {
    'classifier__C': [0.01, 0.05, 0.1, 0.5, 1, 5, 10]
}

# 4. 定义嵌套交叉验证
# 内层循环 (GridSearchCV): 用于选择最佳参数 (3折)
# 外层循环 (cross_validate): 用于评估模型性能 (5折重复5次)

print("\n开始嵌套交叉验证 (外层5折x5次, 内层3折调参)...")
print("这可能需要一些时间，因为要训练 25 * 7 = 175 次模型...")

# 内层：自动调参器
# refit=True 表示找到最佳参数后，会用该参数在所有传入数据上重新训练一个模型
grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='roc_auc', n_jobs=1, verbose=1)

# 外层：评估器
cv_outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
scoring = ['accuracy', 'roc_auc']

# 注意：这里传入的是 grid_search 对象，而不是 pipeline 对象
scores = cross_validate(grid_search, X, y, cv=cv_outer, scoring=scoring, n_jobs=-1, return_train_score=False)

print("\n=== 优化后模型 (GridSearch LR) 评估结果 ===")
print(f"平均 Accuracy: {scores['test_accuracy'].mean():.4f} (+/- {scores['test_accuracy'].std():.4f})")
print(f"平均 ROC AUC:  {scores['test_roc_auc'].mean():.4f} (+/- {scores['test_roc_auc'].std():.4f})")

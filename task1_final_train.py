import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold

# 1. 加载数据
print("正在加载全量训练数据...")
train_df = pd.read_csv('data/train.csv')
X_train = train_df.drop(columns=['label'])
y_train = train_df['label']

# 加载测试数据 (Task 1)
test_df = pd.read_csv('data/test_in_domain.csv')
# 注意：测试集没有 'y' 列，直接就是特征
X_test = test_df 

print(f"训练集形状: {X_train.shape}")
print(f"测试集形状: {X_test.shape}")

# 2. 定义最佳模型 Pipeline (基于 task1_03.py 的纯 SVM 方案)
pipeline = Pipeline([
    ('selector', VarianceThreshold(threshold=0)), 
    ('scaler', StandardScaler()),
    ('classifier', SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42))
])

# 3. 定义参数网格
# 我们使用之前验证过的参数范围
param_grid = {
    'classifier__C': [0.001, 0.01, 0.1, 1, 10]
}

# 4. 全量训练与调参
print("\n开始在全量数据上进行 Grid Search 寻找最佳参数...")
# 这里 cv=5，用更多的数据来验证参数，确保选出的参数最稳
# 同时计算 AUC 和 Accuracy
scoring = {'AUC': 'roc_auc', 'Accuracy': 'accuracy'}
grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring=scoring, refit='AUC', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳 CV AUC: {grid_search.best_score_:.4f}")

# 获取最佳参数对应的 Accuracy
best_index = grid_search.best_index_
mean_acc = grid_search.cv_results_['mean_test_Accuracy'][best_index]
print(f"最佳参数对应的平均 CV Accuracy: {mean_acc:.4f}")

# 5. 生成预测
print("\n正在生成预测结果...")
# grid_search.predict 会自动使用 best_estimator_ 进行预测
y_pred = grid_search.predict(X_test)
y_proba = grid_search.predict_proba(X_test)[:, 1] # 获取预测为正类(1)的概率

# 统计正负类比例
unique, counts = np.unique(y_pred, return_counts=True)
print("\n=== 预测结果统计 ===")
print(f"正类占比: {counts[1]/len(y_pred):.2%}" if 1 in unique else "正类占比: 0%")

# 统计置信度 (Confidence)
# 置信度 = max(p(0), p(1))，即模型对自己预测结果的确信程度
confidence = np.max(grid_search.predict_proba(X_test), axis=1)
print(f"平均置信度: {confidence.mean():.4f}")
print(f"置信度中位数: {np.median(confidence):.4f}")
print(f"置信度 < 0.6 (模棱两可) 的样本数: {sum(confidence < 0.6)}")

# # 6. 保存结果
# output_file = 'pred_in_domain.csv'
# # 格式要求: 包含一个名为 y_pred 的列
# submission = pd.DataFrame({'y_pred': y_pred})
# submission.to_csv(output_file, index=False)

# print(f"预测文件已保存至: {output_file}")
# print("前10行预览:")
# print(submission.head(10))

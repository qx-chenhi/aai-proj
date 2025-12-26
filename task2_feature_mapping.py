import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.feature_selection import VarianceThreshold

def load_and_clean_data():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test = test_df
    
    # 剔除已知的两个坏样本
    outlier_indices = [71, 82]
    X_test_clean = X_test.drop(index=outlier_indices).reset_index(drop=True)
    
    return X_train, y_train, X_test_clean

def run_feature_mapping():
    X_train, y_train, X_test = load_and_clean_data()
    
    print("\n[方案 C] 运行特征直方图匹配 (Feature Histogram Matching)...")
    print("  原理: 将 B 类数据的每个特征分布强制映射为 A 类数据的分布形状")
    
    # 1. 预处理：去除方差为0的特征 (避免除0错误或无效映射)
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)
    
    print(f"  特征数量: {X_train_sel.shape[1]}")
    
    # 2. 映射过程
    # 步骤 1: 将 Test 数据变换到 Uniform 分布 (基于 Test 自身的分布)
    # 这步消除了 Test 的原始分布形状，只保留了 Rank 信息
    qt_test = QuantileTransformer(output_distribution='uniform', n_quantiles=X_test_sel.shape[0], random_state=42)
    X_test_uniform = qt_test.fit_transform(X_test_sel)
    
    # 步骤 2: 将 Uniform 分布变换回 Train 分布 (基于 Train 的分布)
    # 这步赋予了 Test 数据与 Train 数据完全相同的边缘分布
    qt_train = QuantileTransformer(output_distribution='uniform', n_quantiles=X_train_sel.shape[0], random_state=42)
    qt_train.fit(X_train_sel) # Fit on Train
    X_test_mapped = qt_train.inverse_transform(X_test_uniform) # Inverse transform from Uniform to Train
    
    # 此时 X_test_mapped 的每一列的直方图都应该和 X_train_sel 对应列非常相似
    
    # 3. 标准化 (SVM 需要)
    # 注意：现在 Test 已经映射到了 Train 的分布，所以我们用 Train 的 scaler 即可
    scaler = StandardScaler()
    X_train_final = scaler.fit_transform(X_train_sel)
    X_test_final = scaler.transform(X_test_mapped)
    
    # 4. 训练 SVM
    print("  正在训练 SVM...")
    svm = SVC(kernel='linear', C=0.01, class_weight='balanced', probability=True, random_state=42)
    svm.fit(X_train_final, y_train)
    
    # 5. 预测
    y_pred = svm.predict(X_test_final)
    y_proba = svm.predict_proba(X_test_final)[:, 1]
    
    pos_ratio = np.mean(y_pred)
    mean_conf = np.mean(np.max(svm.predict_proba(X_test_final), axis=1))
    
    print(f"  映射后预测结果 -> 正类比例: {pos_ratio:.4f}, 平均置信度: {mean_conf:.4f}")
    
    # 检查一下预测结果的前几个
    print(f"  前20个预测: {y_pred[:20]}")
    
    return y_pred

if __name__ == "__main__":
    run_feature_mapping()

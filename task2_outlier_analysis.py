import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
import matplotlib.pyplot as plt

def analyze_outliers():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test = test_df
    
    # 1. 预处理 (Baseline)
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)
    feature_names = X_train.columns[selector.get_support()]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    # 2. 训练 SVM
    print("训练 SVM...")
    svm = SVC(kernel='linear', C=0.01, class_weight='balanced', random_state=42)
    svm.fit(X_train_scaled, y_train)
    
    # 3. 找到那两个异常样本
    dec_vals = svm.decision_function(X_test_scaled)
    outlier_indices = np.argsort(dec_vals)[-2:] # 得分最高的两个
    print(f"异常样本索引: {outlier_indices}")
    print(f"异常样本得分: {dec_vals[outlier_indices]}")
    
    # 4. 特征归因分析
    # Linear SVM 决策值 = sum(w_i * x_i) + b
    # 我们看 w_i * x_i 哪一项最大
    coef = svm.coef_[0]
    
    print("\n分析异常样本的高分来源...")
    for idx in outlier_indices:
        sample = X_test_scaled[idx]
        # 计算每个特征的贡献 (w * x)
        contributions = coef * sample
        
        # 找到贡献最大的前 10 个特征
        top_k_indices = np.argsort(contributions)[-10:][::-1]
        
        print(f"\n样本 {idx} 的 Top 10 贡献特征:")
        for feat_idx in top_k_indices:
            feat_name = feature_names[feat_idx]
            w = coef[feat_idx]
            x = sample[feat_idx]
            contrib = contributions[feat_idx]
            print(f"  特征: {feat_name}, 贡献值: {contrib:.2f} (权重 w: {w:.4f}, 特征值 x: {x:.2f})")
            
    # 5. 尝试剔除这些“罪魁祸首”特征后的预测
    # 收集所有异常样本的 Top 50 贡献特征
    bad_features = set()
    for idx in outlier_indices:
        sample = X_test_scaled[idx]
        contributions = coef * sample
        top_50 = np.argsort(contributions)[-50:]
        bad_features.update(top_50)
        
    print(f"\n共识别出 {len(bad_features)} 个导致异常高分的特征。")
    
    # 创建剔除后的特征集
    good_indices = [i for i in range(len(feature_names)) if i not in bad_features]
    X_train_clean = X_train_scaled[:, good_indices]
    X_test_clean = X_test_scaled[:, good_indices]
    
    print("剔除这些特征后重新训练 SVM...")
    svm_clean = SVC(kernel='linear', C=0.01, class_weight='balanced', random_state=42)
    svm_clean.fit(X_train_clean, y_train)
    
    y_pred_clean = svm_clean.predict(X_test_clean)
    pos_ratio = np.mean(y_pred_clean)
    print(f"剔除异常特征后的预测正类比例: {pos_ratio:.4f}")
    
    # 保存新的预测结果
    pd.DataFrame({'y_pred': y_pred_clean}).to_csv('pred_cross_domain_clean.csv', index=False)
    print("已保存新的预测结果到 pred_cross_domain_clean.csv")

if __name__ == "__main__":
    analyze_outliers()

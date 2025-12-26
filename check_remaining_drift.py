import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from scipy.stats import ks_2samp

def analyze_remaining_features():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    X_test = test_df
    
    # 1. 剔除那两个已知的坏样本
    outlier_indices = [71, 82]
    X_test_clean = X_test.drop(index=outlier_indices).reset_index(drop=True)
    print(f"剔除坏样本后，测试集形状: {X_test_clean.shape}")
    
    # 2. 预处理 (对齐列)
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    # 注意：这里要用 transform，保证列对应
    X_test_sel = selector.transform(X_test_clean)
    feature_names = X_train.columns[selector.get_support()]
    
    # 3. 检查剩余样本中的特征分布差异 (KS 检验)
    print("\n正在检查剩余样本的特征分布差异 (KS Test)...")
    p_values = []
    for i, col in enumerate(feature_names):
        # 比较 Train 和 Clean Test 在该特征上的分布
        stat, p_val = ks_2samp(X_train_sel[:, i], X_test_sel[:, i])
        p_values.append(p_val)
        
    p_values = np.array(p_values)
    
    # 统计显著差异的特征数量 (p < 0.05)
    n_drifted = np.sum(p_values < 0.05)
    print(f"分布发生显著偏移 (p < 0.05) 的特征数量: {n_drifted} / {len(feature_names)}")
    print(f"占比: {n_drifted / len(feature_names):.2%}")
    
    # 4. 检查是否有特征在测试集中方差极小或极大
    test_std = np.std(X_test_sel, axis=0)
    train_std = np.std(X_train_sel, axis=0)
    
    # 比如测试集方差是训练集的 10 倍以上，或者 1/10 以下
    ratio = test_std / (train_std + 1e-9)
    n_extreme_var = np.sum((ratio > 10) | (ratio < 0.1))
    print(f"方差发生剧烈变化 (>10x 或 <0.1x) 的特征数量: {n_extreme_var}")

if __name__ == "__main__":
    analyze_remaining_features()

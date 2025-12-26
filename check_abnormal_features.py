import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

def check_all_abnormalities():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    X_test = test_df
    
    # 预处理
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)
    feature_names = X_train.columns[selector.get_support()]
    
    scaler = StandardScaler()
    scaler.fit(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    # 异常样本索引
    outlier_indices = [71, 82]
    
    for idx in outlier_indices:
        print(f"\n分析样本 {idx} 的异常特征值...")
        sample = X_test_scaled[idx]
        
        # 统计绝对值大于不同阈值的特征数量
        # 标准化后，正常值通常在 [-3, 3] 之间
        thresholds = [10, 100, 1000, 10000, 1000000]
        for t in thresholds:
            count = np.sum(np.abs(sample) > t)
            print(f"  绝对值 > {t} 的特征数量: {count}")
            
        # 看看具体有哪些特征值特别大
        huge_indices = np.where(np.abs(sample) > 100)[0]
        if len(huge_indices) > 0:
            print(f"  (详细) 共有 {len(huge_indices)} 个特征的值 > 100")
            # 打印前 10 个最大的
            sorted_huge_indices = huge_indices[np.argsort(np.abs(sample[huge_indices]))[::-1]]
            print("  前 10 个最大值特征:")
            for i in sorted_huge_indices[:10]:
                print(f"    {feature_names[i]}: {sample[i]:.2f}")
        else:
            print("  没有发现极端异常值 (>100)")

if __name__ == "__main__":
    check_all_abnormalities()

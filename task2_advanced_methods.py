import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from scipy.linalg import sqrtm, inv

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
    
    # 基础预处理
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test_clean)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    return X_train_scaled, y_train, X_test_scaled

# ==========================================
# 方案 A: CORAL (Correlation Alignment)
# ==========================================
def run_coral(X_source, y_source, X_target):
    print("\n[方案 A] 运行 CORAL 对齐...")
    
    # 1. 计算协方差矩阵
    n_source = X_source.shape[0]
    n_target = X_target.shape[0]
    
    # 添加正则化项以防奇异矩阵
    cov_source = np.cov(X_source, rowvar=False) + np.eye(X_source.shape[1]) * 1.0
    cov_target = np.cov(X_target, rowvar=False) + np.eye(X_target.shape[1]) * 1.0
    
    print("  计算协方差矩阵完成，正在进行白化与着色变换...")
    
    # 2. 计算变换矩阵 A = C_S^(-1/2) * C_T^(1/2)
    # 由于维度太高 (12700)，直接求矩阵平方根和逆非常慢且容易内存溢出
    # 我们采用简化版 CORAL：仅对齐方差 (Diagonal CORAL) 或者降维后 CORAL
    # 鉴于资源限制，这里先尝试 Diagonal CORAL (即只对齐每个特征的方差，忽略相关性)
    # 这其实等价于 "Independent Standardization" (Scheme 1)，我们之前试过是全1。
    
    # 为了做真正的 CORAL，我们需要降维。
    # 先用 PCA 降维到 100 维 (保留主要信息)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=100, random_state=42)
    X_source_pca = pca.fit_transform(X_source)
    X_target_pca = pca.transform(X_target)
    
    cov_s = np.cov(X_source_pca, rowvar=False) + np.eye(100) * 0.1
    cov_t = np.cov(X_target_pca, rowvar=False) + np.eye(100) * 0.1
    
    # A = C_S^(-1/2) * C_T^(1/2)
    # C_S^(-1/2)
    cov_s_sqrt_inv = inv(sqrtm(cov_s))
    # C_T^(1/2)
    cov_t_sqrt = sqrtm(cov_t)
    
    transform_matrix = np.dot(cov_s_sqrt_inv, cov_t_sqrt)
    
    # 3. 变换 Source 数据
    # X_source_aligned = X_source * A
    X_source_aligned = np.dot(X_source_pca, transform_matrix)
    # Target 数据保持在 PCA 空间
    X_target_aligned = X_target_pca
    
    # 4. 训练 SVM
    svm = SVC(kernel='linear', C=0.01, class_weight='balanced', probability=True, random_state=42)
    svm.fit(X_source_aligned, y_source)
    
    # 5. 预测
    y_pred = svm.predict(X_target_aligned)
    y_proba = svm.predict_proba(X_target_aligned)[:, 1]
    
    pos_ratio = np.mean(y_pred)
    mean_conf = np.mean(np.max(svm.predict_proba(X_target_aligned), axis=1))
    
    print(f"  CORAL 预测结果 -> 正类比例: {pos_ratio:.4f}, 平均置信度: {mean_conf:.4f}")
    return y_pred

# ==========================================
# 方案 B: 最优传输 (Optimal Transport)
# ==========================================
def run_optimal_transport(X_source, y_source, X_target):
    print("\n[方案 B] 运行 Optimal Transport (OT) 对齐...")
    try:
        import ot
    except ImportError:
        print("  缺少 'pot' 库，正在尝试安装...")
        import subprocess
        subprocess.check_call(["pip", "install", "pot"])
        import ot

    # 同样需要降维，否则距离矩阵计算量太大 (12700维)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50, random_state=42) # OT 计算量大，降到 50 维
    X_source_pca = pca.fit_transform(X_source)
    X_target_pca = pca.transform(X_target)
    
    # 1. 计算距离矩阵 (Cost Matrix)
    # 使用欧氏距离平方
    M = ot.dist(X_source_pca, X_target_pca, metric='sqeuclidean')
    M /= M.max() # 归一化
    
    # 2. 求解最优传输计划 (Sinkhorn 算法)
    # 假设均匀分布权重
    n_s = X_source_pca.shape[0]
    n_t = X_target_pca.shape[0]
    a = np.ones((n_s,)) / n_s
    b = np.ones((n_t,)) / n_t
    
    print("  正在求解 Sinkhorn 最优传输...")
    # reg 是正则化参数，越小越精确但越慢
    Gs = ot.sinkhorn(a, b, M, reg=0.1)
    
    # 3. 标签传播 (Label Propagation)
    # 我们不搬运样本，而是把 Source 的标签通过传输矩阵“推”给 Target
    # y_target_soft = Gs.T * y_source * (n_s / a) ? 
    # 更简单的方法：Barycentric Mapping (重心映射)
    # 把 Target 样本映射到 Source 空间，或者把 Source 映射到 Target
    # 这里采用：把 Source 样本变换到 Target 空间
    # X_source_transported = n_s * Gs * X_target
    # 但这里我们直接用标签传播更直接：
    # 对于每个 Target 样本 j，它的预测概率是 sum_i (Gs[i, j] * y_source[i]) / sum_i (Gs[i, j])
    
    # Gs[i, j] 表示 Source i 搬运到 Target j 的质量
    # Target j 的标签 = 加权平均 Source 的标签
    
    # 注意：Gs 的列和是 b[j] = 1/n_t
    y_pred_soft = np.dot(y_source.values.astype(float), Gs) / np.sum(Gs, axis=0)
    
    # y_pred_soft 是概率值
    y_pred = (y_pred_soft > 0.5).astype(int)
    
    # 计算置信度 (距离 0.5 的远近)
    confidence = np.abs(y_pred_soft - 0.5) * 2 # 映射到 0-1
    
    pos_ratio = np.mean(y_pred)
    mean_conf = np.mean(confidence)
    
    print(f"  OT 预测结果 -> 正类比例: {pos_ratio:.4f}, 平均置信度: {mean_conf:.4f}")
    return y_pred

def main():
    X_train, y_train, X_test = load_and_clean_data()
    
    # 运行方案 A
    run_coral(X_train, y_train, X_test)
    
    # 运行方案 B
    run_optimal_transport(X_train, y_train, X_test)

if __name__ == "__main__":
    main()

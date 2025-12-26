import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.feature_selection import VarianceThreshold

def analyze_domain_shift():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_b_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test_b = test_b_df
    
    print(f"训练集 (Domain A): {X_train.shape}")
    print(f"测试集 (Domain B): {X_test_b.shape}")

    # 1. 预处理
    # 合并数据以进行统一的特征清洗和标准化
    # 添加来源标记以便后续区分
    X_train['domain'] = 'A'
    X_test_b['domain'] = 'B'
    
    combined_X = pd.concat([X_train, X_test_b], axis=0, ignore_index=True)
    domain_labels = combined_X['domain']
    combined_X = combined_X.drop(columns=['domain'])
    
    # 去除常量特征
    selector = VarianceThreshold(threshold=0)
    combined_X_sel = selector.fit_transform(combined_X)
    print(f"特征选择后维度: {combined_X_sel.shape[1]}")
    
    # 标准化
    scaler = StandardScaler()
    combined_X_scaled = scaler.fit_transform(combined_X_sel)
    
    # 分离回 Train 和 Test B
    n_train = len(X_train)
    X_train_scaled = combined_X_scaled[:n_train]
    X_test_b_scaled = combined_X_scaled[n_train:]
    
    # 2. PCA 可视化
    print("正在进行 PCA 降维...")
    pca = PCA(n_components=2)
    # 在全量数据上拟合 PCA，以便在同一空间对比
    X_pca = pca.fit_transform(combined_X_scaled)
    
    X_train_pca = X_pca[:n_train]
    X_test_b_pca = X_pca[n_train:]
    
    plt.figure(figsize=(10, 8))
    
    # 绘制 Domain A (Train) - 按真实标签着色
    plt.scatter(X_train_pca[y_train==0, 0], X_train_pca[y_train==0, 1], 
                c='blue', label='Domain A (Class 0)', alpha=0.6, marker='o', s=30)
    plt.scatter(X_train_pca[y_train==1, 0], X_train_pca[y_train==1, 1], 
                c='cyan', label='Domain A (Class 1)', alpha=0.6, marker='x', s=30)
    
    # 绘制 Domain B (Test) - 灰色，因为无标签
    plt.scatter(X_test_b_pca[:, 0], X_test_b_pca[:, 1], 
                c='red', label='Domain B (Unknown)', alpha=0.3, marker='.', s=20)
    
    plt.title(f'PCA Visualization of Domain Shift\nExplained Variance: {pca.explained_variance_ratio_}')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_img = 'domain_shift_pca.png'
    plt.savefig(output_img)
    print(f"PCA 可视化已保存为: {output_img}")
    
    # 3. 无监督聚类 (K-Means)
    print("\n正在对 Domain B 数据进行 K-Means 聚类 (k=2)...")
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_test_b_scaled)
    
    # 统计聚类结果
    cluster_counts = pd.Series(clusters).value_counts().sort_index()
    print("Domain B 聚类结果统计:")
    print(cluster_counts)
    
    ratio_0 = cluster_counts.get(0, 0) / len(clusters)
    ratio_1 = cluster_counts.get(1, 0) / len(clusters)
    print(f"聚类比例 (Cluster 0 : Cluster 1) = {ratio_0:.2f} : {ratio_1:.2f}")
    
    # 尝试将聚类结果映射回 PCA 图
    plt.figure(figsize=(10, 8))
    plt.scatter(X_test_b_pca[clusters==0, 0], X_test_b_pca[clusters==0, 1], 
                c='purple', label='Domain B (Cluster 0)', alpha=0.5)
    plt.scatter(X_test_b_pca[clusters==1, 0], X_test_b_pca[clusters==1, 1], 
                c='orange', label='Domain B (Cluster 1)', alpha=0.5)
    plt.title('K-Means Clustering on Domain B (PCA Projection)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('domain_b_clustering.png')
    print("Domain B 聚类可视化已保存为: domain_b_clustering.png")

if __name__ == "__main__":
    analyze_domain_shift()

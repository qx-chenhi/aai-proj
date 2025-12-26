import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

def visualize_distributions():
    print("Loading data...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    # Remove outliers
    outliers = [71, 82]
    test_clean = test_df.drop(index=outliers).reset_index(drop=True)
    
    print(f"Train shape: {train_df.shape}")
    print(f"Test (Clean) shape: {test_clean.shape}")
    
    # Prepare data for visualization
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test = test_clean
    
    # Combine for scaling and reduction
    X_combined = pd.concat([X_train, X_test], axis=0)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    # Create labels for plotting
    # 0: Train Class 0
    # 1: Train Class 1
    # 2: Test Domain
    domain_labels = np.concatenate([
        y_train.values, 
        np.full(X_test.shape[0], 2)
    ])
    
    # PCA
    print("Running PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # t-SNE
    print("Running t-SNE...")
    # Perplexity needs to be smaller than number of samples. We have ~400 samples, so 30 is fine.
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    
    # Plotting
    plt.figure(figsize=(16, 7))
    
    # PCA Plot
    plt.subplot(1, 2, 1)
    # Use a custom palette
    palette = {0: 'blue', 1: 'red', 2: 'green'}
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=domain_labels, palette=palette, alpha=0.6, s=60)
    plt.title('PCA: Train (Blue/Red) vs Test Clean (Green)')
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    
    # Custom legend
    # Create dummy handles for legend
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10),
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10),
                    Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10)]
    plt.legend(custom_lines, ['Train Class 0', 'Train Class 1', 'Test Domain'])
    
    # t-SNE Plot
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=domain_labels, palette=palette, alpha=0.6, s=60)
    plt.title('t-SNE: Train (Blue/Red) vs Test Clean (Green)')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.legend(custom_lines, ['Train Class 0', 'Train Class 1', 'Test Domain'])
    
    plt.tight_layout()
    output_file = 'distribution_clean.png'
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    visualize_distributions()

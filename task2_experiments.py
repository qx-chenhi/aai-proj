import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import VarianceThreshold
from scipy.stats import ks_2samp
import warnings

# 忽略一些警告以保持输出整洁
warnings.filterwarnings('ignore')

def load_data():
    print("正在加载数据...")
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test = test_df
    
    return X_train, y_train, X_test

def get_invariant_features(X_train, X_test, p_value_threshold=0.05, top_k=1000):
    """
    使用 KS 检验筛选在两个域之间分布一致的特征。
    优先保留 p-value 大的特征（分布差异小）。
    """
    print(f"正在运行不变特征选择 (KS检验)...")
    p_values = []
    # 确保列名对齐
    common_cols = X_train.columns.intersection(X_test.columns)
    
    for col in common_cols:
        # KS 检验
        stat, p_val = ks_2samp(X_train[col], X_test[col])
        p_values.append((col, p_val))
            
    # 按 p-value 降序排列 (p值越大越好，表示分布越接近)
    p_values.sort(key=lambda x: x[1], reverse=True)
    
    # 选取前 top_k 个
    kept_features = [x[0] for x in p_values[:top_k]]
    
    print(f"选择了前 {len(kept_features)} 个不变特征 (最佳 p-value: {p_values[0][1]:.4e}, 最差: {p_values[top_k-1][1]:.4e}).")
    return kept_features

def run_experiment(exp_name, X_train_raw, y_train_raw, X_test_raw, 
                   use_indep_std=False, use_pseudo_label=False, use_invariant_feat=False):
    
    print(f"\n{'='*20} 运行实验: {exp_name} {'='*20}")
    
    # 1. 特征对齐与基础清洗 (VarianceThreshold)
    # 先在训练集上拟合，去除常量特征
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train_raw)
    # 获取保留的列名
    support = selector.get_support()
    valid_cols = X_train_raw.columns[support]
    
    X_train = pd.DataFrame(X_train_sel, columns=valid_cols)
    X_test = X_test_raw[valid_cols].copy() # 保证测试集列与训练集一致
    y_train = y_train_raw.copy()

    # 2. (可选) 不变特征选择 Scheme 3
    if use_invariant_feat:
        inv_feats = get_invariant_features(X_train, X_test)
        if len(inv_feats) == 0:
            print("警告: 未找到不变特征！回退到使用所有特征。")
        else:
            X_train = X_train[inv_feats]
            X_test = X_test[inv_feats]

    # 3. 标准化处理
    scaler_train = StandardScaler()
    X_train_scaled = scaler_train.fit_transform(X_train)
    
    if use_indep_std:
        # Scheme 1: 独立标准化 (Test集用自己的统计量)
        print("应用独立标准化 (目标域特定)...")
        scaler_test = StandardScaler()
        X_test_scaled = scaler_test.fit_transform(X_test)
    else:
        # Baseline: 直接迁移 (Test集用Train的统计量)
        print("应用直接迁移标准化 (源域统计量)...")
        X_test_scaled = scaler_train.transform(X_test)

    # 转换回 DataFrame 以便后续处理方便
    X_train_final = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_final = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    y_train_final = y_train.reset_index(drop=True)

    # 4. 模型训练 (GridSearch)
    # 定义 SVM 模型
    svm = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42)
    # 强制使用较大的 C，避免欠拟合导致只学到先验
    param_grid = {'C': [0.01, 0.1, 1, 10]}
    
    print("正在使用 GridSearchCV 训练 SVM...")
    clf = GridSearchCV(svm, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
    clf.fit(X_train_final, y_train_final)
    print(f"最佳参数: {clf.best_params_}, 最佳 CV 分数: {clf.best_score_:.4f}")
    
    best_model = clf.best_estimator_
    
    # 打印决策函数统计
    dec_vals = best_model.decision_function(X_test_final)
    print(f"决策函数统计 -> 最小值: {dec_vals.min():.4f}, 最大值: {dec_vals.max():.4f}, 均值: {dec_vals.mean():.4f}")

    # 5. (可选) 伪标签学习 Scheme 2
    if use_pseudo_label:
        print("应用伪标签学习...")
        # 第一轮预测
        probs = best_model.predict_proba(X_test_final)[:, 1]
        
        # 选取高置信度样本
        # 阈值策略：置信度 > 0.9 为正，< 0.1 为负 (可以根据实际情况调整)
        high_conf_idx_pos = np.where(probs > 0.9)[0]
        high_conf_idx_neg = np.where(probs < 0.1)[0]
        
        print(f"发现 {len(high_conf_idx_pos)} 个正类和 {len(high_conf_idx_neg)} 个负类伪标签。")
        
        if len(high_conf_idx_pos) > 0 or len(high_conf_idx_neg) > 0:
            # 构建伪标签数据
            X_pseudo_pos = X_test_final.iloc[high_conf_idx_pos]
            y_pseudo_pos = pd.Series([1] * len(high_conf_idx_pos))
            
            X_pseudo_neg = X_test_final.iloc[high_conf_idx_neg]
            y_pseudo_neg = pd.Series([0] * len(high_conf_idx_neg))
            
            # 合并到训练集
            X_train_augmented = pd.concat([X_train_final, X_pseudo_pos, X_pseudo_neg], ignore_index=True)
            y_train_augmented = pd.concat([y_train_final, y_pseudo_pos, y_pseudo_neg], ignore_index=True)
            
            # 重训
            print("使用伪标签重新训练...")
            # 这里为了节省时间，直接用之前找到的最佳参数，或者重新GridSearch
            # 考虑到分布变化，重新GridSearch更稳妥，但这里简化直接用best_params_对应的C
            # 实际上，数据量变了，C可能需要微调。为了严谨，我们用 best_params_ 重新 fit
            final_model = SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42, **clf.best_params_)
            final_model.fit(X_train_augmented, y_train_augmented)
            best_model = final_model
        else:
            print("高置信度样本不足，无法重新训练。")

    # 6. 最终预测
    y_pred = best_model.predict(X_test_final)
    y_proba = best_model.predict_proba(X_test_final)[:, 1]
    
    # 统计信息
    pos_ratio = np.mean(y_pred)
    mean_conf = np.mean(np.max(best_model.predict_proba(X_test_final), axis=1))
    print(f"预测统计 -> 正类比例: {pos_ratio:.4f}, 平均置信度: {mean_conf:.4f}")
    
    # 保存结果
    filename = f"pred_cross_domain_{exp_name}.csv"
    output_df = pd.DataFrame({'y_pred': y_pred})
    output_df.to_csv(filename, index=False)
    print(f"已保存预测结果到 {filename}")
    
    return {
        '实验名称': exp_name,
        '正类比例': pos_ratio,
        '平均置信度': mean_conf,
        '最佳CV_AUC': clf.best_score_
    }

def main():
    X_train, y_train, X_test = load_data()
    
    results = []
    
    # 1. Baseline
    results.append(run_experiment("Baseline", X_train, y_train, X_test, 
                                  use_indep_std=False, use_pseudo_label=False, use_invariant_feat=False))
    
    # 2. Scheme 1: Independent Standardization
    results.append(run_experiment("Scheme1_IndepStd", X_train, y_train, X_test, 
                                  use_indep_std=True, use_pseudo_label=False, use_invariant_feat=False))
    
    # 3. Scheme 2: Pseudo Labeling (on top of Baseline)
    results.append(run_experiment("Scheme2_PseudoLabel", X_train, y_train, X_test, 
                                  use_indep_std=False, use_pseudo_label=True, use_invariant_feat=False))
    
    # 4. Scheme 3: Invariant Features
    results.append(run_experiment("Scheme3_InvariantFeat", X_train, y_train, X_test, 
                                  use_indep_std=False, use_pseudo_label=False, use_invariant_feat=True))
    
    # 5. Combo: IndepStd + PseudoLabel
    results.append(run_experiment("Combo_IndepStd_Pseudo", X_train, y_train, X_test, 
                                  use_indep_std=True, use_pseudo_label=True, use_invariant_feat=False))
    
    # 6. Combo: IndepStd + InvariantFeat
    results.append(run_experiment("Combo_IndepStd_InvFeat", X_train, y_train, X_test, 
                                  use_indep_std=True, use_pseudo_label=False, use_invariant_feat=True))
    
    # 7. All: IndepStd + InvariantFeat + PseudoLabel
    results.append(run_experiment("Combo_All", X_train, y_train, X_test, 
                                  use_indep_std=True, use_pseudo_label=True, use_invariant_feat=True))

    print("\n" + "="*50)
    print("Summary of Experiments")
    print("="*50)
    summary_df = pd.DataFrame(results)
    print(summary_df)
    summary_df.to_csv("task2_experiment_summary.csv", index=False)

if __name__ == "__main__":
    main()

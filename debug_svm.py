import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

def debug_svm():
    # Load data
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test_cross_domain.csv')
    
    X_train = train_df.drop(columns=['label'])
    y_train = train_df['label']
    X_test = test_df
    
    # Preprocess (Baseline style: fit on train, transform test)
    selector = VarianceThreshold(threshold=0)
    X_train_sel = selector.fit_transform(X_train)
    X_test_sel = selector.transform(X_test)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    # Train SVM
    print("Training SVM...")
    # Using the parameters from the log: C=0.01
    svm = SVC(kernel='linear', C=0.01, class_weight='balanced', probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)
    
    # Predict
    print("Predicting...")
    dec_func = svm.decision_function(X_test_scaled)
    y_pred = svm.predict(X_test_scaled)
    
    print(f"Decision Function Stats: Min={dec_func.min()}, Max={dec_func.max()}, Mean={dec_func.mean()}")
    print(f"Prediction Stats: Sum={y_pred.sum()}, Mean={y_pred.mean()}")
    
    # Check consistency
    consistent = np.all((dec_func > 0) == (y_pred == 1))
    print(f"Decision Function > 0 implies Predict == 1? {consistent}")
    
    if not consistent:
        print("Inconsistency found!")
        mismatch_idx = np.where((dec_func > 0) != (y_pred == 1))[0]
        print(f"Mismatch indices: {mismatch_idx[:10]}")
        print(f"Dec Func at mismatch: {dec_func[mismatch_idx[:10]]}")
        print(f"Pred at mismatch: {y_pred[mismatch_idx[:10]]}")

if __name__ == "__main__":
    debug_svm()

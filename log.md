## task 1
## 逻辑回归
### 01
```shell
=== 基线模型评估结果 ===
平均 Accuracy: 0.6205 (+/- 0.0792)
平均 ROC AUC:  0.6804 (+/- 0.0951)
```

### 02
改进点：
 - 5x5训练的内存增加cv=3的网格搜索，自适应调整参数C（正则化强度）
```shell
=== 优化后模型 (GridSearch LR) 评估结果 ===
平均 Accuracy: 0.6725 (+/- 0.0913)
平均 ROC AUC:  0.7165 (+/- 0.0995)
```

## SVM
### 03
```shell
=== 优化后模型 (GridSearch SVM) 评估结果 ===
平均 Accuracy: 0.7032 (+/- 0.0506)
平均 ROC AUC:  0.7621 (+/- 0.0649)
```

### 04
引入了 SelectKBest：
    先用统计方法（F-test）给每个特征打分。
    保留分数最高的 Top K 个特征（K 是多少？我们让网格搜索自己去试：100, 300, 500...）。
    把剩下的特征喂给 SVM。

```shell
=== 优化后模型 (SelectKBest + SVM) 评估结果 ===
平均 Accuracy: 0.6930 (+/- 0.0620)
平均 ROC AUC:  0.7451 (+/- 0.0693)
```


## task02
Baseline: 直接迁移（使用源域的标准化参数）。
Scheme 1 (IndepStd): 独立标准化（目标域使用自己的均值/方差进行标准化）。
Scheme 2 (PseudoLabel): 伪标签学习（将高置信度的目标域样本加入训练集重训）。
Scheme 3 (InvariantFeat): 不变特征选择（仅保留在两个领域分布差异不显著的特征）。
Combo 1+2: 独立标准化 + 伪标签。
Combo 1+3: 不变特征 + 独立标准化。
Combo 1+2+3 (All): 不变特征 + 独立标准化 + 伪标签。
(注：组合 2+3 通常不如 1+2+3 常见，且独立标准化几乎总是对跨域有帮助，所以重点放在包含 Scheme 1 的组合上)

Summary of Experiments
==================================================
                     实验名称  正类比例     平均置信度  最佳CV_AUC
0                Baseline  0.01  0.999993  0.764396
1        Scheme1_IndepStd  0.99  0.713274  0.764396
2     Scheme2_PseudoLabel  0.01  0.683281  0.764396
3   Scheme3_InvariantFeat  0.00  0.999955  0.788857
4   Combo_IndepStd_Pseudo  0.99  0.710502  0.764396
5  Combo_IndepStd_InvFeat  0.99  0.711091  0.788857
6               Combo_All  0.99  0.710131  0.788857

剔除两个异常样本
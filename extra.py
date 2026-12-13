from sklearn.metrics import roc_auc_score

lr_probs = meta_lr.predict_proba(Z_test)[:, 1]
auc = roc_auc_score(y_test, lr_probs)
print(f"ROC-AUC (Stacked LR): {auc:.4f}")
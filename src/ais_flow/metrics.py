from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score


def compute_all_metrics(y_true, y_pred, y_proba):
    metrics = {}
    try:
        metrics['AUC'] = roc_auc_score(y_true, y_proba)
    except:
        metrics['AUC'] = 0.0
    try:
        metrics['AUPR'] = average_precision_score(y_true, y_proba)
    except:
        metrics['AUPR'] = 0.0
    metrics['ACC'] = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        (tn, fp, fn, tp) = cm.ravel()
    else:
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
    metrics['Sen'] = tp / (tp + fn) if tp + fn > 0 else 0.0
    metrics['Spe'] = tn / (tn + fp) if tn + fp > 0 else 0.0
    metrics['Pre'] = tp / (tp + fp) if tp + fp > 0 else 0.0
    metrics['F1'] = 2 * metrics['Pre'] * metrics['Sen'] / (metrics['Pre'] + metrics['Sen']) if metrics['Pre'] + metrics['Sen'] > 0 else 0.0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    metrics['MCC'] = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    return metrics


def format_metrics_string(metrics, short=False):
    if short:
        return f"AUC: {metrics['AUC']:.4f} | AUPR: {metrics['AUPR']:.4f} | ACC: {metrics['ACC']:.4f} | F1: {metrics['F1']:.4f}"
    return f"AUC: {metrics['AUC']:.4f} | AUPR: {metrics['AUPR']:.4f} | ACC: {metrics['ACC']:.4f} | Sen: {metrics['Sen']:.4f} | Spe: {metrics['Spe']:.4f} | Pre: {metrics['Pre']:.4f} | F1: {metrics['F1']:.4f} | MCC: {metrics['MCC']:.4f}"

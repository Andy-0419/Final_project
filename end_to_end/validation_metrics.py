"""Validation metrics on existing label masks; no label generation or fitting."""
import numpy as np
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_recall_curve,
                             roc_auc_score)

TASKS = ('expansion', 'question', 'termination', 'engagement', 'valence')


def evaluate(logits, predictions, labels, masks, selected, expansion_loss='huber'):
    result = {'sample_count': int(np.sum(selected))}
    for task in TASKS:
        valid = selected & masks[task]
        y = labels[task][valid]
        p = predictions[task][valid].astype(np.float64)
        z = logits[task][valid].astype(np.float64)
        result[task+'_valid_count'] = len(y)
        if task == 'expansion':
            err = p-y
            losses = err**2 if expansion_loss == 'mse' else np.where(abs(err)<=1, .5*err**2, abs(err)-.5)
            scores = {'mae': np.mean(abs(err)) if len(y) else np.nan,
                      'rmse': np.sqrt(np.mean(err**2)) if len(y) else np.nan}
        elif task in ('question', 'termination'):
            z = z.reshape(-1)
            losses = np.logaddexp(0, z)-y*z
            reason = '' if len(np.unique(y)) == 2 else ('no_valid_labels' if not len(y) else 'only_positive_class' if y[0] == 1 else 'only_negative_class')
            scores = {'bce': np.mean(losses) if len(y) else np.nan,
                      'auroc': roc_auc_score(y,p) if not reason else np.nan,
                      'pr_auc': auc(*precision_recall_curve(y,p)[1::-1]) if not reason else np.nan,
                      'auc_undefined_reason': reason,
                      'positive_count': int(np.sum(y==1)), 'negative_count': int(np.sum(y==0))}
        else:
            losses = np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y.astype(int)]
            scores = {'cross_entropy': np.mean(losses) if len(y) else np.nan,
                      'accuracy': accuracy_score(y,p.argmax(axis=1)) if len(y) else np.nan,
                      'macro_f1': f1_score(y,p.argmax(axis=1),labels=[0,1,2],average='macro',zero_division=0) if len(y) else np.nan}
            scores.update({f'class_{i}_count': int(np.sum(y==i)) for i in range(3)})
        scores['validation_loss'] = np.mean(losses) if len(y) else np.nan
        result.update({task+'_'+key: value for key,value in scores.items()})
    return result


def differences(result, baseline, predictions, actual, masks, selected):
    for task in TASKS:
        diff = abs(predictions[task].astype(np.float64)-actual[task])
        result[task+'_prediction_mad_all'] = float(diff[selected].mean()) if selected.any() else np.nan
        valid = selected & masks[task]
        result[task+'_prediction_mad_valid'] = float(diff[valid].mean()) if valid.any() else np.nan
    for key,value in baseline.items():
        if isinstance(value,(float,np.floating)) and not key.endswith('_count'):
            result[key+'_delta_vs_actual'] = result[key]-value
    return result

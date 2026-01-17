import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, recall_score, brier_score_loss, log_loss, classification_report)
import calibration as cal
import torch
from tqdm import tqdm
import scipy.interpolate as interpolate

def eval_metrics_from_loader(algorithm, loader, device, add_arrays=False):
    targets_all, gs_all, preds_all = predict_on_set(algorithm, loader, device)
    return eval_metrics(preds_all, targets_all, gs_all, add_arrays = add_arrays)


def predict_on_set(algorithm, loader, device):
    ys, gs, ps = [], [], []

    algorithm.eval()
    with torch.no_grad():
        for x, g, y in tqdm(loader):
            p = algorithm.predict(x.to(device), g = g)
            if len(p.shape) == 1:
                p = torch.sigmoid(p).detach().cpu().numpy()
            else:
                p = torch.softmax(p, dim=-1).detach().cpu().numpy()
                if p.shape[-1] == 2:
                    p = p[:, 1]

            ps.append(p)
            ys.append(y)
            gs.append(g)
    
    return [np.concatenate(ys, axis=0), np.concatenate(gs, axis=0), np.concatenate(ps, axis=0)]

def standard_suf_gap_all_weighted(y_hat, y, A, a, n_bins=10, p=1, cal_gap = False):
    y_hat = np.asarray(y_hat, dtype=float)
    y  = np.asarray(y)
    A  = np.asarray(A)

    if len(y_hat.shape) == 1:
        y_hat = np.stack([1 - y_hat, y_hat], axis = -1)

    n, K  = y_hat.shape
    mask_g  = (A == a)
    n_g = mask_g.sum()

    gap_accum = np.zeros(K, dtype=float) 

    for k in range(K):
        quantiles = np.linspace(0, 1, n_bins + 1)
        edges = np.quantile(y_hat[:, k], quantiles)
        edges[0] = 0.0
        edges[-1] = 1.0000001

        bin_idx = np.digitize(y_hat[:, k], edges, right=False) - 1

        for b in range(n_bins):
            idx_b_all   = (bin_idx == b)
            if not idx_b_all.any():
                continue                     # no data in this bin at all

            idx_b_group = idx_b_all & mask_g
            if not idx_b_group.any():
                continue                     # group a has no data in this bin

            # Empirical P(Y = k | f_k in bin, •)
            p_overall = (y[idx_b_all]   == k).mean()
            p_group = (y[idx_b_group] == k).mean()

            # Weight by empirical P(bin | G = a)
            weight = idx_b_group.sum() / n_g

            if cal_gap:
                bin_midpoint = (edges[b] + edges[b + 1]) / 2
                gap_accum[k] += weight * (abs(p_group - bin_midpoint) ** p)
            else:
                gap_accum[k] += weight * (abs(p_group - p_overall) ** p)

    suf_gap = (gap_accum.mean()) ** (1.0 / p)
    return float(suf_gap)


def eval_metrics(preds, targets, attributes, add_arrays=False, transition_mat = None):
    label_set = np.unique(targets)

    res = {}
    if transition_mat is not None:
        _, counts = np.unique(attributes, return_counts=True) 
        p_A = counts/len(attributes)
        transition_mat_overall = np.sum([transition_mat[a]*p_A[a] for a in np.unique(attributes)], axis = 0)
        res['overall'] = prob_metrics(targets, preds, label_set, transition_mat = transition_mat_overall)
    else:
        res['overall'] = prob_metrics(targets, preds, label_set)

    res['per_attribute'] = {}
    res['per_class'] = {}

    # per attribute results
    for a in np.unique(attributes):
        mask = attributes == a
        res['per_attribute'][int(a)] = prob_metrics(targets[mask], preds[mask], label_set, transition_mat = transition_mat[a] if transition_mat is not None else None)
        res['per_attribute'][int(a)][f'suf_g'] = standard_suf_gap_all_weighted(preds, targets, attributes, a, 10, 1)
        res['per_attribute'][int(a)]['proportion'] = mask.sum() / len(targets)

    res['min_attr'] = pd.DataFrame(res['per_attribute']).min(axis=1).to_dict()
    res['max_attr'] = pd.DataFrame(res['per_attribute']).max(axis=1).to_dict()
    res['max_gap'] = (pd.DataFrame(res['per_attribute']).max(axis=1) - pd.DataFrame(res['per_attribute']).min(axis=1)).to_dict()
    res['signed_gap'] = (pd.Series(res['per_attribute'][1]) - pd.Series(res['per_attribute'][0])).to_dict()

    res['overall'][f'suf_macro'] = sum([res['per_attribute'][a][f'suf_g'] for a in res['per_attribute']]) / len(res['per_attribute'])
    res['overall'][f'suf_micro'] = sum([res['per_attribute'][a][f'suf_g'] * res['per_attribute'][a]['proportion'] for a in res['per_attribute']])
    res['overall'][f'suf_worst'] = max([res['per_attribute'][a][f'suf_g'] for a in res['per_attribute']])

    if add_arrays:
        res['y'] = targets
        res['a'] = attributes
        res['preds'] = preds

    return res

def prob_metrics(targets, preds, label_set, return_arrays=False, transition_mat = None):
    if len(targets) == 0:
        return {}

    if len(preds.shape) == 1:
        pred_labels = (preds >= 0.5).astype(int)
    else:
        pred_labels = np.argmax(preds, axis=1)

    res = {
        'Accuracy': accuracy_score(targets, pred_labels),
        'BCE': log_loss(targets, preds, labels=label_set),
        'ECE_Marginal': cal.get_calibration_error(preds, targets, p = 1, debias=False, mode='marginal'),
        'ECE_Top': cal.get_calibration_error(preds, targets, p = 1, debias=False, mode='top-label'),
        'CE_Marginal': cal.get_calibration_error(preds, targets, p = 2, mode='marginal'),
        'CE_Top': cal.get_calibration_error(preds, targets, p = 2, mode='top-label')
    }

    if len(set(targets)) > 2:
        # happens when you predict a class, but there are no samples with that class in the dataset
        try:
            res['AUROC'] = roc_auc_score(targets, preds, multi_class='ovr', labels=label_set)
        except:
            pass

        res['AUROC_ovo'] = roc_auc_score(targets, preds, multi_class='ovo', labels=label_set)
        
        targets_ohe = np.eye(len(label_set))[targets]
        res['brier'] = np.mean(np.sum((preds - targets_ohe)**2, axis=1))
    elif len(set(targets)) == 2:
        res['AUROC'] = roc_auc_score(targets, preds, labels=label_set)
    elif len(set(targets)) == 1:
        res['AUROC'] = None

    if len(set(targets)) == 2:
        res['AUPRC'] = average_precision_score(targets, preds)
        res['brier'] = brier_score_loss(targets, preds)
        res['mean_pred_1'] = preds[targets == 1].mean()
        res['mean_pred_0'] = preds[targets == 0].mean()
            
    if return_arrays:
        res['targets'] = targets
        res['preds'] = preds

    return res


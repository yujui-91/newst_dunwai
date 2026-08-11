import numpy as np
import pandas as pd
from scipy import stats
import os
from tqdm import tqdm

def METRICS(tn, fp, fn, tp):
    """
    Calculate confusion matrix and various performance metrics.
    Args:
        tn (int): True Negatives
        fp (int): False Positives
        fn (int): False Negatives
        tp (int): True Positives
    Returns:
        cm_df (pd.DataFrame): Confusion matrix as a DataFrame.
        metric_df (pd.DataFrame): Performance metrics as a DataFrame.
    """
    tn = tn.astype(np.float32)
    fp = fp.astype(np.float32)
    fn = fn.astype(np.float32)
    tp = tp.astype(np.float32)

    cm_dict = {'predict\\actual':['Positive', 'Negative']
               ,'Positive':[tp, fn]
               ,'Negative':[fp, tn]}

    cm_df = pd.DataFrame(cm_dict)
    
    accuracy = round((tp + tn) / (tp + tn + fp + fn), 4) if (tp + tn + fp + fn) > 0 else 0  
    sensitivity = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0
    specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0
    ppv = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0
    npv = round(tn / (tn + fn), 4) if (tn + fn) > 0 else 0
    mcc = round((tp * tn - fp * fn) / np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)), 4) if (tp + fp) > 0 and (tp + fn) > 0 and (tn + fp) > 0 and (tn + fn) > 0 else 0

    metric_dict = {'metric':['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV', 'MCC'],
                   'Value':[accuracy, sensitivity, specificity, ppv, npv, mcc]}

    metric_df = pd.DataFrame(metric_dict)

    return cm_df, metric_df


def t_test(non_mace_avg, non_mace_std, non_mace_group_size, mace_avg, mace_std, mace_group_size): # std 樣本標準差 (N-1)
    t_statistic, p_value = stats.ttest_ind_from_stats(mean1=non_mace_avg, std1=non_mace_std, nobs1=non_mace_group_size, mean2=mace_avg, std2=mace_std, nobs2=mace_group_size)
    if p_value is not np.float32:
        p_value = np.float32(p_value)
    return t_statistic, p_value

def quartile(data, axis=0):
    Q1 = np.quantile(data, 0.25, axis=axis)
    Q3 = np.quantile(data, 0.75, axis=axis)
    iqr = Q3 - Q1
    return iqr


def major_voted_with_threshold(voted_array, threshold=0.5):

    counts = np.bincount(voted_array, minlength=2)
    total_counts = np.sum(counts)
    if counts[1] / total_counts >= threshold:
        major_voted = np.int32((1))
    else:
        major_voted = np.int32(0)
    return major_voted

def combine_cm(cm_sample_level):
    tp = cm_sample_level.iloc[0,1]
    fp = cm_sample_level.iloc[0,2]
    fn = cm_sample_level.iloc[1,1]
    tn = cm_sample_level.iloc[1,2]

    return tp, fp, fn, tn



def train_majority_vote(y_label, yhat_proba, set_name='train'):
    """
    Evaluate binary classification performance at a specific threshold.
    Args:
        y_true_label (pd.DataFrame): True/predict binary labels (0 or 1).
        y_pred_proba (pd.DataFrame): Predicted probabilities for the positive class.
        threshold (float): Threshold to convert probabilities to binary predictions.
    Returns:
        result_df (pd.DataFrame): DataFrame with research_id, true labels, and predicted labels.
        cm_df (pd.DataFrame): Confusion matrix as a DataFrame.
        metric_df (pd.DataFrame): Performance metrics as a DataFrame.
    """
    y_label = y_label.rename(columns={f'file_name': 'research_id'})
    yhat_proba = yhat_proba.rename(columns={f'file_name': 'research_id'})
    
    research_id = y_label['research_id'].to_numpy()
    y_true_label = y_label[f'y_{set_name}'].to_numpy()
    y_pred_proba = yhat_proba[f'yhat_{set_name}_proba'].to_numpy()

    unique_ids, id_indices, id_counts = np.unique(research_id, return_inverse=True, return_counts=True)

    y_true_label_subject = (np.bincount(id_indices, weights=y_true_label) / id_counts).astype(int)
    if len(np.unique(y_true_label_subject)) != 2:
        raise ValueError('Subject-level true labels must contain both classes 0 and 1 for meaningful evaluation.')

    proba_threshold_range = np.sort(np.unique(np.round(y_pred_proba*10000)))/10000 # Generate thresholds based on unique predicted probabilities

    best_proba_threshold = None
    best_label_threshold = None
    best_cm = (0, 0, 0, 0)
    best_MCC = -np.inf

    for ii, current_proba_threshold in enumerate(tqdm(proba_threshold_range)):
        # if ii > 2:
        #     break
        binary_preds = (y_pred_proba >= current_proba_threshold).astype(int)

        yhat_score_subject = np.bincount(id_indices, weights=binary_preds) / id_counts

        label_threshold_range = np.sort(np.unique(yhat_score_subject))

        for jj, current_label_threshold in enumerate(label_threshold_range):

            y_pred_final = (yhat_score_subject >= current_label_threshold).astype(int)

            tp = np.sum((y_true_label_subject == 1) & (y_pred_final == 1))
            tn = np.sum((y_true_label_subject == 0) & (y_pred_final == 0))
            fp = np.sum((y_true_label_subject == 0) & (y_pred_final == 1))
            fn = np.sum((y_true_label_subject == 1) & (y_pred_final == 0))
            MCC_value = round((tp * tn - fp * fn) / np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)), 4) if (tp + fp) > 0 and (tp + fn) > 0 and (tn + fp) > 0 and (tn + fn) > 0 else 0

            if MCC_value > best_MCC:
                best_MCC = MCC_value
                best_label_threshold = float(current_label_threshold)
                best_proba_threshold = float(current_proba_threshold)
                best_cm = (tn, fp, fn, tp)
        
    best_cm_df, best_metric_df = METRICS(best_cm[0], best_cm[1], best_cm[2], best_cm[3])



    return best_cm_df, best_metric_df, best_proba_threshold, best_label_threshold


def test_majority_vote(y_label, yhat_proba, set_name='test', best_proba_threshold=0.5, best_label_threshold=0.5):
    """
    Evaluate binary classification performance at a specific threshold.
    Args:
        y_true_label (pd.DataFrame): True/predict binary labels (0 or 1).
        y_pred_proba (pd.DataFrame): Predicted probabilities for the positive class.
        threshold (float): Threshold to convert probabilities to binary predictions.
    Returns:
        result_df (pd.DataFrame): DataFrame with research_id, true labels, and predicted labels.
        cm_df (pd.DataFrame): Confusion matrix as a DataFrame.
        metric_df (pd.DataFrame): Performance metrics as a DataFrame.
    """
    y_label = y_label.rename(columns={f'file_name': 'research_id'})
    yhat_proba = yhat_proba.rename(columns={f'file_name': 'research_id'})
    
    research_id = y_label['research_id'].to_numpy()
    y_true_label = y_label[f'y_{set_name}'].to_numpy()
    y_pred_proba = yhat_proba[f'yhat_{set_name}_proba'].to_numpy()

    unique_ids, id_indices, id_counts = np.unique(research_id, return_inverse=True, return_counts=True)

    y_true_label_subject = (np.bincount(id_indices, weights=y_true_label) / id_counts).astype(int)
    if len(np.unique(y_true_label_subject)) != 2:
        raise ValueError('Subject-level true labels must contain both classes 0 and 1 for meaningful evaluation.')

    binary_preds = (y_pred_proba >= best_proba_threshold).astype(int)

    yhat_score_subject = np.bincount(id_indices, weights=binary_preds) / id_counts

    y_pred_final = (yhat_score_subject >= best_label_threshold).astype(int)

    tp = np.sum((y_true_label_subject == 1) & (y_pred_final == 1))
    tn = np.sum((y_true_label_subject == 0) & (y_pred_final == 0))
    fp = np.sum((y_true_label_subject == 0) & (y_pred_final == 1))
    fn = np.sum((y_true_label_subject == 1) & (y_pred_final == 0))

    best_cm_df, best_metric_df = METRICS(tn, fp, fn, tp)

    return best_cm_df, best_metric_df
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

def evaluate_model(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict:
    '''
    Evaluates an inferred mask against a true mask.
    
    Args:
        pred_mask (np.ndarray): Predicted binary mask.
        true_mask (np.ndarray): Target binary mask.
        
    Returns:
        dict: A dictionary containing evaluation metrics.
    '''
    # Flatten arrays
    y_pred = pred_mask.flatten()
    y_true = true_mask.flatten()
    
    # Filter out NaNs if any exist
    valid_idx = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true = y_true[valid_idx]
    y_pred = y_pred[valid_idx]
    
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Intersection over Union (IoU)
    # TP / (TP + FP + FN)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    iou = tp / (tp + fp + fn + 1e-15)
    
    metrics = {
        'Accuracy': round(acc, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'F1-Score': round(f1, 4),
        'IoU': round(iou, 4)
    }
    
    return metrics

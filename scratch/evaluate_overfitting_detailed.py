import sys
import os
import numpy as np
import tensorflow as tf
import rasterio

# Add project src to path
sys.path.append(r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project')

from src.model.unet import iou_score
from src.model.train import create_training_patches

def evaluate_overfitting():
    image_path = r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project\data\processed\mosaics\flood_mosaic.tif'
    mask_path = r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project\data\processed\masks\flood_mask.tif'
    model_path = r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project\models\unet_flood.h5'

    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print("Data files missing.")
        return

    # Load 100 patches to have enough for train/val comparison
    print("Loading 100 patches...")
    X, y = create_training_patches(image_path, mask_path, max_patches=100)
    
    if X is None or len(X) < 50:
        print(f"Not enough patches found: {len(X) if X is not None else 0}")
        return

    # Replicate the split from train.py (80% train, 20% val)
    # If the model was trained on the first 50 patches, the first 40 were training and the next 10 were validation
    X_train_seen = X[:40]
    y_train_seen = y[:40]
    
    X_val_seen = X[40:50]
    y_val_seen = y[40:50]
    
    X_unseen = X[50:]
    y_unseen = y[50:]

    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path, custom_objects={'iou_score': iou_score})

    def get_metrics(X_set, y_set, name):
        results = model.evaluate(X_set, y_set, verbose=0)
        # model.metrics_names: ['loss', 'accuracy', 'iou_score']
        print(f"\nResults for {name}:")
        print(f"  Loss: {results[0]:.4f}")
        print(f"  Accuracy: {results[1]:.4f}")
        print(f"  IoU Score: {results[2]:.4f}")
        return results

    m_train = get_metrics(X_train_seen, y_train_seen, "Seen Training Patches (First 40)")
    m_val = get_metrics(X_val_seen, y_val_seen, "Seen Validation Patches (Next 10)")
    
    if len(X_unseen) > 0:
        m_unseen = get_metrics(X_unseen, y_unseen, f"Completely Unseen Patches ({len(X_unseen)})")
        
        iou_diff = m_train[2] - m_unseen[2]
        print(f"\nIoU Gap (Train - Unseen): {iou_diff:.4f}")
        
        if iou_diff > 0.15:
            print("ALERT: Significant performance gap detected. Model is likely OVERFITTING to the training patches.")
        elif iou_diff < 0.05:
            print("INFO: Model shows good generalization (low gap).")
        else:
            print("INFO: Moderate generalization gap.")
    else:
        print("\nNo unseen patches available for generalization check.")

if __name__ == "__main__":
    evaluate_overfitting()

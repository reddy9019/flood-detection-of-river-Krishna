import sys
import os
import tensorflow as tf

# Add project src to path
sys.path.append(r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project')

from src.model.unet import build_unet

model = build_unet()
model.summary()

total_params = model.count_params()
print(f"\nTOTAL PARAMETERS: {total_params:,}")

# Check if we can load the actual weights and see their range/standard deviation
try:
    model.load_weights(r'c:\Users\bthim\OneDrive\Desktop\intern\Major Project\Flood_Inundation_Mapping_and_Risk_Assessment_project\models\unet_flood.h5')
    print("Successfully loaded model weights.")
    
    # Check weight distributions for hints of overfitting (extreme values)
    import numpy as np
    weights = model.get_weights()
    means = [np.mean(w) for w in weights if len(w.shape) > 1]
    stds = [np.std(w) for w in weights if len(w.shape) > 1]
    print(f"Weight Mean Statistics: Average Mean={np.mean(means):.6f}, Max Mean={np.max(means):.6f}")
    print(f"Weight Std Statistics: Average Std={np.mean(stds):.6f}, Max Std={np.max(stds):.6f}")
except Exception as e:
    print(f"Could not load weights: {e}")

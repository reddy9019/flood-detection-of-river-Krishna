import os
import numpy as np
import rasterio
import tensorflow as tf
from .unet import build_unet, iou_score

def predict_flood_mask(model_path: str, image_path: str, output_path: str, patch_size: int = 256):
    '''
    Runs inference on a full image using a trained U-Net model by breaking it into patches,
    inferring on patches, and stitching them back together.
    
    Args:
        model_path (str): Path to saved H5 model.
        image_path (str): Input full scene raster path.
        output_path: Path to save the resulting U-Net predicted mask.
        patch_size: Square size of patches to predict.
    '''
    if not os.path.exists(model_path) or not os.path.exists(image_path):
        print(f"Warning: Model or input image not found for prediction.")
        return

    try:
        # Load model using custom objects
        model = tf.keras.models.load_model(model_path, custom_objects={'iou_score': iou_score})
        
        with rasterio.open(image_path) as src:
            image_data = src.read(1)
            
            # Pad image to be divisible by patch_size 
            # (or stride if using overlap, but we will use stride=patch_size for simplicity in stub)
            height, width = image_data.shape
            
            pad_h = (patch_size - height % patch_size) % patch_size
            pad_w = (patch_size - width % patch_size) % patch_size
            
            padded_image = np.pad(image_data, ((0, pad_h), (0, pad_w)), mode='reflect')
            
            # Normalize inputs using same dB clip/scale as train.py
            padded_image = np.nan_to_num(padded_image, nan=-30.0)
            padded_image = np.clip(padded_image, -30, 0)
            padded_image = (padded_image + 30) / 30.0
            
            mask = np.zeros_like(padded_image, dtype=np.float32)
            
            print(f"Predicting on {image_path} with patches...")
            # Naive no-overlap patching for simplicity (in a production system, use overlapping patches + weighted blending)
            for y in range(0, padded_image.shape[0], patch_size):
                for x in range(0, padded_image.shape[1], patch_size):
                    patch = padded_image[y:y+patch_size, x:x+patch_size]
                    patch = np.expand_dims(patch, axis=(0, -1)) # Add batch and channel dims
                    
                    pred_patch = model.predict(patch, verbose=0)
                    mask[y:y+patch_size, x:x+patch_size] = pred_patch[0, :, :, 0]
            
            # Crop back to original size
            mask = mask[:height, :width]
            
            # Apply threshold
            flood_mask = (mask > 0.5).astype(np.uint8)
            
            out_meta = src.meta.copy()
            out_meta.update({
                "dtype": "uint8",
                "count": 1
            })
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(flood_mask, 1)
                
        print(f"Successfully generated U-Net mask at {output_path}")

    except Exception as e:
        print(f"Error predicting flood mask: {e}")

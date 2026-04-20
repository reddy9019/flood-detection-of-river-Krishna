import os
import numpy as np
import rasterio
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from .unet import build_unet

def create_training_patches(image_path, mask_path, config, patch_size=256, stride=128):
    '''
    Load large rasters and slice them into patches.
    '''
    max_patches = config.get('max_patches', 500)
    if not os.path.exists(image_path) or not os.path.exists(mask_path):
        print("Warning: Training source files not found.")
        return None, None

    with rasterio.open(image_path) as img_src, rasterio.open(mask_path) as msk_src:
        image = img_src.read(1)
        mask = msk_src.read(1)
        
        # Cleanup NaNs or Inf
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Simple normalization: Clip and rescale to [0, 1]
        # SAR dB usually ranges from -30 to 0
        image = np.clip(image, -30, 0)
        image = (image + 30) / 30.0
        
        h, w = image.shape
        X_patches = []
        y_patches = []
        
        count = 0
        for y in range(0, h - patch_size, stride):
            for x in range(0, w - patch_size, stride):
                img_p = image[y:y+patch_size, x:x+patch_size]
                msk_p = mask[y:y+patch_size, x:x+patch_size]
                
                # Only keep patches with some flood presence to avoid class imbalance
                if np.sum(msk_p) > 10:
                    X_patches.append(img_p[..., np.newaxis])
                    y_patches.append(msk_p[..., np.newaxis])
                    count += 1
                
                if count >= max_patches:
                    break
            if count >= max_patches:
                break
                
        return np.array(X_patches), np.array(y_patches)

def train_model_on_real_data(image_path, mask_path, config):
    '''
    End-to-end wrapper to load patches and train.
    '''
    X, y = create_training_patches(image_path, mask_path, config)
    
    if X is None or len(X) == 0:
        print("Failed to generate training patches. Skipping training.")
        return None
        
    print(f"Generated {len(X)} training patches from real data.")
    return train_model(X, y, config)

def train_model(X_train, y_train, config):
    '''
    Trains the U-Net model using training data.
    '''
    input_shape = tuple(config.get('input_shape', [256, 256, 1]))
    batch_size = config.get('batch_size', 4) # Small batch for CPU safety
    epochs = config.get('epochs', 30) 
    learning_rate = config.get('learning_rate', 0.0001)
    
    # Validation split index based on train_split
    split_idx = int(len(X_train) * config.get('train_split', 0.8))
    
    X_t, X_v = X_train[:split_idx], X_train[split_idx:]
    y_t, y_v = y_train[:split_idx], y_train[split_idx:]

    model = build_unet(input_shape=input_shape, learning_rate=learning_rate)
    
    # Callbacks
    os.makedirs(os.path.dirname(config['model_weights']), exist_ok=True)
    checkpoint = ModelCheckpoint(config['model_weights'], monitor='val_loss', save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=3, verbose=1, restore_best_weights=True)

    # Combined generator which yields image and masks
    seed = 42
    image_datagen = ImageDataGenerator(horizontal_flip=True, vertical_flip=True)
    mask_datagen = ImageDataGenerator(horizontal_flip=True, vertical_flip=True)
    
    image_generator = image_datagen.flow(X_t, batch_size=batch_size, seed=seed)
    mask_generator = mask_datagen.flow(y_t, batch_size=batch_size, seed=seed)
    train_generator = zip(image_generator, mask_generator)

    steps_per_epoch = max(1, len(X_t) // batch_size)
    
    print(f"Starting U-Net model training for {epochs} epochs...")
    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=(X_v, y_v),
        callbacks=[checkpoint, early_stop]
    )

    print(f"Training completed. model saved to {config['model_weights']}")
    return history

import argparse
import yaml
import os
import sys

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def run_pipeline(demo_mode=False, skip_preprocess=False, skip_training=False):
    print("==============================================")
    print("Flooding Pipeline Runner")
    print(f"Demo Mode: {demo_mode}")
    print(f"Skip Preprocess: {skip_preprocess}")
    print(f"Skip Training: {skip_training}")
    print("==============================================\n")
    
    config = load_config()

    if demo_mode:
        print("Running in DEMO MODE. Generating synthetic data...")
        from src.dashboard.demo_data import load_or_create_demo_geojson
        # Generate both for dashboard completeness
        load_or_create_demo_geojson("July 2019 (Pre-flood)", "Normal Rainfall")
        load_or_create_demo_geojson("August 2019 (Flood)", "Heavy Rainfall")
        print("Demo data generated successfully.")
    else:
        # Step 0: Geocoding (Crucial fix for missing datasets)
        if not skip_preprocess:
            print("Step 0: Geocoding all raw SARS files...")
            from src.preprocessing.geocode_s1 import geocode_s1_files
            geocode_s1_files(config['paths']['raw_pre_flood'])
            geocode_s1_files(config['paths']['raw_flood'])

        # Define scenarios to process
        scenarios = [
            {'name': 'july', 'raw_path': config['paths']['raw_pre_flood'], 'out_geojson': config['paths']['flood_geojson_july']},
            {'name': 'august', 'raw_path': config['paths']['raw_flood'], 'out_geojson': config['paths']['flood_geojson_august']}
        ]

        for scn in scenarios:
            print(f"\n>>>> PROCESSING SCENARIO: {scn['name'].upper()} <<<<")
            
            if not skip_preprocess:
                print(f"Step 1 & 2: Preprocessing - Mosaics for {scn['name']}")
                from src.preprocessing.mosaic import create_mosaic
                mosaic_path = config['paths']['pre_mosaic'] if scn['name'] == 'july' else config['paths']['flood_mosaic']
                create_mosaic(scn['raw_path'], mosaic_path)
            
            # For simplicity in this logic, we use the flood_mosaic as the 'current' target
            current_mosaic = config['paths']['pre_mosaic'] if scn['name'] == 'july' else config['paths']['flood_mosaic']
            
            print("Step 6: Feature Extraction - Backscatter Difference")
            from src.features.backscatter import compute_backscatter_difference, threshold_flood_mask
            # We compare the current mosaic against the PRE_mosaic (even if current is pre-mosaic itself, just for consistency)
            diff_tif = f"data/processed/features/backscatter_diff_{scn['name']}.tif"
            compute_backscatter_difference(
                config['paths']['pre_mosaic'], 
                current_mosaic, 
                diff_tif
            )
            
            print("Step 7: Classical Flood Detection")
            mask_tif = f"data/processed/masks/flood_mask_{scn['name']}.tif"
            threshold_flood_mask(diff_tif, mask_tif)
            
            final_mask_tif = mask_tif
            
            # Step 8: Model Loading/Training (Only if not skip)
            # Typically you only train on the heaviest flood data, but can use mask as labels
            if not skip_training and scn['name'] == 'august':
                print("Training U-Net model on August data...")
                from src.model.train import train_model_on_real_data
                model_config = config['model'].copy()
                model_config['model_weights'] = config['paths']['model_weights']
                train_model_on_real_data(current_mosaic, mask_tif, model_config)
                
                print("Predicting flood mask with trained U-Net...")
                from src.model.predict import predict_flood_mask
                unet_mask_tif = f"data/processed/masks/unet_flood_mask_{scn['name']}.tif"
                predict_flood_mask(model_config['model_weights'], current_mosaic, unet_mask_tif)
                if os.path.exists(unet_mask_tif):
                    final_mask_tif = unet_mask_tif
            
            print("Step 9: Prediction & GIS Integration")
            from src.gis.overlay import overlay_with_dem
            from src.gis.vectorize import raster_to_vector
            
            risk_tif = f"data/processed/masks/risk_zones_{scn['name']}.tif"
            overlay_with_dem(final_mask_tif, config['paths']['dem'], risk_tif)
            raster_to_vector(risk_tif, scn['out_geojson'])

            print(f"Step 12: Compute Statistics for {scn['name']}")
            from src.gis.statistics import compute_flood_statistics
            stats = compute_flood_statistics(scn['out_geojson'], config['paths']['dem'])
            print(f"Statistics for {scn['name']}:", stats)

    print("\nPipeline complete. Run: streamlit run src/dashboard/app.py")

    print("\nPipeline complete. Run: streamlit run src/dashboard/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-mode", action="store_true", help="Uses pre-generated synthetic data — for offline demo")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip mosaic generation")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    args = parser.parse_args()

    run_pipeline(demo_mode=args.demo_mode, 
                 skip_preprocess=args.skip_preprocess, 
                 skip_training=args.skip_training)

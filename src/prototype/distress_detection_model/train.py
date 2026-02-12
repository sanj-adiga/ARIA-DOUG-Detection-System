import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch
import cv2
import numpy as np
from tqdm import tqdm
import kagglehub
import shutil



def download_visdrone_dataset():
    """
    Downloads the VisDrone dataset from Kaggle using kagglehub.
    Returns the local path to the dataset.
    """
    print("Downloading VisDrone dataset from Kaggle...")
    cache_path = kagglehub.dataset_download("banuprasadb/visdrone-dataset")
    print("Dataset downloaded at:", cache_path)

    local_path = Path("raw/VisDrone")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Copy dataset from cache to your local project folder
    if local_path.exists():
        print("Existing folder found. Removing old data...")
        shutil.rmtree(local_path)
    
    print(f"Copying dataset to project directory: {local_path}")
    shutil.copytree(cache_path, local_path)
    
    print("Dataset successfully copied to:", local_path)
    return local_path


# ==========================================
# PART 1: DATASET FILTERING
# ==========================================

RAW_DATA_DIR = "data/raw/VisDrone/VisDrone_Dataset"
OUTPUT_DIR = "data/processed"
DATA_SPLITS = ["train", "val"]  # skip test-dev
PERSON_CLASS = 0  # only keep person

for split in DATA_SPLITS:
    images_dir = os.path.join(RAW_DATA_DIR, f"VisDrone2019-DET-{split}", "images")
    labels_dir = os.path.join(RAW_DATA_DIR, f"VisDrone2019-DET-{split}", "labels")

    output_images_dir = os.path.join(OUTPUT_DIR, split, "images")
    output_labels_dir = os.path.join(OUTPUT_DIR, split, "labels")
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)

    label_files = [f for f in os.listdir(labels_dir) if f.endswith(".txt")]

    for label_file in label_files:
        src_label_path = os.path.join(labels_dir, label_file)
        dst_label_path = os.path.join(output_labels_dir, label_file)

        # Read label lines
        with open(src_label_path, "r") as f:
            lines = f.readlines()

        # Filter only person class
        person_lines = [line for line in lines if line.strip().split()[0] == str(PERSON_CLASS)]

        if len(person_lines) == 0:
            # skip images with no person
            continue

        # Save filtered label
        with open(dst_label_path, "w") as f:
            f.writelines(person_lines)

        # Copy corresponding image
        img_file = label_file.replace(".txt", ".jpg")
        src_img_path = os.path.join(images_dir, img_file)
        dst_img_path = os.path.join(output_images_dir, img_file)
        shutil.copy2(src_img_path, dst_img_path)

# ==========================================
# PART 2: TRAINING
# ==========================================


# Load a YOLOv8-nano pre-trained model
model = YOLO("yolov8n.pt")  # nano version for fast training and edge deployment

# Train
model.train(
    data="data/processed/data.yaml",  # path to your data.yaml
    epochs=100,                        # adjust based on dataset size
    imgsz=640,                         # input image size
    batch=16,                          # reduce if GPU memory is limited
    name="yolov8_visdrone_person",     # folder name for saved weights
    project="runs/train"               # where to store results
)



def train_model(data_yaml='data/processed/data.yaml', epochs=20, batch_size=16, img_size=640):
    """
    Train YOLOv8-Nano on VisDrone dataset
    Simple and straightforward
    """
    print("\n Starting training...")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Image size: {img_size}")
    print(f"   Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    model = YOLO("yolov8n.pt") # YOLO version


    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=0 if torch.cuda.is_available() else 'cpu',
        
        # Basic augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.5,
        
        # Save settings
        project='models',
        name='yolov8n_visdrone',
        exist_ok=True,
        
        # Other
        patience=50,
        save_period=10,
        verbose=True
    )
    
    print("\n Training complete!")
    print(f" Model saved to: models/yolov8n_visdrone/weights/tree.pt")
    
    return results


# ==========================================
# PART 3: VALIDATION
# ==========================================

def validate_model(model_path='models/yolov8n_visdrone/weights/best.pt'):
    """
    Validate trained model and show metrics
    """
    print("\n Validating model...")
    
    model = YOLO(model_path)
    metrics = model.val()
    
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    print(f"mAP@0.5:      {metrics.box.map50:.4f} ({metrics.box.map50*100:.1f}%)")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f} ({metrics.box.map*100:.1f}%)")
    print(f"Precision:    {metrics.box.mp:.4f} ({metrics.box.mp*100:.1f}%)")
    print(f"Recall:       {metrics.box.mr:.4f} ({metrics.box.mr*100:.1f}%)")
    print("="*50)
    
    # Reality check
    if metrics.box.map50 > 0.4:
        print(" Good results for aerial person detection!")
    else:
        print(" Lower than expected. This can happen with:")
        print("   - Small training set")
        print("   - Need more epochs")
        print("   - Challenging aerial angles")
    
    return metrics


# ==========================================
# PART 4: TEST INFERENCE
# ==========================================

def test_inference(model_path='models/yolov8n_visdrone/weights/best.pt', 
                   test_images='data/processed/val/images'):
    """
    Test inference on sample images
    """
    print("\nTesting inference on sample images...")
    
    model = YOLO(model_path)
    test_dir = Path(test_images)
    
    # Get 5 random images
    images = list(test_dir.glob('*.jpg'))[:5]
    
    if not images:
        print("No test images found!")
        return
    
    results = model.predict(
        source=images,
        save=True,
        conf=0.25,
        project='predictions',
        name='test',
        exist_ok=True
    )
    
    print(f"Predictions saved to: predictions/test/")
    print("   Check the images to see how well the model works!")


# ==========================================
# PART 5: MAIN FUNCTION                     
# ==========================================

def main():
    """
    Main function - Choose what you want to do
    """
    print("\n" + "="*60)
    print("DOUG's DRONE TRAINING SCRIPT")
    print("="*60)
    
    print("\nWhat do you want to do?")
    print("0. Download VisDrone dataset from Kaggle")
    print("1. Convert VisDrone dataset to YOLO format")
    print("2. Train model (full training - 200 epochs)")
    print("3. Train model (quick test - 10 epochs)")
    print("4. Validate existing model")
    print("5. Test inference on sample images")
    print("6. Do everything (convert + train + validate)")
    
    choice = input("\nEnter choice (1-6): ").strip()
    
    if choice == '0':
        print("\nOption 0 selected: Downloading VisDrone dataset...")
        visdrone_path = download_visdrone_dataset()
        print(f"\nDataset downloaded successfully to: {visdrone_path}")
        print("You can now run Option 1 to convert it to YOLO format.")
        
    elif choice == '1':
        # visdrone_path = input("Enter VisDrone dataset path (default: data/raw/VisDrone/VisDrone_Dataset): ").strip()
        # if not visdrone_path:
        #     visdrone_path = 'data/raw/VisDrone/VisDrone_Dataset/'
        # convert_visdrone_to_yolo(visdrone_path, 'data/processed')
        visdrone_to_yolo()
    
    elif choice == '2':
        train_model(data_yaml='data/processed/data.yaml', epochs=200)
        validate_model()
    
    elif choice == '3':
        print("\n⚡ Quick training mode (10 epochs for testing)")
        train_model(epochs=10, batch_size=8)
        validate_model()
    
    elif choice == '4':
        model_path = input("Enter model path (or press Enter for default): ").strip()
        if not model_path:
            model_path = 'models/yolov8n_visdrone/weights/best.pt'
        validate_model(model_path)
    
    elif choice == '5':
        test_inference()
    
    elif choice == '6':
        # Full pipeline
        print("\n Running complete pipeline...")
        
        # Step 1: Convert dataset
        visdrone_path = input("\nEnter VisDrone path (default: data/raw/VisDrone): ").strip()
        if not visdrone_path:
            visdrone_path = 'raw/VisDrone'
        
        if not Path(visdrone_path).exists():
            print(f"Path not found: {visdrone_path}")
            print("Download from: https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset")
            return
        
        # convert_visdrone_to_yolo(visdrone_path, 'data/processed')
        
        # Step 2: Train
        print("\n" + "="*60)
        train_full = input("Train full 200 epochs? (y/n, default=y): ").strip().lower()
        if train_full != 'n':
            train_model(epochs=200)
        else:
            train_model(epochs=10)
        
        # Step 3: Validate
        validate_model()
        
        # Step 4: Test
        test_inference()
        
        print("\n" + "="*60)
        print(" ALL DONE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Check validation metrics above")
        print("2. Look at predictions/test/ folder")
        print("3. Run export.py to convert to TFLite")
        print("4. Deploy to Raspberry Pi!")
    
    else:
        print("Invalid choice")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def quick_setup_check():
    """Quick check to see if everything is ready"""
    print("\n Checking setup...")
    
    issues = []
    
    # Check PyTorch
    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("No GPU detected (training will be slow)")
    except ImportError:
        issues.append("PyTorch not installed")
    
    # Check Ultralytics
    try:
        from ultralytics import YOLO
        print("Ultralytics YOLO")
    except ImportError:
        issues.append("Ultralytics not installed")
    
    # Check dataset
    if Path('data/processed/data.yaml').exists():
        print("Dataset converted")
    else:
        if Path('data/raw/VisDrone').exists():
            print("Dataset found but not converted yet")
            print("   Run option 1 to convert")
        else:
            print("VisDrone dataset not found")
            issues.append("Download dataset from Kaggle")
    
    if issues:
        print("\n Issues found:")
        for issue in issues:
            print(f"   - {issue}")
        print("\nFix these before training!")
        return False
    
    print("\n All clear: everything looks good!")
    return True


# ==========================================
# RUN THE SCRIPT
# ==========================================

if __name__ == "__main__":
    # Quick setup check first
    # download_visdrone_dataset()
    if not quick_setup_check():
        print("\nRun: pip install -r requirements.txt")
        exit(1)
    
    # Run main menu
    main()
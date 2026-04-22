import argparse
import torch
from ultralytics import YOLO
import sys

def train_model(epochs=600, batch=32, imgsz=640, device=None):
    # Detect device
    if device is None:
        if torch.cuda.is_available():
            device = 0  # GPU
            print("🚀 GPU detected! Using GPU for training.")
        else:
            device = 'cpu'
            print("💻 GPU not found. Using CPU for training.")
    else:
        print(f"⚙️ Using specified device: {device}")

    try:
        # Load a model
        model = YOLO("yolov8n.pt")

        # Train the model
        model.train(
            data="data.yaml",
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            cache=True, # Speed up training by caching images in RAM
            workers=16 if device != 'cpu' else 0,
            amp=True    # Ensure Automatic Mixed Precision is used (default is True)
        )
        print("✅ Training completed successfully!")
    except Exception as e:
        print(f"❌ Error during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Training Script with CPU/GPU support")
    parser.add_argument("--epochs", type=int, default=600, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--device", type=str, default=None, help="Device to use: 'cpu', '0', '1', etc. (default: auto-detect)")

    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device
    )

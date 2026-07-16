import os
import json
import shutil
from pathlib import Path

import torch
import numpy as np

# Giả định chúng ta chạy script này trong thư mục Drowsy
from train_npz_model import BiLSTMClassifier

def main():
    model_dir = Path("result/outputs_npz_handcrafted_seq60")
    android_assets_dir = Path("../DrowsyApp/app/src/main/assets")
    android_assets_dir.mkdir(parents=True, exist_ok=True)

    print("1. Exporting PyTorch model to ONNX...")
    model = BiLSTMClassifier(
        input_size=7,
        hidden_size=32,
        num_layers=1,
        dropout=0.3,
        num_classes=2,
    )
    state_dict = torch.load(model_dir / "best_model.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    onnx_path = android_assets_dir / "drowsy_model.onnx"
    dummy_input = torch.randn(1, 60, 7)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=13,
    )
    print(f"   Saved {onnx_path}")

    print("2. Extracting scaler stats to JSON...")
    scaler = np.load(model_dir / "scaler_stats.npz")
    mean = scaler["mean"].astype(float).tolist()
    std = scaler["std"].astype(float).tolist()

    with open(android_assets_dir / "scaler_mean.json", "w") as f:
        json.dump(mean, f)
    with open(android_assets_dir / "scaler_std.json", "w") as f:
        json.dump(std, f)
    print("   Saved scaler_mean.json and scaler_std.json")

    print("3. Copying MediaPipe face_landmarker.task...")
    landmarker_src = Path("face_landmarker.task")
    if landmarker_src.exists():
        shutil.copy(landmarker_src, android_assets_dir / "face_landmarker.task")
        print("   Copied face_landmarker.task")
    else:
        print("   Warning: face_landmarker.task not found in current dir!")

    print("Done! All assets are ready for Android.")

if __name__ == "__main__":
    main()

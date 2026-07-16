# Drowsiness Training Pipeline

Train a sequence model from 3-second driver video clips using MediaPipe Face Mesh features.

## Expected dataset structure

```text
DATASET_ROOT/
  1/
    0_clips/
      alert/
        clip_001.mp4
      drowsy/
        clip_003.mp4
      low_vigilance/
        clip_002.mp4
  2/
    0_clips/
      alert/
      drowsy/
      low_vigilance/
```

The script recursively scans subject folders and builds labels automatically from class folder names, for example:

- `alert`
- `drowsy`
- `low_vigilance`

The numeric mapping is saved to `label_map.json`.

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train_sequence_model.py ^
  --data-root "D:\path\to\Dataset_Main_Capstone" ^
  --output-dir "D:\Drowsy\outputs" ^
  --target-fps 30 ^
  --sequence-length 90 ^
  --epochs 30 ^
  --batch-size 16
```

Recommended defaults for your 3-second clips:

- `target-fps=30`
- `sequence-length=90`

## Outputs

The script saves:

- `best_model.pt`: trained weights
- `scaler_stats.npz`: feature normalization stats
- `metrics.json`: validation and test metrics
- `label_map.json`: class mapping

## Notes

- Split is done by subject, not by clip, to reduce identity leakage.
- Clips with failed landmark detection are skipped.
- If your videos use another extension, the script already supports common formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`.

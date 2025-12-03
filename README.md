# Colonoscopy Loop Detection - YOLO Segmentation Model

This repository contains the validation results and reproduction scripts for a YOLO11 segmentation model trained to detect and segment colonoscopy loop formations.

## Results

### Per-Class Performance

| ID | Class Name | Train | Val | Total | mAP50 (Segmentation) | mAP50-95 (Segmentation) | mAP50 (bbox) | mAP50-95 (bbox) |
|----|------------|------:|----:|------:|---------------------:|------------------------:|-------------:|----------------:|
| 0 | Alpha loop (Left Lateral) | 5,340 | 218 | 5,558 | 0.961 | 0.814 | 0.961 | 0.958 |
| 1 | Alpha loop (Supine) | 32 | 18 | 50 | 0.995 | 0.789 | 0.995 | 0.9 |
| 2 | N-loop (Left Lateral) | 5,598 | 2,237 | 7,835 | 0.989 | 0.71 | 0.989 | 0.989 |
| 3 | N-loop (Supine) | 558 | 267 | 825 | 0.993 | 0.691 | 0.993 | 0.992 |
| 4 | Reverse alpha (Left Lateral) | 4,044 | 979 | 5,023 | 0.995 | 0.794 | 0.995 | 0.989 |
| 5 | Reverse alpha (Right Lateral) | 33 | 18 | 51 | 0.995 | 0.776 | 0.995 | 0.995 |
| 6 | Reverse alpha (Supine) | 648 | 51 | 699 | 0.953 | 0.767 | 0.953 | 0.953 |
| 7 | Spiral coiling (Left Lateral) | 413 | 35 | 448 | 0.99 | 0.783 | 0.99 | 0.99 |
| 8 | Spiral coiling (Supine) | 759 | 426 | 1,185 | 0.995 | 0.656 | 0.995 | 0.995 |
| 9 | Buckling at Sigmoid (Left lateral) | 422 | 11 | 433 | 0.995 | 0.944 | 0.995 | 0.995 |
| 10 | Gamma Loop (Left lateral) | 1,012 | 27 | 1,039 | 0.995 | 0.871 | 0.995 | 0.995 |
| 11 | Gamma Loop (Supine) | 405 | 21 | 426 | 0.995 | 0.892 | 0.995 | 0.995 |
| 12 | M-Shape Loop (Left lateral) | 517 | 46 | 563 | 0.989 | 0.804 | 0.989 | 0.989 |
| 13 | M-Shape Loop (Supine) | 43 | 10 | 53 | 0.995 | 0.837 | 0.995 | 0.995 |
| | ANNOTATIONS TOTAL | 19,824 | 4,364 | 24,188 | | | | |
| | Background | 2,680 | 1,504 | 4,184 | | | | |
| | Total Images | 22,508 | 5,868 | 28,376 | | | | |
| | Split Percentage | 79.30% | 20.70% | | | | | |
| | **OVERALL** | | 5,868 | | **0.9882** | **0.7949** | **0.988** | **0.981** |


### Overall Model Performance

| Metric | Segmentation | Bounding Box (bbox) |
|--------|-------------:|--------------------:|
| mAP50 | 0.9882 | 0.9882 |
| mAP50-95 | 0.7949 | 0.9807 |
| Precision | 0.9523 | 0.9523 |
| Recall | 0.9695 | 0.9695 |

---

## Reproducing Results

### Prerequisites

1. **Python 3.8+**
2. **Required packages:**
   ```bash
   pip install ultralytics pandas pyyaml openpyxl
   ```

### Obtaining the Dataset and Model

The dataset images and trained model weights are not included in this repository due to size and privacy constraints.

**To obtain access:**
- Contact the research team through appropriate institutional channels
- Request access to:
  - `data.yaml` (dataset configuration file)
  - `images/` directory (training and validation images)
  - `labels/` directory (YOLO format segmentation annotations)
  - `best.pt` (trained model weights)

### Directory Structure

Once you have the data, ensure the following structure:

```
yolo_segmentation_dataset/
├── data.yaml
├── generate_results.py
├── best.pt          # Trained model (request access)
├── images/
│   ├── train/       # Training images (request access)
│   └── val/         # Validation images (request access)
├── labels/
│   ├── train/       # Training labels
│   └── val/         # Validation labels
└── README.md
```

### Running the Reproduction Script

Once you have all required files:

```bash
python generate_results.py --model best_combined.pt --data data.yaml --output loop_detection_results.xlsx
```

**Arguments:**
- `--model`: Path to the trained YOLO model (.pt file)
- `--data`: Path to data.yaml configuration file (default: `data.yaml`)
- `--output`: Output Excel file path (default: `loop_detection_results.xlsx`)

### Expected Output

The script will:
1. Count dataset statistics (images, annotations per class)
2. Run model validation on the validation set
3. Generate an Excel file with:
   - Per-class annotation counts (Train/Val/Total)
   - Per-class mAP50 and mAP50-95 for both Mask and Box
   - Overall metrics summary
   - Image count statistics

---

## Classes

The model detects 14 types of colonoscopy loop formations:

| ID | Class Name | Description |
|----|------------|-------------|
| 0 | Alpha loop (Left Lateral) | Alpha loop in left lateral position |
| 1 | Alpha loop (Supine) | Alpha loop in supine position |
| 2 | N-loop (Left Lateral) | N-loop in left lateral position |
| 3 | N-loop (Supine) | N-loop in supine position |
| 4 | Reverse alpha (Left Lateral) | Reverse alpha in left lateral position |
| 5 | Reverse alpha (Right Lateral) | Reverse alpha in right lateral position |
| 6 | Reverse alpha (Supine) | Reverse alpha in supine position |
| 7 | Spiral coiling (Left Lateral) | Spiral coiling in left lateral position |
| 8 | Spiral coiling (Supine) | Spiral coiling in supine position |
| 9 | Buckling at Sigmoid (Left lateral) | Sigmoid buckling in left lateral position |
| 10 | Gamma Loop (Left lateral) | Gamma loop in left lateral position |
| 11 | Gamma Loop (Supine) | Gamma loop in supine position |
| 12 | M-Shape Loop (Left lateral) | M-shape loop in left lateral position |
| 13 | M-Shape Loop (Supine) | M-shape loop in supine position |

---

## License

Please contact the research team for licensing information.


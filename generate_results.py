#!/usr/bin/env python3
"""
Loop Detection Results Generator

Reproduces the complete validation results table for the YOLO segmentation model.
Generates an Excel file with dataset statistics and model performance metrics.

Usage:
    python generate_results.py --model path/to/model.pt --output results.xlsx
"""

import argparse
from pathlib import Path
from collections import defaultdict
import yaml
import pandas as pd
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Generate loop detection results table")
    parser.add_argument("--model", type=str, required=True, help="Path to trained YOLO model (.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--output", type=str, default="loop_detection_results.xlsx", help="Output Excel file")
    return parser.parse_args()


def count_dataset_statistics(data_yaml_path: Path) -> dict:
    """Count images and annotations per class for each split."""
    with open(data_yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    
    class_names = config["names"]
    num_classes = config["nc"]
    base_path = data_yaml_path.parent
    
    # Define splits and their folder mappings
    splits = {
        "train": "train",
        "val": "val_combined"
    }
    
    stats = {
        "class_names": class_names,
        "num_classes": num_classes,
        "splits": {}
    }
    
    for split_name, folder_name in splits.items():
        images_dir = base_path / "images" / folder_name
        labels_dir = base_path / "labels" / folder_name
        
        split_stats = {
            "total_images": 0,
            "images_with_labels": 0,
            "background_images": 0,
            "annotations_per_class": defaultdict(int)
        }
        
        # Count total images
        if images_dir.exists():
            image_files = [f for f in images_dir.iterdir() if f.is_file() and not f.name.startswith('.')]
            split_stats["total_images"] = len(image_files)
        
        # Count annotations per class
        if labels_dir.exists():
            label_files = list(labels_dir.glob("*.txt"))
            for label_path in label_files:
                with open(label_path, 'r') as f:
                    content = f.read().strip()
                    if content:
                        split_stats["images_with_labels"] += 1
                        for line in content.split('\n'):
                            parts = line.strip().split()
                            if parts:
                                class_id = int(parts[0])
                                split_stats["annotations_per_class"][class_id] += 1
                    else:
                        split_stats["background_images"] += 1
            
            # Images without label files are also backgrounds
            split_stats["background_images"] += split_stats["total_images"] - len(label_files)
        
        stats["splits"][split_name] = split_stats
    
    return stats


def run_validation(model_path: str, data_yaml_path: str) -> dict:
    """Run YOLO validation and extract metrics."""
    model = YOLO(model_path)
    results = model.val(data=data_yaml_path, split='val', verbose=False)
    
    metrics = {
        "box": {
            "map50": results.box.map50,
            "map50_95": results.box.map,
            "precision": results.box.mp,
            "recall": results.box.mr,
            "ap50_per_class": results.box.ap50.tolist(),
            "ap50_95_per_class": results.box.ap.tolist()
        },
        "mask": {
            "map50": results.seg.map50,
            "map50_95": results.seg.map,
            "precision": results.seg.mp,
            "recall": results.seg.mr,
            "ap50_per_class": results.seg.ap50.tolist(),
            "ap50_95_per_class": results.seg.ap.tolist()
        }
    }
    
    return metrics


def create_excel_report(stats: dict, metrics: dict, output_path: str):
    """Create Excel report with all statistics and metrics."""
    class_names = stats["class_names"]
    num_classes = stats["num_classes"]
    train_stats = stats["splits"]["train"]
    val_stats = stats["splits"]["val"]
    
    # Column names matching the required format
    cols = ["ID", "Class Name", "Train", "Val", "Total", 
            "mAP50 (Segmentation)", "mAP50-95 (Segmentation)", 
            "mAP50 (bbox)", "mAP50-95 (bbox)"]
    
    rows = []
    
    # Per-class rows
    for i in range(num_classes):
        train_ann = train_stats["annotations_per_class"].get(i, 0)
        val_ann = val_stats["annotations_per_class"].get(i, 0)
        total_ann = train_ann + val_ann
        
        row = {
            "ID": i,
            "Class Name": class_names[i],
            "Train": train_ann,
            "Val": val_ann,
            "Total": total_ann,
            "mAP50 (Segmentation)": round(metrics["mask"]["ap50_per_class"][i], 3),
            "mAP50-95 (Segmentation)": round(metrics["mask"]["ap50_95_per_class"][i], 3),
            "mAP50 (bbox)": round(metrics["box"]["ap50_per_class"][i], 3),
            "mAP50-95 (bbox)": round(metrics["box"]["ap50_95_per_class"][i], 3)
        }
        rows.append(row)
    
    # ANNOTATIONS TOTAL row
    train_total_ann = sum(train_stats["annotations_per_class"].values())
    val_total_ann = sum(val_stats["annotations_per_class"].values())
    rows.append({
        "ID": "",
        "Class Name": "ANNOTATIONS TOTAL",
        "Train": train_total_ann,
        "Val": val_total_ann,
        "Total": train_total_ann + val_total_ann,
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Background row
    rows.append({
        "ID": "",
        "Class Name": "Background",
        "Train": train_stats["background_images"],
        "Val": val_stats["background_images"],
        "Total": train_stats["background_images"] + val_stats["background_images"],
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Total Images row
    rows.append({
        "ID": "",
        "Class Name": "Total Images",
        "Train": train_stats["total_images"],
        "Val": val_stats["total_images"],
        "Total": train_stats["total_images"] + val_stats["total_images"],
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Split Percentage row
    total_images = train_stats["total_images"] + val_stats["total_images"]
    train_pct = f"{train_stats['total_images'] / total_images * 100:.2f}%" if total_images > 0 else ""
    val_pct = f"{val_stats['total_images'] / total_images * 100:.2f}%" if total_images > 0 else ""
    rows.append({
        "ID": "",
        "Class Name": "Split Percentage",
        "Train": train_pct,
        "Val": val_pct,
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # OVERALL row
    rows.append({
        "ID": "",
        "Class Name": "OVERALL",
        "Train": "",
        "Val": val_stats["total_images"],
        "Total": "",
        "mAP50 (Segmentation)": round(metrics["mask"]["map50"], 4),
        "mAP50-95 (Segmentation)": round(metrics["mask"]["map50_95"], 4),
        "mAP50 (bbox)": round(metrics["box"]["map50"], 3),
        "mAP50-95 (bbox)": round(metrics["box"]["map50_95"], 3)
    })
    
    # Empty row
    rows.append({k: "" for k in cols})
    
    # Overall Model Performance header
    rows.append({
        "ID": "Overall Model Performance",
        "Class Name": "",
        "Train": "",
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Metric header row
    rows.append({
        "ID": "Metric",
        "Class Name": "Segmentation",
        "Train": "Bounding Box (bbox)",
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # mAP50 row
    rows.append({
        "ID": "mAP50",
        "Class Name": round(metrics["mask"]["map50"], 4),
        "Train": round(metrics["box"]["map50"], 4),
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # mAP50-95 row
    rows.append({
        "ID": "mAP50-95",
        "Class Name": round(metrics["mask"]["map50_95"], 4),
        "Train": round(metrics["box"]["map50_95"], 4),
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Precision row
    rows.append({
        "ID": "Precision",
        "Class Name": round(metrics["mask"]["precision"], 4),
        "Train": round(metrics["box"]["precision"], 4),
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Recall row
    rows.append({
        "ID": "Recall",
        "Class Name": round(metrics["mask"]["recall"], 4),
        "Train": round(metrics["box"]["recall"], 4),
        "Val": "",
        "Total": "",
        "mAP50 (Segmentation)": "",
        "mAP50-95 (Segmentation)": "",
        "mAP50 (bbox)": "",
        "mAP50-95 (bbox)": ""
    })
    
    # Create DataFrame and save
    df = pd.DataFrame(rows, columns=cols)
    df.to_excel(output_path, index=False, sheet_name="Results")
    
    print(f"\nResults saved to: {output_path}")


def main():
    args = parse_args()
    
    model_path = Path(args.model)
    data_yaml_path = Path(args.data)
    output_path = args.output
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Data config not found: {data_yaml_path}")
    
    print("=" * 60)
    print("Loop Detection Results Generator")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Data config: {data_yaml_path}")
    print(f"Output: {output_path}")
    
    print("\n[1/3] Counting dataset statistics...")
    stats = count_dataset_statistics(data_yaml_path)
    
    print("[2/3] Running model validation...")
    metrics = run_validation(str(model_path), str(data_yaml_path))
    
    print("[3/3] Generating Excel report...")
    create_excel_report(stats, metrics, output_path)
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()


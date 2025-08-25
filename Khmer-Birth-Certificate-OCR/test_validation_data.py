#!/usr/bin/env python3
"""
Test script to verify validation data loading works correctly
"""

from pathlib import Path
import os

def main():
    print("=== Validation Data Loading Test ===")
    
    # Simulate the same environment setup
    current_dir = Path.cwd()
    print(f"Current directory: {current_dir}")
    
    # Find project root (same logic as cloud_evaluate_models.py)
    project_root = current_dir
    temp_root = current_dir
    max_attempts = 10
    attempts = 0
    
    while temp_root.parent != temp_root and attempts < max_attempts:
        attempts += 1
        has_paddleocr = (temp_root / "PaddleOCR").exists()
        has_birth_cert = (temp_root / "PaddleOCR" / "Birth_Certificate").exists()
        
        if has_paddleocr and has_birth_cert:
            project_root = temp_root
            break
        temp_root = temp_root.parent
    
    os.chdir(project_root)
    print(f"Project root: {project_root}")
    
    # Test validation data paths
    classifier_dir = project_root / "PaddleOCR" / "models" / "classifier_model"
    print(f"Classifier dir exists: {classifier_dir.exists()}")
    
    val_data_paths = [
        project_root / "PaddleOCR" / "data" / "classifier_data",
        Path("PaddleOCR/data/classifier_data"),  # Relative path
        classifier_dir.parent.parent / "data" / "classifier_data"  # Relative to models
    ]
    
    print("\nChecking validation data paths:")
    val_data_dir = None
    val_list_file = None
    
    for data_dir in val_data_paths:
        potential_file = data_dir / "val_list.txt"
        print(f"  {data_dir}: {'✅ EXISTS' if data_dir.exists() else '❌ MISSING'}")
        print(f"    val_list.txt: {'✅ EXISTS' if potential_file.exists() else '❌ MISSING'}")
        
        if potential_file.exists():
            val_data_dir = data_dir
            val_list_file = potential_file
            print(f"✅ Found validation data at: {val_list_file}")
            break
    
    if val_list_file:
        # Test loading the data
        print(f"\nTesting data loading from: {val_list_file}")
        test_images = []
        true_labels = []
        
        try:
            with open(val_list_file, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 2:
                            img_path = parts[0]
                            label = int(parts[1])
                            
                            full_path = val_data_dir / img_path
                            print(f"  Line {line_num}: {img_path} -> {full_path} (exists: {full_path.exists()})")
                            
                            if full_path.exists():
                                test_images.append(str(full_path))
                                true_labels.append(label)
                        else:
                            print(f"  Line {line_num}: Invalid format: {line}")
                    
                    if line_num >= 5:  # Just show first 5 lines
                        break
            
            print(f"\n✅ Successfully loaded {len(test_images)} validation samples")
            if test_images:
                print(f"Sample paths:")
                for i, img in enumerate(test_images[:3]):
                    print(f"  {i+1}. {img}")
            
        except Exception as e:
            print(f"❌ Error loading validation data: {e}")
    else:
        print("❌ No validation data found")

if __name__ == "__main__":
    main()

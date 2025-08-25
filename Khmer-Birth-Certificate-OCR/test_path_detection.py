#!/usr/bin/env python3
"""
Simple script to test path detection in cloud environment
Run this first to verify paths are detected correctly.
"""

import os
import sys
from pathlib import Path

def main():
    print("=== Path Detection Test ===")
    print(f"Current working directory: {Path.cwd()}")
    print(f"Script location: {Path(__file__).parent}")
    
    # Test the same logic as cloud_evaluate_models.py
    current_dir = Path.cwd()
    project_root = current_dir
    
    # Go up directory tree to find project root
    temp_root = current_dir
    max_attempts = 10
    attempts = 0
    
    while temp_root.parent != temp_root and attempts < max_attempts:
        attempts += 1
        print(f"Checking level {attempts}: {temp_root}")
        
        # Check if this directory looks like our project root
        has_paddleocr = (temp_root / "PaddleOCR").exists()
        has_birth_cert = (temp_root / "PaddleOCR" / "Birth_Certificate").exists()
        has_models_dir = (temp_root / "models").exists()
        is_khmer_project = ("Khmer" in str(temp_root.name)) or ("OCR" in str(temp_root.name))
        
        print(f"  PaddleOCR: {has_paddleocr}")
        print(f"  Birth_Certificate: {has_birth_cert}")
        print(f"  models: {has_models_dir}")
        print(f"  Khmer/OCR in name: {is_khmer_project}")
        
        # Strong indicators this is the project root
        if has_paddleocr and has_birth_cert:
            project_root = temp_root
            print(f"✅ Found project root by PaddleOCR + Birth_Certificate: {project_root}")
            break
        elif has_paddleocr and is_khmer_project:
            project_root = temp_root
            print(f"✅ Found project root by PaddleOCR + Khmer name: {project_root}")
            break
        elif has_models_dir and has_paddleocr:
            project_root = temp_root
            print(f"✅ Found project root by models + PaddleOCR: {project_root}")
            break
            
        temp_root = temp_root.parent
    
    print(f"\nFinal project root: {project_root}")
    
    # Test key paths
    print("\n=== Key Path Tests ===")
    test_paths = {
        "PaddleOCR": project_root / "PaddleOCR",
        "Birth Certificate": project_root / "PaddleOCR" / "Birth_Certificate", 
        "Classifier Model": project_root / "PaddleOCR" / "models" / "classifier_model",
        "Classifier Config": project_root / "PaddleOCR" / "models" / "classifier_model" / "my_text_classifier.yaml",
        "Classifier Weights": project_root / "PaddleOCR" / "models" / "classifier_model" / "model.pdparams",
        "Validation Data": project_root / "PaddleOCR" / "data" / "classifier_data" / "val_list.txt"
    }
    
    for name, path in test_paths.items():
        exists = path.exists()
        print(f"{name}: {'✅' if exists else '❌'} {path}")
    
    print("\nPath detection test complete!")

if __name__ == "__main__":
    main()

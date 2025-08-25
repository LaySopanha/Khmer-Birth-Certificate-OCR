"""
Khmer Birth Certificate OCR - Model Training Environment

This project contains the training environment for Khmer OCR models.
Use this for training, evaluating, and exporting models.

For production inference, use the OCR-Project instead.

Available training scripts:
- train_classifier.py - Train text classification model
- train_detection.py - Train text detection model  
- train_recognition.py - Train text recognition model
- evaluate_models.py - Evaluate trained models

Usage:
    python scripts/train_classifier.py
    python scripts/evaluate_models.py
"""

import os
import sys

def main():
    """Main entry point for training environment"""
    print("=== Khmer Birth Certificate OCR - Training Environment ===")
    print("Available commands:")
    print("  python scripts/train_classifier.py - Train classification model")
    print("  python scripts/evaluate_models.py - Evaluate all models")
    print("  python scripts/export_models.py - Export models for production")
    print()
    print("For production inference, use the OCR-Project instead.")
    print("Model output location:", os.path.join(os.getcwd(), "models"))

if __name__ == "__main__":
    main()

# Khmer Birth Certificate OCR - Training Environment

This directory contains the training environment for Khmer OCR models. It includes PaddleOCR and PaddleClas frameworks for training custom models for Khmer text detection, recognition, and classification.

## 📁 Directory Structure

```text
Khmer-Birth-Certificate-OCR/
├── main.py                     # Training environment entry point
├── scripts/                    # Training and evaluation scripts
│   ├── train_classifier.py     # Train text classification model
│   ├── train_detection.py      # Train text detection model (TODO)
│   ├── train_recognition.py    # Train text recognition model (TODO)
│   ├── evaluate_models.py      # Model evaluation script
│   └── export_models.py        # Export models for production (TODO)
├── models/                     # Trained model outputs
│   ├── classifier_model/       # Text classifier (printed/handwritten)
│   ├── detection_model/        # Text detection model
│   └── recognition_model/      # Text recognition model
├── data/                       # Training datasets
│   ├── classifier_data/        # Classification training data
│   ├── detection_data/         # Detection training data
│   └── recognition_data/       # Recognition training data
├── configs/                    # Training configuration files
├── PaddleOCR/                  # PaddleOCR framework
├── PaddleClas/                 # PaddleClas framework
├── requirements-training.txt   # Training dependencies
└── requirements-inference.txt  # Minimal inference dependencies
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Install training dependencies
pip install -r requirements-training.txt

# Or install minimal inference dependencies
pip install -r requirements-inference.txt
```

### 2. Training Models

```bash
# Train text classifier
python scripts/train_classifier.py --config configs/classifier_config.yaml

# Train detection model (TODO)
python scripts/train_detection.py --config configs/detection_config.yaml

# Train recognition model (TODO)  
python scripts/train_recognition.py --config configs/recognition_config.yaml
```

### 3. Evaluate Models

```bash
# Evaluate all trained models
python scripts/evaluate_models.py

# This generates an evaluation report with metrics
```

### 4. Export for Production

```bash
# Export trained models for production use
python scripts/export_models.py --output ../OCR-Project/models/
```

## 📊 Model Information

### Text Classifier
- **Purpose**: Distinguish between printed and handwritten Khmer text
- **Framework**: PaddleClas
- **Architecture**: ResNet-based classifier
- **Output**: Classification confidence scores

### Text Detection
- **Purpose**: Locate text regions in images
- **Framework**: PaddleOCR
- **Architecture**: DB (Differentiable Binarization)
- **Output**: Bounding boxes for text regions

### Text Recognition  
- **Purpose**: Convert detected text regions to text
- **Framework**: PaddleOCR
- **Architecture**: CRNN (Convolutional Recurrent Neural Network)
- **Output**: Recognized Khmer text strings

## 🔗 Integration with Production

The trained models are used by the production application in `../OCR-Project/`.

The production config (`../OCR-Project/backend/config.py`) automatically references models from this directory:

```python
self.KHMER_OCR_PATH = os.path.join(
    os.path.dirname(self.BASE_DIR), 
    "Khmer-Birth-Certificate-OCR"
)
```

## 📝 Notes

- This is the **training environment** - use `../OCR-Project/` for production inference
- Models are automatically discovered by the production application
- Keep training data organized in the `data/` directory
- Use the evaluation scripts to monitor model performance
- Export models to production when training is complete

## 🛠️ Development

To add new training scripts:

1. Create script in `scripts/` directory
2. Follow the existing pattern for argument parsing
3. Add model paths to production config if needed
4. Update this README with usage instructions

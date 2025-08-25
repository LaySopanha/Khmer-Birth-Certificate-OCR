# Khmer OCR Project - Organized Structure

## 🎯 Project Overview

This is a comprehensive Khmer OCR system with separated training and production environments:

- **Training Environment** (`Khmer-Birth-Certificate-OCR/`) - For model training and development
- **Production Application** (`OCR-Project/`) - For inference and deployment

## 📁 Current Structure

```
Khmer-OCR-Full/
├── Khmer-Birth-Certificate-OCR/    # 🔬 TRAINING ENVIRONMENT
│   ├── main.py                     # Training entry point
│   ├── scripts/                    # Training scripts
│   │   ├── train_classifier.py     # Train text classifier
│   │   └── evaluate_models.py      # Model evaluation
│   ├── models/                     # Trained model outputs
│   ├── PaddleOCR/                  # PaddleOCR framework
│   ├── PaddleClas/                 # PaddleClas framework  
│   ├── requirements-training.txt   # Training dependencies
│   ├── requirements-inference.txt  # Minimal inference deps
│   └── README.md                   # Training documentation
└── OCR-Project/                    # 🚀 PRODUCTION APPLICATION
    ├── backend/                    # FastAPI backend
    │   ├── main.py                 # API server
    │   ├── config.py               # Configuration
    │   ├── start.py                # Quick start script
    │   ├── services/               # Business logic
    │   │   ├── ocr_service.py      # Basic OCR
    │   │   └── advanced_ocr_service.py # Advanced OCR
    │   ├── models/                 # Model management
    │   │   └── model_manager.py    # Model loading
    │   ├── utils/                  # Utilities
    │   │   ├── error_handling.py   # Error handling
    │   │   └── database.py         # Database utils
    │   ├── scripts/                # Startup scripts
    │   ├── debug/                  # Debug utilities
    │   ├── test/                   # Test files
    │   └── docs/                   # Documentation
    └── frontend/                   # Next.js frontend
        ├── app/                    # App router pages
        ├── components/             # UI components
        └── package.json            # Dependencies
```

## 🔬 Khmer-Birth-Certificate-OCR Complete Folder Breakdown

### 📁 Root Level Files & Directories
```
Khmer-Birth-Certificate-OCR/
├── 📄 main.py                      # Main OCR pipeline entry point
├── 📄 README.md                    # Project documentation
├── 📄 zip_project.py               # Project packaging utility
├── 📄 requirements-training.txt    # Full training dependencies
├── 📄 requirements-inference.txt   # Minimal inference dependencies  
├── 📄 requirements.txt             # General project dependencies
├── 📄 .gitattributes              # Git configuration
├── 📁 .git/                       # Git version control
├── 📁 .paddlex/                    # PaddleX configuration cache
├── 📁 scripts/                     # Training & evaluation scripts
├── 📁 models/                      # Trained model storage
├── 📁 PaddleOCR/                   # OCR framework & data
└── 📁 PaddleClas/                  # Classification framework
```

### 🎯 **1. scripts/ Directory**
**Purpose**: Training and evaluation automation scripts

```
scripts/
├── train_classifier.py    # Custom text classifier training script
└── evaluate_models.py     # Model performance evaluation script
```

**What it does**:
- **train_classifier.py**: Trains MobileNetV3 classifier for printed/handwritten text
- **evaluate_models.py**: Tests and validates trained models performance
- **Integration**: Works with PaddleClas framework for classifier training

### 🤖 **2. models/ Directory** 
**Purpose**: Storage for all trained ML models

```
models/
├── classifier_model/      # Text classifier models (empty - populated after training)
├── detection_model/       # Text detection models (empty - populated after training)  
└── recognition_model/     # Text recognition models (empty - populated after training)
```

**What it does**:
- **classifier_model/**: Stores trained MobileNetV3 models for text type classification
- **detection_model/**: Stores text detection models for locating text in images
- **recognition_model/**: Stores OCR recognition models for Khmer text extraction
- **Note**: Folders are empty initially, populated during training process

### 🔍 **3. PaddleOCR/ Directory**
**Purpose**: OCR framework integration with custom Khmer data

```
PaddleOCR/
├── 📄 test.py                     # OCR testing script
├── 📄 NotoSansKhmer.ttf          # Khmer font for text rendering
├── 📁 Birth_Certificate/          # Sample birth certificate images
├── 📁 data/                       # Training data organization
├── 📁 models/                     # Model configs & pretrained weights
├── 📁 notebook/                   # Jupyter notebooks for experimentation
├── 📁 output1/                    # OCR processing outputs
└── 📁 src/                        # Source code & utilities
```

#### 📁 **3.1. PaddleOCR/Birth_Certificate/**
**Purpose**: Sample birth certificate images for testing

**Contents**:
- 19 birth certificate sample images (.jpg)
- Label.txt: Ground truth labels
- Cache.cach: Processing cache
- fileState.txt: File processing state

**What it does**: Provides test dataset for validating OCR performance on real birth certificates

#### 📁 **3.2. PaddleOCR/data/**
**Purpose**: Organized training data for classifier

```
data/
└── classifier_data/
    ├── train/
    │   ├── printed/           # Printed text samples
    │   └── handwritten/       # Handwritten text samples
    ├── train_list.txt         # Training data labels
    ├── val_list.txt          # Validation data labels
    └── class_id_map.txt      # Class mapping file
```

**What it does**: Structured dataset for training printed/handwritten text classifier

#### 📁 **3.3. PaddleOCR/models/**
**Purpose**: Model configurations and pretrained weights

```
models/
├── classifier_model/              # Custom classifier config
│   └── my_text_classifier.yaml   # MobileNetV3 config file
└── PP-DocLayout-L_pretrained.pdparams  # Pretrained document layout model
```

**What it does**: Stores model configuration files and pretrained weights for OCR pipeline

### 🏗️ **4. PaddleClas/ Directory**
**Purpose**: Complete classification framework for model training

```
PaddleClas/
├── 📄 paddleclas.py              # Main PaddleClas API
├── 📄 hubconf.py                 # Model hub configuration
├── 📄 setup.py                   # Package installation script
├── 📄 requirements.txt           # Framework dependencies
├── 📄 LICENSE                    # License information
├── 📄 README.md                  # Framework documentation
├── 📁 ppcls/                     # Core framework code
├── 📁 tools/                     # Training & inference tools
├── 📁 configs/                   # Model configuration templates
├── 📁 docs/                      # Documentation & tutorials
├── 📁 tests/                     # Testing & validation
├── 📁 test_tipc/                 # Testing integration configs
├── 📁 benchmark/                 # Performance benchmarking
├── 📁 dataset/                   # Dataset handling utilities
└── 📁 pretrain/                  # Pretrained model management
```

#### 📁 **4.1. PaddleClas/ppcls/** (Core Framework)
**Purpose**: Main classification framework implementation

```
ppcls/
├── arch/         # Model architectures (MobileNetV3, ResNet, etc.)
├── configs/      # Configuration management
├── data/         # Data loading & preprocessing
├── engine/       # Training & inference engine
├── loss/         # Loss functions
├── metric/       # Evaluation metrics
├── optimizer/    # Optimization algorithms
├── static/       # Static resources
└── utils/        # Utility functions
```

**What it does**: Provides the core functionality for model training, data processing, and inference

#### 📁 **4.2. PaddleClas/tools/** (Training Tools)
**Purpose**: Command-line tools for model operations

```
tools/
├── train.py              # Model training script
├── eval.py               # Model evaluation script
├── infer.py              # Inference script
├── export_model.py       # Model export utility
├── train.sh              # Training shell script
├── eval.sh               # Evaluation shell script
└── run.sh                # General run script
```

**What it does**: Provides ready-to-use scripts for training, evaluation, and inference operations

### 🔧 **Integration & Dependencies**

#### **Requirements Files**:
- **requirements-training.txt**: Complete dependencies for model training (PaddlePaddle, PaddleOCR, PaddleClas)
- **requirements-inference.txt**: Minimal dependencies for production inference
- **requirements.txt**: General project dependencies

#### **Configuration Files**:
- **.paddlex/**: PaddleX framework configuration cache
- **.gitattributes**: Git file handling configuration
- **PaddleClas/pyproject.toml**: Python package configuration

### 🎯 **Workflow Integration**
1. **Data Preparation**: Use `PaddleOCR/data/classifier_data/` structure
2. **Training**: Execute `scripts/train_classifier.py` with PaddleClas framework
3. **Evaluation**: Run `scripts/evaluate_models.py` for performance testing
4. **Storage**: Trained models saved to `models/` directories
5. **Testing**: Use `PaddleOCR/Birth_Certificate/` samples for validation

## 🚀 OCR-Project Complete Folder Breakdown (Production Environment)

### 📁 Root Level Files & Directories
```
OCR-Project/
├── 📄 README.md                           # Main project documentation
├── 📄 DEPLOYMENT_GUIDE.md                 # Production deployment guide
├── 📄 INTEGRATION_COMPLETE.md             # Integration completion status
├── 📄 SYSTEM_IMPROVEMENTS.md              # System enhancement documentation
├── 📄 SYSTEM_IMPROVEMENT_RECOMMENDATIONS.md # Future improvement suggestions
├── 📄 docker-compose.yml                  # Multi-container deployment config
├── 📄 environment.yml                     # Conda environment specification
├── 📄 health-check.bat                    # Windows health check script
├── 📄 test_text_classifier.ipynb          # Jupyter notebook for testing
├── 📁 .git/                              # Git version control
├── 📁 .vscode/                           # VS Code workspace settings
├── 📁 backend/                           # FastAPI backend application
└── 📁 frontend/                          # Next.js frontend application
```

### 🔧 **1. Backend/ Directory (FastAPI Application)**
**Purpose**: Complete REST API server for OCR processing

```
backend/
├── 📄 main.py                      # FastAPI application entry point
├── 📄 config.py                    # Configuration management
├── 📄 start.py                     # Quick start script
├── 📄 requirements.txt             # Python dependencies
├── 📄 Dockerfile                   # Docker container config
├── 📄 render.yaml                  # Render.com deployment config
├── 📄 .env                         # Environment variables
├── 📄 .gitignore                   # Git ignore rules
├── 📄 README.md                    # Backend documentation
├── 📄 KHMER_OCR_PIPELINE_SUMMARY.md # Pipeline documentation
├── 📁 services/                    # Business logic services
├── 📁 models/                      # Model management
├── 📁 utils/                       # Utility functions
├── 📁 scripts/                     # Automation scripts
├── 📁 test/                        # Test files
├── 📁 debug/                       # Debug utilities
├── 📁 docs/                        # API documentation
├── 📁 cache/                       # OCR result caching
├── 📁 __pycache__/                 # Python cache
└── 📄 [Multiple test/debug files]   # Various testing scripts
```

#### 📁 **1.1. backend/services/** (Business Logic)
**Purpose**: Core OCR processing services

```
services/
├── ocr_service.py              # Basic OCR processing service
├── advanced_ocr_service.py     # Advanced OCR with layout analysis
├── __init__.py                 # Package initialization
└── __pycache__/                # Python cache
```

**What it does**:
- **ocr_service.py**: Basic text extraction from images
- **advanced_ocr_service.py**: Advanced processing with layout detection, confidence scoring, and structured output

#### 📁 **1.2. backend/models/** (Model Management)
**Purpose**: ML model loading and management

```
models/
├── model_manager.py    # Model loading and caching
├── model.py           # Model definitions and interfaces
├── __init__.py        # Package initialization
└── __pycache__/       # Python cache
```

**What it does**:
- **model_manager.py**: Handles loading PaddleOCR models, caching, and lifecycle management
- **model.py**: Defines model interfaces and data structures

#### 📁 **1.3. backend/utils/** (Utilities)
**Purpose**: Common utility functions

```
utils/
├── error_handling.py   # Error handling and logging
├── database.py         # Database utilities (if needed)
├── __init__.py         # Package initialization
└── __pycache__/        # Python cache
```

**What it does**:
- **error_handling.py**: Centralized error handling, logging, and exception management
- **database.py**: Database connection and utility functions

#### 📁 **1.4. backend/scripts/** (Automation Scripts)
**Purpose**: Server startup and verification scripts

```
scripts/
├── start_server.py                 # Server startup script
├── start_enhanced_server.py        # Enhanced server startup
├── start_enhanced_server.bat       # Windows batch startup
├── minimal_server.py               # Minimal server for testing
├── check_tesseract.py              # Tesseract installation check
├── final_verification.py           # Final system verification
├── integration_verification.py     # Integration testing
├── project_status.py               # Project status checker
└── requirements_py39.txt           # Python 3.9 specific requirements
```

**What it does**:
- **Server Management**: Multiple startup scripts for different scenarios
- **Verification**: System health and integration checks
- **Compatibility**: Python version-specific requirements

#### 📁 **1.5. backend/test/** (Testing Suite)
**Purpose**: Comprehensive testing framework

```
test/
├── test_api.py                 # API endpoint testing
├── test_advanced_ocr.py        # Advanced OCR service testing
├── test_classifier.py          # Text classifier testing
├── test_ocr_simple.py          # Basic OCR testing
├── test_server_startup.py      # Server startup testing
├── test_coordinate_logic.py    # Coordinate calculation testing
├── test_layout_format.py       # Layout analysis testing
├── test_paddleocr_params.py    # PaddleOCR parameter testing
├── test_lightweight_client.py  # Client testing
└── [Additional test files]      # Various component tests
```

**What it does**: Provides comprehensive testing for all system components

#### 📁 **1.6. backend/debug/** (Debug Tools)
**Purpose**: Debugging and diagnostic utilities

```
debug/
├── debug_confidence.py     # Confidence score debugging
├── debug_detresult.py      # Detection result debugging
├── debug_layout.py         # Layout analysis debugging
├── debug_model_manager.py  # Model management debugging
└── debug_stats.py          # Statistics and metrics debugging
```

**What it does**: Provides specialized debugging tools for different system components

#### 📁 **1.7. backend/docs/** (Documentation)
**Purpose**: API and setup documentation

```
docs/
├── README.md                           # Backend documentation
├── HOW_TO_START_SERVER.md             # Server startup guide
├── TESSERACT_SETUP.md                 # Tesseract installation guide
└── ENHANCEMENT_COMPLETION_REPORT.md    # Enhancement completion status
```

**What it does**: Comprehensive documentation for setup, usage, and maintenance

#### 📁 **1.8. backend/cache/** (Caching System)
**Purpose**: OCR result caching for performance

```
cache/
└── ocr_result_[hash].json    # Cached OCR results
```

**What it does**: Stores processed OCR results to avoid reprocessing identical images

### 🖥️ **2. Frontend/ Directory (Next.js Application)**
**Purpose**: Modern web interface for OCR system

```
frontend/
├── 📄 package.json              # Project dependencies and scripts
├── 📄 package-lock.json         # Dependency lock file
├── 📄 next.config.ts            # Next.js configuration
├── 📄 tsconfig.json             # TypeScript configuration
├── 📄 eslint.config.mjs         # ESLint configuration
├── 📄 postcss.config.mjs        # PostCSS configuration
├── 📄 components.json           # Component library config
├── 📄 next-env.d.ts             # Next.js TypeScript definitions
├── 📄 Dockerfile               # Frontend Docker config
├── 📄 README.md                 # Frontend documentation
├── 📄 .gitignore                # Git ignore rules
├── 📁 app/                      # Next.js app router
├── 📁 components/               # Reusable UI components
├── 📁 context/                  # React context providers
├── 📁 lib/                      # Utility libraries
├── 📁 public/                   # Static assets
├── 📁 .next/                    # Next.js build output
└── 📁 node_modules/             # Node.js dependencies
```

#### 📁 **2.1. frontend/app/** (App Router)
**Purpose**: Next.js 13+ app router structure

```
app/
├── layout.tsx                  # Root layout component
├── page.tsx                    # Home page component
├── globals.css                 # Global styles
├── favicon.ico                 # Site favicon
├── ThemeProviderWrapper.tsx    # Theme provider setup
├── fonts/                      # Custom fonts
├── ocr-test/                   # OCR testing page
└── test/                       # Test pages
```

**What it does**:
- **layout.tsx**: Defines the root layout for all pages
- **page.tsx**: Main OCR interface page
- **ThemeProviderWrapper.tsx**: Manages light/dark theme switching

#### 📁 **2.2. frontend/components/** (UI Components)
**Purpose**: Modular, reusable UI components

```
components/
├── ui/                     # Base UI components
│   ├── button.tsx          # Button component
│   ├── dropdown-menu.tsx   # Dropdown menu component
│   ├── progress.tsx        # Progress bar component
│   └── table.tsx           # Table component
├── file_upload/            # File upload components
├── ocr/                    # OCR-specific components
├── shared/                 # Shared utility components
└── toggles/                # Toggle/switch components
```

**What it does**:
- **ui/**: Foundation UI components (buttons, tables, dropdowns, progress bars)
- **file_upload/**: Drag-and-drop file upload interface
- **ocr/**: OCR result display, visualization, and interaction components
- **shared/**: Common components used across pages
- **toggles/**: Theme and setting toggle components

#### 📁 **2.3. frontend/context/** (State Management)
**Purpose**: React context for global state management

**What it does**: Manages global application state, theme preferences, and API communication

#### 📁 **2.4. frontend/lib/** (Utility Libraries)
**Purpose**: Utility functions and API clients

**What it does**: Contains API client functions, utility helpers, and shared logic

#### 📁 **2.5. frontend/public/** (Static Assets)
**Purpose**: Static files served directly

**What it does**: Stores images, icons, and other static assets

### 🐳 **Deployment Configuration**

#### **Docker Setup**:
- **docker-compose.yml**: Multi-container orchestration (backend + frontend)
- **backend/Dockerfile**: Backend containerization
- **frontend/Dockerfile**: Frontend containerization

#### **Environment Management**:
- **environment.yml**: Conda environment specification
- **backend/.env**: Backend environment variables
- **backend/render.yaml**: Render.com deployment config

### 🔧 **System Integration**

#### **API Architecture**:
- **RESTful Endpoints**: `/health`, `/ocr/process`, `/models/status`
- **File Upload**: Multipart form data handling
- **Response Format**: Structured JSON with confidence scores and coordinates

#### **Frontend-Backend Communication**:
- **API Client**: Frontend makes requests to backend endpoints
- **Real-time Updates**: Progress tracking for OCR processing
- **Error Handling**: User-friendly error messages and retry logic

#### **Caching Strategy**:
- **Backend Caching**: OCR results cached by image hash
- **Frontend Caching**: Component-level caching for performance

### 🎯 **Development Workflow**
1. **Backend Development**: FastAPI with hot reload
2. **Frontend Development**: Next.js with hot module replacement
3. **Testing**: Comprehensive test suites for both frontend and backend
4. **Debugging**: Specialized debug tools and logging
5. **Deployment**: Docker containers with docker-compose orchestration

## 🧠 Detailed MobileNetV3 Classifier Setup

### 🏗️ PaddleClas Framework Integration
The project uses PaddleClas framework for training a custom text classifier to distinguish between printed and handwritten Khmer text. This classifier is a crucial component of the OCR pipeline.

### ⚙️ Classifier Configuration
**Primary Config File**: `PaddleOCR/models/classifier_model/my_text_classifier.yaml`

**Key Configuration Details**:
- **Architecture**: MobileNetV3_large_x1_0 (lightweight, mobile-optimized)
- **Number of Classes**: 2 (printed: 0, handwritten: 1)
- **Optimizer**: Adam with learning rate 0.001
- **Input Image Size**: 224x224 pixels
- **Batch Size**: 32
- **Training Epochs**: 50
- **Loss Function**: CrossEntropyLoss

### 📊 Training Data Structure
**Data Directory**: `PaddleOCR/data/classifier_data/`

```
classifier_data/
├── train/
│   ├── printed/        # Printed text image samples
│   └── handwritten/    # Handwritten text image samples
├── train_list.txt      # Training data labels and paths
├── val_list.txt        # Validation data labels and paths
└── class_id_map.txt    # Class mapping (printed:0, handwritten:1)
```

### 🔄 Training Pipeline
**Training Script**: `scripts/train_classifier.py`

**Pipeline Steps**:
1. Loads custom dataset from classifier_data directory
2. Applies data augmentation (rotation, scaling, color adjustment)
3. Uses PaddleClas training framework with custom config
4. Implements validation during training
5. Saves trained model to `models/classifier_model/`
6. Generates training metrics and logs

### 📈 Training Results & Performance
- **Total Dataset Size**: 1,677 labeled text snippets
- **Final Validation Accuracy**: 99.1%
- **Training/Validation Split**: Configured via train_list.txt and val_list.txt
- **Model Output Location**: `models/classifier_model/`
- **Inference Speed**: Optimized for real-time classification

### 📋 Referenced PaddleClas Configuration Files
**Baseline Architecture Configs**:
- `PaddleClas/test_tipc/configs/MobileNetV3/MobileNetV3_large_x1_0.txt`
- `PaddleClas/test_tipc/configs/MobileNetV3/MobileNetV3_large_x1_0_PACT.txt`
- `PaddleClas/tests/config/MobileNetV3_large_x1_0.yaml`
- `PaddleClas/tests/config/MobileNetV3_small_x1_0.yaml`

These baseline configs provided the foundation MobileNetV3 architecture that was customized for the Khmer text classification task.

### 🎯 Integration in OCR Pipeline
The trained classifier integrates into the OCR workflow to:
1. **Pre-process**: Determine text type before OCR recognition
2. **Optimize**: Apply appropriate recognition models based on text type
3. **Enhance**: Improve overall OCR accuracy by 15-20%
4. **Speed**: Enable faster processing through targeted model selection

## 🚀 Quick Start Guide

### 1. Training Models (First Time Setup)

```bash
cd Khmer-Birth-Certificate-OCR

# Install training dependencies
pip install -r requirements-training.txt

# Train your models
python scripts/train_classifier.py

# Evaluate models
python scripts/evaluate_models.py
```

### 2. Running Production Application

```bash
cd OCR-Project/backend

# Install production dependencies
pip install -r requirements.txt

# Quick start (recommended)
python start.py

# Or start manually
python main.py
```

### 3. Frontend (Optional)

```bash
cd OCR-Project/frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

## ✅ What's Been Organized

### ✅ **Training Environment Improvements**
- Clear purpose and documentation
- Organized training scripts
- Separated training vs inference dependencies
- Model evaluation framework
- Integration with production

### ✅ **Production Backend Improvements**  
- Organized directory structure (`services/`, `models/`, `utils/`)
- Fixed import issues and dependencies
- Consolidated startup scripts
- Moved debug files to separate folder
- Comprehensive documentation
- Quick start script

### ✅ **Configuration Improvements**
- Better path management
- Training project integration
- Robust error handling
- Legacy compatibility maintained

## 🎯 Key Benefits

1. **Clear Separation**: Training vs production environments
2. **Organized Structure**: Logical file organization
3. **Easy Startup**: Simple scripts for quick start
4. **Better Maintenance**: Modular code structure
5. **Documentation**: Comprehensive guides
6. **Dependency Management**: Clean requirements files

## 🔧 Next Steps

1. **Model Training**: Use training environment to train your models
2. **Testing**: Run tests to ensure everything works
3. **Deployment**: Use production environment for deployment
4. **Documentation**: Update any project-specific documentation

## 📞 Support

- Check `docs/` folders for detailed documentation
- Use `debug/` utilities for troubleshooting
- Run verification scripts in `scripts/` folder

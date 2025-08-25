#!/usr/bin/env python
"""
Install Missing Dependencies for Khmer OCR Evaluation

This script helps install the required dependencies for proper model evaluation.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command: str, description: str):
    """Run a command and handle errors"""
    print(f"\n{description}...")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ Success: {description}")
        if result.stdout:
            print(f"Output: {result.stdout[:200]}...")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {description}")
        print(f"Error output: {e.stderr}")
        return False

def check_import(module_name: str, package_name: str = None):
    """Check if a module can be imported"""
    try:
        __import__(module_name)
        print(f"✅ {module_name} is available")
        return True
    except ImportError:
        print(f"❌ {module_name} is not available")
        if package_name:
            print(f"   Need to install: {package_name}")
        return False

def main():
    print("=== Khmer OCR Dependencies Installer ===")
    print("This script will install missing dependencies for model evaluation.")
    
    # Check current environment
    print(f"\nPython executable: {sys.executable}")
    print(f"Current directory: {os.getcwd()}")
    
    # Check existing dependencies
    print("\n=== Checking Current Dependencies ===")
    
    dependencies = [
        ("paddle", "paddlepaddle"),
        ("paddleocr", "paddleocr"),
        ("ppcls", "paddleclas"),
        ("cv2", "opencv-python"),
        ("numpy", "numpy")
    ]
    
    missing_packages = []
    for module, package in dependencies:
        if not check_import(module, package):
            missing_packages.append(package)
    
    if not missing_packages:
        print("\n🎉 All dependencies are already installed!")
        return
    
    # Install missing packages
    print(f"\n=== Installing Missing Packages ===")
    print(f"Missing packages: {missing_packages}")
    
    # First, try to install PaddlePaddle with GPU support
    if "paddlepaddle" in missing_packages:
        print("\n1. Installing PaddlePaddle...")
        success = run_command(
            "pip install paddlepaddle-gpu -i https://pypi.tuna.tsinghua.edu.cn/simple",
            "Installing PaddlePaddle GPU version"
        )
        if not success:
            print("GPU version failed, trying CPU version...")
            run_command(
                "pip install paddlepaddle -i https://pypi.tuna.tsinghua.edu.cn/simple",
                "Installing PaddlePaddle CPU version"
            )
    
    # Install PaddleOCR
    if "paddleocr" in missing_packages:
        print("\n2. Installing PaddleOCR...")
        run_command(
            "pip install paddleocr",
            "Installing PaddleOCR"
        )
    
    # Install PaddleClas
    if "paddleclas" in missing_packages:
        print("\n3. Installing PaddleClas...")
        # Try different methods
        success = run_command(
            "pip install paddleclas",
            "Installing PaddleClas from PyPI"
        )
        
        if not success:
            print("PyPI installation failed, trying alternative...")
            run_command(
                "pip install https://github.com/PaddlePaddle/PaddleClas/archive/release/2.5.zip",
                "Installing PaddleClas from GitHub"
            )
    
    # Install other dependencies
    other_packages = [pkg for pkg in missing_packages if pkg not in ["paddlepaddle", "paddleocr", "paddleclas"]]
    if other_packages:
        print(f"\n4. Installing other dependencies: {other_packages}")
        for package in other_packages:
            run_command(f"pip install {package}", f"Installing {package}")
    
    # Verify installation
    print("\n=== Verifying Installation ===")
    all_good = True
    for module, package in dependencies:
        if not check_import(module):
            all_good = False
    
    if all_good:
        print("\n🎉 All dependencies installed successfully!")
        print("\nYou can now run the evaluation script:")
        print("python evaluate_models.py")
    else:
        print("\n⚠️ Some dependencies are still missing.")
        print("You may need to:")
        print("1. Check your Python environment")
        print("2. Manually install missing packages")
        print("3. Use the local PaddleClas installation in the project")
    
    # Check local PaddleClas
    ppcls_local = Path(__file__).parent.parent / "PaddleClas"
    if ppcls_local.exists():
        print(f"\n📁 Local PaddleClas found at: {ppcls_local}")
        print("The evaluation script will try to use this local installation.")

if __name__ == "__main__":
    main()

"""
Quick test script to check if the evaluation fixes work
"""

import sys
from pathlib import Path

# Add the scripts directory to the path
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """Test if all required imports work"""
    print("🔍 Testing imports...")
    
    try:
        import cv2
        print(f"✅ OpenCV: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV: {e}")
    
    try:
        import paddle
        print(f"✅ PaddlePaddle: {paddle.__version__}")
    except ImportError as e:
        print(f"❌ PaddlePaddle: {e}")
    
    try:
        from paddleocr import PaddleOCR
        print("✅ PaddleOCR: Available")
    except ImportError as e:
        print(f"❌ PaddleOCR: {e}")
    
    try:
        # Try both local and system PaddleClas
        try:
            sys.path.append(str(Path(__file__).parent.parent / "PaddleClas"))
            from ppcls.engine.predictor import Predictor
            print("✅ PaddleClas: Available (local)")
        except ImportError:
            from ppcls.engine.predictor import Predictor
            print("✅ PaddleClas: Available (system)")
    except ImportError as e:
        print(f"❌ PaddleClas: {e}")

def test_evaluate_script():
    """Test if the evaluate_models.py script can be imported"""
    print("\n🔍 Testing evaluate_models.py...")
    
    try:
        import evaluate_models
        print("✅ evaluate_models.py: Import successful")
        
        # Test if main functions exist
        functions_to_check = [
            'evaluate_classifier',
            'evaluate_detection', 
            'evaluate_recognition',
            'generate_report',
            'main'
        ]
        
        for func_name in functions_to_check:
            if hasattr(evaluate_models, func_name):
                print(f"✅ Function {func_name}: Found")
            else:
                print(f"❌ Function {func_name}: Missing")
                
    except Exception as e:
        print(f"❌ evaluate_models.py: Import failed - {e}")

def main():
    """Main test function"""
    print("=" * 60)
    print("🧪 Testing Khmer OCR Evaluation Script Fixes")
    print("=" * 60)
    
    test_imports()
    test_evaluate_script()
    
    print("\n" + "=" * 60)
    print("📋 Test Summary")
    print("=" * 60)
    print("If you see mostly ✅ above, the fixes are working!")
    print("If you see ❌ for PaddleClas, run: python fix_dependencies_windows.py")
    print("To run full evaluation: python evaluate_models.py")

if __name__ == "__main__":
    main()

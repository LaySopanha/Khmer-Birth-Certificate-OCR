"""
Test PaddleClas Import - Quick Check

This script tests if we can import PaddleClas from the local directory
"""

import sys
from pathlib import Path

def test_paddleclas_import():
    """Test if we can import PaddleClas"""
    print("🔍 Testing PaddleClas import...")
    
    # Add PaddleClas to Python path
    paddleclas_path = Path(__file__).parent.parent / "PaddleClas"
    print(f"📁 PaddleClas path: {paddleclas_path}")
    print(f"📁 Path exists: {paddleclas_path.exists()}")
    
    if paddleclas_path.exists():
        sys.path.insert(0, str(paddleclas_path))
        print(f"✅ Added to Python path: {paddleclas_path}")
        
        try:
            import ppcls
            print("✅ Successfully imported ppcls")
            
            # Try to import the specific module we need
            from ppcls.engine.engine import Engine
            print("✅ Successfully imported ppcls.engine.engine.Engine")
            
            # Check if we can find predictor
            import os
            engine_dir = paddleclas_path / "ppcls" / "engine"
            files = list(engine_dir.glob("*.py"))
            print(f"📄 Files in engine/: {[f.name for f in files]}")
            
            # Check if there's a predictor or inference module
            for subdir in engine_dir.iterdir():
                if subdir.is_dir():
                    print(f"📁 Subdirectory: {subdir.name}")
                    py_files = list(subdir.glob("*.py"))
                    if py_files:
                        print(f"   📄 Python files: {[f.name for f in py_files]}")
            
            return True
            
        except ImportError as e:
            print(f"❌ Failed to import ppcls: {e}")
            return False
    else:
        print("❌ PaddleClas directory not found")
        return False

def test_alternative_imports():
    """Test alternative ways to use PaddleClas"""
    print("\n🔄 Testing alternative import methods...")
    
    paddleclas_path = Path(__file__).parent.parent / "PaddleClas"
    sys.path.insert(0, str(paddleclas_path))
    
    try:
        # Try importing the main paddleclas module
        import paddleclas
        print("✅ Successfully imported paddleclas")
        
        # Check what's available
        print(f"📋 paddleclas attributes: {dir(paddleclas)}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Failed to import paddleclas: {e}")
        
    try:
        # Try using tools directly
        tools_path = paddleclas_path / "tools"
        sys.path.insert(0, str(tools_path))
        print(f"✅ Added tools path: {tools_path}")
        
        # Check what's in tools
        tool_files = list(tools_path.glob("*.py"))
        print(f"📄 Tool files: {[f.name for f in tool_files]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with tools approach: {e}")
        
    return False

def main():
    """Main test function"""
    print("=" * 60)
    print("🧪 Testing PaddleClas Import")
    print("=" * 60)
    
    success1 = test_paddleclas_import()
    success2 = test_alternative_imports()
    
    print("\n" + "=" * 60)
    print("📋 Test Results")
    print("=" * 60)
    
    if success1 or success2:
        print("✅ PaddleClas is available in some form!")
        print("💡 We can modify the evaluation script to use what's available")
    else:
        print("❌ PaddleClas import issues detected")
        print("💡 We may need to use a different approach")
    
    print("\n📝 Recommendations:")
    print("1. Run the evaluation script anyway - it has fallback methods")
    print("2. We can modify it to use PaddleClas tools directly if needed")
    print("3. The main issue might just be the import path")

if __name__ == "__main__":
    main()

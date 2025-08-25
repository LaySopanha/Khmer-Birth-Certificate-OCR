"""
Fix Dependencies for Windows - Khmer OCR Project

This script handles Windows-specific installation issues for PaddlePaddle components
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def run_command_with_retry(cmd, max_retries=3):
    """Run command with retries for Windows permission issues"""
    for attempt in range(max_retries):
        try:
            print(f"Attempt {attempt + 1}: {cmd}")
            result = subprocess.run(
                cmd, 
                shell=True, 
                capture_output=True, 
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode == 0:
                print(f"✅ Success: {cmd}")
                return True, result.stdout
            else:
                print(f"❌ Failed (attempt {attempt + 1}): {result.stderr}")
                if attempt < max_retries - 1:
                    print("Retrying in 5 seconds...")
                    time.sleep(5)
                    
        except subprocess.TimeoutExpired:
            print(f"⏰ Timeout on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(5)
        except Exception as e:
            print(f"💥 Exception on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
    
    return False, ""

def check_admin_rights():
    """Check if running with admin rights"""
    try:
        import ctypes
        return ctypes.windll.shell32.IsUserAnAdmin()
    except:
        return False

def kill_python_processes():
    """Kill any hanging Python processes that might lock files"""
    try:
        print("🔄 Killing any hanging Python processes...")
        subprocess.run("taskkill /f /im python.exe", shell=True, capture_output=True)
        subprocess.run("taskkill /f /im pythonw.exe", shell=True, capture_output=True)
        time.sleep(2)
        print("✅ Process cleanup completed")
    except Exception as e:
        print(f"⚠️ Process cleanup warning: {e}")

def restart_as_admin():
    """Restart script with admin privileges"""
    if check_admin_rights():
        return True
    
    print("⚠️ Admin rights not detected")
    print("💡 Recommendation: Right-click Command Prompt and 'Run as administrator'")
    print("   Then navigate to this directory and run the script again")
    
    response = input("\nDo you want to continue with user-level installation? (y/n): ")
    return response.lower().startswith('y')

def fix_opencv_conflicts():
    """Fix OpenCV conflicts that cause permission errors"""
    print("\n🔧 Fixing OpenCV conflicts...")
    
    # Try to uninstall conflicting OpenCV packages
    opencv_packages = [
        "opencv-python",
        "opencv-contrib-python", 
        "opencv-python-headless",
        "cv2"
    ]
    
    for package in opencv_packages:
        print(f"🗑️ Removing {package}...")
        success, _ = run_command_with_retry(f"pip uninstall {package} -y")
        if success:
            print(f"✅ Removed {package}")
        else:
            print(f"⚠️ Could not remove {package} (might not be installed)")
    
    # Reinstall OpenCV
    print("📦 Reinstalling OpenCV...")
    success, _ = run_command_with_retry("pip install opencv-python --user --force-reinstall")
    if success:
        print("✅ OpenCV reinstalled successfully")
        return True
    else:
        print("❌ Failed to reinstall OpenCV")
        return False

def install_paddlepaddle():
    """Install PaddlePaddle with Windows-specific handling"""
    print("\n🚀 Installing PaddlePaddle...")
    
    # First try standard installation
    success, _ = run_command_with_retry("pip install paddlepaddle --user")
    if success:
        print("✅ PaddlePaddle installed successfully")
        return True
    
    # Try CPU version specifically
    print("🔄 Trying CPU-specific version...")
    success, _ = run_command_with_retry("pip install paddlepaddle==2.5.2 -i https://pypi.tuna.tsinghua.edu.cn/simple --user")
    if success:
        print("✅ PaddlePaddle CPU version installed")
        return True
    
    print("❌ Failed to install PaddlePaddle")
    return False

def install_paddleocr():
    """Install PaddleOCR"""
    print("\n🔍 Installing PaddleOCR...")
    
    success, _ = run_command_with_retry("pip install paddleocr --user")
    if success:
        print("✅ PaddleOCR installed successfully")
        return True
    
    print("❌ Failed to install PaddleOCR")
    return False

def install_paddleclas_manual():
    """Install PaddleClas manually from local directory"""
    print("\n📚 Installing PaddleClas from local directory...")
    
    # Change to PaddleClas directory
    paddleclas_dir = Path("../PaddleClas")
    if not paddleclas_dir.exists():
        paddleclas_dir = Path("PaddleClas")
    
    if not paddleclas_dir.exists():
        print("❌ PaddleClas directory not found")
        return False
    
    original_dir = os.getcwd()
    try:
        os.chdir(paddleclas_dir)
        print(f"📁 Changed to: {os.getcwd()}")
        
        # Install in development mode
        success, _ = run_command_with_retry("pip install -e . --user")
        if success:
            print("✅ PaddleClas installed in development mode")
            return True
        
        # Try regular setup.py install
        success, _ = run_command_with_retry("python setup.py install --user")
        if success:
            print("✅ PaddleClas installed via setup.py")
            return True
        
        print("❌ Failed to install PaddleClas")
        return False
        
    finally:
        os.chdir(original_dir)
        print(f"📁 Returned to: {os.getcwd()}")

def verify_installations():
    """Verify that all packages are installed correctly"""
    print("\n🔍 Verifying installations...")
    
    packages_to_check = {
        "paddle": "import paddle; print(f'PaddlePaddle: {paddle.__version__}')",
        "paddleocr": "import paddleocr; print('PaddleOCR: Available')", 
        "ppcls": "import ppcls; print('PaddleClas: Available')",
        "cv2": "import cv2; print(f'OpenCV: {cv2.__version__}')"
    }
    
    results = {}
    
    for package, test_code in packages_to_check.items():
        try:
            result = subprocess.run(
                [sys.executable, "-c", test_code],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode == 0:
                print(f"✅ {package}: {result.stdout.strip()}")
                results[package] = True
            else:
                print(f"❌ {package}: Import failed")
                results[package] = False
                
        except Exception as e:
            print(f"❌ {package}: Error - {e}")
            results[package] = False
    
    return results

def main():
    """Main installation and fix function"""
    print("=" * 60)
    print("🔧 Windows Dependency Fixer for Khmer OCR Project")
    print("=" * 60)
    
    # Check admin rights
    if not restart_as_admin():
        print("❌ Exiting: Admin rights or user confirmation needed")
        return 1
    
    # Kill any hanging processes
    kill_python_processes()
    
    # Step 1: Fix OpenCV conflicts
    print("\n" + "="*50)
    print("STEP 1: Fixing OpenCV conflicts")
    print("="*50)
    
    if not fix_opencv_conflicts():
        print("⚠️ OpenCV fix failed, but continuing...")
    
    # Step 2: Install PaddlePaddle
    print("\n" + "="*50)
    print("STEP 2: Installing PaddlePaddle")
    print("="*50)
    
    if not install_paddlepaddle():
        print("❌ PaddlePaddle installation failed")
        return 1
    
    # Step 3: Install PaddleOCR
    print("\n" + "="*50)
    print("STEP 3: Installing PaddleOCR")
    print("="*50)
    
    if not install_paddleocr():
        print("❌ PaddleOCR installation failed")
        return 1
    
    # Step 4: Install PaddleClas
    print("\n" + "="*50)
    print("STEP 4: Installing PaddleClas")
    print("="*50)
    
    if not install_paddleclas_manual():
        print("❌ PaddleClas installation failed")
        print("💡 You can try running the evaluate script without PaddleClas")
        print("   It will use fallback evaluation methods")
    
    # Step 5: Verify installations
    print("\n" + "="*50)
    print("STEP 5: Verification")
    print("="*50)
    
    results = verify_installations()
    
    # Summary
    print("\n" + "="*60)
    print("📋 INSTALLATION SUMMARY")
    print("="*60)
    
    success_count = sum(results.values())
    total_count = len(results)
    
    print(f"✅ Successful: {success_count}/{total_count}")
    
    if success_count >= 3:  # At least paddle, paddleocr, cv2
        print("🎉 Minimum requirements met! You can now run the evaluation script.")
        print("\n💡 To test, run:")
        print("   cd scripts")
        print("   python evaluate_models.py")
    else:
        print("⚠️ Some packages failed to install.")
        print("💡 You can still try running the evaluation script.")
        print("   It has fallback methods for missing dependencies.")
    
    print("\n📝 Next steps:")
    print("1. Try running: python scripts/evaluate_models.py")
    print("2. If issues persist, check the detailed error messages above")
    print("3. Consider running Command Prompt as Administrator")
    
    return 0 if success_count >= 3 else 1

if __name__ == "__main__":
    sys.exit(main())

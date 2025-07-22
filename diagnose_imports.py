#!/usr/bin/env python3
"""
Import diagnostics script for Auto Labeler API v0.03
Helps identify and resolve ASGI module import issues
"""

import sys
import os
import traceback
from pathlib import Path

def diagnose_imports():
    """Comprehensive import diagnostics for Docker container"""
    
    print("Auto Labeler API v0.03 Import Diagnostics")
    print("=" * 50)
    
    # 1. Basic environment info
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Script location: {__file__}")
    print()
    
    # 2. Python path analysis
    print("Python Path Analysis:")
    for i, path in enumerate(sys.path):
        print(f"  {i}: {path}")
    print()
    
    # 3. Project structure analysis
    print("Project Structure:")
    current_dir = Path(".")
    if current_dir.exists():
        print("Current directory contents:")
        for item in sorted(current_dir.iterdir()):
            if item.is_dir():
                print(f"  DIR  {item.name}/")
            else:
                print(f"  FILE {item.name}")
    
    src_dir = Path("src")
    if src_dir.exists():
        print(f"\nSrc directory contents:")
        for item in sorted(src_dir.iterdir()):
            if item.is_dir():
                print(f"  DIR  src/{item.name}/")
            else:
                print(f"  FILE src/{item.name}")
    else:
        print("ERROR: src/ directory not found!")
    print()
    
    # 4. FastAPI and dependencies check
    print("Dependency Analysis:")
    required_packages = [
        "fastapi",
        "uvicorn", 
        "pydantic",
        "torch",
        "numpy",
        "PIL",
        "cv2"
    ]
    
    for package in required_packages:
        try:
            if package == "PIL":
                import PIL
                print(f"  SUCCESS {package} (Pillow {PIL.__version__})")
            elif package == "cv2":
                import cv2
                print(f"  SUCCESS {package} (OpenCV {cv2.__version__})")
            else:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                print(f"  SUCCESS {package} ({version})")
        except ImportError as e:
            print(f"  ERROR {package}: {e}")
    print()
    
    # 5. Main module import test
    print("Main Module Import Test:")
    
    # Add current directory to Python path
    if "." not in sys.path:
        sys.path.insert(0, ".")
        print("  Added current directory to Python path")
    
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
        print("  Added /app to Python path")
    
    # Test main module import
    try:
        print("  Attempting: import src.main")
        import src.main as main_module
        print("  SUCCESS: src.main imported successfully!")
        
        # Check for FastAPI app
        if hasattr(main_module, 'app'):
            print(f"  SUCCESS: FastAPI app found: {type(main_module.app)}")
            
            # Check app configuration
            if hasattr(main_module.app, 'routes'):
                print(f"  SUCCESS: Routes found: {len(main_module.app.routes)} routes")
                
                # List some routes
                for i, route in enumerate(main_module.app.routes[:5]):
                    if hasattr(route, 'path'):
                        print(f"    Route {i+1}: {route.path}")
            
        else:
            print("  ERROR: FastAPI app not found in src.main")
            attrs = [attr for attr in dir(main_module) if not attr.startswith('_')]
            print(f"  Available attributes: {attrs}")
            
    except ImportError as e:
        print(f"  ERROR: Import failed: {e}")
        print("  Full traceback:")
        traceback.print_exc()
        
        # Try alternative approaches
        print("\n  Trying alternative import methods...")
        
        # Method 2: Direct path manipulation
        try:
            src_path = os.path.join(os.getcwd(), 'src')
            if src_path not in sys.path:
                sys.path.insert(0, src_path)
            import main as main_direct
            print("  SUCCESS: Direct import successful")
        except Exception as e2:
            print(f"  ERROR: Direct import failed: {e2}")
        
        # Method 3: Check if main.py exists and is readable
        main_py = Path("src/main.py")
        if main_py.exists():
            print(f"  INFO: src/main.py exists ({main_py.stat().st_size} bytes)")
            try:
                with open(main_py, 'r') as f:
                    content = f.read()[:500]  # First 500 chars
                    print(f"  INFO: File content preview: {content[:100]}...")
                    if 'FastAPI' in content:
                        print("  SUCCESS: FastAPI found in main.py content")
                    if 'app = ' in content:
                        print("  SUCCESS: app variable found in main.py")
            except Exception as e3:
                print(f"  ERROR: Could not read main.py: {e3}")
        else:
            print("  ERROR: src/main.py does not exist")
    
    print()
    
    # 6. Uvicorn compatibility test
    print("Uvicorn Compatibility Test:")
    try:
        import uvicorn
        print(f"  SUCCESS: uvicorn imported ({uvicorn.__version__})")
        
        # Test if we can create a uvicorn server
        try:
            # This should work if src.main:app is importable
            from uvicorn.config import Config
            config = Config("src.main:app", host="0.0.0.0", port=8000, log_level="info")
            print("  SUCCESS: Uvicorn config created successfully")
        except Exception as e:
            print(f"  ERROR: Uvicorn config creation failed: {e}")
            
    except ImportError as e:
        print(f"  ERROR: uvicorn import failed: {e}")
    
    print()
    print("Diagnostics complete!")
    print("\nRecommendations:")
    
    if not src_dir.exists():
        print("  1. Ensure src/ directory is properly mounted in container")
    
    main_py = Path("src/main.py")
    if not main_py.exists():
        print("  2. Ensure src/main.py exists and is accessible")
    
    print("  3. Verify PYTHONPATH includes the project root (/app)")
    print("  4. Check that all required dependencies are installed")
    print("  5. Ensure FastAPI app is properly defined as 'app' in src/main.py")


if __name__ == "__main__":
    diagnose_imports()
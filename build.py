import os
import subprocess
import sys

def build():
    print("Building GPU Benchmarker Executable...")
    
    # Check if pyinstaller is installed
    try:
        import PyInstaller
    except ImportError:
        print("PyInstaller not found. Please run: pip install pyinstaller")
        sys.exit(1)
        
    command = [
        sys.executable,
        "-m", "PyInstaller",
        "--name", "GpuBench",
        "--windowed", # Don't show terminal window
        "--onefile", # Package everything into a single .exe
        "--hidden-import", "PySide6.QtCore",
        "--hidden-import", "PySide6.QtGui",
        "--hidden-import", "PySide6.QtWidgets",
        "--hidden-import", "pyqtgraph",
        "--hidden-import", "pynvml",
        "--hidden-import", "psutil",
        # We might need to handle torch specially depending on size
        "--clean",
        "main.py"
    ]
    
    print(f"Running command: {' '.join(command)}")
    subprocess.run(command, check=True)
    print("Build complete! Check the 'dist' folder for GpuBench.exe")

if __name__ == "__main__":
    build()

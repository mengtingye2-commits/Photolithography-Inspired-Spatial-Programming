#!/bin/bash

# Build script for Image to HPC Processor Mac App
# This script creates a standalone Mac application using PyInstaller

set -e

echo "=========================================="
echo "Building Image to HPC Processor App"
echo "=========================================="

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if PyInstaller is installed
if ! command -v pyinstaller &> /dev/null; then
    echo "PyInstaller not found. Installing..."
    pip install pyinstaller
fi

# Check required packages
echo "Checking required packages..."
pip install numpy pillow scipy --quiet

# Clean previous builds
echo "Cleaning previous builds..."
rm -rf build dist *.spec

# Run PyInstaller
echo "Building application..."
pyinstaller \
    --name "Image to HPC Processor" \
    --windowed \
    --onefile \
    --add-data "data:data" \
    --icon "" \
    --noconfirm \
    process_image_gui.py

echo ""
echo "=========================================="
echo "Build complete!"
echo "=========================================="
echo ""
echo "The application is located at:"
echo "  $SCRIPT_DIR/dist/Image to HPC Processor.app"
echo ""
echo "You can drag it to your Applications folder or double-click to run."
echo ""

# Open the dist folder
open dist

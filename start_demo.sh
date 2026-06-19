#!/bin/bash
# Demo launcher — run this before presenting

set -e

cd "$(dirname "$0")"

echo "=== Scientific Image Captioning Demo Setup ==="
echo ""

# Activate venv
source venv/bin/activate
echo "[1/3] Virtual environment activated."

# Open the four demo images in Preview
echo "[2/3] Opening demo images in Preview..."
open -a Preview \
  "data/val2017/000000517069.jpg" \
  "data/val2017/000000179765.jpg" \
  "data/val2017/000000190236.jpg" \
  "data/val2017/000000182417.jpg"

# Open the demo script in TextEdit for reference
echo "[3/3] Opening demo script..."
open -a TextEdit "demo_script.md"

echo ""
echo "Starting Streamlit app..."
echo ">> Open your browser to: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server when done."
echo ""

streamlit run app.py

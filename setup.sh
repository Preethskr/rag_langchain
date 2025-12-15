#!/bin/bash
# ----------------------------------------------------------------------
# SETUP.SH
# Automates creation of venv, installation of all dependencies (including
# optional groups from pyproject.toml), and preparation of the environment.
# ----------------------------------------------------------------------

# --- Configuration ---
VENV_NAME="venv"
PYTHON_BIN="python3" # Use 'python' or 'python3' based on your system preference

echo "--- RAG Project Setup Script ---"

# 1. Create Virtual Environment
echo "1. Creating virtual environment in '$VENV_NAME'..."
if [ -d "$VENV_NAME" ]; then
    echo "   -> Environment already exists. Skipping creation."
else
    # Create the virtual environment using the venv module
    $PYTHON_BIN -m venv "$VENV_NAME"
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to create virtual environment. Do you have $PYTHON_BIN installed?"
        exit 1
    fi
    echo "   -> Virtual environment created successfully."
fi

# 2. Activate Virtual Environment (for the purpose of running the next command)
echo "2. Activating virtual environment..."
# Source is necessary to modify the CURRENT shell's environment
source "$VENV_NAME/bin/activate"

# 3. Install Core and Optional Dependencies
echo "3. Installing core, dev, and web dependencies from pyproject.toml..."
# The 'pip install .' command reads [project].dependencies
# The 'pip install .[dev,web]' command also reads the optional-dependencies groups
pip install --upgrade pip setuptools wheel
pip install .[dev,web] --upgrade

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies. Check installation logs."
    deactivate
    exit 1
fi
echo "   -> Dependencies installed successfully."

# 4. Final Setup Steps
echo "4. Creating necessary directories..."
mkdir -p data
echo "   -> 'data/' directory ensured."

# 5. Inform the User on Next Steps
echo ""
echo "--- SETUP COMPLETE ---"
echo "To begin working, run the following command:"
echo "source $VENV_NAME/bin/activate"
echo ""
echo "Then, run ingestion with: python ingest_data.py"

# The script does NOT leave the venv active in the CURRENT terminal,
# as the 'source' command's effect ends when the script finishes.
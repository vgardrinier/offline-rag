#!/bin/bash

# Check if Python 3.10 is available
if command -v python3.10 &> /dev/null; then
    echo "Running with Python 3.10..."
    python3.10 app.py
else
    echo "Error: Python 3.10 is not installed or not in PATH"
    echo "Please install Python 3.10 or ensure it's available"
    exit 1
fi 
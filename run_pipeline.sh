#!/usr/bin/env bash
set -euo pipefail

JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17}"
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"

PYTHON=".venv/bin/python"

echo "=== DAG stage 1/4: download raw data ==="
"$PYTHON" src/download_data.py --year 2024 --dest data/raw

echo "=== DAG stage 2/4: ETL raw -> silver -> gold ==="
"$PYTHON" src/etl.py --raw data/raw --silver data/silver --gold data/gold

echo "=== DAG stage 3/4: train and evaluate models ==="
"$PYTHON" src/train.py --gold data/gold --models-dir models --reports-dir reports

echo "=== DAG stage 4/4: visualize ==="
"$PYTHON" src/visualize.py --reports reports --figures reports/figures

echo "=== pipeline finished ==="

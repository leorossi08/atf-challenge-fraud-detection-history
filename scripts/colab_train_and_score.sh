#!/usr/bin/env bash
# Reproducible Colab CLI training workflow for the ATF Fraud Detection Case
set -euo pipefail

SESSION="atf-fraud"
COLAB_BIN="${COLAB_BIN:-$HOME/.local/bin/colab}"

echo "[1/5] Packaging code and datasets..."
tar -czf /tmp/atf_fraud_colab_input.tgz services/ml-inference-service/train.py data/transacoes_historico_2025.csv data/transacoes_jan2026.csv

echo "[2/5] Provisioning High-RAM Colab VM ($SESSION)..."
"$COLAB_BIN" new -s "$SESSION" --high-mem
trap '"$COLAB_BIN" stop -s "$SESSION" || true' EXIT

echo "[3/5] Uploading bundle and installing aligned package versions..."
"$COLAB_BIN" upload -s "$SESSION" /tmp/atf_fraud_colab_input.tgz /content/atf_fraud_colab_input.tgz
"$COLAB_BIN" install -s "$SESSION" numpy==2.5.5 pandas==3.1.1 scikit-learn==1.9.1 xgboost==3.4.1 lightgbm==4.7.0 joblib==1.6.0 matplotlib==3.11.2 scipy==1.18.1

echo "[4/5] Running feature engineering, 5-fold CV, model training, and Jan-2026 scoring on Colab..."
cat << 'PY' > /tmp/run_colab_train.py
import subprocess, sys
for cmd in [
    "mkdir -p /content/atf && tar -xzf /content/atf_fraud_colab_input.tgz -C /content/atf",
    "python3 /content/atf/services/ml-inference-service/train.py --n-jobs $(nproc --all)",
    "cd /content/atf && tar -czf /content/atf_fraud_colab_output.tgz models/ deliverables/",
]:
    if subprocess.call(cmd, shell=True) != 0:
        sys.exit(1)
PY
"$COLAB_BIN" exec -s "$SESSION" --timeout 600 -f /tmp/run_colab_train.py

echo "[5/5] Downloading joblib artifacts, metrics, and classified Jan-2026 dataset..."
"$COLAB_BIN" download -s "$SESSION" /content/atf_fraud_colab_output.tgz /tmp/atf_fraud_colab_output.tgz
tar -xzf /tmp/atf_fraud_colab_output.tgz
echo "Done! Artifacts extracted to models/ and deliverables/."

#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/c/Users/Allan/Desktop/my-harness"
UPLOAD="$ROOT/kaggle_transfer/request"
KAGGLE="$ROOT/.venv/bin/kaggle"

cp "$ROOT/batch_exchange/request.json" "$UPLOAD/request.json"

REQUEST_ID=$(
  python -c "import json; print(json.load(open('$UPLOAD/request.json'))['request_id'])"
)

echo "Uploading PLE request: $REQUEST_ID"

"$KAGGLE" datasets version \
  -p "$UPLOAD" \
  -m "PLE request $REQUEST_ID"

echo
echo "Dataset version submitted."
echo "Request ID: $REQUEST_ID"

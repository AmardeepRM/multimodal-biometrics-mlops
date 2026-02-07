#!/usr/bin/env bash
# Initialize DVC for data and model version control.
# Run this once after cloning the repository.

set -euo pipefail

echo "═══ Initializing DVC ═══"

# Initialize DVC (skip if already initialized)
if [ ! -d ".dvc" ]; then
    dvc init
fi

# Configure local remote storage
dvc remote add -d local_storage /tmp/dvc-storage 2>/dev/null || \
    dvc remote modify local_storage url /tmp/dvc-storage
mkdir -p /tmp/dvc-storage

echo "═══ DVC initialized with local remote ═══"
echo ""
echo "Usage:"
echo "  dvc repro                    # Run full pipeline (preprocess → train → evaluate)"
echo "  dvc repro preprocess         # Run preprocessing only"
echo "  dvc repro train              # Run training only"
echo "  dvc repro evaluate           # Run evaluation only"
echo ""
echo "  dvc push                     # Push cached data/models to remote"
echo "  dvc pull                     # Pull cached data/models from remote"
echo "  dvc metrics show             # Show evaluation metrics"
echo "  dvc params diff              # Show param changes between commits"
echo ""
echo "For Azure Blob Storage remote:"
echo "  dvc remote add -d azure_storage azure://your-container/dvc-storage"
echo "  dvc remote modify azure_storage account_name your-account"

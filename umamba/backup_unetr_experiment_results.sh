#!/usr/bin/env bash
set -euo pipefail

# Back up experiment artifacts only. Raw/preprocessed datasets and source code
# are intentionally excluded; validation predictions are retained as results.

TRAINER="nnUNetTrainerUNETR_150epochs__nnUNetPlans__3d_fullres"
DATASET="Dataset705_BraTS2020"
OUTPUT_DIR="${1:-/hy-tmp}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

: "${nnUNet_results:?nnUNet_results is not set}"

RESULT_ROOT="${nnUNet_results}/${DATASET}/${TRAINER}"
RESULT_PARENT="$(dirname "${RESULT_ROOT}")"
ARCHIVE="${OUTPUT_DIR}/UNETR_experiment_results_${TIMESTAMP}.tar"
AUDIT_NAME="UNETR_experiment_audit_${TIMESTAMP}_$$"
AUDIT_DIR="${OUTPUT_DIR}/${AUDIT_NAME}"

EXPECTED_CASES=(74 74 74 74 73)

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

warn() {
  echo "WARNING: $*" >&2
}

command -v tar >/dev/null 2>&1 || fail "tar is not installed"
command -v sha256sum >/dev/null 2>&1 || fail "sha256sum is not installed"
test -d "${RESULT_ROOT}" || fail "result directory not found: ${RESULT_ROOT}"
mkdir -p "${OUTPUT_DIR}" "${AUDIT_DIR}/environment" "${AUDIT_DIR}/metadata" "${AUDIT_DIR}/metrics"

MANIFEST="${AUDIT_DIR}/artifact_manifest.txt"
PROTOCOL="${AUDIT_DIR}/experiment_protocol.txt"

{
  echo "UNETR experiment backup"
  echo "created_at=$(date --iso-8601=seconds 2>/dev/null || date)"
  echo "dataset=${DATASET}"
  echo "trainer=${TRAINER}"
  echo "result_root=${RESULT_ROOT}"
  echo "folds=0 1 2 3 4"
  echo "epochs=150"
  echo "patch_size=128 128 128"
  echo "actual_batch_size=2"
  echo "iterations_per_epoch=250"
  echo "samples_per_epoch=500"
  echo "gradient_accumulation=disabled"
  echo "optimizer=AdamW"
  echo "initial_lr=1e-4"
  echo "weight_decay=0.01"
  echo "deep_supervision=disabled"
  echo
  echo "Training command template:"
  echo "CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 705 3d_fullres FOLD -tr nnUNetTrainerUNETR_150epochs"
} > "${PROTOCOL}"

echo "Checking five-fold artifacts..."
for FOLD in 0 1 2 3 4; do
  FOLD_DIR="${RESULT_ROOT}/fold_${FOLD}"
  VALIDATION_DIR="${FOLD_DIR}/validation"

  test -d "${FOLD_DIR}" || fail "missing fold directory: ${FOLD_DIR}"
  test -f "${FOLD_DIR}/checkpoint_best.pth" || fail "missing fold_${FOLD}/checkpoint_best.pth"
  test -f "${FOLD_DIR}/checkpoint_final.pth" || fail "missing fold_${FOLD}/checkpoint_final.pth"
  test -f "${FOLD_DIR}/progress.png" || fail "missing fold_${FOLD}/progress.png"
  compgen -G "${FOLD_DIR}/training_log_*.txt" >/dev/null || fail "missing fold_${FOLD} training log"
  test -f "${VALIDATION_DIR}/summary.json" || fail "missing fold_${FOLD}/validation/summary.json"

  CASE_COUNT="$(find "${VALIDATION_DIR}" -maxdepth 1 -type f -name '*.nii.gz' | wc -l | tr -d ' ')"
  EXPECTED="${EXPECTED_CASES[${FOLD}]}"
  test "${CASE_COUNT}" -eq "${EXPECTED}" || fail "fold_${FOLD} has ${CASE_COUNT} predictions; expected ${EXPECTED}"

  echo "fold_${FOLD}: predictions=${CASE_COUNT}, checkpoints=best+final, log=present, curve=present, summary=present" | tee -a "${MANIFEST}"
done

echo "Checking separately generated metrics..."
HD95_DIR="/hy-tmp/hd95/UNETR"
test -d "${HD95_DIR}" || fail "missing HD95 directory: ${HD95_DIR}"
for FOLD in 0 1 2 3 4; do
  for EXT in json csv txt; do
    test -f "${HD95_DIR}/fold_${FOLD}.${EXT}" || fail "missing ${HD95_DIR}/fold_${FOLD}.${EXT}"
  done
done
mkdir -p "${AUDIT_DIR}/metrics/hd95"
cp -a "${HD95_DIR}/." "${AUDIT_DIR}/metrics/hd95/"

COMPLEXITY_FILE="/hy-tmp/unetr_complexity.csv"
test -f "${COMPLEXITY_FILE}" || fail "missing complexity result: ${COMPLEXITY_FILE}"
cp -a "${COMPLEXITY_FILE}" "${AUDIT_DIR}/metrics/"

NSD_FOUND=0
mkdir -p "${AUDIT_DIR}/metrics/nsd"
for FILE in /hy-tmp/nsd/UNETR_nsd.csv /hy-tmp/nsd/UNETR_nsd.json; do
  if test -f "${FILE}"; then
    cp -a "${FILE}" "${AUDIT_DIR}/metrics/nsd/"
    NSD_FOUND=1
  fi
done
if test "${NSD_FOUND}" -eq 0; then
  warn "UNETR NSD files were not found; NSD is optional and will not be backed up"
fi

echo "Recording lightweight configuration metadata..."
if test -n "${nnUNet_preprocessed:-}"; then
  PREPROCESSED_META="${nnUNet_preprocessed}/${DATASET}"
  for NAME in dataset.json nnUNetPlans.json splits_final.json dataset_fingerprint.json; do
    if test -f "${PREPROCESSED_META}/${NAME}"; then
      cp -a "${PREPROCESSED_META}/${NAME}" "${AUDIT_DIR}/metadata/"
    else
      warn "metadata not found: ${PREPROCESSED_META}/${NAME}"
    fi
  done
else
  warn "nnUNet_preprocessed is not set; dataset/plans/split metadata was not copied"
fi

echo "Recording software and hardware environment..."
{
  python --version 2>&1 || true
  python -c 'import torch; print("torch=" + torch.__version__); print("cuda_runtime=" + str(torch.version.cuda)); print("cudnn=" + str(torch.backends.cudnn.version()))' 2>&1 || true
  python -c 'import monai; print("monai=" + monai.__version__)' 2>&1 || true
} > "${AUDIT_DIR}/environment/versions.txt"

python -m pip freeze > "${AUDIT_DIR}/environment/pip_freeze.txt" 2>&1 || warn "pip freeze failed"
nvidia-smi > "${AUDIT_DIR}/environment/nvidia_smi.txt" 2>&1 || warn "nvidia-smi failed"

{
  echo "nnUNet_results=${nnUNet_results}"
  echo "nnUNet_preprocessed=${nnUNet_preprocessed:-}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
} > "${AUDIT_DIR}/environment/nnunet_environment.txt"

if git -C "${PROJECT_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "${PROJECT_ROOT}" rev-parse HEAD > "${AUDIT_DIR}/environment/git_commit.txt"
  git -C "${PROJECT_ROOT}" status --short > "${AUDIT_DIR}/environment/git_status.txt"
  git -C "${PROJECT_ROOT}" log -1 --format=fuller > "${AUDIT_DIR}/environment/git_last_commit.txt"
else
  warn "project directory is not a Git worktree; Git revision was not recorded"
fi

find "${RESULT_ROOT}" -type f -printf '%P\t%s bytes\n' | sort > "${AUDIT_DIR}/result_file_inventory.txt"
find "${AUDIT_DIR}/metrics" -type f -printf '%P\t%s bytes\n' | sort > "${AUDIT_DIR}/metric_file_inventory.txt"

SOURCE_KB="$(du -sk "${RESULT_ROOT}" "${AUDIT_DIR}" | awk '{sum += $1} END {print sum}')"
FREE_KB="$(df -Pk "${OUTPUT_DIR}" | awk 'NR == 2 {print $4}')"
REQUIRED_KB=$((SOURCE_KB + SOURCE_KB / 20 + 1048576))
if test "${FREE_KB}" -lt "${REQUIRED_KB}"; then
  fail "insufficient free space: need approximately $((REQUIRED_KB / 1024)) MiB, have $((FREE_KB / 1024)) MiB"
fi

echo "Creating archive (raw/preprocessed data and source code are excluded)..."
tar -cf "${ARCHIVE}" \
  -C "${RESULT_PARENT}" "${TRAINER}" \
  -C "${OUTPUT_DIR}" "${AUDIT_NAME}"

echo "Verifying archive index..."
tar -tf "${ARCHIVE}" >/dev/null
sha256sum "${ARCHIVE}" > "${ARCHIVE}.sha256"

echo
echo "Backup completed."
echo "Archive: ${ARCHIVE}"
echo "Checksum: ${ARCHIVE}.sha256"
echo "Audit directory retained at: ${AUDIT_DIR}"
du -sh "${ARCHIVE}" "${AUDIT_DIR}"
cat "${ARCHIVE}.sha256"
echo
echo "Upload both the .tar file and its .sha256 file before releasing the cloud GPU."

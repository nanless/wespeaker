#!/bin/bash
# Run step0→step3 for newly added datasets, then merge into prior corpus results:
#   - cnceleb_1_2_mossformergan_enhanced
#   - voxceleb_mossformergan_enhanced
# Step0–2: process new datasets only (embeddings written into shared UTT/SPK dirs).
# Step3: recompute speaker similarities on the FULL speakers dir (old + new),
#         after renaming prior speaker_similarity_analysis to a timestamped backup.
# Uses 8 GPUs for step1. Logs under ./logs/new_datasets_<TS>/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# path.sh appends to PYTHONPATH; ensure it is set under `set -u`
export PYTHONPATH="${PYTHONPATH:-}"
. ./path.sh || exit 1

# Prefer 3dspeaker env (has torch + wespeaker deps)
if [ -x /root/miniforge3/envs/3dspeaker/bin/python ]; then
  export PATH="/root/miniforge3/envs/3dspeaker/bin:$PATH"
fi
PYTHON=python3

BASE="/root/group-shared/voiceprint/data/speech/speaker_diarization/merged_datasets_20250610_vad_segments_mtfaa_enhanced_extend_kid_withclone_addlibrilight_1130"
AUDIO_ROOT="${BASE}/audio"
EMB_ROOT="${BASE}/embeddings_wespeaker_samresnet100"
UTT_DIR="${EMB_ROOT}/embeddings_utterances"
SPK_DIR="${EMB_ROOT}/embeddings_speakers"
MODEL_DIR="/root/workspace/speaker_verification/mix_adult_kid/exp/voxblink2_samresnet100"

NEW_DATASETS=(
  "cnceleb_1_2_mossformergan_enhanced"
  "voxceleb_mossformergan_enhanced"
)

TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${SCRIPT_DIR}/logs/new_datasets_${TS}"
WORK_DIR="${SCRIPT_DIR}/.work_new_datasets_${TS}"
AUDIO_LINK_ROOT="${WORK_DIR}/audio_new_only"
UTT_LINK_ROOT="${WORK_DIR}/utterances_new_only"
SPK_LINK_ROOT="${WORK_DIR}/speakers_new_only"
SIM_OUT_SUBDIR="speaker_similarity_analysis"

mkdir -p "$LOG_DIR" "$AUDIO_LINK_ROOT" "$UTT_LINK_ROOT" "$SPK_LINK_ROOT" "$UTT_DIR" "$SPK_DIR" \
  "${SCRIPT_DIR}/logs"
ln -sfn "$LOG_DIR" "${SCRIPT_DIR}/logs/latest_new_datasets"
echo "$LOG_DIR" > "${SCRIPT_DIR}/logs/LATEST_NEW_DATASETS_LOG_DIR.txt"

MASTER_LOG="${LOG_DIR}/pipeline_master.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "============================================================"
echo "New-datasets pipeline step0→step3 (merge into full corpus)"
echo "Start: $(date)"
echo "Python: $(which $PYTHON) ($($PYTHON --version 2>&1))"
echo "Log dir: $LOG_DIR"
echo "Work dir: $WORK_DIR"
echo "Datasets: ${NEW_DATASETS[*]}"
echo "GPUs: 0,1,2,3,4,5,6,7"
echo "Utterance dir: $UTT_DIR"
echo "Speaker dir:   $SPK_DIR"
echo "Similarity:    ${EMB_ROOT}/${SIM_OUT_SUBDIR}"
echo "============================================================"

for ds in "${NEW_DATASETS[@]}"; do
  if [ ! -d "${AUDIO_ROOT}/${ds}" ]; then
    echo "ERROR: missing dataset audio dir: ${AUDIO_ROOT}/${ds}"
    exit 1
  fi
  ln -sfn "${AUDIO_ROOT}/${ds}" "${AUDIO_LINK_ROOT}/${ds}"
  echo "linked audio: ${ds}"
done

if [ ! -f "${MODEL_DIR}/avg_model.pt" ] || [ ! -f "${MODEL_DIR}/config.yaml" ]; then
  echo "ERROR: model files missing under ${MODEL_DIR}"
  exit 1
fi

run_step() {
  local name="$1"
  local logfile="$2"
  shift 2
  echo ""
  echo "========== ${name} START $(date) =========="
  echo "CMD: $*"
  set +e
  "$@" > >(tee -a "$logfile") 2>&1
  local rc=$?
  set -e
  echo "========== ${name} END rc=${rc} $(date) =========="
  if [ $rc -ne 0 ]; then
    echo "ERROR: ${name} failed with exit code ${rc}"
    exit $rc
  fi
}

# ---------- Step 0: resample (two datasets only) ----------
STEP0_LOG="${LOG_DIR}/step0_resample.log"
run_step "STEP0_RESAMPLE" "$STEP0_LOG" \
  "$PYTHON" local/resample_audio_to_16k.py \
    --data_root "$AUDIO_LINK_ROOT" \
    --target_sr 16000 \
    --res_type fft \
    --num_workers 16 \
    --skip_existing

# ---------- Step 1: 8-GPU embedding extraction ----------
STEP1_LOG="${LOG_DIR}/step1_extract_embeddings.log"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export OMP_NUM_THREADS=2
run_step "STEP1_EXTRACT" "$STEP1_LOG" \
  "$PYTHON" local/extract_wespeaker_embeddings_optimized.py \
    --data_root "$AUDIO_LINK_ROOT" \
    --model_dir "$MODEL_DIR" \
    --output_dir "$UTT_DIR" \
    --gpus "0,1,2,3,4,5,6,7" \
    --port 29513 \
    --batch_size 24 \
    --num_workers 6 \
    --random_seed 42 \
    --skip_existing \
    --random_shuffle

# Build utterance/speaker symlink views for new datasets only (step2 input)
for ds in "${NEW_DATASETS[@]}"; do
  if [ ! -d "${UTT_DIR}/${ds}" ]; then
    echo "ERROR: utterance embeddings missing after step1: ${UTT_DIR}/${ds}"
    exit 1
  fi
  ln -sfn "${UTT_DIR}/${ds}" "${UTT_LINK_ROOT}/${ds}"
  mkdir -p "${SPK_DIR}/${ds}"
  ln -sfn "${SPK_DIR}/${ds}" "${SPK_LINK_ROOT}/${ds}"
  echo "linked utterances/speakers: ${ds}"
done

# ---------- Step 2: speaker-average embeddings (new datasets → shared SPK_DIR) ----------
STEP2_LOG="${LOG_DIR}/step2_speaker_embeddings.log"
run_step "STEP2_SPEAKER_EMB" "$STEP2_LOG" \
  "$PYTHON" local/compute_speaker_embeddings_multiprocess.py \
    --utterances_dir "$UTT_LINK_ROOT" \
    --speakers_dir "$SPK_DIR" \
    --min_utterances 1 \
    --num_processes "$(nproc)" \
    --chunk_size 10 \
    --skip_existing \
    --exclude_filename_prefix voiceprint \
    --exclude_filename_pattern "*_clone_text_*"

for ds in "${NEW_DATASETS[@]}"; do
  if [ ! -d "${SPK_DIR}/${ds}" ] || [ -z "$(ls -A "${SPK_DIR}/${ds}" 2>/dev/null || true)" ]; then
    echo "ERROR: speaker embeddings missing/empty after step2: ${SPK_DIR}/${ds}"
    exit 1
  fi
  spk_count=$(find "${SPK_DIR}/${ds}" -name "*.pkl" | wc -l)
  echo "merged speaker embeddings: ${ds} -> ${spk_count} speakers"
done

# ---------- Step 3: FULL-corpus speaker similarities (old + new merged) ----------
# Backup previous analysis, then recompute on all speakers under SPK_DIR.
STEP3_LOG="${LOG_DIR}/step3_speaker_similarities.log"
SIM_DIR="${EMB_ROOT}/${SIM_OUT_SUBDIR}"
SIM_BACKUP="${EMB_ROOT}/${SIM_OUT_SUBDIR}_pre_merge_${TS}"

if [ -d "$SIM_DIR" ]; then
  echo ""
  echo "Backing up prior similarity results:"
  echo "  $SIM_DIR"
  echo "  -> $SIM_BACKUP"
  mv "$SIM_DIR" "$SIM_BACKUP"
  echo "$SIM_BACKUP" > "${LOG_DIR}/similarity_backup_path.txt"
fi
mkdir -p "$SIM_DIR"

echo "Step3 input: FULL corpus under $EMB_ROOT"
echo "  speakers: $(find "$SPK_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l) datasets"
echo "  speaker pkls (estimate walk may take a bit)..."

run_step "STEP3_SIMILARITY_FULL_MERGE" "$STEP3_LOG" \
  "$PYTHON" local/compute_speaker_similarities_fast.py \
    --embeddings_dir "$EMB_ROOT" \
    --utterances_subdir "embeddings_utterances" \
    --speakers_output_subdir "embeddings_speakers" \
    --similarities_output_subdir "$SIM_OUT_SUBDIR" \
    --num_workers 32 \
    --batch_size 100 \
    --top_k 100 \
    --exclude_filename_pattern "*_clone_text_*" \
    --use_existing_speakers

echo ""
echo "============================================================"
echo "ALL DONE $(date)"
echo "Utterance embeddings: $UTT_DIR/{${NEW_DATASETS[0]},${NEW_DATASETS[1]}}"
echo "Speaker embeddings:   $SPK_DIR/{${NEW_DATASETS[0]},${NEW_DATASETS[1]}}"
echo "Similarity (merged):  $SIM_DIR"
if [ -d "$SIM_BACKUP" ]; then
  echo "Similarity backup:    $SIM_BACKUP"
fi
echo "Logs:                 $LOG_DIR"
echo "Master log:           $MASTER_LOG"
echo "============================================================"

# Convenience pointer to latest logs
ln -sfn "$LOG_DIR" "${SCRIPT_DIR}/logs/latest_new_datasets"
echo "$LOG_DIR" > "${SCRIPT_DIR}/logs/LATEST_NEW_DATASETS_LOG_DIR.txt"

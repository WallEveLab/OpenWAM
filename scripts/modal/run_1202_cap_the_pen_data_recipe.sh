#!/usr/bin/env bash
# 1202 "Cap the pen." data recipe on OpenWAM (egosteer yjw_docs/2026-12-02-data_recipe/data_recipe.txt): five runs that
# differ only in the probability of drawing a training sample from each of the five sources, sampled from atomic
# episodes (configs/dataloader/yam_sharpa_cap_the_pen_1202.yaml + cap_the_pen_1202_exp{1..5}.yaml).
#   source order: failure_plus_recovery / cap_the_pen_1111 / onehand_1129 / grasp_pen_cap_1125 / planner_1104
#   exp1 human-only-uniform             0    / 0.5  / 0    / 0.5  / 0
#   exp2 human+recover-uniform          0.33 / 0.34 / 0    / 0.33 / 0
#   exp3 human+recover+onehand-uniform  0.25 / 0.25 / 0.25 / 0.25 / 0
#   exp4 all-uniform                    0.2  / 0.2  / 0.2  / 0.2  / 0.2
#   exp5 all-weighted                   0.3  / 0.2  / 0.25 / 0.2  / 0.05
# Model / history / batch / length: our usual Wan setting, run 0152 (1105_test_refactor/0152_sparse_wan22_nhist4_rand_b128_ep20,
# same as 0140 / 0145 / 0150): Wan2.2-TI2V-5B, joint_self_attn, fingertips_rel, 4 history frames (train: 3 random rows of
# the past 100 + frame t; val / deploy: [-60,-40,-20,0]), future rows 4..32, 384x224, bs 16 x 8 H200 = 128; length:
# 90k steps (user, 2026-12-07; egosteer's 90k x 128) instead of 0152's 20 epochs (here ~93k steps).
# Extra Hydra overrides (e.g. training.max_steps=...) are appended to every run.
#
# Prerequisite, once (the five runs share it: every source is opened in every experiment):
#   the text-cache file at TEXT_CACHE (9272 prompts; on openwam-runs since 2026-12-07), built + uploaded by
#   docs/1207_atomic_dataset/04_data_recipe_configs/build_and_upload_text_cache.sh.
#
#   bash scripts/modal/run_1202_cap_the_pen_data_recipe.sh <exp1|exp2|exp3|exp4|exp5|all> [extra hydra overrides]
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root
USAGE="usage: run_1202_cap_the_pen_data_recipe.sh <exp1|exp2|exp3|exp4|exp5|all> [extra hydra overrides]"
WHICH="${1:?$USAGE}"; shift 1
export BACKBONE=wan22_ti2v_5b ACTION_MODE=fingertips_rel
export GPU_TYPE="${GPU_TYPE:-H200}"   # 0152 ran on 8 x H200 (bs 16 / GPU)
export WANDB_GROUP="${WANDB_GROUP:-1202_cap_the_pen_data_recipe}"
BS="${BS:-16}"       # per GPU (x 8)
MAX_STEPS="${MAX_STEPS:-90000}"   # step-only (num_epochs null); the cosine schedule spans these steps
# On the openwam-runs Volume (mounted at /runs); see the prerequisite above.
TEXT_CACHE="${TEXT_CACHE:-/runs/yjw/text_cache/cap_the_pen_1202_wan22_ti2v_5b.pt}"
LOG_DIR="${LOG_DIR:-outputs/launch_logs/${WANDB_GROUP}}"
mkdir -p "${LOG_DIR}"

# Volume paths of the five sources (the Volume has no dataset/ level) + the recipe's own stats file.
DATA_OVERRIDES=(
  '~dataloader.sources.simteleop' '~dataloader.sources.gpt_rollout'
  dataloader.sources.failure_plus_recovery.dataset_dir=/data/8_cap_the_pen_failure_plus_recovery_labelled
  dataloader.sources.cap_the_pen_1111.dataset_dir=/data/cap_the_pen_1111_labels1201
  dataloader.sources.onehand_1129.dataset_dir=/data/cap_the_pen_onehand_1129
  dataloader.sources.grasp_pen_cap_1125.dataset_dir=/data/grasp_pen_cap_1125_labels1201
  dataloader.sources.planner_1104.dataset_dir=/data/planner_1104_cap_the_pen_labels1201
  "dataloader.normalization_stats_path=/runs/yjw/norm_stats_modal/yam_sharpa_cap_the_pen_1202_\${.action_mode}.npy"
  "assets.text_cache_file=${TEXT_CACHE}"
)

case "${WHICH}" in
    all) EXPS=(exp1 exp2 exp3 exp4 exp5) ;;
    exp1|exp2|exp3|exp4|exp5) EXPS=("${WHICH}") ;;
    *) echo "${USAGE}" >&2; exit 1 ;;
esac
for EXP in "${EXPS[@]}"; do
    NAME="cap_pen_1202_${EXP}_atomic_wan22_nhist4_rand_b$(( 8 * BS ))_$(( MAX_STEPS / 1000 ))k"
    LOG="${LOG_DIR}/${EXP}.log"
    echo "[1202_recipe] ${EXP}: run ${NAME}, client log ${LOG}"
    # Each run is its own detached Modal run (run_modal.sh takes the next run index and stays attached to the log).
    DATALOADER="cap_the_pen_1202_${EXP}" WANDB_RUN_NAME="${NAME}" bash run_modal.sh \
      dataloader.height=384 dataloader.width=224 \
      'dataloader.history_offsets=[-60,-40,-20,0]' 'dataloader.future_offsets=[4,8,12,16,20,24,28,32]' \
      dataloader.history_sampling=random dataloader.history_window=100 \
      model.architecture.history_encoding=per_frame model.architecture.clean_attention=bidirectional \
      training.batch_size=${BS} training.num_epochs=null training.max_steps=${MAX_STEPS} training.use_gradient_checkpointing=false \
      "${DATA_OVERRIDES[@]}" "$@" > "${LOG}" 2>&1 &
    sleep 20   # let this run take its index and pass run_modal.sh's dir check before the next one starts
done
wait

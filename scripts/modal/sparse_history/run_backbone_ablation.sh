#!/usr/bin/env bash
# 1028 video-backbone ablation on Modal: the 5 sparse-history backbones, one 8-GPU run each, on dataset_1028
# (simteleop_1028 only, no gpt data) with its own norm stats (norm_stats_modal/1028/, uploaded by
# 29_dataset_1028_norm_stats/make_modal_stats.py).
# Recipe = run 0125 (Wan nhist4 rand b128) for every backbone: 4 history frames, train history = 3 random rows of the
# past 100 rows (5 s) + frame t, val / deploy = 1 fps rows [-60,-40,-20,0]; 4 proprio tokens; bs 16/GPU (global 128).
# Per-backbone layout as the 07 arms: GE has 1+8 future frames (8x VAE), LongLive a per-frame causal history.
#
#   bash scripts/modal/sparse_history/run_backbone_ablation.sh                         # all 5 arms
#   BACKBONES="cosmos3_edge flux3_action_base" bash scripts/modal/sparse_history/run_backbone_ablation.sh   # some arms
#   EPOCHS=20 BS=16 bash scripts/modal/sparse_history/run_backbone_ablation.sh        # defaults shown (run names end _ep<EPOCHS>)
#   bash scripts/modal/sparse_history/run_backbone_ablation.sh training.save_steps=2500   # extra Hydra overrides go to every arm
#   RUN_TAG=isolated BACKBONES=wan22_ti2v_5b bash scripts/modal/sparse_history/run_backbone_ablation.sh \
#     model.architecture.attention_mask_mode=isolated      # Fast-WAM mask (run name ends _isolated)
set -euo pipefail
cd "$(dirname "$0")/../../.."   # repo root
export ACTION_MODE=fingertips_rel
export WANDB_GROUP="${WANDB_GROUP:-1028_ablate_backbone_1028simonly}"
BACKBONES="${BACKBONES:-wan22_ti2v_5b cosmos3_edge longlive2_robot_s ge_base_fast flux3_action_base}"
BS="${BS:-16}"           # per-GPU batch size (global 8 * BS)
EPOCHS="${EPOCHS:-20}"   # training.num_epochs: 20 x 4,587 = ~91.7k steps (6 epochs = 27.5k was too few for
                         # the simteleop-only data); runs > 24 h auto-resume via train.py's Modal retries
GLOBAL_BS=$(( 8 * BS ))
# dataset_1028 on the openwam-sharpa-data Volume; staged runs read norm_stats_local/1028/ (train.py rewrites the path).
DATA_OVERRIDES="~dataloader.sources.gpt_rollout dataloader.sources.simteleop.dataset_dir=/data/simteleop_1028 \
  dataloader.normalization_stats_path=/runs/yjw/norm_stats_modal/1028/yam_sharpa_\${.action_mode}.npy"
LOG_DIR="${LOG_DIR:-outputs/launch_logs/${WANDB_GROUP}}"   # local client output of each arm
mkdir -p "${LOG_DIR}"

for B in ${BACKBONES}; do
    # Per-backbone layout (07 arms) + GPU type. Wan / LongLive / flux at bs 16 do not fit an 80 GB H100 (0145 OOMed
    # at step 1; Modal sometimes hands an H100 request an H200, which hid it in 0140-0144), so they ask for H200.
    FUT="[5,10,15,20,25]"; MASK=first_frame_causal; GPU=H100
    case "${B}" in
        cosmos3_edge) ;;
        wan22_ti2v_5b)     GPU=H200 ;;
        longlive2_robot_s) MASK=history_per_frame_causal; GPU=H200 ;;
        ge_base_fast)      FUT="[5,10,15,20,25,30,35,40,45]" ;;
        flux3_action_base) GPU=H200 ;;
        *) echo "[backbone_ablation] unknown backbone ${B}" >&2; exit 1 ;;
    esac
    NAME="sparse_${B}_nhist4_rand_b${GLOBAL_BS}_ep${EPOCHS}${RUN_TAG:+_${RUN_TAG}}"   # RUN_TAG: optional name suffix
    LOG="${LOG_DIR}/${NAME}.log"
    echo "[backbone_ablation] ${B} on 8x${GPU}, client log: ${LOG}"
    # Each arm is its own detached Modal run; run_modal.sh streams its log until training ends, so it goes to the background.
    BACKBONE="${B}" GPU_TYPE="${GPU_TYPE:-${GPU}}" WANDB_RUN_NAME="${NAME}" bash run_modal.sh \
      ${DATA_OVERRIDES} \
      dataloader.height=384 dataloader.width=224 \
      '+dataloader.history_offsets=[-60,-40,-20,0]' "+dataloader.future_offsets=${FUT}" +dataloader.min_rows_ahead=45 \
      +dataloader.history_sampling=random +dataloader.history_window=100 \
      +model.architecture.num_history_frames=4 +model.architecture.num_proprio_tokens=4 \
      model.architecture.video_attention_mask_mode=${MASK} \
      training.batch_size=${BS} training.num_epochs=${EPOCHS} training.use_gradient_checkpointing=false \
      "$@" > "${LOG}" 2>&1 &
    sleep 20   # let this arm take its run index and pass run_modal.sh's dir check before the next one starts
done
echo "[backbone_ablation] all arms submitted. The local clients only stream logs: Ctrl-C detaches, the Modal runs keep going."
wait

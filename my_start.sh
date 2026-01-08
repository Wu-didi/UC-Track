#!/bin/bash

# ============================================
# UC-Track Training and Evaluation Scripts
# ============================================

# Multi-GPU Training
# bash tools/dist_train.sh projects/configs/tracking/petr/f3_q500_800x320.py 4 \
#     --work-dir work_dirs/f3_petr_800x320/

# Single-GPU Training
# python tools/train.py ./projects/configs/tracking/petr/f3_q500_800x320.py \
#     --work-dir work_dirs/f3_petr_800x320/

# Evaluation
# python tools/test_tracking.py projects/configs/tracking/petr/f3_q500_800x320.py \
#     work_dirs/f3_petr_800x320/epoch_24.pth \
#     --jsonfile_prefix ./work_dirs/f3_petr_800x320/results \
#     --eval bbox

# Visualization
# python tools/demo_visualization.py \
#     --data_infos_path ./data/nuscenes/tracking_forecasting_infos_val.pkl \
#     --result ./work_dirs/f3_petr_800x320/results/results_nusc_tracking.json \
#     --show-dir ./work_dirs/visualizations/

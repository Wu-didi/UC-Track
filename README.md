# UC-Track

This repository contains the official implementation of **UC-Track**.

<p align="center">
  <img src="assets/video_demo_cover.gif" width="800"/>
</p>

## Table of Contents

- [Environment Setup](#environment-setup)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Visualization](#visualization)
- [Acknowledgements](#acknowledgements)

## Environment Setup

Our implementation mainly relies on `mmdetection3d==v0.17.1`.

**Step 1: Create conda environment**

```bash
conda create -n uctrack python=3.8 -y
conda activate uctrack
```

**Step 2: Install PyTorch**

```bash
# PyTorch 1.9.0, CUDA 11.1
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
```

**Step 3: Install OpenMMLab packages**

```bash
# Install mmcv-full
pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html

# Install mmdetection
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection && git checkout v2.24.1
pip install -r requirements/build.txt && pip install -e .
cd ..

# Install mmsegmentation
git clone https://github.com/open-mmlab/mmsegmentation.git
cd mmsegmentation && git checkout v0.20.2
pip install -e .
cd ..

# Install mmdetection3d
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d && git checkout v0.17.1
pip install -e .
cd ..
```

**Step 4: Install other dependencies**

```bash
pip install nuscenes-devkit==1.1.7 motmetrics==1.1.3 pycocotools==2.0.4
pip install hydra-core==1.1.1 omegaconf wandb seaborn
```

**Step 5: (Optional) Install SimpleTrack for BEV visualization**

```bash
git clone https://github.com/tusen-ai/SimpleTrack
cd SimpleTrack && pip install -e .
```

> **Note:** Do not use higher versions of `motmetrics`, as it will cause `nuscenes-devkit` bugs (known dependency issue).

## Model Checkpoints

Download the pretrained model checkpoints and place them in `./ckpts/`:

| Model | Description | Download |
|-------|-------------|----------|
| `fcos3d_vovnet_imgbackbone-remapped.pth` | Pretrained image backbone | [Google Drive](TODO) |
| `f1_q5_e12.pth` | Stage 1 checkpoint (800x320) | [Google Drive](TODO) |
| `f1_q5_fullres_e24.pth` | Stage 1 checkpoint (1600x640) | [Google Drive](TODO) |
| `f1_detr3d_fullres_e24.pth` | DETR3D backbone checkpoint | [Google Drive](TODO) |

```bash
mkdir -p ckpts
# Download checkpoints and place them in ./ckpts/
```

## Dataset Preparation

### 1. Download nuScenes

Download the [nuScenes dataset](https://www.nuscenes.org/download) and soft-link it to `./data/nuscenes`:

```bash
ln -s /path/to/nuscenes ./data/nuscenes
```

The data structure should look like:

```
data/nuscenes/
├── v1.0-trainval/
├── v1.0-test/
├── v1.0-mini/
├── samples/
├── sweeps/
└── maps/
```

### 2. Generate Info Files

You can either download our pre-processed files or generate them yourself.

**Option A: Download pre-processed files**

Download the info files and extract them to `./data/nuscenes/`.

**Option B: Generate info files**

For training and validation splits (~3 hours):

```bash
python tools/create_data.py nuscenes-tracking \
    --root-path ./data/nuscenes \
    --out-dir ./data/nuscenes \
    --extra-tag tracking_forecasting \
    --version v1.0 \
    --forecasting
```

For mini splits (~3 minutes):

```bash
python tools/create_data.py nuscenes-tracking \
    --root-path ./data/nuscenes \
    --out-dir ./data/nuscenes \
    --extra-tag tracking_forecasting \
    --version v1.0-mini \
    --forecasting
```

For test split:

```bash
python tools/create_data.py nuscenes-tracking-test \
    --root-path ./data/nuscenes \
    --out-dir ./data/nuscenes \
    --extra-tag tracking_forecasting \
    --version v1.0 \
    --forecasting
```

After preparation, the data structure should look like:

```
data/nuscenes/
├── v1.0-trainval/
├── v1.0-test/
├── v1.0-mini/
├── samples/
├── sweeps/
├── maps/
├── tracking_forecasting_infos_train.pkl
├── tracking_forecasting_infos_val.pkl
├── tracking_forecasting_infos_test.pkl
├── tracking_forecasting-mini_infos_train.pkl
└── tracking_forecasting-mini_infos_val.pkl
```

## Training

### Single GPU Training

```bash
python tools/train.py CONFIG_PATH --work-dir WORK_DIR
```

### Multi-GPU Training

```bash
bash tools/dist_train.sh CONFIG_PATH NUM_GPUS --work-dir WORK_DIR
```

### Example

Train UC-Track with 800x320 resolution on 8 GPUs:

```bash
bash tools/dist_train.sh projects/configs/tracking/petr/f3_q500_800x320.py 8 --work-dir ./work_dirs/f3_petr_800x320
```

### Configuration Files

We provide several configuration files in `projects/configs/tracking/`:

| Config                         | Resolution | Backbone |
| ------------------------------ | ---------- | -------- |
| `petr/f3_q500_800x320.py`    | 800x320    | PETR     |
| `petr/f3_q500_1600x640.py`   | 1600x640   | PETR     |
| `detr3d/f3_q500_800x320.py`  | 800x320    | DETR3D   |
| `detr3d/f3_q500_1600x640.py` | 1600x640   | DETR3D   |

## Evaluation

### Run Evaluation

```bash
python tools/test_tracking.py CONFIG_PATH CHECKPOINT --jsonfile_prefix SAVE_DIR --eval bbox
```

### Example

Evaluate a trained model:

```bash
python tools/test_tracking.py \
    projects/configs/tracking/petr/f3_q500_800x320.py \
    ./work_dirs/f3_petr_800x320/final.pth \
    --jsonfile_prefix ./work_dirs/f3_petr_800x320/results \
    --eval bbox
```

> **Note:** 3D MOT requires sequential inference on all frames, so distributed inference is not supported currently.

## Visualization

We provide several visualization tools in `tools/video_demo/`.

### 1. Multi-Camera Tracking Video

Visualize tracking results on multi-camera images:

```bash
python tools/video_demo/cam_demo.py \
    --data_infos_path INFO_FILE_PATH \
    --result TRACKING_RESULT_JSON \
    --show-dir SAVE_DIR
```

**Example:**

```bash
python tools/video_demo/cam_demo.py \
    --data_infos_path ./data/nuscenes/tracking_forecasting_infos_val.pkl \
    --result ./work_dirs/f3_petr_800x320/results/results_nusc_tracking.json \
    --show-dir ./work_dirs/visualizations/
```

### 2. Bird's-Eye-View (BEV) Video

Visualize tracking results in BEV (requires SimpleTrack installed):

```bash
python tools/video_demo/bev.py CONFIG_PATH \
    --result TRACKING_RESULT_JSON \
    --show-dir SAVE_DIR
```

**Example:**

```bash
python tools/video_demo/bev.py \
    projects/configs/tracking/petr/f3_q500_800x320.py \
    --result ./work_dirs/f3_petr_800x320/results/results_nusc_tracking.json \
    --show-dir ./work_dirs/visualizations/
```

### 3. BEV with Trajectory Prediction

Visualize BEV results with predicted future trajectories:

```bash
python tools/visualize_tracking_result.py CONFIG_PATH \
    --result TRACKING_RESULT_JSON \
    --show-dir SAVE_DIR
```

**Example:**

```bash
python tools/visualize_tracking_result.py \
    projects/configs/tracking/petr/f3_q500_800x320.py \
    --result ./work_dirs/f3_petr_800x320/results/results_nusc_tracking.json \
    --show-dir ./work_dirs/visualizations/
```

### 4. Combined Visualization

Generate combined visualization with both camera views and BEV:

```bash
python tools/demo_visualization.py \
    --data_infos_path INFO_FILE_PATH \
    --result TRACKING_RESULT_JSON \
    --show-dir SAVE_DIR
```

**Example:**

```bash
python tools/demo_visualization.py \
    --data_infos_path ./data/nuscenes/tracking_forecasting-mini_infos_val.pkl \
    --result ./work_dirs/f3_petr_800x320/results/results_nusc_tracking.json \
    --show-dir ./work_dirs/visualizations/
```

## Acknowledgements

This project is built upon the following open-source projects:

- [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [DETR3D](https://github.com/WangYueFt/detr3d)
- [PETR](https://github.com/megvii-research/PETR)
- [SimpleTrack](https://github.com/tusen-ai/SimpleTrack)

We thank the authors for their excellent work.

## License

This project is released under the [Apache 2.0 license](LICENSE).

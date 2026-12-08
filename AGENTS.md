# AGENTS.md

## Overview
Multi-model chest X-ray abnormality detection served with NVIDIA Triton Inference Server: one classification model (normal / abnormal) plus three detection models, each followed by a Python post-processing model, chained by an ensemble. Trained on the VinBigData / VinDr-CXR dataset (14 abnormality classes + "No finding"). Educational/research use only, not a medical device.

## Layout
- `triton_pipeline/` — the full Triton model repository: `models/{classification_model, detection_model_1..3, postprocess_1..3, ensemble_model}` (ONNX models + `config.pbtxt`; `postprocess_*/1/model.py` are Python-backend models), `Dockerfile` (Triton 23.02: gRPC 8004, HTTP 8005, metrics 8006), `run_infer.py` (gRPC client; reads a DICOM, applies VOI LUT, draws boxes), `utils.py`.
- `classification/` and `detection/` — standalone single-model Triton repositories with their own `Dockerfile` and `main.py` client (used before the ensemble was built).
- `onnx_runtime/` — `convert_2_onnx.py` (export to ONNX), `run_onnx.py` (local ONNX Runtime inference).
- `yte/` — training workspace and data: `data.py`, `loss.py`, `pipeline/` (classification + detection + predict, `configs/config1.yaml`), `csvs/` (annotation CSVs `train.csv`, `train_new.csv`, classification/YOLO splits: removed from the repo in 2026-12, kept local; `.gitignore` blocks them), image folders `data/`, `data_train/`, `data_val/`, `data_yolo_c1/{images,labels}` (local only, removed from the repo in 2026-12; `data_yolo_c1/data.yaml` is kept), `metrics.ipynb`, `runs/detect/` (YOLO training results).
- `yte2/` — second YOLO dataset/run: `train/` (`data_yolo/{images,labels}` local only, removed in 2026-12; `data_yolo/data.yaml` kept, `csv/` (annotation CSVs, removed from the repo in 2026-12), `runs/`) and `deploy/` (a Triton model repository + `utils.py`).
- The ~38,000 dataset JPEGs and YOLO label files, plus the Ultralytics `train_batch*`/`val_batch*`/`predict*` previews (they show dataset X-rays), were removed from HEAD in 2026-12 and are gitignored. They are still in git history, so a full clone is ~1.9 GB: clone with `--filter=blob:none` (partial clone) or `--depth 1`.

## Commands
- Build/run Triton: `cd triton_pipeline && docker build -t triton-cxr . && docker run --gpus all -p 8004:8004 -p 8005:8005 -p 8006:8006 -v $(pwd)/models:/models triton-cxr`.
- Client: `python triton_pipeline/run_infer.py --help` (needs `tritonclient[grpc]`, `pydicom`, `opencv-python`).
- Export: `python onnx_runtime/convert_2_onnx.py`.

## Rules
- Never commit patient data, raw DICOM or dataset annotations (`*.dcm`, `yte/csvs/**/*.csv` and `yte2/train/csv/` are gitignored; the sample `.dcm` and the annotation CSVs were removed from HEAD in 2026-12 but remain in git history). Respect the dataset's license — do not commit dataset images, labels or previews of them.
- Getting the data: VinDr-CXR from PhysioNet (credentialed access, https://physionet.org/content/vindr-cxr/) or the VinBigData Chest X-ray Abnormalities Detection competition on Kaggle; `train.csv` there has the columns `image_id,class_name,class_id,rad_id,x_min,y_min,x_max,y_max`. The split notebooks (`yte/test.ipynb`, `yte2/train/test.ipynb`) and `yte/preprocess_yolo.py` rebuild the other CSVs from it; `yte/preprocess.py`, `yte/preprocess_yolo.py` and `yte2/train/preprocess_yolo.py` convert the DICOMs into the JPEG/YOLO folders.
- The scripts' default `--image_path` points to a DICOM that is not in the repo; pass your own `.dcm` file.
- Do not commit `__pycache__`, `*.cache`, logs or `.bash_history` (gitignored; previously tracked ones were untracked).
- Scripts contain absolute paths from the original server (`/home/ubuntu/ductq/...`); use relative paths when editing.
- Keep model names in `config.pbtxt`, the ensemble and the client in sync.
- Do not run plain `git commit`/`git status`/`git diff` in a partial (blobless) clone of this repo: they download thousands of image blobs. Use `--filter=blob:none --no-checkout`, `git read-tree HEAD`, then plumbing (`hash-object`, `update-index`, `write-tree`, `commit-tree`).

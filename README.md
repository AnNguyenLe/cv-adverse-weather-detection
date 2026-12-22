# Real-Time CNN (Convolutional Neural Network) vs. Vision-Transformer Object Detection under Adverse Weather and Low-Light Conditions for Autonomous Driving

Reproducible codebase and living GitHub Pages report comparing three NMS-free (Non-Maximum Suppression) real-time 2D (two-dimensional) object detection paradigms — pure CNN (**YOLOv10** / You Only Look Once v10), hybrid CNN–Transformer (**RT-DETR** / Real-Time Detection Transformer), and DINOv2 ViT / Vision Transformer (**RF-DETR** / Roboflow Detection Transformer) — across **BDD100K** (Berkeley DeepDrive 100K), **DAWN** (Detection in Adverse Weather Nature), and **ExDark** (Exclusively Dark) on free-tier cloud GPUs (Graphics Processing Units).

- **Live Report Page:** `https://annguyenle.github.io/cv-adverse-weather-detection/`
- **Course Hub:** `https://annguyenle.github.io/ComputerVision_n_PerceptiveAI/`

## Repository Structure

```text
cv-adverse-weather-detection/
├── docs/
│   ├── index.html            # Living GitHub Pages report (seasonal themes + auto Night Reader mode)
│   ├── assets/style.css      # Responsive academic stylesheet + print styles
│   └── .nojekyll             # Serves static assets directly on GitHub Pages
├── src/                      # Detector wrappers, evaluation harness, and probing scripts
├── configs/                  # YAML (YAML Ain't Markup Language) experiment & split configs
├── notebooks/                # Free-tier cloud GPU runner notebooks (Colab / Kaggle)
├── report/                   # Summary PDF (Portable Document Format) report output
├── scripts/
│   └── check_env.py          # Python / OpenCV (Open Source Computer Vision Library) / PyTorch sanity check
├── requirements.txt          # Core Python dependencies
├── .gitignore                # Excludes raw datasets, model weights, checkpoints, and run caches
└── README.md
```

## Quickstart & Environment Check

```bash
git clone https://github.com/AnNguyenLe/cv-adverse-weather-detection.git
cd cv-adverse-weather-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/check_env.py
```

## Local Documentation Preview

```bash
python3 -m http.server 8002 --directory docs
# Open http://127.0.0.1:8002
```

## Reproducibility Notes

- Raw datasets (`BDD100K`, `DAWN`, `ExDark`) and model checkpoints (`*.pt`, `*.pth`, `*.onnx`) are excluded via `.gitignore` and never redistributed in this repository.
- Fixed random seeds, stratified split manifests, evaluation metrics — mAP (mean Average Precision), vulnerable-road-user recall, GFLOPs (Giga Floating-Point Operations), VRAM (Video Random Access Memory), and FPS (Frames Per Second) — are tracked under `configs/` and `src/`.

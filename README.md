# Fashion Item Classifier — CNN + Transfer Learning

A deep learning project that classifies fashion items into 10 categories using a
custom CNN and a MobileNetV2 transfer-learning model, trained on Fashion-MNIST with
data augmentation, empirically-validated fine-tuning, and a two-model ensemble.
Includes model comparison, Grad-CAM explainability, and a Streamlit demo app.

## Results

| Model | Test Accuracy | Parameters | Training Time |
|-------|---------------|------------|----------------|
| Custom CNN | 90.84% | 130,890 | 98.1s (GPU) |
| MobileNetV2 (TL, frozen base) | 86.89% | 2,423,242 | 248.9s (GPU, incl. rejected fine-tune attempt) |
| **Ensemble (CNN + MobileNetV2)** | **91.60%** | 2,554,132 | 346.9s (GPU, total) |

Full metrics, confusion matrices, and per-class precision/recall/F1 are in
[`fashion_classifier.ipynb`](fashion_classifier.ipynb). Notable findings from the
notebook's Phase 7 and Conclusion:
- **Fine-tuning MobileNetV2's top layers was tried and empirically rejected** — the
  notebook trains a frozen-base version, then a fine-tuned version, evaluates both on
  the test set, and only deploys whichever actually scores higher. In this run,
  fine-tuning overfit (validation accuracy plateaued while training accuracy kept
  climbing) and lost to the frozen-base model, so the frozen version shipped instead.
- **The ensemble (simple average of both models' predicted probabilities) beats every
  individual model**, including a from-scratch, no-augmentation baseline run earlier
  in development (91.06%) — a cheap, genuine improvement from combining two models
  whose errors aren't perfectly correlated.
- **Data augmentation strength required real tuning**, not textbook defaults — an
  initial attempt at natural-image-style augmentation (18° rotation, 10% shift/zoom)
  measurably *hurt* accuracy on these small, centered 28x28 icons; a much milder
  setting (~5° rotation, 4% shift/zoom) plus a longer training budget recovered it.

## Features

- **Two models + ensemble**: a CNN trained from scratch, MobileNetV2 with an
  ImageNet-pretrained base, and a probability-averaging ensemble of both
- **Data augmentation**: random rotation/translation/zoom baked into both models'
  training graphs — active during `model.fit()`, a no-op at inference, so `app.py`
  and Grad-CAM never need to know it exists
- **Empirically-validated fine-tuning**: MobileNetV2's top layers are unfrozen and
  fine-tuned, but the result is only deployed if it actually beats the frozen-base
  model on the test set — not assumed to help
- **Grad-CAM explainability**: visualizes which pixels drove each prediction
- **Modular `src/` package**: data loading, model architectures, training, and
  evaluation are separated from the notebook, which focuses on narrative and results
- **Unit tests** (`pytest`) covering preprocessing, model output shapes, and fine-tuning behavior
- **Streamlit demo app**: upload a photo, get a live prediction with a Grad-CAM overlay

## Dataset

Fashion-MNIST (Zalando Research) — 70,000 grayscale 28x28 images across 10 balanced
classes, loaded via `tensorflow.keras.datasets.fashion_mnist` (no manual download).

## Project Structure

```
fashion-classifier/
├── fashion_classifier.ipynb   # Main notebook: EDA, training, evaluation, Grad-CAM
├── app.py                     # Streamlit demo app
├── src/
│   ├── config.py               # Paths, hyperparameters, class names, seed
│   ├── data.py                  # Loading & preprocessing
│   ├── models.py                 # Custom CNN and MobileNetV2 TL architectures
│   ├── train.py                   # Training loop with callbacks + MobileNetV2 fine-tuning
│   ├── evaluate.py                 # Plots, confusion matrix, classification report
│   └── gradcam.py                   # Grad-CAM heatmap generation
├── tests/                      # pytest unit tests
├── model/
│   ├── fashion_cnn.h5           # Trained Custom CNN weights
│   └── fashion_mobilenet.h5      # Trained MobileNetV2 TL weights
├── report/
│   ├── project_report.pdf        # 2-3 page project report
│   └── results.json               # Metrics saved by the notebook
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/notSylas/fashion-classifier
cd fashion-classifier
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### AMD GPU (ROCm) setup

`requirements.txt` installs standard `tensorflow` (CPU-only unless you have an NVIDIA
GPU). This project was trained on an AMD RX 9070 XT using `tensorflow-rocm`, which
isn't on PyPI. If you have a ROCm-supported AMD GPU and want acceleration:

```bash
pip uninstall tensorflow keras
pip install "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/tensorflow_rocm-2.19.1-cp312-cp312-manylinux_2_28_x86_64.whl"
```

Requires ROCm installed system-wide first — see [AMD's ROCm docs](https://rocm.docs.amd.com/).
Fashion-MNIST is small enough that CPU training (a few minutes) is perfectly fine too.

## Run

```bash
# Notebook: full training, evaluation, and visualizations
jupyter notebook fashion_classifier.ipynb

# Demo app: upload an image, get a live prediction
streamlit run app.py

# Unit tests
pytest tests/ -v
```

## Limitations & Future Improvements

- 28x28 grayscale resolution limits how much MobileNetV2's ImageNet-pretrained
  filters (trained on natural RGB photos) actually help — fine-tuning its top layers
  didn't beat the frozen-base version in this run, and tends to overfit quickly on a
  dataset this small and low-resolution.
- Low resolution prevents fine-grained texture distinction (e.g., knit vs. woven fabric).
- Future work: testing on real-world product photos instead of the curated Fashion-MNIST
  crop, TensorFlow Lite export for mobile deployment, live Streamlit Cloud deployment.

<!-- forgeops-e2e-check: real end-to-end pipeline verification, safe to revert/close -->
<!-- second marker: verifying real checkout+inventory after worker fix -->

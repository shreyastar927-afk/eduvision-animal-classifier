# EduVision Animal Classifier

A MobileNetV2 image classifier that recognises **15 animals plus a background class** (16 classes).
It's part of *EduVision*, a child-education system that will run on an FPGA board (PYNQ-Z2).

**Result: 94.6 % accuracy on the held-out test set (457 / 483 images)**. The target was > 90 %.
The correct animal is among the model's top 3 guesses for 99.6 % of test images.

Classes: bear, cat, cow, deer, dog, elephant, giraffe, goat, horse, lion, monkey, rabbit, sheep, tiger, zebra, background.

![Example predictions on unseen test images](results/test_predictions.png)

## Quick start

```bash
pip install -r requirements.txt

# predict any image: class + confidence + top 3
python src/predict.py models/best_model.pt path/to/image.jpg
# e.g.  image.jpg: zebra (100.0%)  | top-3: zebra 100.0%, cat 0.0%, tiger 0.0%
```

Add `--show` to display each image with its prediction.

### Live webcam demo

Hold an animal, or a picture of one, inside the green box. The window shows the predicted animal, its confidence and the top 3 guesses, updated live.
If confidence is below 60 % it shows **"Not sure - show the picture again"** instead.

```bash
pip install onnxruntime opencv-python numpy pillow   # light install, no PyTorch needed
python src/webcam_demo.py
```

* **Keys:** `q` quits, `s` saves a snapshot to `snapshots/`, `f` switches between the box and the full camera frame.
* **Options:**
  * `--camera 1` uses another camera
  * `--threshold 0.5` changes the "not sure" level
  * `--model models/best_model.pt` uses the PyTorch model
* **Without a camera:** `python src/webcam_demo.py --image photo.jpg`

The demo uses exactly the same preprocessing as training (verified: 457/483 on the test set, identical to `evaluate.py`).

## Repository layout

```
├── src/
│   ├── common.py      # split, preprocessing, augmentation, model builder
│   ├── prepare.py     # load the dataset with the saved split and cache resized images
│   ├── train.py       # training (all experiment options)
│   ├── evaluate.py    # test accuracy, per-class report, confusion matrix, prediction gallery
│   ├── predict.py     # predict new images with confidence
│   └── webcam_demo.py # live webcam demo (ONNX or PyTorch)
├── models/
│   ├── best_model.pt              # trained model (PyTorch)
│   └── animal_mobilenetv2.onnx    # same model in ONNX (for deployment)
├── data/
│   └── split.json     # exact train / val / test file lists (the images aren't included)
├── results/           # confusion matrix, prediction galleries, metrics
└── requirements.txt
```

## Dataset

3,213 images (200×200 RGB JPEG), one folder per class: 157–197 per animal and 500 background images.
The dataset was provided for the assignment and **isn't included in this repository**.

Split per class (stratified, seed 42): **train 2,247 / validation 483 / test 483 (70 / 15 / 15 %)**.
The exact lists are in `data/split.json`. The test set was used only for the final evaluation and never to choose settings.

## Method

1. **Preprocessing:** convert to RGB, resize to 224×224, normalise with ImageNet mean/std.
2. **Augmentation (training only):**
   * random resized crop (40–100 % of the image)
   * horizontal flip
   * rotation ±15°
   * colour jitter
   * random grayscale (10 %)
   * random erasing (25 %)
3. **Model:** MobileNetV2 pretrained on ImageNet (transfer learning). The 1000-class head is replaced by Dropout(0.2) → Linear(1280 → 16).
4. **Training:**
   * the first 14 feature blocks stay frozen; the last 5 blocks and the new classifier are trained
   * AdamW (weight decay 1e-4), one-cycle learning rate (5e-4 backbone, 1.5e-3 classifier)
   * label smoothing 0.1, batch size 32, 15 epochs
5. **Model selection:** configurations were compared on the validation set.
6. **Final model:** the chosen configuration retrained on train + validation (2,730 images), keeping the last epoch.

## Experiments

Validation accuracy on the 483 validation images (not used for training in these runs):

| Configuration | Epochs | Val acc | Train acc* | Outcome |
|---|---|---|---|---|
| Train only the new classifier (backbone frozen), medium aug | 12 | 92.3 % | 92.1 % | already > 90 % |
| Last 5 blocks + classifier, medium aug | 12 | 93.0 % | 99.4 % | starting to memorise |
| Whole network, medium aug | 12 | 91.5 % | 99.6 % | overfits |
| **Last 5 blocks + classifier, strong aug** | 15 | **93.2 %** | 96.8 % | **chosen** |
| + class-weighted loss | 15 | 91.9 % | – | not adopted |
| + MixUp / CutMix | 20 | 92.1 % | – | not adopted |
| Last 9 blocks + classifier, lower LR (3e-4) | 15 | 92.3 % | 97.7 % | not adopted |

\*Accuracy on augmented training images in the last epoch. A large gap above validation accuracy means the model is memorising.

**What worked:**
* **Transfer learning.** Even a frozen ImageNet backbone reaches 92 %.
* **Fine-tuning only the last blocks.** The early layers already detect generic edges and textures.
* **Strong augmentation.** It reduces memorising.
* **Training the final model on train + validation.** Test accuracy rose from 93.6 % to 94.6 %.

**What didn't:**
* Training the whole network (overfits with ~2,200 images).
* Class weighting.
* MixUp/CutMix (still improving at 20 epochs; may need much longer training).
* Unfreezing more blocks.

## Results (test set, 483 unseen images)

| Metric | Value |
|---|---|
| Accuracy | **94.6 %** (457 / 483) |
| Top-3 accuracy | 99.6 % |
| Correct when confidence ≥ 60 % | 98.3 % (86.5 % of images reach that confidence) |

| Class | Precision | Recall | | Class | Precision | Recall |
|---|---|---|---|---|---|---|
| bear | 96.2 % | 96.2 % | | horse | 84.4 % | 96.4 % |
| cat | 100 % | 93.1 % | | lion | 96.2 % | 96.2 % |
| cow | 92.6 % | 92.6 % | | monkey | 88.5 % | 85.2 % |
| deer | 91.7 % | 81.5 % | | rabbit | 96.3 % | 92.9 % |
| dog | 96.4 % | 96.4 % | | sheep | 96.0 % | 96.0 % |
| elephant | 96.4 % | 96.4 % | | tiger | 96.6 % | 100 % |
| giraffe | 100 % | 96.3 % | | zebra | 100 % | 100 % |
| goat | 90.9 % | 83.3 % | | background | 93.8 % | 100 % |

![Confusion matrix](results/confusion_matrix.png)

The weakest classes are **deer, goat and monkey**. Most errors are between similar-looking four-legged animals (goat ↔ deer ↔ sheep).
All misclassified test images are in [`results/test_errors.png`](results/test_errors.png).

## Reproducing

```bash
pip install -r requirements.txt
python src/prepare.py --data path/to/dataset            # uses data/split.json
python src/train.py --trainval                          # final model -> runs/partial_strong_e15_trainval.pt
python src/evaluate.py runs/partial_strong_e15_trainval.pt
```

Experiments, for example: `python src/train.py --config head --aug medium --epochs 12` (keeps the epoch with the best validation accuracy).
Training takes roughly 25 minutes on a 2-core CPU and a few minutes on a GPU.

**Note on ImageNet weights:** by default `train.py` downloads torchvision's official MobileNetV2 ImageNet weights (`IMAGENET1K_V1`).
The reported model was trained from equivalent ImageNet MobileNetV2 weights published in the [`d-li14/mobilenetv2.pytorch`](https://github.com/d-li14/mobilenetv2.pytorch) repository (same architecture, different training run), because the official download wasn't reachable from the training machine.
Retraining with the official weights may give slightly different numbers, roughly ±1 %.
To use a local weights file instead: `--weights path/to/weights.pth`.

## Limitations and next steps

* **Small test set.** One image = 0.2 %, so differences under ~1 % are within noise.
* **Unfamiliar photos.** On a separate check with photos from other sources, accuracy on the harder farm and wild classes (cow, deer, goat, horse, monkey, sheep) was about 90 %. Goat was the weakest.
* **Animals outside the 15 classes** are forced into one of the 16 classes. A confidence threshold ("not sure, show the card again") is a planned safeguard.
* **FPGA deployment** (8-bit quantisation, speed on the PYNQ-Z2) isn't done yet. `models/animal_mobilenetv2.onnx` is the starting point.
* **Deployment preprocessing must match:** RGB channel order, resize to 224×224, ImageNet normalisation.

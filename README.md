# EduVision Animal Classifier

A MobileNetV2 image classifier that recognises **15 animals plus a background class** (16 classes).
It's part of *EduVision*, a child-education system that will run on an FPGA board (PYNQ-Z2).

| Test set | Accuracy | Top-3 |
|---|---|---|
| Provided test set (483 held-out images) | **94.4 %** (456 / 483) | 98.6 % |
| New-photo test set (1,701 photos from images.cv and other sources) | **95.5 %** (1,624 / 1,701) | 99.0 % |

The target was > 90 %. The current model is trained on the provided dataset plus 1,729 extra photos downloaded from images.cv, including bears
(see [Improving the model with images.cv](#improving-the-model-with-imagescv)).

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

The demo uses exactly the same preprocessing as training: it gives the same test results as `evaluate.py`.

## Repository layout

```
├── src/
│   ├── common.py          # split, preprocessing, augmentation, model builder
│   ├── prepare.py         # load the provided dataset with the saved split, cache resized images
│   ├── prepare_extra.py   # cache the extra photos listed in data/extra_photos.json
│   ├── train.py           # training (all experiment options)
│   ├── evaluate.py        # provided test set: accuracy, per-class report, confusion matrix, galleries
│   ├── evaluate_extra.py  # new-photo test set: accuracy overall and per class
│   ├── predict.py         # predict new images with confidence
│   └── webcam_demo.py     # live webcam demo (ONNX or PyTorch)
├── notebooks/
│   └── download_images_cv.ipynb   # download extra training images from images.cv
├── models/
│   ├── best_model.pt              # trained model (PyTorch)
│   └── animal_mobilenetv2.onnx    # same model in ONNX (for deployment)
├── data/
│   ├── split.json         # provided dataset: exact train / val / test file lists
│   └── extra_photos.json  # extra photos: which were used for training and which for the new-photo test set
├── results/               # confusion matrix, prediction galleries, metrics
└── requirements.txt
```

Images aren't included in this repository; the lists in `data/` say exactly which ones were used.

## Dataset

**Provided dataset:** 3,213 images (200×200 RGB JPEG), one folder per class: 157–197 per animal and 500 background images.
Split per class (stratified, seed 42): **train 2,247 / validation 483 / test 483 (70 / 15 / 15 %)**, listed in `data/split.json`.
The test set was used only for final evaluations and never to choose settings.

**Extra photos (images.cv):** see [below](#improving-the-model-with-imagescv).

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
6. **Final model:** the chosen configuration retrained on train + validation + the extra images.cv training photos (4,459 images), keeping the last epoch.

## Experiments (provided dataset)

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
* **Training the final model on train + validation.** Provided-test accuracy rose from 93.6 % to 94.6 %.

**What didn't:**
* Training the whole network (overfits with ~2,200 images).
* Class weighting.
* MixUp/CutMix (still improving at 20 epochs; may need much longer training).
* Unfreezing more blocks.

## Improving the model with images.cv

### 1. Downloading

`notebooks/download_images_cv.ipynb` downloads labelled photos from [images.cv](https://images.cv) with the official `imagescv` package. No manual downloading is needed.

1. Create an images.cv account and generate an API key (Dashboard → API keys).
2. Open the notebook in Jupyter or VS Code and run the cells in order. The key is asked for with a hidden prompt, or read from the `IMAGESCV_API_KEY` environment variable. Never put the key in the notebook or the repository.

What the notebook does:
* finds the images.cv dataset for each class. Overrides are possible, including a mix of several datasets for one class.
* downloads it and keeps up to `MAX_PER_CLASS` images per class (300)
* sorts them into `images_cv_extra/animals_<class>/`, named like the training dataset
* shows a preview grid per class
* optionally flags copies of images you already have, with a perceptual hash. In a test it caught 99 % of resized copies with no false alarms, but it doesn't catch crops.
* zips the result

images.cv has no single "bear" dataset, so bear is a mix of 180 brown, 70 American black and 50 polar bear photos, matching the original bear class.

### 2. Cleaning

Of the 4,500 downloaded photos (300 for each of 15 animals):

* **Copies removed: 879.** Many images.cv photos are already in the provided dataset, as resized copies, including **92 copies of provided test images**. Others were in an earlier download.
  * Duplicates were found with MobileNetV2 feature similarity (≥ 0.92) plus ORB keypoint matching (≥ 10 consistent matches), which also catches crops.
  * Copies were removed from the provided dataset and from earlier extra photos.
* **Unsuitable images removed: 391,** after checking every remaining image by eye.
  * cartoons, drawings, toys, statues, logos, text, edited images
  * wrong animals, for example antelopes in *deer*, sheep, llamas and dogs in *goat*, an ostrich in *giraffe*, a fox and a heron in *rabbit*, tarsiers and lemurs in *monkey*
  * bears hidden in grass or snow
* **Sheep:** most of the sheep download was near-identical close-ups of sheep faces through pen bars (frames of one recording), so only the 64 varied sheep photos were kept (204 removed).

**Result: 3,026 new photos.** Look-alike photos were grouped, then each class was split in half:
* about half for **training** (1,729 training photos, incl. 213 from an earlier images.cv download)
* the other half, together with earlier extra test photos, forms a **new-photo test set** that the model never trains on

The new-photo test set was then cleaned once more:
* repeated photos merged into one
* mislabelled photos removed (for example a nilgai labelled *deer*, goats labelled *cow*)
* wild goats (ibex, chamois, mountain goats) removed, so *goat* means farm goats

That leaves **1,701 photos**. Both lists are in `data/extra_photos.json`.

### 3. Fair before/after tests

Each change was trained on the provided training split plus the extra photos, then compared on the new-photo test set and the validation set.
The rule for each change was fixed before training.

| Change | Result | Adopted? |
|---|---|---|
| + images.cv photos (14 animals) | new-photo test 92.0 % → 94.5 %, validation 93.2 % → 93.6 %; **goat 69 % → 90 %** (measured before the test set was cleaned) | yes |
| + bears (131) | bear on new photos 88 % → 96 %, overall unchanged | yes |
| + 295 more images.cv goats | goat didn't improve, horse and deer got worse | no |
| farm goats only (wild goats removed from goat training) | goat unchanged; deer and overall better | no (goat was the target) |
| + uploaded Open Images goats (94) | 72 were copies; of the rest only ~5 were farm goats | too few to test |
| + 90 goats from a goat-health dataset (934 files, only 132 distinct) | goat unchanged, overall −0.5 points | no |

**Goat:** the images.cv photos fixed most of the goat problem (78 % → about 93 % on farm-goat photos). Three further goat sources didn't help.
The remaining goat errors are a handful of hard photos, like a goat on a person's back, unusual close-ups, and goats that look like sheep or deer.

### 4. Final model

| | Provided data only | + images.cv | **+ images.cv + bears (current)** |
|---|---|---|---|
| Provided test set (483) | 94.6 % | 95.0 % | 94.4 % |
| New-photo test set (1,701) | 93.4 %* | 94.8 % | **95.5 %** |
| Bear on new photos | 91 %* | 86 % | **96 %** |
| Goat on new farm-goat photos | 78 %* | 93 % | 93 % |

\*Trained on the provided training split only. Differences on the provided test set (± 3 images) are within noise; the new-photo test set is 3.5× larger and more reliable.

## Results of the current model

**Provided test set (483 unseen images):** accuracy **94.4 %**, top-3 98.6 %.
When confidence is ≥ 60 % (89 % of images), the model is right 98.6 % of the time; on the new-photo test set, 99.5 %.

| Class | Precision | Recall | | Class | Precision | Recall |
|---|---|---|---|---|---|---|
| bear | 100 % | 92.3 % | | horse | 90.0 % | 96.4 % |
| cat | 96.2 % | 86.2 % | | lion | 100 % | 96.2 % |
| cow | 89.7 % | 96.3 % | | monkey | 89.3 % | 92.6 % |
| deer | 92.3 % | 88.9 % | | rabbit | 100 % | 89.3 % |
| dog | 96.4 % | 96.4 % | | sheep | 92.0 % | 92.0 % |
| elephant | 93.1 % | 96.4 % | | tiger | 96.4 % | 96.4 % |
| giraffe | 100 % | 96.3 % | | zebra | 96.8 % | 100 % |
| goat | 80.0 % | 83.3 % | | background | 96.2 % | 100 % |

![Confusion matrix](results/confusion_matrix.png)

**New-photo test set (1,701 photos):** accuracy **95.5 %**. By class:
bear 96.2 %, cat 95.7 %, cow 92.7 %, deer 92.0 %, dog 95.0 %, elephant 97.0 %, giraffe 94.4 %, goat 93.1 %, horse 92.7 %, lion 94.9 %, monkey 95.2 %, rabbit 97.7 %, sheep 93.5 %, tiger 98.6 %, zebra 100 %.
It has no background photos.

Weakest classes: **goat** (the provided test set has 24 goats, some of them wild goats), **deer** and **cat**. Most errors are between similar-looking farm animals.
All misclassified provided-test images are in [`results/test_errors.png`](results/test_errors.png).

## Reproducing

```bash
pip install -r requirements.txt
python src/prepare.py --data path/to/dataset                 # provided dataset, uses data/split.json
python src/prepare_extra.py --images_cv_extra notebooks/images_cv_extra \
    --animal_extra_train path/to/animal_extra_train --animals90 path/to/animals90   # extra photos
python src/train.py --trainval --extra data/extra_train.pt   # final model
python src/evaluate.py runs/partial_strong_e15_trainval_extra.pt
python src/evaluate_extra.py runs/partial_strong_e15_trainval_extra.pt
```

Without the extra photos, `python src/train.py --trainval` trains the previous model (provided data only).
Experiments, for example: `python src/train.py --config head --aug medium --epochs 12` (keeps the epoch with the best validation accuracy).
Training on all 4,459 images takes about 50 minutes on a 2-core CPU, and a few minutes on a GPU.

**Note on ImageNet weights:** by default `train.py` downloads torchvision's official MobileNetV2 ImageNet weights (`IMAGENET1K_V1`).
The reported models were trained from equivalent ImageNet MobileNetV2 weights published in the [`d-li14/mobilenetv2.pytorch`](https://github.com/d-li14/mobilenetv2.pytorch) repository (same architecture, different training run), because the official download wasn't reachable from the training machine.
Retraining with the official weights may give slightly different numbers, roughly ±1 %.
To use a local weights file instead: `--weights path/to/weights.pth`.

## Limitations and next steps

* **Goat** is the weakest class. More internet photos didn't help further; real photos from the actual camera setup would.
* **Animals outside the 15 classes** are forced into one of the 16 classes. The webcam demo's confidence threshold ("not sure, show the picture again") is a partial safeguard.
* **Licences:** images.cv reports mixed or unknown licences for most of these datasets. Check before publishing the images themselves; this repository only lists file names.
* **FPGA deployment** (8-bit quantisation, speed on the PYNQ-Z2) isn't done yet. `models/animal_mobilenetv2.onnx` is the starting point.
* **Deployment preprocessing must match:** RGB channel order, resize to 224×224, ImageNet normalisation.

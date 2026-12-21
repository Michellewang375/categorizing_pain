# categorizing_pain

Experiments in **classifying pain from facial expressions**. The project started from facial *emotion* recognition (FER2013 style, 48×48 grayscale faces). It added a "pain" class to that, then moved on to grading pain into **five levels**: no pain, mild, moderate, severe and very severe. Several approaches are tried along the way:

| Approach | Folder | Framework | Task |
|---|---|---|---|
| Linear SVM baseline | `Code/` | scikit-learn | Pain level from raw 48×48 pixels |
| Small VGG / ResNet CNNs | `VGG/` | TensorFlow 1.x | 7 emotions + pain (8 classes) |
| Small VGG CNN | `painrankdata/` | TensorFlow 1.x | 5 pain levels |
| ResNet-50 transfer learning | `deep-learning/` | PyTorch | 5 pain levels (best: **0.890** validation accuracy) |
| Reference-based pain detector | `pain_detector/` | PyTorch | Continuous PSPI pain score vs. neutral reference frames |

The helper scripts that prepare the data are in `predata/` and `pain(ind)/`.

> **Data and weights are not included.** Face images, the pixel CSV/NPY files built from them, and model checkpoints are left out on purpose (see `.gitignore`). The code expects them at the paths described below.

## Data pipeline

```
raw face images (.png)
   │  pain(ind)/imgtocsv.py      → grayscale, resize to 48×48, one CSV row per image:
   │                               "emotion,pixel,Usage" (FER2013 format)
   ▼
FER2013-style CSV (emotions 0–6 + pain = 7)
   │  predata/csvtoimg.py        → turns the CSV rows back into .jpg files, sorted into
   │                               <Usage>/<class>/ folders (Training / PublicTest / PrivateTest)
   ▼
image folders  →  VGG/train_vgg.py, VGG/train_resnet.py, …
```

- **`predata/opencvfindface.py`, `predata/dilib.py`**: data cleaning. They run OpenCV's Haar cascade (`haarcascade_frontalface_default.xml`) over a folder and **delete** any image with no face detected. `dilib.py` also has a dlib HOG face-detector demo. ⚠️ These delete files in place, so run them on a copy.
- **`predata/opencvdata.py`**: opens the webcam and shows a mirrored live feed (press Esc to quit). It's a quick camera test.
- **`Code/fixdata.py`**: converts a label CSV (`levellab.csv`) to `.npy` for the SVM.
- **`main.py`**: a workflow outline (in Chinese), not runnable code. Translated, the plan is:
  1. Collect, augment and preprocess the data: convert to grayscale, clean out bad samples, normalize.
  2. Write the code: imports, load the data, train/test split, define the model and hyperparameters, log accuracy and loss, then plot with matplotlib.
  3. Run a statistical analysis of the results in SPSS.

## Approaches

### `Code/`: SVM baseline
`emotionrecon.py` loads flattened 48×48 pixel vectors (`painlevel.npy`) and pain-level labels (`levellab.npy`). It makes an 80/20 split and trains a **linear SVC** (one-vs-one, `C=2e-7`). Then it prints the test accuracy and saves the model as `svm_1.pk1`.

### `VGG/`: emotion + pain CNNs (TensorFlow)
- **`model_vgg.py`**: a compact VGG-style network for 48×48×1 input. It has four conv(3×3)+max-pool stages (16→32→64→128 filters), then fully connected layers built as convolutions (1024 → 1024 → classes) with dropout, and finally softmax.
- **`model_resnet.py`**: a small ResNet with 2 stem convolutions and four stages of residual blocks (16/32/64/128 channels, `n` blocks each). It uses zero-padded shortcuts, L2 regularization and global average pooling before the FC layer.
- **`train_vgg.py`**: trains the VGG on `data/Training/<0-7>/` and validates on `data/PrivateTest/`. The 8 classes are anger, disgust, fear, happy, sad, surprised, normal and pain. Settings: Adam, learning rate 1e-4 with exponential decay, batch size 200, 50 epochs × 1000 steps. It saves a checkpoint per epoch to `model/vgg/` and writes TensorBoard summaries to `summary/`.
- **`train_resnet.py` / `test_resnet.py` / `test_vgg.py`**: the same setup for the ResNet, and evaluation on a test folder. These use the original **7** FER2013 emotion labels.
- **`video_test.py`**: runs the trained ResNet on a video. It finds faces with `face_recognition`, classifies each one, draws boxes with labels, and writes `emotion_test_result.avi`.

### `painrankdata/`: VGG for pain levels
This is the same VGG model and training loop as `VGG/`, retargeted to **5 pain levels**. Classes 0–4 are no pain, mild, moderate, severe and very severe. It reads `.png` images from `data/train/` and `data/test/`.

### `deep-learning/`: ResNet-50 pain-level classifier (PyTorch)
- **`models/ResNet.py`**: ResNet-34/50/101 and ResNeXt definitions, the standard torchvision architecture.
- **`train.py`**: loads ImageNet-pretrained ResNet-50 weights (`pretrained/resnet50-19c8e357.pth`) and replaces the final layer with a 5-class head. It fine-tunes on `datasets/paindata/{train,test}` (an `ImageFolder` layout) with 240×352 inputs, random flips, Adam at a learning rate of 1e-4, batch size 4 and 100 epochs. It logs to `logs/` and TensorBoard, and saves a checkpoint each time validation accuracy improves.
- **`evaluate.py`**: reports accuracy, macro precision, recall and F1, and a confusion-matrix plot on the test split.
- **`predict.py`**: classifies individual images (by default the Delaware Pain Database test faces) and shows the predicted class and confidence.
- **`class_indices.json`**: maps class index to name (0 mild, 1 moderate, 2 nopain, 3 severe, 4 very_severe).

**Results.** There were about 790 training and 109 test images. `logs/classification.log` shows training accuracy reaching about 99–100%. The best checkpoint reached **0.890 validation accuracy at epoch 14**. After that, validation accuracy swings between about 0.74 and 0.89, which suggests overfitting on this small dataset.

`results/results.xlsx` applies the model to 29 Delaware Pain Database images: 6 participants, one woman and one man each from the Asian, Black and White groups. It lists the predicted class and confidence for each image, so the model's behavior can be compared across demographic groups. The predictions vary a lot by participant. For example, the Asian female participant is mostly predicted as *no pain*, while every image of the White male participant is predicted as *severe*.

### `pain_detector/`: reference-based pain estimator
This is a continuous pain estimator, with added comments. It appears to be adapted from the comparative pain-detection model of Rezaei et al. (UNBC-McMaster + University of Regina datasets).

- **`pain_detector.py`** (`PainDetector`): detects 68 facial landmarks with `face_alignment` (FAN). It aligns the face with a similarity transform, then a piecewise-affine warp to a mean face shape. It crops to 160×160 grayscale and applies CLAHE.
- **`models/comparative_model.py`** (`ConvNetOrdinalLateFusion`): a CNN that feeds the target frame and a **neutral reference frame** of the same person through shared convolution layers. It subtracts the two feature maps and predicts a **PSPI pain score**, the Prkachin and Solomon Pain Intensity scale.
- **`test.py`**: adds 3 reference frames, predicts the PSPI score of a target frame (averaged over the references and clipped at ≥ 0), and can benchmark FPS. Use `-unbc_only` to load the checkpoint trained only on UNBC.
- It needs `standard_face_68.npy`, `checkpoints/…/model_epoch*.pt` and `example_frames/`. None of these are in this repo.

## Setup

The TensorFlow code (`VGG/`, `painrankdata/`) targets **TensorFlow 1.x** (`VGG/requirements.txt`: TF 1.13.1, opencv-python 4.1, face_recognition 1.2.3, numpy 1.16). The PyTorch code needs:

```bash
pip install torch torchvision tensorboard tqdm scikit-learn matplotlib pillow opencv-python face-alignment scikit-image
```

Many scripts have hard-coded absolute paths like `/Users/michellewang/Desktop/...`. Update these to your own data location.

## Known issues

- **TensorFlow version mix:** `model_vgg.py` and the training scripts import `tensorflow._api.v2.compat.v1`, which only exists in TF 2. But `model_resnet.py` and `video_test.py` use TF 1-only APIs (`tf.layers`, `tf.contrib`, `tf.placeholder`). The two groups can't run in the same environment as written.
- **Double softmax in the VGG:** `VGG.predict` ends with `tf.nn.softmax`, and the training loss then applies `softmax_cross_entropy_with_logits` again. Return the raw logits from the model instead.
- **Label sets don't match:** `train_vgg.py` trains on 8 classes, but `test_vgg.py` builds the model with 7 classes and reads `datasets/test`. It will fail to restore the 8-class checkpoint.
- **`painrankdata/`:** the test folder on disk is named `test ` with a trailing space, but the script reads `data/test`.
- **ResNet-50 model selection:** the "test" split is also the split used to pick the best checkpoint, so the 0.890 figure is optimistic. Vertical flips during training produce upside-down faces, which aren't realistic.
- **SVM:** `C=2e-7` is very strong regularization. It is probably worth tuning.
- **`pain_detector.py`:**
  - `ValueError(...)` is created but never `raise`d.
  - `np.int` was removed in NumPy ≥ 1.24, so use `int`.
  - The code crashes if no face is found (`landmarks` is `None`).
  - Newer `face_alignment` versions rename `LandmarksType._2D` to `TWO_D`.
- **Face-cleaning scripts:** they compare a NumPy array to `()`, and remove items from a list while looping over it by index, which skips some images.
- **`opencvdata.py`:** `cv.destoryAllWindows()` is misspelled (`destroyAllWindows`).

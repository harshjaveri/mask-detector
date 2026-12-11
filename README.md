# Face Mask Detector

Face mask classifier using MobileNetV2 transfer learning on top of OpenCV's pre-trained Caffe SSD face detector. Detects faces in images or webcam frames and labels each face as `Mask` or `No Mask`.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the sample dataset (~1,376 images from `prajnasb/observations`) into `dataset/`:

```bash
python prepare_dataset.py
```

If you want to use your own data instead, organize images into:

```text
dataset/
  with_mask/
  without_mask/
```

## Usage

### Train

```bash
python mask_detector.py train
```

Optional flags:
- `--dataset`: path to the dataset root (default: `dataset`)
- `--model`: output model path (default: `mask_detector.h5`)

Training skips duplicate files and pre-augmented `augmented_image_*` copies, uses a group split by base image ID to avoid train/val leakage, and writes the trained model plus `training_curves.png`.

### Predict on an image

```bash
python mask_detector.py predict path/to/photo.jpg
```

Optional flags:
- `--model`: path to a trained model (default: `mask_detector.h5`)
- `--output`: output image path (default: `output_<filename>` in the current directory)

On the first inference run, `deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel` are downloaded next to `mask_detector.py` if they are not already present.

### Webcam

```bash
python mask_detector.py webcam
```

Optional flags:
- `--model`: path to a trained model (default: `mask_detector.h5`)
- `--camera`: camera device index (default: `0`)

Press `Q` or `Esc` (or close the window) to exit.

## Project Files

- `mask_detector.py` - dataset loading, training, single-image inference, and webcam loop
- `prepare_dataset.py` - downloads and unpacks the sample dataset
- `requirements.txt` - Python package requirements

## Notes

- Training constants (`INIT_LR`, `EPOCHS`, `BATCH_SIZE`) are at the top of `mask_detector.py`.
- If you unfreeze `MobileNetV2` (`base.trainable = True`) to fine-tune deeper layers, lower the learning rate (around `1e-5`) and keep `BatchNormalization` layers in inference mode so small batches do not corrupt their running statistics.

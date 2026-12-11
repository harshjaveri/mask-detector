"""Face mask detector using MobileNetV2 and OpenCV's Caffe SSD face detector."""

import argparse
import hashlib
import os
import shutil
import urllib.request

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

INIT_LR = 1e-4
EPOCHS = 20
BATCH_SIZE = 32
IMG_SIZE = 224
DATASET_DIR = "dataset"
MODEL_PATH = "mask_detector.h5"
CLASSES = ("with_mask", "without_mask")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/4.x/"
    "samples/dnn/face_detector/deploy.prototxt"
)
WEIGHTS_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/"
    "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
)


def _group_id(filename):
    stem = os.path.splitext(filename)[0]
    if stem.endswith("-with-mask"):
        return stem[: -len("-with-mask")]
    return stem


def load_dataset(dataset_dir):
    images, labels, groups = [], [], []
    seen_hashes = set()
    skipped_aug = 0
    skipped_dups = 0

    for class_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(dataset_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing class folder: {cls_dir}")

        for fname in sorted(os.listdir(cls_dir)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                continue
            # prajnasb/observations mixes pre-augmented files that leak across random splits
            if fname.startswith("augmented_image_"):
                skipped_aug += 1
                continue

            fpath = os.path.join(cls_dir, fname)
            if not os.path.isfile(fpath):
                continue

            with open(fpath, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            if digest in seen_hashes:
                skipped_dups += 1
                continue
            seen_hashes.add(digest)

            img = cv2.imread(fpath)
            if img is None:
                print(f"Warning: skipping unreadable image {fpath}")
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            images.append(preprocess_input(img.astype("float32")))
            labels.append(class_idx)
            groups.append(_group_id(fname))

    if not images:
        raise RuntimeError(f"No valid images found under {dataset_dir}")
    if len(set(labels)) < len(CLASSES):
        raise ValueError("Dataset must contain samples from every class")

    print(
        f"Loaded {len(images)} images "
        f"(skipped {skipped_dups} duplicates, {skipped_aug} pre-augmented files)"
    )
    return (
        np.array(images, dtype="float32"),
        keras.utils.to_categorical(labels, num_classes=len(CLASSES)),
        np.array(groups),
    )


def build_model(num_classes=len(CLASSES)):
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs=base.input, outputs=outputs)


def save_training_curves(history, out_path="training_curves.png"):
    epochs = range(1, len(history.history["loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history.history["loss"], label="train")
    ax_loss.plot(epochs, history.history["val_loss"], label="val")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()

    ax_acc.plot(epochs, history.history["accuracy"], label="train")
    ax_acc.plot(epochs, history.history["val_accuracy"], label="val")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved training curves to {out_path}")


def train(dataset_dir=DATASET_DIR, model_path=MODEL_PATH):
    print("Loading dataset...")
    data, labels, groups = load_dataset(dataset_dir)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, val_idx = next(splitter.split(data, labels, groups))
    train_x, val_x = data[train_idx], data[val_idx]
    train_y, val_y = labels[train_idx], labels[val_idx]
    print(f"Split: {len(train_x)} train, {len(val_x)} val")

    augment = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.06),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ]
    )
    train_ds = (
        tf.data.Dataset.from_tensor_slices((train_x, train_y))
        .shuffle(len(train_x), seed=42)
        .batch(BATCH_SIZE)
        .map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model(num_classes=len(CLASSES))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=INIT_LR),
        metrics=["accuracy"],
    )

    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
    )

    print("Training classifier head...")
    history = model.fit(
        train_ds,
        validation_data=(val_x, val_y),
        epochs=EPOCHS,
        callbacks=[lr_scheduler],
    )

    preds = np.argmax(model.predict(val_x, batch_size=BATCH_SIZE), axis=1)
    print(classification_report(val_y.argmax(axis=1), preds, target_names=CLASSES))

    model.save(model_path)
    print(f"Saved model to {model_path}")

    curves_path = os.path.join(
        os.path.dirname(os.path.abspath(model_path)), "training_curves.png"
    )
    save_training_curves(history, curves_path)
    return model


def _download_if_missing(url, dest_path, label):
    if os.path.exists(dest_path):
        return
    print(f"Downloading {label}...")
    tmp_path = dest_path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(
            tmp_path, "wb"
        ) as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def load_face_detector(model_dir=BASE_DIR):
    prototxt = os.path.join(model_dir, "deploy.prototxt")
    weights = os.path.join(model_dir, "res10_300x300_ssd_iter_140000.caffemodel")
    _download_if_missing(PROTOTXT_URL, prototxt, "face detector prototxt")
    _download_if_missing(WEIGHTS_URL, weights, "face detector weights")
    return cv2.dnn.readNet(prototxt, weights)


def detect_and_predict(frame, face_net, mask_net, conf_threshold=0.5):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        frame, scalefactor=1.0, size=(300, 300), mean=(104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    faces, locs = [], []
    for i in range(detections.shape[2]):
        if detections[0, 0, i, 2] < conf_threshold:
            continue

        x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        faces.append(preprocess_input(face.astype("float32")))
        locs.append((x1, y1, x2, y2))

    if not faces:
        return locs, np.empty((0, len(CLASSES)), dtype="float32")

    preds = mask_net.predict(np.array(faces, dtype="float32"), batch_size=32, verbose=0)
    return locs, preds


def draw_predictions(frame, locs, preds):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(3.5, w / 800.0))
    thickness = max(1, int(round(scale * 2)))
    box_thickness = max(2, int(round(scale * 2.5)))

    for (x1, y1, x2, y2), (mask_p, no_mask_p) in zip(locs, preds):
        has_mask = mask_p >= no_mask_p
        label = "Mask" if has_mask else "No Mask"
        color = (0, 200, 0) if has_mask else (0, 0, 220)
        text = f"{label}: {max(mask_p, no_mask_p) * 100:.1f}%"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

        pad = max(4, int(round(scale * 6)))
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
        text_x = max(2, min(x1, w - text_w - pad))
        if y1 - text_h - baseline - pad * 2 >= 0:
            bg_top = y1 - text_h - baseline - pad * 2
            bg_bottom = y1
            text_y = y1 - baseline - pad
        else:
            bg_top = y1
            bg_bottom = min(h, y1 + text_h + baseline + pad * 2)
            text_y = min(h - baseline - 2, y1 + text_h + pad)

        cv2.rectangle(
            frame,
            (text_x - 2, bg_top),
            (min(w, text_x + text_w + pad), bg_bottom),
            color,
            -1,
        )
        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def _resolve_model_path(model_path):
    if os.path.exists(model_path):
        return model_path
    fallback = os.path.join(BASE_DIR, model_path)
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError(f"Model file not found: {model_path}")


def predict_image(image_path, model_path=MODEL_PATH, output_path=None):
    face_net = load_face_detector()
    mask_net = load_model(_resolve_model_path(model_path), compile=False)

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    locs, preds = detect_and_predict(frame, face_net, mask_net)
    if not locs:
        print(f"No faces detected in {image_path}")
    else:
        draw_predictions(frame, locs, preds)

    out_path = output_path or f"output_{os.path.basename(image_path)}"
    cv2.imwrite(out_path, frame)
    print(f"Saved annotated image to {out_path}")
    return frame


def run_webcam(model_path=MODEL_PATH, camera_index=0):
    face_net = load_face_detector()
    mask_net = load_model(_resolve_model_path(model_path), compile=False)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    win_name = "Mask Detector (Q or Esc to quit)"
    print("Webcam running. Press Q or Esc to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            if w > 800:
                new_h = int(round(h * (800.0 / w)))
                frame = cv2.resize(frame, (800, new_h), interpolation=cv2.INTER_AREA)

            locs, preds = detect_and_predict(frame, face_net, mask_net)
            draw_predictions(frame, locs, preds)

            cv2.imshow(win_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Face mask detector")
    sub = parser.add_subparsers(dest="cmd")

    p_train = sub.add_parser("train", help="Train the mask classifier")
    p_train.add_argument("--dataset", default=DATASET_DIR)
    p_train.add_argument("--model", default=MODEL_PATH)

    p_img = sub.add_parser("predict", help="Run inference on a single image")
    p_img.add_argument("image")
    p_img.add_argument("--model", default=MODEL_PATH)
    p_img.add_argument("--output", default=None)

    p_cam = sub.add_parser("webcam", help="Run live webcam inference")
    p_cam.add_argument("--model", default=MODEL_PATH)
    p_cam.add_argument("--camera", type=int, default=0)

    args = parser.parse_args()
    if args.cmd == "train":
        train(args.dataset, args.model)
    elif args.cmd == "predict":
        predict_image(args.image, args.model, args.output)
    elif args.cmd == "webcam":
        run_webcam(args.model, args.camera)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

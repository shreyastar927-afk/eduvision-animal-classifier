"""Live webcam demo: hold an animal (or a picture of one) inside the green box and see the
predicted animal with its confidence and the top 3 guesses.

Lightweight install (no PyTorch needed):
    pip install onnxruntime opencv-python numpy pillow
Run:
    python src/webcam_demo.py                       # uses models/animal_mobilenetv2.onnx
    python src/webcam_demo.py --camera 1            # another camera
    python src/webcam_demo.py --model models/best_model.pt   # PyTorch model (needs torch)
Keys:  q = quit,  s = save a snapshot (to snapshots/),  f = full frame / box toggle

Test without a camera (prints the prediction for image files):
    python src/webcam_demo.py --image photo1.jpg photo2.jpg
"""
import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

CLASSES = ["bear", "cat", "cow", "deer", "dog", "elephant", "giraffe", "goat", "horse", "lion",
           "monkey", "rabbit", "sheep", "tiger", "zebra", "background"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def preprocess(bgr):
    """OpenCV BGR image -> 1x3x224x224 float32, same preprocessing as training
    (RGB, resize to 224x224 with bicubic interpolation, ImageNet normalisation)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Pillow's bicubic resize (exactly as in training): it smooths when shrinking, unlike cv2.INTER_CUBIC,
    # which matters for large camera frames
    rgb = np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BICUBIC))
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def load_model(path):
    """Returns a function: 1x3x224x224 array -> class probabilities (16,)."""
    if path.endswith(".onnx"):
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda x: softmax(sess.run(None, {name: x})[0][0])
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from common import load_trained
    model, _ = load_trained(path)
    def run(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).softmax(1)[0].numpy()
    return run


def box_coords(frame, frac=0.7):
    """Centre square covering `frac` of the shorter side (the green guide box)."""
    h, w = frame.shape[:2]
    s = int(min(h, w) * frac)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return x0, y0, s


def draw_panel(frame, probs, threshold, fps):
    """Return the camera frame with a white results panel stacked above it."""
    order = np.argsort(probs)[::-1][:3]
    top, conf = CLASSES[order[0]], probs[order[0]]
    h, w = frame.shape[:2]
    panel = np.full((150, w, 3), 255, np.uint8)
    if conf >= threshold:
        title, colour = f"{top.upper()}  {conf:.0%}", (40, 140, 40)
    else:
        title, colour = "Not sure - show the picture again", (30, 120, 220)
    scale = 1.1 if w >= 900 else 0.8
    cv2.putText(panel, title, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
    bar_max = max(60, min(300, w - 230))
    for r, k in enumerate(order):
        y = 72 + r * 26
        cv2.putText(panel, f"{CLASSES[k]:<10s} {probs[k]:6.1%}", (14, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (40, 40, 40), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (200, y - 10), (200 + int(probs[k] * bar_max), y + 6), (230, 160, 60), -1)
    cv2.putText(frame, f"{fps:4.1f} fps   q quit  s snapshot  f box/full", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([panel, frame])


def run_images(predict, paths):
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: could not read image")
            continue
        probs = predict(preprocess(img))
        order = np.argsort(probs)[::-1][:3]
        print(f"{p}: {CLASSES[order[0]]} ({probs[order[0]]:.1%})  | top-3: " +
              ", ".join(f"{CLASSES[k]} {probs[k]:.1%}" for k in order))


def run_camera(predict, a):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DirectShow opens faster on Windows
    cap = cv2.VideoCapture(a.camera, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {a.camera}. Try --camera 1, or close other apps using the camera.")
    history = deque(maxlen=a.smooth)  # average the last few predictions to stop flicker
    use_box, t_prev, fps = True, time.time(), 0.0
    os.makedirs("snapshots", exist_ok=True)
    print("Camera open. Hold the animal inside the green box. Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not received; stopping.")
            break
        frame = cv2.flip(frame, 1) if a.mirror else frame
        if use_box:
            x0, y0, s = box_coords(frame)
            crop = frame[y0:y0 + s, x0:x0 + s]
        else:
            crop = frame
        history.append(predict(preprocess(crop)))
        probs = np.mean(history, axis=0)
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6); t_prev = now
        shown = frame.copy()
        if use_box:
            cv2.rectangle(shown, (x0, y0), (x0 + s, y0 + s), (60, 200, 60), 3)
        cv2.imshow("EduVision animal classifier", draw_panel(shown, probs, a.threshold, fps))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("EduVision animal classifier", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s"):
            name = f"snapshots/{time.strftime('%Y%m%d_%H%M%S')}_{CLASSES[int(np.argmax(probs))]}.jpg"
            cv2.imwrite(name, crop); print("saved", name)
        if key == ord("f"):
            use_box = not use_box; history.clear()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/animal_mobilenetv2.onnx")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.6, help="below this confidence show 'Not sure'")
    p.add_argument("--smooth", type=int, default=5, help="number of frames to average")
    p.add_argument("--mirror", action="store_true", help="mirror the preview (selfie view)")
    p.add_argument("--image", nargs="+", help="predict image files instead of using the camera")
    a = p.parse_args()
    predict = load_model(a.model)
    if a.image:
        run_images(predict, a.image)
    else:
        run_camera(predict, a)

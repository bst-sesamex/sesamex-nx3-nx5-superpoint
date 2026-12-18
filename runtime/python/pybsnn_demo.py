import argparse
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

MODEL_W, MODEL_H = 640, 480
CELL = 8


def _to_chw(arr, expected_c):
    a = np.asarray(arr, dtype=np.float32)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"Unexpected output shape {arr.shape}")
    if a.shape[0] == expected_c:
        return a
    if a.shape[2] == expected_c:
        return a.transpose(2, 0, 1)
    raise ValueError(f"Cannot locate channel dim {expected_c} in shape {a.shape}")


def semi_to_heatmap(semi_chw):
    semi = semi_chw - semi_chw.max(axis=0, keepdims=True)
    e = np.exp(semi)
    prob = e[:-1] / e.sum(axis=0, keepdims=True)
    _, h, w = prob.shape
    return prob.reshape(CELL, CELL, h, w).transpose(2, 0, 3, 1).reshape(h * CELL, w * CELL)


def _max_pool(x, r):
    k = 2 * r + 1
    return cv2.dilate(x, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=-np.inf)


def simple_nms(scores, nms_radius):
    scores = scores.astype(np.float32)
    zeros = np.zeros_like(scores)
    max_mask = scores == _max_pool(scores, nms_radius)
    for _ in range(2):
        supp_mask = _max_pool(max_mask.astype(np.float32), nms_radius) > 0
        supp_scores = np.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == _max_pool(supp_scores, nms_radius)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return np.where(max_mask, scores, zeros)


def extract_keypoints(heat, nms_radius=4, threshold=0.005, remove_borders=4, max_kpts=1000):
    s = simple_nms(heat, nms_radius) if nms_radius > 0 else heat.copy()
    if remove_borders > 0:
        b = remove_borders
        s[:b] = -1
        s[:, :b] = -1
        s[-b:] = -1
        s[:, -b:] = -1
    ys, xs = np.nonzero(s > threshold)
    scores = s[ys, xs]
    order = np.argsort(-scores, kind="stable")
    if max_kpts is not None and max_kpts > 0:
        order = order[:max_kpts]
    kpts = np.stack([xs[order], ys[order]], axis=-1).astype(np.float32)
    return kpts, scores[order].astype(np.float32)


def sample_descriptors(kpts, desc_chw, s=CELL):
    c, h, w = desc_chw.shape
    if len(kpts) == 0:
        return np.zeros((0, c), np.float32)
    x = (kpts[:, 0] + 0.5) / s - 0.5
    y = (kpts[:, 1] + 0.5) / s - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    out = np.zeros((len(kpts), c), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            wgt = (1.0 - np.abs(x - xi)) * (1.0 - np.abs(y - yi))
            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            xi_c, yi_c = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
            vec = desc_chw[:, yi_c, xi_c].T
            vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
            out += (vec * (wgt * valid)[:, None]).astype(np.float32)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return out


class SuperPointDemo:
    def __init__(self, model_path, width=MODEL_W, height=MODEL_H):
        self.model = BSNNLite(model_path)
        self.width = width
        self.height = height

    def preprocess(self, img_bgr):
        """Resize to 640x480 (INTER_AREA) and pack planar BGR uint8 (WHD).

        C1200 on-chip Prep converts BGR->RGB and scales by 1/256 directly in hardware.
        """
        if img_bgr.shape[1] != self.width or img_bgr.shape[0] != self.height:
            resized = cv2.resize(img_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        else:
            resized = img_bgr
        return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.uint8), resized

    def postprocess(self, raw_outputs, nms_radius=4, threshold=0.005, remove_borders=4, max_kpts=1000):
        semi_chw = None
        desc_chw = None
        for arr in raw_outputs:
            shape = np.asarray(arr).shape
            if 65 in shape:
                semi_chw = _to_chw(arr, 65)
            elif 256 in shape:
                desc_chw = _to_chw(arr, 256)
        if semi_chw is None or desc_chw is None:
            raise RuntimeError(f"Could not find semi(65) and desc(256) in {[np.asarray(a).shape for a in raw_outputs]}")
        heat = semi_to_heatmap(semi_chw)
        kpts, scores = extract_keypoints(heat, nms_radius, threshold, remove_borders, max_kpts)
        descs = sample_descriptors(kpts, desc_chw)
        return kpts, scores, descs

    def run(self, image_path, warmup=5, runs=20, nms_radius=4, threshold=0.005, max_kpts=1000):
        img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        img_input, resized = self.preprocess(img_bgr)

        for _ in range(max(0, warmup)):
            _ = self.model.inference([img_input])

        times_ms = []
        raw_outputs = None
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            raw_outputs = self.model.inference([img_input])
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(times_ms))
        print(f"-> pybsnn inference time (median of {len(times_ms)}): {med_ms:.3f} ms ({1000.0 / med_ms:.2f} FPS)")
        kpts, scores, descs = self.postprocess(raw_outputs, nms_radius=nms_radius, threshold=threshold, max_kpts=max_kpts)
        return kpts, scores, descs, resized, med_ms


def draw_keypoints(img_bgr, kpts):
    vis = img_bgr.copy()
    for x, y in kpts:
        pt = (int(round(x)), int(round(y)))
        cv2.circle(vis, pt, 3, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, pt, 3, (0, 80, 0), 1, cv2.LINE_AA)
    label = f"SuperPoint PyBSNN: {len(kpts)} keypoints"
    cv2.putText(vis, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    py_utils = os.path.normpath(os.path.join(base_dir, "../../../../../utils/py_utils/deploy"))
    if os.path.isdir(py_utils):
        sys.path.insert(0, py_utils)
        from pybsnn_paths import resolve_model_dir, resolve_prebuild_asset
    else:
        def resolve_model_dir(sdir, variant):
            return os.path.normpath(os.path.join(sdir, "../../model/c1200", f"{variant}-c1200"))

        def resolve_prebuild_asset(sdir, *parts):
            return os.path.normpath(os.path.join(sdir, "../../test_data", *parts))

    parser = argparse.ArgumentParser(description="SuperPoint PyBSNN Keypoint Detection Demo (C1200)")
    parser.add_argument("--model", default=None, help="Explicit model directory or .meta path")
    parser.add_argument("--image", default=resolve_prebuild_asset(base_dir, "image0.png"))
    parser.add_argument("--output", default="pybsnn_result.jpg")
    parser.add_argument("--max-kpts", type=int, default=1000)
    parser.add_argument("--nms-radius", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.005)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    model_path = args.model or resolve_model_dir(base_dir, "superpoint")
    print(f"Running SuperPoint PyBSNN Demo...\nModel: {model_path}\nImage: {args.image}")
    demo = SuperPointDemo(model_path)
    kpts, scores, descs, resized, _ = demo.run(
        args.image, warmup=args.warmup, runs=args.runs,
        nms_radius=args.nms_radius, threshold=args.threshold, max_kpts=args.max_kpts
    )
    print(f"Detected {len(kpts)} keypoints (descriptors shape={descs.shape}), top-5:")
    for i in range(min(5, len(kpts))):
        print(f"  [{i}] x={kpts[i, 0]:.1f} y={kpts[i, 1]:.1f} score={scores[i]:.4f}")
    vis = draw_keypoints(resized, kpts)
    cv2.imwrite(args.output, vis)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()

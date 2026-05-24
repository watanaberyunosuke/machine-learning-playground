# Databricks notebook source
# DBTITLE 1,Required Packages
# pip install opencv-python numpy

import cv2
import numpy as np
from pathlib import Path
from itertools import product

# COMMAND ----------

# DBTITLE 1,PARAM

INPUT_IMAGE = "cctv_frame.png"
DIAGRAM3_IMAGE = "diagram3_pattern.png"  # crop/screenshot of HK Cap.374E Diagram 3 glyph sheet
OUT_DIR = Path("hk_plate_generic_output")
OUT_DIR.mkdir(exist_ok=True)


# Official HK Diagram 3 layout from the reference image:
DIAGRAM3_ROWS = [
    "ABCDEFG",
    "HIJKLM",
    "NOPQRST",
    "UVWXYZ",
    "1234567",
    "890",
]


# COMMAND ----------

# DBTITLE 1,Library Methods
def save(name, img):
    path = OUT_DIR / name
    cv2.imwrite(str(path), img)
    print(path)


def threshold_dark(img):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Dark glyphs become white foreground
    _, th = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
    return th


def projection_segments(mask, axis=0, min_gap=5, min_size=8):
    """
    Segment using pixel projection.
    axis=0 = split columns.
    axis=1 = split rows.
    """
    proj = mask.sum(axis=axis)
    active = proj > 0

    segments = []
    start = None

    for i, value in enumerate(active):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= min_size:
                segments.append((start, i))
            start = None

    if start is not None and len(active) - start >= min_size:
        segments.append((start, len(active)))

    # Merge nearby fragments
    merged = []
    for seg in segments:
        if not merged:
            merged.append(seg)
        else:
            prev = merged[-1]
            if seg[0] - prev[1] <= min_gap:
                merged[-1] = (prev[0], seg[1])
            else:
                merged.append(seg)

    return merged


def tight_crop(mask, pad=2):
    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return mask

    y1 = max(0, ys.min() - pad)
    y2 = min(mask.shape[0], ys.max() + pad + 1)
    x1 = max(0, xs.min() - pad)
    x2 = min(mask.shape[1], xs.max() + pad + 1)

    return mask[y1:y2, x1:x2]


def extract_official_glyphs(diagram_path):
    """
    Extracts A-Z and 0-9 templates from the official Diagram 3 reference image.
    """
    img = cv2.imread(diagram_path)
    if img is None:
        raise FileNotFoundError(diagram_path)

    mask = threshold_dark(img)

    row_segments = projection_segments(
        mask,
        axis=1,
        min_gap=18,
        min_size=20,
    )

    glyphs = {}

    for row_index, labels in enumerate(DIAGRAM3_ROWS):
        if row_index >= len(row_segments):
            print(f"Missing row for {labels}")
            continue

        y1, y2 = row_segments[row_index]
        row_mask = mask[y1:y2, :]

        col_segments = projection_segments(
            row_mask,
            axis=0,
            min_gap=8,
            min_size=8,
        )

        if len(col_segments) != len(labels):
            print(f"Warning: row {labels} produced {len(col_segments)} segments")

        for label, (x1, x2) in zip(labels, col_segments):
            glyph = row_mask[:, x1:x2]
            glyph = tight_crop(glyph, pad=2)
            glyphs[label] = glyph

            save(f"glyph_{label}.png", glyph)

    return glyphs


def detect_yellow_plate(img):
    """
    Detects a yellow rear HK plate area.
    Returns crop and mask.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower = np.array([15, 35, 70])
    upper = np.array([45, 255, 255])

    yellow_mask = cv2.inRange(hsv, lower, upper)

    yellow_mask = cv2.medianBlur(yellow_mask, 5)
    yellow_mask = cv2.morphologyEx(
        yellow_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)),
        iterations=2,
    )

    contours, _ = cv2.findContours(
        yellow_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    h, w = img.shape[:2]
    candidates = []

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        ratio = cw / max(ch, 1)

        if 1.4 <= ratio <= 7.0 and area > 80:
            candidates.append((area, x, y, cw, ch))

    if not candidates:
        return None, yellow_mask

    _, x, y, cw, ch = max(candidates, key=lambda t: t[0])

    pad_x = int(cw * 0.6)
    pad_y = int(ch * 1.0)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + cw + pad_x)
    y2 = min(h, y + ch + pad_y)

    crop = img[y1:y2, x1:x2]

    return crop, yellow_mask


def enhance_plate(crop):
    """
    Upscale, grayscale, local contrast, sharpen.
    """
    up = cv2.resize(crop, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    cl = clahe.apply(gray)

    denoised = cv2.fastNlMeansDenoising(
        cl,
        None,
        h=8,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    blur = cv2.GaussianBlur(denoised, (0, 0), 2)
    sharp = cv2.addWeighted(denoised, 1.8, blur, -0.8, 0)

    return up, sharp


def segment_plate_characters(enhanced_gray):
    """
    Segments possible plate characters from the enhanced crop.
    This is intentionally generic: no MD/86 assumptions.
    """
    # Dark characters become white
    th = cv2.adaptiveThreshold(
        enhanced_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )

    th = cv2.morphologyEx(
        th,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    # Find connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(th, 8)

    h, w = th.shape
    boxes = []

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]

        if area < 20:
            continue

        aspect = bw / max(bh, 1)

        # Keep character-like components
        if 0.15 <= aspect <= 1.3 and 0.25 * h <= bh <= 0.95 * h:
            boxes.append((x, y, bw, bh, area))

    # Sort left-to-right
    boxes = sorted(boxes, key=lambda b: b[0])

    chars = []

    for idx, (x, y, bw, bh, area) in enumerate(boxes):
        pad = 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)

        char = th[y1:y2, x1:x2]
        char = tight_crop(char, pad=2)

        chars.append(char)
        save(f"observed_char_{idx+1}.png", char)

    save("plate_binary_segmented.png", th)

    return chars, th


def normalize_char(mask, size=(64, 96)):
    """
    Normalize glyph/observed character for comparison.
    """
    mask = tight_crop(mask, pad=2)

    h, w = mask.shape
    target_w, target_h = size

    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)

    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    _, canvas = cv2.threshold(canvas, 80, 255, cv2.THRESH_BINARY)

    return canvas


def score_match(observed, template):
    """
    Compare two normalized binary masks.
    Higher is better.
    """
    obs = normalize_char(observed).astype(np.float32) / 255.0
    tmp = normalize_char(template).astype(np.float32) / 255.0

    # Try a few small shifts to tolerate imperfect segmentation
    best = -1.0

    for dx in range(-3, 4):
        for dy in range(-3, 4):
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                tmp,
                matrix,
                (tmp.shape[1], tmp.shape[0]),
                borderValue=0,
            )

            obs_norm = obs - obs.mean()
            tmp_norm = shifted - shifted.mean()

            denom = (obs_norm.std() * tmp_norm.std()) + 1e-6
            score = float((obs_norm * tmp_norm).mean() / denom)

            if score > best:
                best = score

    return best


def classify_characters(chars, glyphs, top_k=5):
    results = []

    for idx, char in enumerate(chars):
        scores = []

        for label, glyph in glyphs.items():
            score = score_match(char, glyph)
            scores.append((score, label))

        scores.sort(reverse=True)
        results.append(scores[:top_k])

        print(f"\nCharacter {idx + 1}:")
        for score, label in scores[:top_k]:
            print(f"  {label}: {score:.4f}")

    return results


def build_generic_plate_guesses(char_results, max_guesses=30):
    """
    Build possible plate strings from top character matches.
    No candidate list. No client memory.
    """
    if not char_results:
        return []

    # Use top 3 per position to avoid explosion
    choices = [[label for _, label in pos[:3]] for pos in char_results]

    guesses = []

    for combo in product(*choices):
        plate = "".join(combo)

        # Simple HK ordinary plate format preference:
        # usually 1-2 prefix letters + up to 4 digits.
        # But do not hard reject anything here.
        score = 0

        for i, ch in enumerate(combo):
            pos_scores = dict((label, s) for s, label in char_results[i])
            score += pos_scores.get(ch, 0)

        avg_score = score / len(combo)
        guesses.append((avg_score, plate))

    guesses.sort(reverse=True)

    return guesses[:max_guesses]




# COMMAND ----------

# DBTITLE 1,Main workflow
def main():
    img = cv2.imread(INPUT_IMAGE)
    if img is None:
        raise FileNotFoundError(INPUT_IMAGE)

    glyphs = extract_official_glyphs(DIAGRAM3_IMAGE)

    crop, yellow_mask = detect_yellow_plate(img)
    save("yellow_mask.png", yellow_mask)

    if crop is None:
        raise RuntimeError(
            "Could not auto-detect yellow plate. "
            "Use a manual crop and pass that image as INPUT_IMAGE instead."
        )

    save("plate_crop.png", crop)

    upscaled, enhanced = enhance_plate(crop)

    save("plate_upscaled.png", upscaled)
    save("plate_enhanced.png", enhanced)

    chars, binary = segment_plate_characters(enhanced)

    print(f"\nDetected {len(chars)} possible characters.")

    char_results = classify_characters(chars, glyphs, top_k=5)

    guesses = build_generic_plate_guesses(char_results, max_guesses=30)

    print("\nGeneric possible plate reads:")
    for score, plate in guesses:
        print(f"{plate:10s} score={score:.4f}")


if __name__ == "__main__":
    main()
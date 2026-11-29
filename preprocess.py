"""preprocess.py - turn a drawing or photo of a digit into an MNIST-style input.

MNIST digits are: light strokes on a dark background, scaled to fit a 20x20 box
(aspect ratio kept), then placed in a 28x28 image so that the centre of mass of
the pixels is at the centre. The model was trained on exactly that format, so
every user image is converted to it here.

Pipeline (see prepare_digit):
  1. grayscale + optional down-scaling of very large photos
  2. polarity check  - invert dark-ink-on-light-paper images (and flatten shadows)
  3. Otsu threshold  - find the ink, drop small specks
  4. crop to the digit's bounding box
  5. scale the longer side to 20 px (aspect ratio kept)
  6. pad to 28x28 and centre by centre of mass
  7. normalise to 0-1
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

TARGET = 28          # final image size
BOX = 20             # the digit is scaled to fit this box
MAX_SIDE = 800       # larger photos are shrunk first (speed)
MIN_CONTRAST = 40    # below this, the image is treated as blank


# ----------------------------------------------------------------- inputs ---
def canvas_to_gray(image_data):
    """RGBA array from the drawing canvas -> 2-D uint8 grayscale (composited on black)."""
    arr = np.asarray(image_data)
    if arr.ndim == 2:
        return np.clip(arr, 0, 255).astype(np.uint8)
    rgb = arr[..., :3].astype(np.float32)
    if arr.shape[-1] == 4:
        rgb = rgb * (arr[..., 3:4].astype(np.float32) / 255.0)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.clip(gray, 0, 255).astype(np.uint8)


def pil_to_gray(img):
    """Uploaded PIL image -> 2-D uint8 grayscale (fixes phone rotation, handles transparency)."""
    img = ImageOps.exif_transpose(img)
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        gray = None
        for colour in ((255, 255, 255, 255), (0, 0, 0, 255)):   # try white, then black backdrop
            backdrop = Image.new("RGBA", rgba.size, colour)
            gray = np.array(Image.alpha_composite(backdrop, rgba).convert("L"))
            if int(gray.max()) - int(gray.min()) >= MIN_CONTRAST:
                break
        return gray
    return np.array(img.convert("L"))


# --------------------------------------------------------------- pipeline ---
def _otsu(g):
    t, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t), mask


def _blank(steps, reason="blank"):
    return None, {"reason": reason, "steps": steps}


def prepare_digit(gray):
    """2-D grayscale image (any polarity) -> (28x28 float32 in 0-1, info dict).

    Returns (None, info) when no digit can be found. info["steps"] holds the
    intermediate images (uint8) so the app can show them.
    """
    g = np.asarray(gray)
    if g.ndim == 3:
        g = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g = np.clip(g, 0, 255).astype(np.uint8)

    # 1. shrink huge photos
    h, w = g.shape
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        g = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    steps = {"gray": g}
    if int(g.max()) - int(g.min()) < MIN_CONTRAST:
        return _blank(steps)
    blur = cv2.GaussianBlur(g, (3, 3), 0)

    # 2. polarity: if most border pixels are on the bright side of Otsu, the background is light
    _, binary = _otsu(blur)
    b = max(2, int(0.05 * min(blur.shape)))
    border = np.concatenate([binary[:b].ravel(), binary[-b:].ravel(),
                             binary[:, :b].ravel(), binary[:, -b:].ravel()])
    light_bg = bool((border > 0).mean() > 0.5)
    if light_bg:
        plain = 255 - blur
        # flatten uneven lighting (shadows on paper): divide by a "paper" estimate, then invert.
        # The kernel must be wider than the pen strokes, otherwise thick strokes get erased.
        k = max(15, (min(blur.shape) // 3) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        paper = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, kernel)
        flat = 255 - cv2.divide(blur, np.maximum(paper, 1), scale=255)
        # safety net: if flattening removed most of the ink, use the plain inverted image
        ink_plain = (_otsu(plain)[1] > 0).sum()
        ink_flat = (_otsu(flat)[1] > 0).sum()
        pol = flat if (ink_plain > 0 and ink_flat >= 0.6 * ink_plain) else plain
    else:
        pol = blur
    steps["polarity"] = pol
    if int(pol.max()) - int(pol.min()) < MIN_CONTRAST:
        return _blank(steps)

    # 3. Otsu threshold -> ink mask; drop specks (< 5% of all ink)
    t, mask = _otsu(pol)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return _blank(steps)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= max(0.05 * areas.sum(), 10))[0] + 1
    clean = np.isin(labels, keep)
    if not clean.any():
        return _blank(steps)
    steps["mask"] = clean.astype(np.uint8) * 255

    # keep grey levels (anti-aliasing) around the ink, zero everywhere else
    bg_level = float(np.median(pol[~clean])) if (~clean).any() else 0.0
    peak = max(float(pol[clean].max()), bg_level + 1.0)
    digit = np.clip((pol.astype(np.float32) - bg_level) / (peak - bg_level), 0.0, 1.0)
    dk = max(3, (int(0.012 * max(pol.shape)) // 2) * 2 + 1)
    region = cv2.dilate(clean.astype(np.uint8), np.ones((dk, dk), np.uint8)) > 0
    digit *= region

    # 4. crop to the bounding box of the digit
    ys, xs = np.where(region)
    crop = digit[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    steps["cropped"] = (crop * 255).astype(np.uint8)

    # 5. scale the longer side to 20 px, keeping the aspect ratio
    ch, cw = crop.shape
    scale = BOX / max(ch, cw)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small = cv2.resize(crop, (nw, nh), interpolation=interp)

    # 6. pad to 28x28, then shift so the centre of mass is at the image centre
    canvas = np.zeros((TARGET, TARGET), np.float32)
    ox, oy = (TARGET - nw) // 2, (TARGET - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        centre = (TARGET - 1) / 2.0
        shift = np.float32([[1, 0, round(centre - cx)], [0, 1, round(centre - cy)]])
        canvas = cv2.warpAffine(canvas, shift, (TARGET, TARGET),
                                flags=cv2.INTER_NEAREST, borderValue=0)

    # 7. normalise to 0-1 (strokes reach 1.0, like MNIST)
    x28 = np.clip(canvas, 0.0, 1.0).astype(np.float32)
    if x28.max() > 0:
        x28 = x28 / x28.max()
    steps["final"] = (x28 * 255).astype(np.uint8)
    return x28, {"reason": None, "inverted": light_bg, "threshold": t, "steps": steps}

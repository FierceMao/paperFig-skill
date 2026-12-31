"""Aligned, de-identified PNG cases and hard Dice for qualitative comparisons."""

from __future__ import annotations

import base64
from binascii import Error as Base64Error
from io import BytesIO
from textwrap import fill

from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd
from PIL import Image

from .data import require, validate
from .mask_checks import overlap
from .panels import constant, ordered, panels
from .style import Look

MAX_PIXELS = 4_194_304
MAX_BYTES = 16_000_000


def decode_png(raw: bytes, mask: bool) -> np.ndarray:
    """Read one small aligned PNG; reject implicit thresholding or reorientation."""
    require(0 < len(raw) <= MAX_BYTES, "Invalid PNG length")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            w, h = image.size
            require(2 <= min(w, h) and w * h <= MAX_PIXELS, "Expected 2D PNGs up to 4 megapixels")
            require(
                image.n_frames == 1 and "transparency" not in image.info, "Flat opaque PNG required"
            )
            require(image.getexif().get(274, 1) == 1, "Resolve EXIF orientation first")
            allowed = ("1", "L") if mask else ("L", "RGB")
            require(image.mode in allowed, f"Expected PNG mode in {allowed}")
            pixels = np.array(image)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot decode PNG") from exc
    if not mask:
        return pixels
    require(
        np.isin(pixels, [0, 1]).all() or np.isin(pixels, [0, 255]).all(),
        "Binary masks only: use 0/1 or 0/255, never probabilities or label IDs",
    )
    return pixels.astype(bool)


def encode_png(pixels: np.ndarray) -> str:
    """Discard ancillary metadata and store only the aligned pixels."""
    require(pixels.dtype in (np.uint8, bool), "Expected 8-bit channels or binary mask")
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    require(stream.tell() <= MAX_BYTES, "Encoded PNG too large")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _read(text: str, mask: bool) -> np.ndarray:
    """Allow embedded data only; never follow URLs or paths from a results CSV."""
    require(len(text) <= 4 * ((MAX_BYTES + 2) // 3), "Oversized PNG payload")
    try:
        raw = base64.b64decode(text, validate=True)
    except (Base64Error, ValueError) as exc:
        raise ValueError("Invalid base64 PNG field") from exc
    return decode_png(raw, mask)


def inspect_cases(frame: pd.DataFrame) -> tuple:
    """Check exactly one background, one GT and the same methods for every case."""
    d = validate(frame, "case label display role method png", "case role method")
    for key in ["display", "label"]:
        constant(d, "case", key)
    require(d.display.isin(["outline", "fill"]).all(), "Use outline or fill")
    require(
        set(d.role) == {"image", "reference", "prediction"}, "Need image, reference and prediction"
    )
    require(
        (d.method.eq("-") == d.role.ne("prediction")).all(),
        "Use '-' for image and reference, and distinct names for predictions",
    )
    cases = ordered(d, "case")
    methods = ordered(d.loc[d.role == "prediction"], "method")
    require(1 <= len(cases) <= 5 and 2 <= len(methods) <= 5, "Choose 1-5 cases and 2-5 methods")
    require(
        all(len(name) <= 22 and name != "GT" for name in methods),
        "Use short names distinct from GT",
    )
    require(d.label.str.len().le(38).all(), "Use short, anonymous display labels")
    result = []
    total = 0
    for key in cases:
        part = d[d.case == key].set_index(["role", "method"])
        require(len(part) == len(methods) + 2, "Incomplete method comparison")
        image = _read(part.loc[("image", "-"), "png"], False)
        total += image.shape[0] * image.shape[1] * (len(methods) + 2)
        require(total <= 32_000_000, "Split high-resolution cases into separate figures")
        masks = [_read(part.loc[("reference", "-"), "png"], True)]
        masks.extend(_read(part.loc[("prediction", name), "png"], True) for name in methods)
        require(
            all(x.shape == image.shape[:2] for x in masks),
            "Aligned dimensions required; no resizing",
        )
        result.append((key, part.label.iloc[0], part.display.iloc[0], image, masks))
    return methods, result


def plot_overlays(frame: pd.DataFrame, kind: str, ref: str, look: Look) -> tuple:
    """Color one mask per image and show every DSC, including zero and undefined."""
    methods, rows = inspect_cases(frame)
    cols = 1 + len(methods)
    fig, axes = panels(cols * len(rows), cols, (1.51, 1.61), look)
    records = []
    for i, (key, label, mode, image, masks) in enumerate(rows):
        stats = [overlap(masks[0], x) for x in masks[1:]]
        values = [r["dice"] for r in stats if r["dice"] is not None]
        best = max(values, default=None)
        h, w = masks[0].shape
        records.append(
            {
                "case": key,
                "label": label,
                "display": mode,
                "shape": [h, w],
                "scores": dict(zip(methods, stats)),
            }
        )
        for j, (mask, name) in enumerate(zip(masks, ["GT", *methods])):
            ax = axes[i * cols + j]
            ax.set_axis_off()
            ax.imshow(image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            if mode == "outline" and mask.any():
                ax.contour(
                    np.arange(-1, w + 1),
                    np.arange(-1, h + 1),
                    np.pad(mask, 1).astype(float),
                    levels=[0.5],
                    colors=[look.color(0)],
                    linewidths=look.spec["line_width"] * 0.66,
                )
            if mode == "fill":
                color = np.zeros((*mask.shape, 4), np.uint8)
                color[mask, :3] = np.rint(255 * np.asarray(to_rgb(look.color(1)))).astype(np.uint8)
                color[mask, 3] = 178
                ax.imshow(color, interpolation="nearest")
            ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))
            if i == 0:
                ax.set_title(fill(name, 13), fontsize="small", pad=4)
            if j == 0:
                ax.text(
                    -0.075,
                    0.5,
                    f"({chr(97 + i)})\n" + fill(label, 13),
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize="small",
                )
            else:
                value = stats[j - 1]["dice"]
                winner = value is not None and value == best
                ax.text(
                    0.5,
                    -0.025,
                    "NA" if value is None else f"{100 * value:.1f}",
                    color=look.color(2),
                    fontsize="small",
                    weight="bold" if winner else "normal",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                )
    return (
        fig,
        (
            "每行使用同一张已对齐的原图，左列为真值，随后逐方法绘制单个前景轮廓或半透明区域。"
            "下方为二维硬掩膜的 DSC 百分数，粗体标出未舍入的行内最大值。双方均空标为 NA。"
            "所选切片不能代表整个三维体积或病例分布。"
        ),
        {"cases": records},
    )

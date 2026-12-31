"""Resolve JSON presets, project settings and CLI overrides for one figure."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

CONFIG = Path(__file__).resolve().parents[2] / "references" / "themes.json"
PRESETS = json.loads(CONFIG.read_text(encoding="utf-8"))
SOURCE_COLORS = json.loads(CONFIG.with_name("source-colors.json").read_text(encoding="utf-8"))
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<")
LINES = ("-", "--", "-.", ":")
ROLE_MARKERS = {
    "majority": "o",
    "minority": "^",
    "synthetic": "+",
    "rejected": "x",
    "removed": "x",
    "majority_proto": "D",
    "minority_proto": "D",
}
BASE = {"ink": "#202937", "muted": "#697888", "grid_color": "#dce3ea", "band_alpha": 0.13}
LIMITS = {
    "font_size": (6, 24),
    "line_width": (0.3, 5),
    "marker_size": (1, 12),
    "scale": (0.65, 2),
    "dpi": (72, 1200),
    "band_alpha": (0.01, 1),
}


def check(ok: bool, message: str) -> None:
    """Report the option that is invalid before opening an output directory."""
    if not ok:
        raise ValueError(message)


def color(value: str) -> str:
    """Require opaque six-digit RGB values for reproducible exports."""
    check(
        isinstance(value, str) and re.fullmatch("#[0-9a-fA-F]{6}", value) is not None,
        f"Expected a #RRGGBB color, got {value!r}",
    )
    return value


def lighten(value: str, white: float) -> str:
    """Mix a color with a white paper background."""
    return to_hex(np.array(to_rgb(value)) * (1 - white) + white)


def cell_text(rgba: tuple) -> str:
    """Pick the higher-contrast text color for the actual heatmap cell."""
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return "black" if linear @ [0.2126, 0.7152, 0.0722] > 0.179 else "white"


def unique_keys(pairs: list[tuple]) -> dict:
    """Disallow silent duplicate JSON keys, especially repeated method names."""
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate JSON key in style file")
    return result


def read_style(source: Path | None, kinds: Iterable[str]) -> dict:
    """Read a project file once and flag mistyped plot identifiers."""
    if source is None:
        return {}
    data = json.loads(source.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    check(isinstance(data, dict), "Style must be a JSON object")
    plots = data.get("plots", {})
    check(isinstance(plots, dict), "plots must be a JSON object")
    for key, settings in plots.items():
        check(key in kinds and isinstance(settings, dict), f"Invalid plot override: {key}")
    return data


def _merge(base: dict, changes: dict) -> dict:
    """Allow a plot to replace a single method attribute without losing others."""
    merged = base.copy()
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _merge(base[key], value)
        else:
            merged[key] = value
    return merged


def _validate(settings: dict) -> None:
    """Validate both scalar settings and named encoding overrides."""
    for key, (low, high) in LIMITS.items():
        value = settings[key]
        check(
            type(value) in (int, float) and math.isfinite(value) and low <= value <= high,
            f"{key} must be in [{low}, {high}]",
        )
    check(type(settings["dpi"]) is int, "dpi must be an integer")
    check(type(settings["grid"]) is bool, "grid must be true or false")
    check(settings["legend"] in ("top", "bottom"), "legend must be top or bottom")
    check(isinstance(settings["font"], str) and bool(settings["font"].strip()), "Invalid font")
    for key in ("ink", "muted", "grid_color"):
        color(settings[key])
    colors = settings["colors"]
    check(isinstance(colors, list) and 2 <= len(colors) <= 24, "Provide 2 to 24 colors")
    for item in colors:
        color(item)
    for group in ("series", "roles"):
        mapping = settings[group]
        check(isinstance(mapping, dict), f"{group} must map names to styles")
        for label, spec in mapping.items():
            check(bool(label.strip()) and isinstance(spec, dict), f"Invalid style for {label}")
            keys = {"color", "marker", "linestyle"} if group == "series" else {"color", "marker"}
            check(not set(spec) - keys, f"Unknown {group} option for {label}: {set(spec) - keys}")
            if group == "roles":
                check(label in ROLE_MARKERS, f"Unknown sample role: {label}")
            if "color" in spec:
                color(spec["color"])
            if "marker" in spec:
                check(
                    spec["marker"] in MARKERS + ("+", "x", ">", "*", "p", "h"),
                    f"Invalid marker for {label}",
                )
            if "linestyle" in spec:
                check(spec["linestyle"] in LINES, f"Invalid linestyle for {label}")


@dataclass(frozen=True)
class Look:
    """One resolved visual configuration, independent of experiment settings."""

    spec: dict
    family: str

    @property
    def colors(self) -> list[str]:
        """Expose the resolved color cycle."""
        return self.spec["colors"]

    def color(self, index: int) -> str:
        """Cycle through a palette without assuming its length."""
        return self.colors[index % len(self.colors)]

    def source_colors(self, kind: str) -> bool:
        """Keep specialized color ramps only with their original foreground colors."""
        return self.spec["palette"] == "source" and self.colors == SOURCE_COLORS.get(kind)

    def series(self, labels: Iterable[str]) -> dict:
        """Assign stable styles for a fixed label set, independent of CSV row order."""
        result = {}
        for i, name in enumerate(sorted(set(labels))):
            stroke = {
                "color": self.colors[i % len(self.colors)],
                "marker": MARKERS[i % 8],
                "linestyle": LINES[i % 4],
            }
            stroke.update(self.spec["series"].get(name, {}))
            result[name] = stroke
        return result

    def roles(self) -> dict:
        """Keep semantic roles stable even when a panel omits one of them."""
        colors = self.colors
        defaults = [
            lighten(colors[0], 0.24),
            colors[1],
            colors[2 % len(colors)],
            colors[3 % len(colors)],
            self.spec["ink"],
            colors[0],
            colors[1],
        ]
        roles = {}
        for (name, marker), value in zip(ROLE_MARKERS.items(), defaults):
            override = self.spec["roles"].get(name, {})
            label = name.replace("_proto", " prototype").capitalize()
            roles[name] = (override.get("marker", marker), override.get("color", value), label)
        return roles

    def heatmap(self, reverse: bool = False) -> LinearSegmentedColormap:
        """Use the same sequential scale for confusion matrices and inverse ranks."""
        cmap = LinearSegmentedColormap.from_list("score", ["#fafafa", self.colors[0]])
        return cmap.reversed() if reverse else cmap

    def rc(self) -> dict:
        """Return per-render matplotlib parameters for use with rc_context."""
        s = self.spec
        return {
            "font.family": self.family,
            "font.size": s["font_size"],
            "text.parse_math": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "paperfig",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "axes.titlesize": s["font_size"] + 0.5,
            "legend.fontsize": s["font_size"] - 0.5,
            "lines.linewidth": s["line_width"],
            "lines.markersize": s["marker_size"],
            "grid.color": s["grid_color"],
            "grid.linewidth": 0.45,
            "figure.constrained_layout.w_pad": 0.055,
            "figure.constrained_layout.h_pad": 0.05,
            "figure.dpi": 120,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            **{
                key: s["ink"]
                for key in (
                    "text.color",
                    "axes.labelcolor",
                    "axes.edgecolor",
                    "xtick.color",
                    "ytick.color",
                )
            },
        }


def resolve(
    kind: str, config: dict | None = None, *, theme: str | None = None, palette: str | None = None
) -> Look:
    """Resolve defaults, project and plot options, then explicit CLI choices."""
    config = config or {}
    local = config.get("plots", {}).get(kind, {})
    merged = _merge({k: v for k, v in config.items() if k != "plots"}, local)
    chosen = merged.pop("theme", "paper")
    scheme = merged.pop("palette", "source" if kind in SOURCE_COLORS else "classic")
    if theme is not None:
        chosen = theme
    if palette is not None:
        scheme = palette
    if scheme == "source" and kind not in SOURCE_COLORS:
        scheme = "classic"
    check(isinstance(chosen, str) and chosen in PRESETS["themes"], f"Unknown theme: {chosen}")
    check(
        isinstance(scheme, str) and scheme in (*PRESETS["palettes"], "source"),
        f"Unknown palette: {scheme}",
    )
    defaults = {
        **BASE,
        **PRESETS["themes"][chosen],
        "series": {},
        "roles": {},
        "colors": SOURCE_COLORS.get(kind, PRESETS["palettes"]["classic"])
        if scheme == "source"
        else PRESETS["palettes"][scheme],
    }
    unknown = set(merged) - set(defaults)
    check(not unknown, f"Unknown style keys: {sorted(unknown)}")
    # A named preset must also replace resolved values from a saved style.json.
    if theme is not None or "theme" in local:
        for key in PRESETS["themes"][chosen]:
            if theme is not None or key not in local:
                merged.pop(key, None)
    if palette is not None or "palette" in local:
        for key in ("colors", "ink", "muted", "grid_color"):
            if palette is not None or key not in local:
                merged.pop(key, None)
        for group in ("series", "roles"):
            if group in merged and isinstance(merged[group], dict):
                cleaned = {}
                for label, spec in merged[group].items():
                    check(isinstance(spec, dict), f"Invalid style for {label}")
                    cleaned[label] = dict(spec)
                    if palette is not None or "color" not in local.get(group, {}).get(label, {}):
                        cleaned[label].pop("color", None)
                merged[group] = cleaned
    if chosen == "paper" and kind == "pblo_sensitivity":
        defaults["font_size"] = 10
    if scheme == "source":
        defaults.update(ink="#171717", muted="#777777", grid_color="#d9d9d9")
    if scheme == "mono":
        defaults.update(ink="#222222", muted="#696969", grid_color="#dddddd")
    settings = {**defaults, **merged, "theme": chosen, "palette": scheme}
    _validate(settings)
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        f
        for f in (settings["font"], "Times New Roman", "Liberation Serif", "DejaVu Serif")
        if f in names
    )
    return Look(settings, family)


def add_style_args(parser: argparse.ArgumentParser) -> None:
    """Expose the same controls for single figures and the whole catalogue."""
    parser.add_argument("--theme", choices=sorted(PRESETS["themes"]))
    parser.add_argument("--palette", choices=sorted([*PRESETS["palettes"], "source"]))
    parser.add_argument("--style", type=Path, help="Project style JSON or a saved style.json")


def download_href(path: Path) -> str:
    """Use embedded bytes because local file links can ignore the download attribute."""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:application/json;base64,{encoded}"

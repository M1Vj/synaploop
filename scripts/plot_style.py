"""Publication-grade Okabe-Ito figure styling utilities for SYNAPLOOP.

Provides a colorblind-safe Okabe-Ito palette with redundant grayscale-accessible
encodings (distinct line styles, markers, and bar hatches per experimental arm),
clean typography, non-overlapping legend/layout helpers, and dual 300-DPI PNG +
vector SVG export.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402


# Colorblind-safe Okabe-Ito palette (Okabe & Ito, 2008)
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "sky_blue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
}

OKABE_ITO_HEX: Tuple[str, ...] = tuple(OKABE_ITO.values())

# Neutral structural accents (borders, shaded regimes, gridlines)
NEUTRAL_DARK = "#222222"
NEUTRAL_MID = "#5C646D"
NEUTRAL_LIGHT = "#E9ECEF"
NEUTRAL_BG = "#F8F9FA"


class ArmStyle(NamedTuple):
    """Visual specification for one experimental arm (color + grayscale redundant)."""

    label: str
    color: str
    linestyle: Any
    marker: str
    linewidth: float = 1.85
    markersize: float = 5.6
    hatch: str = ""
    zorder: int = 4


# Canonical Track 1 & Track 2 arm styles using strictly Okabe-Ito hex colors
ARM_STYLES: Dict[str, ArmStyle] = {
    # Primary SYNAPLOOP methods (highlighted in Vermilion, solid line, bold width)
    "synaploop": ArmStyle(
        label="SYNAPLOOP (Full)",
        color=OKABE_ITO["vermilion"],
        linestyle="-",
        marker="o",
        linewidth=2.45,
        markersize=6.2,
        hatch="",
        zorder=7,
    ),
    "synaploop_causal": ArmStyle(
        label="SYNAPLOOP Causal (4.2M)",
        color=OKABE_ITO["vermilion"],
        linestyle="-",
        marker="o",
        linewidth=2.45,
        markersize=6.2,
        hatch="",
        zorder=7,
    ),
    # SYNAPLOOP ablations / variants
    "synaploop_token_local": ArmStyle(
        label="SynapLoop (token_local)",
        color=OKABE_ITO["orange"],
        linestyle=":",
        marker="v",
        linewidth=1.95,
        markersize=5.8,
        hatch="///",
        zorder=5,
    ),
    "synaploop_delta_only": ArmStyle(
        label="SynapLoop-DeltaOnly",
        color=OKABE_ITO["orange"],
        linestyle="--",
        marker="s",
        linewidth=1.85,
        markersize=5.4,
        hatch="///",
        zorder=5,
    ),
    "synaploop_additive": ArmStyle(
        label="SynapLoop-Additive",
        color=OKABE_ITO["reddish_purple"],
        linestyle="-.",
        marker="^",
        linewidth=1.85,
        markersize=5.6,
        hatch="\\\\\\",
        zorder=4,
    ),
    "synaploop_random_kick": ArmStyle(
        label="SynapLoop-RandomKick",
        color=OKABE_ITO["sky_blue"],
        linestyle=":",
        marker="v",
        linewidth=1.85,
        markersize=5.6,
        hatch="xxx",
        zorder=4,
    ),
    # Architectural / clock / memory baselines
    "flatloop": ArmStyle(
        label="FlatLoop",
        color=OKABE_ITO["black"],
        linestyle="--",
        marker="s",
        linewidth=2.0,
        markersize=5.4,
        hatch="///",
        zorder=5,
    ),
    "loop_film": ArmStyle(
        label="Loop-FiLM",
        color=OKABE_ITO["reddish_purple"],
        linestyle=(0, (3, 1, 1, 1)),
        marker="D",
        linewidth=2.0,
        markersize=5.4,
        hatch="\\\\\\",
        zorder=6,
    ),
    "operloop": ArmStyle(
        label="OperLoop",
        color=OKABE_ITO["bluish_green"],
        linestyle="-.",
        marker="^",
        linewidth=1.85,
        markersize=5.6,
        hatch="--",
        zorder=4,
    ),
    "isomem_flatloop": ArmStyle(
        label="IsoMem-FlatLoop",
        color=OKABE_ITO["sky_blue"],
        linestyle=(0, (5, 2)),
        marker="X",
        linewidth=1.8,
        markersize=5.6,
        hatch="oo",
        zorder=3,
    ),
    "infiloop": ArmStyle(
        label="InfiLoop",
        color=OKABE_ITO["blue"],
        linestyle="-.",
        marker="P",
        linewidth=1.9,
        markersize=5.8,
        hatch="||",
        zorder=5,
    ),
    # Track 2 Ouro-1.4B baselines
    "vanilla": ArmStyle(
        label="Ouro-1.4B (Vanilla)",
        color=OKABE_ITO["black"],
        linestyle="--",
        marker="^",
        linewidth=2.0,
        markersize=5.8,
        hatch="...",
        zorder=5,
    ),
    "rld": ArmStyle(
        label="RLD (4.2M)",
        color=OKABE_ITO["blue"],
        linestyle="-.",
        marker="s",
        linewidth=1.95,
        markersize=5.6,
        hatch="///",
        zorder=5,
    ),
}

TRACK1_ARM_ORDER: Tuple[str, ...] = (
    "flatloop",
    "operloop",
    "isomem_flatloop",
    "loop_film",
    "infiloop",
    "synaploop_additive",
    "synaploop_delta_only",
    "synaploop_random_kick",
    "synaploop",
)

TRACK2_ARM_ORDER: Tuple[str, ...] = (
    "vanilla",
    "rld",
    "loop_film",
    "synaploop_token_local",
    "synaploop_causal",
)

ARM_LABELS: Dict[str, str] = {k: v.label for k, v in ARM_STYLES.items()}
ARM_COLORS: Dict[str, str] = {k: v.color for k, v in ARM_STYLES.items()}

_FALLBACK_COLORS = (
    OKABE_ITO["blue"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["black"],
)
_FALLBACK_LINESTYLES = ("-", "--", "-.", ":")
_FALLBACK_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
_FALLBACK_HATCHES = ("", "///", "\\\\\\", "...", "xxx", "++")


def get_arm_style(arm: str, fallback_idx: int = 0) -> ArmStyle:
    """Return the Okabe-Ito ArmStyle for `arm`, with deterministic fallback for unknown arms."""
    if arm in ARM_STYLES:
        return ARM_STYLES[arm]
    return ArmStyle(
        label=arm.replace("_", " ").title(),
        color=_FALLBACK_COLORS[fallback_idx % len(_FALLBACK_COLORS)],
        linestyle=_FALLBACK_LINESTYLES[fallback_idx % len(_FALLBACK_LINESTYLES)],
        marker=_FALLBACK_MARKERS[fallback_idx % len(_FALLBACK_MARKERS)],
        hatch=_FALLBACK_HATCHES[fallback_idx % len(_FALLBACK_HATCHES)],
    )


def sort_arms(arms: Iterable[str], preferred_order: Sequence[str]) -> List[str]:
    """Sort arm identifiers using `preferred_order` first, then alphabetically."""
    order_idx = {a: i for i, a in enumerate(preferred_order)}
    return sorted(set(arms), key=lambda a: (order_idx.get(a, len(order_idx)), a))


def apply_publication_style() -> None:
    """Configure Matplotlib rcParams for crisp, publication-grade Okabe-Ito figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.titlepad": 9.0,
            "axes.labelsize": 9.5,
            "axes.labelweight": "normal",
            "axes.labelcolor": NEUTRAL_DARK,
            "axes.edgecolor": "#343A40",
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "figure.titlesize": 12.2,
            "figure.titleweight": "bold",
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.08,
            "figure.constrained_layout.w_pad": 0.08,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "xtick.color": NEUTRAL_DARK,
            "ytick.color": NEUTRAL_DARK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "grid.color": "#9AA0A6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.30,
            "legend.fontsize": 8.4,
            "legend.frameon": False,
            "legend.handlelength": 2.4,
            "legend.columnspacing": 1.35,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "svg.fonttype": "none",
            "svg.hashsalt": "synaploop-v1",
            "mathtext.default": "regular",
        }
    )


def style_axes(ax: Axes, *, grid_axis: str = "both") -> None:
    """Apply clean publication spines, tick styling, and subtle background grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#343A40")
    ax.spines["bottom"].set_color("#343A40")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.set_axisbelow(True)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.30, color="#9AA0A6")
    else:
        ax.grid(False)
    ax.tick_params(axis="both", which="both", direction="out", length=3.5, width=0.8)


def draw_empty_state(
    ax: Axes,
    headline: str,
    detail: Optional[str] = None,
    *,
    accent_color: str = OKABE_ITO["blue"],
    headline_fontsize: Optional[float] = None,
) -> None:
    """Render a clean, intentional empty-state card inside `ax` for in-flight/pending panels."""
    style_axes(ax, grid_axis="none")
    ax.set_facecolor(NEUTRAL_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#CED4DA")
        ax.spines[side].set_linestyle("--")
        ax.spines[side].set_linewidth(0.9)

    # Top Okabe-Ito status accent rule
    ax.plot(
        [0.08, 0.92],
        [0.68, 0.68],
        transform=ax.transAxes,
        color=accent_color,
        linewidth=2.0,
        solid_capstyle="round",
    )
    if headline_fontsize is None:
        max_line = max((len(line) for line in headline.splitlines()), default=0)
        hl_fs = 8.1 if max_line > 42 else (8.8 if max_line > 32 else 9.5)
    else:
        hl_fs = float(headline_fontsize)
    ax.text(
        0.5,
        0.56,
        headline,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=hl_fs,
        fontweight="bold",
        color=NEUTRAL_DARK,
    )
    if detail:
        ax.text(
            0.5,
            0.37,
            detail,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=8.0,
            color=NEUTRAL_MID,
            linespacing=1.35,
        )


def collect_unique_legend_handles(axes: Sequence[Axes]) -> Tuple[List[Any], List[str]]:
    """Deduplicate legend handles/labels across subplots preserving first-seen order."""
    seen: Dict[str, Any] = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l and not l.startswith("_") and l not in seen:
                seen[l] = h
    labels_out = list(seen.keys())
    handles_out = [seen[l] for l in labels_out]
    return handles_out, labels_out


def save_figure(
    fig: Figure,
    base_path: str | Path,
    *,
    dpi: int = 300,
) -> Tuple[Path, Path]:
    """Save `fig` to both 300-DPI PNG and vector SVG with sanitized metadata.

    Args:
        fig: Matplotlib Figure to save.
        base_path: Output path with or without extension (e.g., `docs/figures/fig1_...`).
        dpi: Resolution for PNG raster output (default 300).

    Returns:
        Tuple of `(png_path, svg_path)`.
    """
    base = Path(base_path)
    if base.suffix.lower() in (".png", ".svg", ".pdf"):
        stem_path = base.with_suffix("")
    else:
        stem_path = base

    png_path = stem_path.with_suffix(".png")
    svg_path = stem_path.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        png_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.12,
        facecolor="white",
        metadata={"Software": "SYNAPLOOP"},
    )
    fig.savefig(
        svg_path,
        bbox_inches="tight",
        pad_inches=0.12,
        facecolor="white",
        metadata={"Creator": "SYNAPLOOP", "Date": None},
    )
    return png_path, svg_path


def _bboxes_overlap(a: Bbox, b: Bbox, tol: float = 1.5) -> bool:
    """Return True if two display-coordinate bounding boxes intersect beyond `tol` px."""
    x_overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    y_overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    return (x_overlap > tol) and (y_overlap > tol)


def check_figure_layout_no_overlap(fig: Figure, tol_px: float = 2.0) -> List[str]:
    """Check rendered display-space bounding boxes for overlapping sibling axes or legends.

    Twin axes sharing the same position as their host axis are excluded from pairwise
    axis checks. Returns a list of human-readable overlap diagnostics (empty == clean).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues: List[str] = []

    # Separate primary plot axes from colorbars and twin axes
    primary_axes: List[Axes] = []
    seen_positions: List[Tuple[float, float, float, float]] = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        # Skip twin axes (identical normalized box) and thin colorbar axes
        pos = tuple(round(float(v), 4) for v in ax.get_position().bounds)
        if pos in seen_positions:
            continue
        if ax.get_label() == "<colorbar>":
            continue
        seen_positions.append(pos)
        primary_axes.append(ax)

    # Check pairwise primary axes box overlap (in pixels)
    ax_boxes = [(ax, ax.get_window_extent(renderer=renderer)) for ax in primary_axes]
    for i in range(len(ax_boxes)):
        for j in range(i + 1, len(ax_boxes)):
            if _bboxes_overlap(ax_boxes[i][1], ax_boxes[j][1], tol=tol_px):
                issues.append(f"Axes {i} and {j} data boxes overlap")

    # Check subplot titles against suptitle and sibling axes
    suptitle = getattr(fig, "_suptitle", None)
    sup_bbox = suptitle.get_window_extent(renderer=renderer) if (suptitle is not None and suptitle.get_text().strip()) else None
    for idx, (ax, ax_bbox) in enumerate(ax_boxes):
        if ax.title.get_text().strip():
            t_bbox = ax.title.get_window_extent(renderer=renderer)
            if sup_bbox is not None and _bboxes_overlap(t_bbox, sup_bbox, tol=tol_px):
                issues.append(f"Subplot {idx} title overlaps figure suptitle")

    # Check figure-level legends against primary axes data boxes
    for l_idx, leg in enumerate(fig.legends):
        if not leg.get_visible():
            continue
        leg_bbox = leg.get_window_extent(renderer=renderer)
        for idx, (_, ax_bbox) in enumerate(ax_boxes):
            if _bboxes_overlap(leg_bbox, ax_bbox, tol=tol_px):
                issues.append(f"Figure legend {l_idx} overlaps subplot {idx} data box")

    return issues


def check_axes_text_no_overlap(ax: Axes, tol_px: float = 1.5) -> List[str]:
    """Check display-space bounding boxes of in-axes text labels and legend for overlaps.

    Returns a list of overlap diagnostics (empty == clean).
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues: List[str] = []

    text_boxes: List[Tuple[str, Bbox]] = []
    for txt in ax.texts:
        if not txt.get_visible():
            continue
        content = txt.get_text().strip()
        if not content:
            continue
        text_boxes.append((content.replace("\n", " "), txt.get_window_extent(renderer=renderer)))

    for i in range(len(text_boxes)):
        for j in range(i + 1, len(text_boxes)):
            if _bboxes_overlap(text_boxes[i][1], text_boxes[j][1], tol=tol_px):
                issues.append(f"Text '{text_boxes[i][0]}' overlaps '{text_boxes[j][0]}'")

    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        leg_bbox = leg.get_window_extent(renderer=renderer)
        for label, tb in text_boxes:
            if _bboxes_overlap(leg_bbox, tb, tol=tol_px):
                issues.append(f"Axes legend overlaps text '{label}'")

    return issues

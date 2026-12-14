"""Report figures and the numbers the report quotes, read from a finished notebook run."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from matplotlib import patheffects as pe
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.typing import ColorType
from shapely.geometry import Point, box
from shapely.geometry.base import BaseGeometry

from src.aliases import Pair
from src.config import DATA, OUT, ROOT
from src.s1_sources.footprints import all_digitising_counts, flight_pairs, tile_fits
from src.s1_sources.imagery import read_window, tile_file
from src.s1_sources.tiles import catalog
from src.s2_dataset.select import TrainSet
from src.s4_inference.scores import held_sample

INK, ORANGE, GREEN, MUTED = "#1B1F2A", "#EA580C", "#16A34A", "#64748B"
CLASS = {"new": GREEN, "demolished": ORANGE}
SHORT = {"new": "New", "demolished": "Dem"}
# a dark rim that keeps white lines and text readable on bright imagery
HALO = [pe.Stroke(linewidth=2.2, foreground=INK), pe.Normal()]
# swissTLM3D change labels over imagery
LABEL_STYLE: dict[str, Any] = {
    "color": "white",
    "linewidth": 0.9,
    "linestyle": "--",
    "path_effects": HALO,
}
# a GeoDataFrame and the keyword arguments its outlines are drawn with
Layer = tuple[gpd.GeoDataFrame, dict[str, Any]]


@dataclass(frozen=True)
class Medium:
    """The figure folder of a document, its full width in inches, font size and whether to add PNGs."""

    folder: Path
    width: float
    font: float
    png: bool = False


# the rank by area of the new building the page one strip shows
STRIP_PICK = 4
# counts below half a thousand show as a dash in the release table
HALF_THOUSAND = 0.5
# precision and recall closer than this count as equal
CLOSE_SCORES = 0.05
# the report figures go on an IEEE two column page that is 7.16 inches wide
REPORT = Medium(ROOT / "report" / "fig", 7.16, 7, png=True)
# the share of the page width that one column takes
COLUMN = 3.5 / 7.16


def canvas(
    m: Medium, frac: float, aspect: float, rows: int = 1, cols: int = 1
) -> tuple[Figure, np.ndarray]:
    """A figure a share of the document width wide, with a grid of axes."""
    plt.rcParams.update(
        {"font.size": m.font, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK}
    )
    plt.rcParams.update(
        {
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    w = m.width * frac
    fig, axes = plt.subplots(rows, cols, figsize=(w, w * aspect), squeeze=False)
    return fig, axes


def save(fig: Figure, m: Medium, name: str) -> None:
    """Write a figure as a PDF into the folder of a document."""
    m.folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(m.folder / f"{name}.pdf", bbox_inches="tight", dpi=220)
    if m.png:
        fig.savefig(m.folder / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


@cache
def pairs() -> list[Pair]:
    """The flight pairs, derived from the cached listings exactly as the notebook does."""
    avail, tlm, flown = catalog()
    return flight_pairs(all_digitising_counts(tlm), avail, flown)


@cache
def pair_of(name: str) -> Pair:
    """A flight pair by name."""
    return next(p for p in pairs() if p["pair"] == name)


@cache
def cv() -> pd.DataFrame:
    """Out of fold scores per fold and pair."""
    return pd.read_csv(OUT / "cv_scores.csv", index_col=[0, 1])


@cache
def held_out(name: str) -> gpd.GeoDataFrame:
    """Held out detections or outlines of every fold and pair."""
    gdf: gpd.GeoDataFrame = pyogrio.read_dataframe(OUT / f"held_out_{name}.gpkg")
    return gdf


@cache
def national_changes(name: str) -> gpd.GeoDataFrame:
    """The national TLM labels of a pair."""
    p = pair_of(name)
    gdf: gpd.GeoDataFrame = pyogrio.read_dataframe(
        DATA / f"labels_national_{name}_{p['r1']}_{p['r2']}.gpkg", layer="changes"
    )
    return gdf


@cache
def tiles() -> pd.DataFrame:
    """The training tile table."""
    return pd.read_csv(DATA / "training_tiles.csv")


def held_keys(fold: int, name: str) -> list[tuple[int, int]]:
    """The held out sample the notebook scored for a fold and pair."""
    t = tiles()
    keys = [(int(x), int(y)) for x, y in zip(t.x, t.y, strict=True)]
    ts = TrainSet(
        keys, dict(zip(keys, t.pair, strict=True)), dict(zip(keys, t.fold, strict=True)), {}, {}
    )
    return held_sample(ts, fold, name)


def chip(ax: Axes, year: int, c: Point, half: float, layers: Sequence[Layer] = ()) -> None:
    """Imagery of a square around a point with polygon outlines over it."""
    x0, y0, x1, y1 = c.x - half, c.y - half, c.x + half, c.y + half
    ax.imshow(read_window(year, x0, y0, x1, y1).transpose(1, 2, 0), extent=(x0, x1, y0, y1))
    for gdf, kw in layers:
        g = gdf[gdf.intersects(box(x0, y0, x1, y1))]
        if len(g):
            g.boundary.plot(ax=ax, **kw)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[], xlabel="", ylabel="")
    for s in ax.spines.values():
        s.set_visible(False)


def single(geom: BaseGeometry) -> gpd.GeoDataFrame:
    """One polygon as a GeoDataFrame."""
    return gpd.GeoDataFrame(geometry=[geom], crs=2056)


# below this sRGB value the WCAG luminance is linear
SRGB_KNEE = 0.04045
# the WCAG contrast every number in the release table keeps against its cell
MIN_CONTRAST = 4.5
# release table cells run along a grey scale, so no hue competes with the pair boxes
LAG_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "lag", mpl.colormaps["Greys"](np.linspace(0.08, 0.6, 256))
)
# release table cells without footprints
EMPTY = "#FAFAFA"
# the box colour and halo of each pair, red and yellow with black halos
PAIR_BOX = (("#DC2626", "black"), ("#FACC15", "black"))
# the WCAG contrast each pair box keeps against every cell and the other box
MIN_BOX_CONTRAST = 3.0
# tiles outside the folds, their country outline and the points the folds take along viridis
LAND, COAST, FOLD_SHADES = "#E7E5E4", "#78716C", (0.0, 0.42, 0.75)


def luminance(colour: ColorType) -> float:
    """The WCAG relative luminance of a colour."""
    c = np.array(mpl.colors.to_rgb(colour))
    lin = np.where(c <= SRGB_KNEE, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(lin @ np.array([0.2126, 0.7152, 0.0722]))


def contrast(a: ColorType, b: ColorType) -> float:
    """The WCAG contrast ratio of two colours."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def ink_on(fill: ColorType) -> tuple[str, float]:
    """Black or white text, whichever contrasts more with a fill, and that contrast."""
    return max(((c, contrast(c, fill)) for c in ("black", "white")), key=lambda t: t[1])


def lag_cells(v: np.ndarray) -> list[list[Any]]:
    """The fill of every release table cell, on a log scale so small counts still differ."""
    norm = mpl.colors.LogNorm(vmin=HALF_THOUSAND, vmax=v.max())
    return [[LAG_CMAP(norm(x)) if x >= HALF_THOUSAND else EMPTY for x in row] for row in v]


def lag_text(ax: Axes, v: np.ndarray, fills: list[list[Any]], size: float) -> float:
    """The count in every release table cell, in the ink that contrasts most, and the lowest contrast."""
    worst = np.inf
    for i, j in np.ndindex(v.shape):
        ink, ratio = ink_on(fills[i][j])
        worst = min(worst, ratio)
        text = f"{v[i, j]:.0f}" if v[i, j] >= HALF_THOUSAND else "\u2013"
        ax.text(j, i, text, ha="center", va="center", fontsize=size, color=ink)
    if worst < MIN_CONTRAST:
        msg = f"release table contrast {worst:.2f} is below {MIN_CONTRAST}"
        raise ValueError(msg)
    return worst


def box_contrast(fills: list[list[Any]]) -> float:
    """The lowest contrast of a pair box or its halo against any cell, and of the two boxes."""
    cells = [c for row in fills for c in row]
    worst = min(max(contrast(b, c), contrast(h, c)) for b, h in PAIR_BOX for c in cells)
    worst = min(worst, contrast(PAIR_BOX[0][0], PAIR_BOX[1][0]))
    if worst < MIN_BOX_CONTRAST:
        msg = f"pair box contrast {worst:.2f} is below {MIN_BOX_CONTRAST}"
        raise ValueError(msg)
    return worst


def fig_release_lag(m: Medium, frac: float = 1.0) -> None:
    """Footprints per swissTLM3D release and source flight, as a table of shaded cells."""
    counts = all_digitising_counts(catalog()[1])
    releases = sorted(counts)
    years = [y for y in range(2017, 2026) if any(counts[r].get(y, 0) for r in releases)]
    v = np.array([[counts[r].get(y, 0) / 1000 for r in releases] for y in years])
    fig, axes = canvas(m, frac, 0.62)
    ax = axes[0, 0]
    fills = lag_cells(v)
    ax.imshow([[mpl.colors.to_rgb(c) for c in row] for row in fills], aspect="auto")
    lag_text(ax, v, fills, m.font - 1)
    # the release each paired flight takes its labels from, boxed in the colour of the pair
    handles = []
    box_contrast(fills)
    for p, (col, halo) in zip(pairs(), PAIR_BOX, strict=False):
        rim = [pe.Stroke(linewidth=3.6, foreground=halo), pe.Normal()]
        for t, r in ((p["t1"], p["r1"]), (p["t2"], p["r2"])):
            i, j = years.index(t), releases.index(r)
            rect = Rectangle(
                (j - 0.46, i - 0.43), 0.92, 0.86, fill=False, edgecolor=col, linewidth=2.5
            )
            rect.set_path_effects(rim)
            ax.add_patch(rect)
        label = f"release used, pair {p['pair']}"
        handles.append(Patch(facecolor=col, edgecolor=halo, linewidth=0.8, label=label))
    ax.set_xticks(range(len(releases)), [r[:4] for r in releases])
    ax.set_yticks(range(len(years)), [str(y) for y in years])
    ax.set(xlabel="swissTLM3D release", ylabel="flight digitised from")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        handlelength=1.4,
    )
    save(fig, m, "release_lag")


def country(ax: Axes, k: np.ndarray) -> None:
    """Every tile with imagery as one warm grey area with a thin darker outline."""
    lo = k.min(axis=0)
    grid = np.zeros(tuple(k.max(axis=0) - lo + 1)[::-1], dtype=float)
    grid[k[:, 1] - lo[1], k[:, 0] - lo[0]] = 1
    extent = (lo[0], lo[0] + grid.shape[1], lo[1], lo[1] + grid.shape[0])
    land = mpl.colors.ListedColormap(["none", LAND])
    ax.imshow(grid, cmap=land, origin="lower", extent=extent, interpolation="nearest")
    xs = lo[0] + np.arange(grid.shape[1]) + 0.5
    ys = lo[1] + np.arange(grid.shape[0]) + 0.5
    ax.contour(xs, ys, grid, levels=[0.5], colors=COAST, linewidths=0.4)
    ax.scatter(
        [], [], color=LAND, edgecolors=COAST, marker="s", linewidths=0.4, label="other tiles"
    )


def fold_colours(dem: pd.Series) -> dict[int, Any]:
    """A viridis colour per fold, ranked by its demolished F1, with large steps in lightness."""
    ranked = dem.sort_values().index
    return {int(f): mpl.colormaps["viridis"](t) for f, t in zip(ranked, FOLD_SHADES, strict=True)}


def fig_folds_map(m: Medium, frac: float = 1.0) -> None:
    """All tiles with imagery and the training tiles of each fold, shaded by its demolished F1."""
    k = np.array(sorted(catalog()[0]))
    fig, axes = canvas(m, frac, 0.64)
    ax = axes[0, 0]
    country(ax, k)
    # the tiles of each fold in the colour of the demolished pixel F1 of its model, over both pairs
    dem = cv()["pixel F1 demolished"].groupby(level="fold").mean()
    colours = fold_colours(dem)
    for f in sorted(tiles().fold.unique()):
        g = tiles()[tiles().fold == f]
        label = f"fold {f}: {dem[f]:.2f}"
        ax.scatter(
            g.x + 0.5, g.y + 0.5, s=2.5, color=colours[f], marker="s", linewidths=0, label=label
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
    leg = ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        handletextpad=0.1,
        title="demolished pixel F1 of each fold, held out",
        title_fontsize=m.font,
    )
    for h in leg.legend_handles:
        h.set_sizes([18])
    # 50 km scale bar and a north arrow, in the km grid of the tile keys
    xmax, ymin, ymax = k[:, 0].max(), k[:, 1].min(), k[:, 1].max()
    ax.plot([xmax - 50, xmax], [ymin, ymin], color=INK, linewidth=2, solid_capstyle="butt")
    ax.text(xmax - 25, ymin + 4, "50 km", ha="center", va="bottom")
    ax.annotate(
        "N",
        (xmax, ymax),
        xytext=(xmax, ymax - 30),
        ha="center",
        va="top",
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1},
    )
    save(fig, m, "folds_map")


def score_groups() -> dict[str, tuple[str, str]]:
    """Score chart bar groups and their column prefixes, for new and demolished, empty where there is no bar."""
    return {
        "pixel\nTLM": ("pixel F1", "pixel F1"),
        "pixel\nrec.": ("pixel F1 reconciled", "pixel F1 reconciled"),
        "object\nTLM": ("object F1", "object F1"),
        "object\nrec.": ("object F1 reconciled", "object F1 reconciled"),
        "object\n+ filter": ("object F1 reconciled gated", ""),
    }


def fig_scores(m: Medium, frac: float = 1.0) -> None:
    """Out of fold F1 per class, and precision and recall against the TLM labels, over all runs."""
    s = cv()
    fig, axes = canvas(m, frac, 0.78, rows=2)
    ax = axes[0, 0]
    for i, (new, dem) in enumerate(score_groups().values()):
        for dx, col, name in (
            (-0.18, f"{new} new", "new"),
            (0.18, f"{dem} demolished", "demolished"),
        ):
            if col == " demolished":
                # the building filter only applies to new detections
                continue
            bar(ax, m, i if not dem else i + dx, s[col], CLASS[name])
    ax.set_xticks(range(len(score_groups())), list(score_groups()))
    ax.set(ylim=(0, 1), ylabel="F1")
    ax.set_title("(a) F1", fontsize=m.font, loc="left")
    handles = [Line2D([], [], color=CLASS[n], linewidth=6) for n in CLASS]
    ax.legend(
        handles, list(CLASS), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2
    )
    # precision solid, recall hatched, per class, at pixel and object level against the TLM labels
    ax = axes[1, 0]
    for i, level in enumerate(("pixel", "object")):
        for j, (name, metric) in enumerate(product(CLASS, ("precision", "recall"))):
            bar(
                ax,
                m,
                i + (j - 1.5) * 0.2,
                s[f"{level} {metric} {name}"],
                CLASS[name],
                0.18,
                hatch=metric == "recall",
            )
    ax.set_xticks(range(2), ["pixel", "object"])
    ax.set(ylim=(0, 1), ylabel="precision, recall")
    ax.set_title(
        "(b) precision (solid) and recall (hatched), TLM labels", fontsize=m.font, loc="left"
    )
    fig.tight_layout(h_pad=1.2)
    save(fig, m, "scores")


def bar(
    ax: Axes,
    m: Medium,
    x: float,
    v: "pd.Series[float]",
    colour: str,
    width: float = 0.34,
    *,
    hatch: bool = False,
) -> None:
    """One bar with the mean of a score over the runs, its standard deviation and its value on top."""
    mean, sd = v.mean(), v.std()
    style = (
        {"facecolor": "white", "edgecolor": colour, "hatch": "////", "linewidth": 1}
        if hatch
        else {"color": colour}
    )
    ax.bar(x, mean, width, yerr=sd, error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2}, **style)
    ax.text(x, mean + sd + 0.02, f"{mean:.2f}", ha="center", fontsize=m.font - 2)


def example(det: gpd.GeoDataFrame, flag: str, change: str) -> pd.Series:
    """A mid sized detection of a flag and class, the third largest if there are three."""
    g = det[(det.flag == flag) & (det.change == change) & det.area_m2.between(150, 3000)]
    return g.sort_values("area_m2", ascending=False).iloc[min(2, len(g) - 1)]


def missed(name: str, det: gpd.GeoDataFrame) -> pd.Series:
    """A mid sized reference change on the held out tiles of a pair that no detection touches."""
    keys = {k for f in range(3) for k in held_keys(f, name)}
    ref = national_changes(name)
    pts = ref.representative_point()
    on = pd.Series(
        [(int(x // 1000), int(y // 1000)) in keys for x, y in zip(pts.x, pts.y, strict=True)],
        index=ref.index,
    )
    ref = ref[on & ~ref.intersects(det.union_all()) & ref.area.between(150, 3000)]
    return ref.assign(area_m2=ref.area).sort_values("area_m2", ascending=False).iloc[2]


def on_imagery(c: Point, half: float, years: Sequence[int]) -> Point:
    """Move a chip centre away from neighbouring tiles without cached imagery, so no black strips show."""
    kx, ky = int(c.x // 1000), int(c.y // 1000)

    def cached(dx: int, dy: int) -> bool:
        return all(tile_file((kx + dx, ky + dy), y).exists() for y in years)

    x0, y0 = kx * 1000, ky * 1000
    x = min(c.x, x0 + 1000 - half) if not cached(1, 0) else c.x
    x = max(x, x0 + half) if not cached(-1, 0) else x
    y = min(c.y, y0 + 1000 - half) if not cached(0, 1) else c.y
    y = max(y, y0 + half) if not cached(0, -1) else y
    return Point(x, y)


def fig_gallery(m: Medium, frac: float = 1.0) -> None:
    """Held out detections of both pairs at both flights, one per kind of outcome."""
    early, late = (r["pair"] for r in pairs())
    det = held_out("detections")
    of = {n: det[det.pair == n] for n in (early, late)}
    picks = {
        "(a) new,\nin TLM": (early, example(of[early], "confirmed by TLM", "new")),
        "(b) demolished,\nin TLM": (early, example(of[early], "confirmed by TLM", "demolished")),
        "(c) demolished,\nregister only": (
            early,
            example(of[early], "confirmed by register", "demolished"),
        ),
        "(d) new,\nin neither": (late, example(of[late], "candidate", "new")),
        "(e) label,\nnot detected": (late, missed(late, of[late])),
    }
    half = 45
    fig, axes = canvas(m, frac, 0.46, rows=2, cols=len(picks))
    for j, (title, (name, r)) in enumerate(picks.items()):
        p = pair_of(name)
        # a missed label is drawn dashed like every label, in the colour of its class
        style = "--" if j == len(picks) - 1 else "-"
        own = (single(r.geometry), {"color": CLASS[r.change], "linewidth": 1.6, "linestyle": style})
        years = (p["t1"], p["t2"])
        centre = on_imagery(r.geometry.centroid, half, years)
        for i, year in enumerate(years):
            chip(axes[i, j], year, centre, half, [(national_changes(name), LABEL_STYLE), own])
            year_tag(axes[i, j], year, m.font - 1)
        axes[0, j].set_title(title, fontsize=m.font - 0.5)
    scale_bar(axes[1, 0], m.font - 1)
    handles = [
        Line2D([], [], color=CLASS["new"], linewidth=1.6),
        Line2D([], [], color=CLASS["demolished"], linewidth=1.6),
        Line2D([], [], color="white", linewidth=0.9, linestyle="--", path_effects=HALO),
    ]
    labels = ["detected new", "detected demolished", "swissTLM3D change label"]
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        handlelength=3,
    )
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, m, "gallery")


def fmt(v: float) -> str:
    """A score with two decimals."""
    return f"{v:.2f}"


def count(n: int) -> str:
    """A count with a thin space between thousands."""
    return f"{n:,}".replace(",", "\\,")


def score_macros() -> dict[str, str]:
    """Mean out of fold scores per pair with suffix A or B and overall without suffix, and their spread."""
    s, out = cv(), {}
    cols = {
        "pxNew": "pixel F1 new",
        "pxDem": "pixel F1 demolished",
        "pxNewRec": "pixel F1 reconciled new",
        "pxDemRec": "pixel F1 reconciled demolished",
        "obNew": "object F1 new",
        "obDem": "object F1 demolished",
        "obNewRec": "object F1 reconciled new",
        "obDemRec": "object F1 reconciled demolished",
        "obNewGate": "object F1 reconciled gated new",
        "olIoU": "outline IoU",
        "olEdge": "outline edge m",
        "olArea": "outline area ratio",
    }
    for macro, col in cols.items():
        out[macro], out[macro + "Sd"] = fmt(s[col].mean()), fmt(s[col].std())
        for letter, p in zip("AB", pairs(), strict=False):
            out[macro + letter] = fmt(s.xs(p["pair"], level="pair")[col].mean())
    return out


def count_macros() -> dict[str, str]:
    """Counts of tiles, labels and detections."""
    out = {
        "nImagery": count(len(catalog()[0])),
        "nTrain": count(len(tiles())),
        "nHeld": count(int(cv().tiles.iloc[0])),
    }
    out["nHeldDet"] = count(len(held_out("detections")))
    avail = catalog()[0]
    out["nNoPair"] = count(sum(not any(tile_fits(k, p, avail) for p in pairs()) for k in avail))
    for letter, p in zip("AB", pairs(), strict=False):
        n = national_changes(p["pair"]).change.value_counts()
        out |= {f"pair{letter}": f"{p['t1']}/{p['t2']}", f"labNew{letter}": count(int(n["new"]))}
        out |= {
            f"labDem{letter}": count(int(n["demolished"])),
            f"lab{letter}": count(int(n.sum())),
            f"rels{letter}": f"{p['r1']} and {p['r2']}",
        }
    return out


def pr_macros() -> dict[str, str]:
    """Object precision and recall per class against the TLM labels, and where demolitions fall furthest behind."""
    s = cv()
    out = {
        f"ob{SHORT[c]}{m[0].upper()}": fmt(s[f"object {m} {c}"].mean())
        for c in CLASS
        for m in ("precision", "recall")
    }
    p = s["object precision new"].mean() - s["object precision demolished"].mean()
    r = s["object recall new"].mean() - s["object recall demolished"].mean()
    if abs(p - r) < CLOSE_SCORES:
        out["demWeak"] = "about equally on precision and recall"
    else:
        out["demWeak"] = "mostly on recall" if r > p else "mostly on precision"
    return out


def lag_macros() -> dict[str, str]:
    """How slowly the second flight of the first pair reaches the releases, two releases apart."""
    counts = all_digitising_counts(catalog()[1])
    p = pairs()[0]
    late = p["r2"]
    rels = sorted(counts)
    early = rels[rels.index(late) - 2]
    return {
        "lagFlight": str(p["t2"]),
        "lagEarly": early,
        "lagLate": late,
        "lagEarlyN": count(round(counts[early].get(p["t2"], 0), -3)),
        "lagLateN": count(round(counts[late].get(p["t2"], 0), -3)),
    }


# the largest unconfirmed held out detections are checked by eye and the verdicts sit in a CSV beside the report
N_AUDIT = 16
AUDIT = ROOT / "report" / "audit"
VERDICTS = ("real change", "false alarm", "unclear")


def audit_key(r: Mapping[Any, Any]) -> tuple[int, str, int, int]:
    """Fold, pair and rounded centre that find a detection in the audit table of an earlier run."""
    return int(r["fold"]), str(r["pair"]), round(float(r["x"])), round(float(r["y"]))


def audit_candidates() -> gpd.GeoDataFrame:
    """The largest held out detections neither TLM nor the register confirms, with verdicts."""
    det = held_out("detections")
    top = det[det.flag == "candidate"].nlargest(N_AUDIT, "area_m2").reset_index(drop=True)
    c = top.geometry.centroid
    top = top.assign(x=c.x.round(1), y=c.y.round(1), verdict="", note="")
    sheet = AUDIT / "unconfirmed_audit.csv"
    if sheet.exists():
        old = pd.read_csv(sheet, keep_default_na=False)
        found = {audit_key(r): (str(r["verdict"]), str(r["note"])) for r in old.to_dict("records")}
        got = [found.get(audit_key(r), ("", "")) for r in top.to_dict("records")]
        top = top.assign(verdict=[v for v, _ in got], note=[n for _, n in got])
    return top


def scale_bar(ax: Axes, size: float) -> None:
    """A white 20 m bar with its length above it in the bottom left corner of an image."""
    x0, y0 = ax.get_xlim()[0] + 6, ax.get_ylim()[0] + 6
    halo = [pe.Stroke(linewidth=3.5, foreground=INK), pe.Normal()]
    ax.plot(
        [x0, x0 + 20],
        [y0, y0],
        color="white",
        linewidth=2,
        solid_capstyle="butt",
        path_effects=halo,
    )
    ax.text(
        x0 + 10,
        y0 + 3,
        "20 m",
        color="white",
        ha="center",
        va="bottom",
        fontsize=size,
        path_effects=HALO,
    )


def fig_strip(m: Medium, frac: float = 1.0) -> None:
    """One held out new building before, after and with its detection outline, in a single row."""
    name = pairs()[0]["pair"]
    det = held_out("detections")
    det = det[(det.pair == name) & (det.flag == "confirmed by TLM") & (det.change == "new")]
    r = det[det.area_m2.between(300, 3000)].sort_values("area_m2", ascending=False).iloc[STRIP_PICK]
    p = pair_of(name)
    half = 40
    centre = on_imagery(r.geometry.centroid, half, (p["t1"], p["t2"]))
    outline = (single(r.geometry), {"color": CLASS["new"], "linewidth": 1.6})
    fig, axes = canvas(m, frac, 0.34, cols=3)
    for ax, year, layers in zip(
        axes[0], (p["t1"], p["t2"], p["t2"]), ([], [], [outline]), strict=True
    ):
        chip(ax, year, centre, half, layers)
        year_tag(ax, year, m.font - 1)
    scale_bar(axes[0, 0], m.font - 1)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.03)
    save(fig, m, "strip")


def year_tag(ax: Axes, year: int, size: float) -> None:
    """The flight year in white on a dark box in the top left corner of an image."""
    box_style = {"facecolor": INK, "edgecolor": "none", "pad": 1.5}
    ax.text(
        0.04,
        0.96,
        str(year),
        transform=ax.transAxes,
        color="white",
        ha="left",
        va="top",
        fontsize=size,
        bbox=box_style,
    )


def fit_half(geom: BaseGeometry) -> float:
    """Half the side of a square chip that shows a whole polygon with a margin, at least 40 m."""
    x0, y0, x1, y1 = geom.bounds
    return max(40.0, 0.6 * max(x1 - x0, y1 - y0))


def write_audit(m: Medium) -> None:
    """The audit table, keeping verdicts for the same detections, and a sheet of both flights."""
    top = audit_candidates()
    AUDIT.mkdir(parents=True, exist_ok=True)
    cols = ["fold", "pair", "change", "area_m2", "x", "y", "verdict", "note"]
    top[cols].round({"area_m2": 0}).to_csv(AUDIT / "unconfirmed_audit.csv", index=False)
    per_row = 4
    rows = -(-len(top) // per_row)
    fig, axes = canvas(m, 1.0, 1.18 * rows / (2 * per_row), rows=rows, cols=2 * per_row)
    for i, (geom, name, change) in enumerate(zip(top.geometry, top.pair, top.change, strict=True)):
        p, half = pair_of(str(name)), fit_half(geom)
        own = (single(geom), {"color": CLASS[str(change)], "linewidth": 1.2})
        for j, year in enumerate((p["t1"], p["t2"])):
            ax: Axes = axes[i // per_row, 2 * (i % per_row) + j]
            chip(ax, year, geom.centroid, half, [(national_changes(str(name)), LABEL_STYLE), own])
            ax.set_title(
                f"#{i + 1}  {year}" if j == 0 else f"{year}  ({2 * half:.0f} m)",
                fontsize=m.font - 1.5,
            )
    fig.subplots_adjust(wspace=0.03, hspace=0.18)
    fig.savefig(AUDIT / "unconfirmed_audit.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def audit_macros() -> dict[str, str]:
    """Counts of audited real changes, false positives and unclear cases, a question mark while any is unchecked."""
    v = pd.read_csv(AUDIT / "unconfirmed_audit.csv", keep_default_na=False).verdict
    done = v.isin(VERDICTS).all()
    out = {"auditN": str(len(v))}
    for macro, verdict in zip(("auditReal", "auditFalse", "auditUnclear"), VERDICTS, strict=True):
        out[macro] = str(int((v == verdict).sum())) if done else "?"
    return out


def write_numbers(folder: Path) -> None:
    """Every value the report quotes, as LaTeX macros."""
    macros = {**score_macros(), **count_macros(), **pr_macros(), **lag_macros(), **audit_macros()}
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "numbers.tex").write_text(
        "% written by scripts/make_figures.py\n" + "\n".join(lines) + "\n"
    )


def main() -> None:
    """Write every report figure, and the numbers for the report and the slides."""
    mpl.use("Agg")
    m = REPORT
    fig_release_lag(m, COLUMN)
    fig_folds_map(m, COLUMN)
    fig_scores(m, COLUMN)
    fig_strip(m, COLUMN)
    fig_gallery(m, 0.85)
    write_audit(m)
    write_numbers(REPORT.folder.parent)


if __name__ == "__main__":
    main()

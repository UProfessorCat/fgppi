"""Build the paper figures (two main-text, four supplement) from the
canonical result files.

Figure schematic: the three samples and the terms of Eq. (4); no data.

Figure hook: PPI vs untuned FG-PPI error bars under the working model
(simulations.csv, S = 2000).
Figure mechanism: coverage and half-width vs the parameter gamma for the
five arms (simulations.csv, S = 2000).
Figure heatmap: standard-PPI coverage and half-width over the
gold bias by error covariance grid (heatmap.csv, PPI only), an auxiliary
working-DGP illustration.

The line figures use a shared blue/orange/gray palette with line-style
and marker dual encoding, legible in grayscale and under color-blind
simulation. The heatmap is colormap-encoded: coverage on Blues,
half-width on Oranges. Figures are written to the figures/ folder as PDF;
the shipped PDFs are additionally converted to outlines for camera-ready.
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Serif body font and STIX math to match the Times-set paper; all text
# is >= 9pt at the final size and the figures are included unscaled.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.linewidth": 0.6, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

BLUE, ORANGE, GRAY = "#1f77b4", "#b54f00", "#666666"
# arm -> (color, linestyle, marker, label); blue = proxy-tuned PPI arms,
# orange = FG-PPI (ours), gray = gold-only and the anchor baseline.
STYLE = {
    "gold_only":  (GRAY,   ":",  "o", "gold-only"),
    "ppi":        (BLUE,   "-",  "s", "PPI"),
    "ppi_pp":     (BLUE,   "--", "^", "PPI++"),
    "ppi_anchor": (GRAY,   "-.", "D", "PPI on anchor"),
    "fg":         (ORANGE, "-",  "v", "FG-PPI"),
}
ARMS = ["gold_only", "ppi", "ppi_pp", "ppi_anchor", "fg"]


def read(path):
    with open(os.path.join(RES, path)) as fh:
        return list(csv.DictReader(fh))


def _sim():
    return [r for r in read("simulations.csv")
            if r["estimand"] == "mean" and r["S"] == "2000"
            and r["N"] == "5000" and r["n"] == "500" and r["m0"] == "100"]


def _series(rows, arm, field):
    pts = sorted((float(r["gamma"]), float(r[field])) for r in rows
                 if r["estimator"] == arm)
    return np.array([g for g, _ in pts]), np.array([v for _, v in pts])


def _grid(ax):
    ax.grid(True, color="0.85", zorder=0)
    ax.set_axisbelow(True)


def figure_hook():
    rows = _sim()
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    _grid(ax)
    ax.axhline(0.0, color="0.4", ls="--", lw=0.9, zorder=1)
    ax.text(0.565, 0.02, "no bias", color="0.4", fontsize=9)
    for arm, dx in (("ppi", -0.012), ("fg", 0.012)):
        g, c = _series(rows, arm, "bias")
        _, hw = _series(rows, arm, "hw")
        color, _ls, mk, _lab = STYLE[arm]
        ax.errorbar(g + dx, c, yerr=hw, fmt=mk, color=color, ms=4.5,
                    capsize=3, lw=1.2, elinewidth=1.2, zorder=3,
                    label="PPI" if arm == "ppi" else "FG-PPI")
    ax.set_xlabel(r"$\gamma$: share of the proxy's error in the gold label")
    ax.set_ylabel(r"mean estimate $-$ $\theta$")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4, borderpad=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_hook.pdf"))
    plt.close(fig)


def figure_mechanism():
    rows = _sim()
    fig, (axC, axW) = plt.subplots(1, 2, figsize=(6.9, 2.16))
    handles = []
    for arm in ARMS:
        color, ls, mk, lab = STYLE[arm]
        g, cov = _series(rows, arm, "coverage")
        h, = axC.plot(g, cov, color=color, ls=ls, marker=mk, ms=4, label=lab)
        handles.append(h)
        g, hw = _series(rows, arm, "hw")
        axW.plot(g, hw, color=color, ls=ls, marker=mk, ms=4)
    for ax in (axC, axW):
        _grid(ax)
        ax.set_xlabel(r"$\gamma$: share of the proxy's error in the gold label")
    axC.axhline(0.95, color="0.4", ls="--", lw=0.9)
    axC.set_ylabel("coverage"); axC.set_ylim(-0.03, 1.03)
    axC.set_title("(a)")
    axW.set_ylabel("mean half-width"); axW.set_title("(b)")
    fig.tight_layout(rect=[0, 0.11, 1, 1], w_pad=1.6)
    fig.legend(handles, [STYLE[a][3] for a in ARMS], loc="lower center",
               ncol=5, frameon=False, columnspacing=1.3, handletextpad=0.4,
               bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(OUT, "fig_mechanism.pdf"))
    plt.close(fig)


def figure_heatmap():
    rows = [r for r in read("heatmap.csv") if r["estimator"] == "ppi"]
    deltas = sorted(set(float(r["delta"]) for r in rows))
    rhos = sorted(set(float(r["rho"]) for r in rows))
    cov = np.full((len(deltas), len(rhos)), np.nan)
    hw = np.full((len(deltas), len(rhos)), np.nan)
    gaps = []
    for r in rows:
        i = deltas.index(float(r["delta"]))
        j = rhos.index(float(r["rho"]))
        cov[i, j] = float(r["coverage"])
        hw[i, j] = float(r["hw"])
        if r["theory"]:
            gaps.append(abs(float(r["coverage"]) - float(r["theory"])))
    bg = [0.4 * d for d in deltas]   # actual gold bias b_g = 0.4 delta

    def _txt(cmap_obj, t):
        # black or white cell text, whichever gives the higher WCAG contrast
        # against the cell colour; the chosen higher-contrast option always clears 4.5:1.
        r, g, b, _ = cmap_obj(float(t))
        lin = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        return "black" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "white"

    fig, (axc, axh) = plt.subplots(1, 2, figsize=(6.9, 3.2))
    for ax, M, ttl, cmap, fmt in (
            (axc, cov, "(a) PPI coverage", "Blues", "{:.2f}"),
            (axh, hw, "(b) PPI mean half-width", "Oranges", "{:.3f}")):
        cmap_obj = plt.get_cmap(cmap)
        if M is cov:
            norm = Normalize(vmin=0.0, vmax=1.0)
        else:
            norm = Normalize(vmin=np.nanmin(M), vmax=np.nanmax(M))
        im = ax.pcolormesh(rhos, bg, M, cmap=cmap_obj, norm=norm,
                           shading="nearest", edgecolors="white", linewidth=0.5)
        for i, y in enumerate(bg):
            for j, x in enumerate(rhos):
                val = M[i, j]
                ax.text(x, y, fmt.format(val), ha="center", va="center",
                        fontsize=9, color=_txt(cmap_obj, norm(val)))
        ax.set_xlabel(r"error covariance parameter $\rho$")
        ax.set_ylabel(r"gold bias $b_g$")
        ax.set_title(ttl)
        ax.set_xticks([0.0, 0.5, 1.0, 1.5])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(OUT, "fig_heatmap.pdf"))
    plt.close(fig)
    return float(np.mean(gaps)) if gaps else float("nan")


def figure_profiles():
    # Compact two-knob profiles from all 49 heatmap.csv cells (no slicing,
    # no interpolation): coverage vs the actual gold bias b_g = 0.4*delta
    # (one blue line per value of rho), and half-width vs rho (one orange
    # line per b_g).
    import matplotlib.cm as cm
    rows = [r for r in read("heatmap.csv") if r["estimator"] == "ppi"]
    deltas = sorted(set(float(r["delta"]) for r in rows))
    rhos = sorted(set(float(r["rho"]) for r in rows))
    cov = {(float(r["delta"]), float(r["rho"])): float(r["coverage"]) for r in rows}
    hw = {(float(r["delta"]), float(r["rho"])): float(r["hw"]) for r in rows}
    bg = [0.4 * d for d in deltas]
    fig, (axc, axw) = plt.subplots(1, 2, figsize=(6.9, 2.2))
    blues = plt.cm.Blues(np.linspace(0.4, 0.95, len(rhos)))
    for j, rho in enumerate(rhos):
        axc.plot(bg, [cov[(d, rho)] for d in deltas], color=blues[j],
                 marker="o", ms=2.5, lw=1.1)
    axc.axhline(0.95, color="0.5", ls="--", lw=0.8)
    axc.set_xlabel(r"gold bias $b_g$"); axc.set_ylabel("PPI coverage")
    axc.set_title("(a)"); _grid(axc)
    # colour bars use the same slice of each colormap as the lines
    blues_cmap = ListedColormap(plt.cm.Blues(np.linspace(0.4, 0.95, 256)))
    sm = cm.ScalarMappable(cmap=blues_cmap, norm=Normalize(min(rhos), max(rhos)))
    sm.set_array([]); fig.colorbar(sm, ax=axc, fraction=0.046, pad=0.03).set_label(r"error covariance parameter $\rho$")
    oranges = plt.cm.Oranges(np.linspace(0.4, 0.95, len(deltas)))
    for i, d in enumerate(deltas):
        axw.plot(rhos, [hw[(d, rho)] for rho in rhos], color=oranges[i],
                 marker="o", ms=2.5, lw=1.1)
    axw.set_xlabel(r"error covariance parameter $\rho$"); axw.set_ylabel("PPI mean half-width")
    axw.set_title("(b)"); _grid(axw)
    oranges_cmap = ListedColormap(plt.cm.Oranges(np.linspace(0.4, 0.95, 256)))
    sm2 = cm.ScalarMappable(cmap=oranges_cmap, norm=Normalize(min(bg), max(bg)))
    sm2.set_array([]); fig.colorbar(sm2, ax=axw, fraction=0.046, pad=0.03).set_label(r"gold bias $b_g$")
    fig.tight_layout(w_pad=1.4)
    fig.savefig(os.path.join(OUT, "fig_profiles.pdf"))
    plt.close(fig)


def figure_m0frontier():
    # anchor-size sweep at gamma = 0.5 (auxiliary working-DGP CSV, S = 1500);
    # legal arms only, no composite/guard.
    arms = [("anchor_only", GRAY, ":", "P", "anchor-only"),
            ("ppi_anchor", GRAY, "-.", "D", "PPI on anchor"),
            ("fg", ORANGE, "-", "v", "FG-PPI")]
    rows = [r for r in read("simulations.csv")
            if r["estimand"] == "mean" and r["N"] == "5000" and r["n"] == "500"
            and r["gamma"] == "0.5" and r["S"] == "1500"]
    def ser(arm, field):
        pts = sorted((int(r["m0"]), float(r[field])) for r in rows
                     if r["estimator"] == arm)
        return [m for m, _ in pts], [v for _, v in pts]
    fig, (axc, axw) = plt.subplots(1, 2, figsize=(6.9, 2.7))
    handles = []
    for arm, color, ls, mk, lab in arms:
        m, cov = ser(arm, "coverage")
        h, = axc.plot(m, cov, color=color, ls=ls, marker=mk, ms=4, label=lab)
        handles.append(h)
        m, hw = ser(arm, "hw")
        axw.plot(m, hw, color=color, ls=ls, marker=mk, ms=4)
    axc.axhline(0.95, color="0.4", ls="--", lw=0.9)
    for ax in (axc, axw):
        _grid(ax); ax.set_xscale("log"); ax.set_xticks([25, 50, 100, 200, 400])
        ax.set_xticklabels(["25", "50", "100", "200", "400"])
        ax.set_xlabel(r"anchor size $m_0$")
    axc.set_ylabel("coverage"); axc.set_ylim(0.90, 0.97); axc.set_title("(a)")
    axw.set_ylabel("mean half-width"); axw.set_title("(b)")
    fig.tight_layout(rect=[0, 0.12, 1, 1], w_pad=1.6)
    fig.legend(handles, [a[4] for a in arms], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(OUT, "fig_m0_frontier.pdf"))
    plt.close(fig)


def figure_schematic():
    # Concept figure for the Setup section (no data). Top: the three
    # disjoint samples, what each records, and the mean it supplies.
    # Bottom: a schematic number line with the expectation of each
    # estimator; the arrows add expectations, not sample means.
    # Single column, 3.3 x 2.62 in, saved at that exact size so the
    # 9 pt text prints at 9 pt.
    from matplotlib.patches import Rectangle, FancyArrowPatch
    from matplotlib.transforms import Bbox
    INK = "#222222"
    W, H = 3.3, 2.62

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])          # data units are inches
    ax.set_xlim(0, W); ax.set_ylim(-0.02, -0.02 + H); ax.axis("off")


    def T(x, y, s, **kw):
        kw.setdefault("ha", "center"); kw.setdefault("va", "center")
        kw.setdefault("color", INK); kw.setdefault("fontsize", 9)
        return ax.text(x, y, s, **kw)


    # ---------------------------------------------------------------- samples
    X_NAME, X_SIZE, X_MEAN = 0.13, 1.37, 2.86
    X_CELL = {"Y": 1.66, "f": 1.89, "g": 2.12, "a": 2.35}
    Y_HEAD, Y_ROWS = 2.47, [2.22, 1.98, 1.74]
    S = 0.125                                  # cell side

    T(X_NAME, Y_HEAD, "Sample", ha="left")
    T(X_SIZE, Y_HEAD, "Units")
    for k, x in X_CELL.items():
        T(x, Y_HEAD, rf"${k}$")
    T(X_MEAN, Y_HEAD, "Mean supplied")
    ax.plot([0.05, W - 0.05], [2.355, 2.355], color=INK, lw=0.6)

    rows = [
        (r"Unlabeled pool $\mathcal{U}$", r"$N$", "f", GRAY,
         r"$\overline{\,f\,}_{\mathcal{U}}$"),
        (r"Labeled sample $\mathcal{L}$", r"$n$", "fg", BLUE,
         r"$\overline{(g-f)}_{\mathcal{L}}$"),
        (r"Anchor $\mathcal{A}$", r"$m_0$", "fga", ORANGE,
         r"$\overline{(a-g)}_{\mathcal{A}}$"),
    ]
    for (name, size, rec, col, mean), y in zip(rows, Y_ROWS):
        ax.add_patch(Rectangle((0.05, y - 0.085), 0.035, 0.17, fc=col, ec="none"))
        T(X_NAME, y, name, ha="left")
        T(X_SIZE, y, size)
        for k, x in X_CELL.items():
            if k in rec:                       # recorded: filled square
                ax.add_patch(Rectangle((x - S / 2, y - S / 2), S, S,
                                       fc="#444444", ec="#444444", lw=0.6))
            else:                              # not recorded: open dotted square
                ax.add_patch(Rectangle((x - S / 2, y - S / 2), S, S, fc="none",
                                       ec="#666666", lw=0.6, ls=(0, (1.2, 1.2))))
        T(X_MEAN, y, mean, color=col)
    ax.plot([0.05, W - 0.05], [1.615, 1.615], color=INK, lw=0.6)

    # key for the squares (9 pt), right under the grid
    yk = 1.51
    ax.add_patch(Rectangle((1.13, yk - 0.045), 0.09, 0.09, fc="#444444",
                           ec="#444444", lw=0.6))
    T(1.26, yk, "recorded", ha="left", fontsize=9, color=GRAY)
    ax.add_patch(Rectangle((1.86, yk - 0.045), 0.09, 0.09, fc="none",
                           ec="#666666", lw=0.6, ls=(0, (1.2, 1.2))))
    T(1.99, yk, "not recorded", ha="left", fontsize=9, color=GRAY)

    # ------------------------------------------------------------ number line
    XF, XG, XT = 0.45, 1.68, 2.88            # E[f], E[g], theta (schematic)
    YA = 0.60                                # axis
    YAR = 0.95                               # arrows
    ax.plot([0.10, W - 0.10], [YA, YA], color=INK, lw=0.8)
    for x in (XF, XG, XT):
        ax.plot([x, x], [YA - 0.04, YA + 0.04], color=INK, lw=0.8)

    # markers: expectation of each estimator
    ax.plot(XF, YA, "o", ms=5.5, mfc="white", mec=GRAY, mew=1.2, zorder=3)
    ax.plot(XG, YA, "s", ms=5.5, mfc=BLUE, mec=BLUE, zorder=3)
    ax.plot(XT, YA, "v", ms=6.5, mfc=ORANGE, mec=ORANGE, zorder=3)

    T(XF, 0.41, r"$\mathbb{E}[f]$")
    T(XG, 0.41, r"$\mathbb{E}[g]=\theta+b_g$")
    T(XT, 0.41, r"$\mathbb{E}[a]=\theta$")
    T(XF, 0.21, "proxy mean", color=GRAY)
    T(XG, 0.21, "PPI", color=BLUE, fontweight="bold")
    T(XT, 0.21, "FG-PPI", color=ORANGE, fontweight="bold")
    T(XT, 0.06, "(Assumption 1)", color=ORANGE, fontsize=9)

    # the gold bias as a signed step from theta to E[g] (negative here),
    # opposite in direction to the gold bias correction above
    yb = YA + 0.105
    ax.add_patch(FancyArrowPatch((XT, yb), (XG, yb), arrowstyle="-|>",
                 mutation_scale=7, lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    T((XG + XT) / 2, yb + 0.085, r"gold bias $b_g=\mathbb{E}[g]-\theta$")

    # the two added terms, as steps
    ax.add_patch(FancyArrowPatch((XF, YAR), (XG - 0.03, YAR), arrowstyle="-|>",
                 mutation_scale=9, lw=1.4, color=BLUE, shrinkA=0, shrinkB=0))
    ax.plot([XG + 0.03, XT - 0.10], [YAR, YAR], color=ORANGE, lw=1.4,
            ls=(0, (4, 1.6)))                 # dashed shaft, solid head
    ax.add_patch(FancyArrowPatch((XT - 0.09, YAR), (XT, YAR), arrowstyle="-|>",
                 mutation_scale=9, lw=1.4, color=ORANGE, shrinkA=0, shrinkB=0))
    ax.plot([XF, XF], [YA + 0.07, YAR], color=GRAY, lw=0.6, ls=":")
    ax.plot(XF, YAR, "o", ms=3.5, color=GRAY)

    xm1, xm2 = (XF + XG) / 2, (XG + XT) / 2
    T(xm1, 1.27, "rectifier", color=BLUE)
    T(xm1, 1.09, r"$+\,\mathbb{E}[g-f]$", color=BLUE)
    T(xm2, 1.27, "gold bias correction", color=ORANGE)
    T(xm2, 1.09, r"$+\,\mathbb{E}[a-g]$", color=ORANGE)

    fig.savefig(os.path.join(OUT, "fig_schematic.pdf"),
                bbox_inches=Bbox([[0, 0], [W, H]]))
    plt.close(fig)

if __name__ == "__main__":
    figure_schematic()
    figure_hook()
    figure_mechanism()
    figure_profiles()
    figure_m0frontier()   # supplement
    gap = figure_heatmap()  # supplement
    print("wrote fig_schematic, fig_hook, fig_mechanism (main); fig_m0_frontier, fig_heatmap, fig_profiles (supplement)")
    print("heatmap mean abs gap to normal-approximation coverage: %.4f" % gap)

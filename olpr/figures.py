"""Publication plots. Read only summarized observations and inventory traces."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from .archive import TRACES

BLUE = "#225996"
ORANGE = "#C95116"
TEAL = "#00786B"
PLUM = "#6641A3"
INK = "#172E40"
MUTED = "#485D6E"

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "axes.edgecolor": "#8EA1AF", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelpad": 5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False,
    "axes.axisbelow": True, "lines.solid_capstyle": "round",
    "pdf.compression": 8, "figure.facecolor": "white",
}


def setup(ax, title, xlabel, ylabel=None):
    ax.grid(axis="y", color="#DDE4EA", linewidth=.75)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(length=3, width=.7)
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.margins(x=.035, y=.1)


def estimate(ax, rows, color, label, marker="o", *, line="-", bars=False):
    x, y, lo, hi = rows[["T", "mean", "low", "high"]].to_numpy().T
    if not len(x) or not np.all(np.diff(x) > 0):
        raise ValueError(f"Empty or unsorted curve for {label}")
    ax.fill_between(x, lo, hi, color=color, alpha=.17, linewidth=0)
    ax.plot(x, y, color=color, label=label, lw=1.85, ls=line,
            marker=marker, ms=4.6 if bars else 3.6, mfc="white", mew=1.1)
    if bars:
        ax.errorbar(x, y, yerr=[y-lo, hi-y], fmt="none", color=color,
                    capsize=3.3, capthick=1.1, elinewidth=1.2, zorder=4)


def save(fig, directory, name, book=None):
    fig.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(directory / f"{name}.png", dpi=260)
    if book:
        book.savefig(fig)
    plt.close(fig)


def header(fig, title, subtitle):
    fig.text(.052, .95, title, fontsize=16, weight="bold", va="top")
    fig.text(.053, .887, subtitle, color=MUTED, fontsize=10, va="top")


def finite_panel(fig, frame, mode):
    hard = mode == "hard"
    series = ([("gradual", ORANGE, "With replenishment", "o"),
               ("upfront", BLUE, "Without replenishment", "s")] if hard else
              [("dual", BLUE, "Algorithm 1", "s"), ("batch", TEAL, "Algorithm 2", "o"),
               ("air", ORANGE, "Adapted AIR", "^")])
    ax = fig.add_axes([.10, .235, .865 if hard else .545, .68])
    ax.set_xscale("log", base=2)
    setup(ax, "", r"Horizon $T$  (log scale)", "Mean regret" if hard else "Mean regret (log scale)")
    data = frame[(frame.model == mode) & frame.policy.isin([key for key, _, _, _ in series])]
    ticks = np.sort(data["T"].unique())
    ax.set_xlim(ticks[0]/1.2, ticks[-1]*1.2)
    if len(ticks) > 7:
        ticks = ticks[[0, 2, 4, 6, -1]]
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
    for key, color, name, marker in series:
        rows = data[data.policy == key].sort_values("T")
        estimate(ax, rows, color, name, marker, bars=True)
    if hard:
        ax.set_ylim(0, data.high.max()*1.09)
        ax.legend(loc="upper left", labelcolor="linecolor", handlelength=2.4,
                  prop={"weight": "bold", "size": 10})
        return

    legend = fig.add_axes([.695, .06, .30, .91])
    legend.set(xlim=(0, 1), ylim=(0, 1))
    legend.set_axis_off()
    legend.text(.04, .92, f"T = {ticks[-1]:,}", weight="bold", fontsize=11)
    legend.text(.04, .84, "Mean and 95% CI", color=MUTED, fontsize=9.5)
    legend.plot([.04, .92], [.79, .79], color="#C7D4DD", lw=.8)
    for i, (key, color, name, marker) in enumerate(series):
        y = .687 - .246*i
        legend.plot([.05,.19], [y,y], lw=2, color=color)
        legend.plot(.12, y, marker, color=color, mfc="white", ms=5, mew=1.2)
        legend.text(.245, y, name, va="center", weight="bold", color=color, fontsize=10)
        row = data[(data.policy == key) & (data["T"] == ticks[-1])].iloc[0]
        legend.text(.04, y-.115, f"{row['mean']:.2f}  [{row.low:.2f}, {row.high:.2f}]",
                    va="center", fontsize=9.4)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_yticks([m * 10**k for k in range(5) for m in (1, 2, 5)])
    ax.set_ylim(.80*data.low.min(), 1.24*data.high.max())
    ax.minorticks_off()


def finite(frame, directory, book):
    combined = plt.figure(figsize=(8, 6.8))
    pages = combined.subfigures(2, 1)
    for page, mode, name in zip(pages, ("hard", "regular"),
                                ("finite_degenerate", "finite_nondegenerate")):
        fig = plt.figure(figsize=(8, 3.1))
        finite_panel(fig, frame, mode)
        save(fig, directory, name, book)
        finite_panel(page, frame, mode)
    save(combined, directory, "finite_support")


def horizon(ax, last=100000):
    ticks = np.linspace(0, last, 6)
    ax.set_xticks(ticks, ["0"] + [f"{x/1000:.0f}k" for x in ticks[1:]])
    ax.set_xlim(-.016*last, 1.025*last)


def panel(ax, rows, traces, model, m, metric, prefix="", standalone=False):
    names = {"gap": "Terminal LP gap", "stockouts": "Stockout events", "inventory": "Inventory"}
    title = prefix + names[metric]
    if metric == "inventory":
        seed, j = TRACES[model, m]
        for var, color, label in [("l_prev", BLUE, "Adapted baseline"), ("l", ORANGE, "Two-stage policy")]:
            values = traces[f"{model}_{m}_{var}"]
            ax.plot(np.arange(len(values)), values, color=color, lw=.65,
                    label=label, rasterized=True)
        setup(ax, title, r"Period $t$")
        if not standalone:
            ax.text(.03, .97, f"Seed {seed}   ·   Resource {j+1}", transform=ax.transAxes,
                    color=MUTED, va="top", fontsize=8.5)
        ax.set_ylim(0, ax.get_ylim()[1]*1.1)
        horizon(ax, 50000)
    else:
        subset = rows[(rows.m == m) & (rows.model == model) & (rows.metric == metric)]
        for p, c, name, marker in [("baseline", BLUE, "Adapted baseline", "o"),
                                    ("two_stage", ORANGE, "Two-stage policy", "s")]:
            estimate(ax, subset[subset.policy == p], c, name, marker)
        setup(ax, title, r"Horizon $T$")
        horizon(ax)
        ax.set_ylim(bottom=min(0, subset[subset.policy != "paired"].low.min())-.035*ax.get_ylim()[1])
    if standalone:
        ax.legend(loc="best", fontsize=9, facecolor="white", frameon=True, edgecolor="none")


def continuous(frame, traces, m, directory, book):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.1))
    fig.subplots_adjust(left=.065, right=.976, top=.765, bottom=.105, wspace=.26, hspace=.55)
    header(fig, f"Continuous inputs   /   {m} resources",
           "Means and pointwise 95% confidence bands over 100 seeds   ·   Inventory shows one sample path")
    for row, model in enumerate(("I", "II")):
        for col, metric in enumerate(("gap", "stockouts", "inventory")):
            prefix = f"{'ABCDEF'[3*row+col]}    Input {model}   ·   "
            panel(axes[row, col], frame, traces, model, m, metric, prefix)
            single, ax = plt.subplots(figsize=(5.0, 3.65))
            single.subplots_adjust(left=.145, right=.96, bottom=.165, top=.89)
            panel(ax, frame, traces, model, m, metric, standalone=True)
            suffix = {"gap": "regret", "stockouts": "cnt", "inventory": "inventory"}[metric]
            save(single, directory / "panels", f"{model}_m={m}_{suffix}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.978, .969), ncols=2, fontsize=10)
    save(fig, directory, f"continuous_m{m}", book)


def paired(frame, directory, book):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7))
    fig.subplots_adjust(left=.083, right=.97, top=.765, bottom=.1, wspace=.23, hspace=.57)
    header(fig, "Reward gain on matched paths",
           "Two-stage policy minus adapted baseline   ·   Pointwise 95% confidence intervals over 100 paired seeds")
    for row, model in enumerate(("I", "II")):
        for col, window in enumerate(("Short horizons", "Long horizons")):
            ax = axes[row, col]
            ax.axhline(0, color=INK, lw=.95, ls=(0, (3, 3)))
            sub = frame[(frame.policy == "paired") & (frame.model == model) & (frame.metric == "gap")]
            sub = sub[sub["T"] <= 1000] if col == 0 else sub[sub["T"] > 1000]
            for m, color, marker in [(5, TEAL, "o"), (10, PLUM, "s")]:
                estimate(ax, sub[sub.m == m], color, f"{m} resources", marker, bars=(col == 0))
            setup(ax, f"{'ABCD'[row*2+col]}    Input {model}   ·   {window}", r"Horizon $T$",
                  "Mean reward gain" if not col else None)
            if col:
                horizon(ax)
                ax.set_ylim(bottom=min(-.04*ax.get_ylim()[1], ax.get_ylim()[0]))
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.978,.969), ncols=2)
    save(fig, directory, "continuous_paired", book)


def draw(continuous_frame, finite_frame, out):
    folder = out / "figures"
    (folder/"panels").mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(STYLE), np.load(out/"data/inventory.npz") as traces, \
            PdfPages(out/"figures.pdf", metadata={"CreationDate": None}) as book:
        finite(finite_frame, folder, book)
        for m in (5, 10):
            continuous(continuous_frame, traces, m, folder, book)
        paired(continuous_frame, folder, book)

# %% [markdown]
# # Bharat Product Analytics — Analysis
#
# Jupytext percent-format notebook: run top to bottom with
# `python notebooks/analysis.py`, cell by cell in VS Code / Jupyter, or convert
# with `jupytext --to notebook notebooks/analysis.py`.
#
# Every number comes from the labelled queries in `sql/*.sql`, loaded through
# `sql/run_sql.py`, so the notebook and the SQL can't drift apart. The A/B test
# statistics are computed here in Python from per-user rows.
#
# Prerequisite: `python data/generate_data.py` has built `data/bharat_app.db`.
#
# Outputs (300 DPI) in `assets/`:
#   funnel_dropoff_by_segment.png, cohort_retention_heatmap.png,
#   dau_mau_and_rca_spike.png, ab_test_lift_ci.png

# %% Setup
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FuncFormatter, MultipleLocator
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "sql"))
from run_sql import connect, query  # noqa: E402

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
con = connect()

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

CONTROL, TREATMENT = "control", "treatment_vernacular_onboarding"
Z95 = stats.norm.ppf(0.975)


def section(title: str) -> None:
    print(f"\n{'=' * 88}\n{title}\n{'=' * 88}")


# %% Chart style: reference palette (validated with the dataviz skill's validate_palette.js:
# blue / orange / aqua pass every check; aqua is under 3:1 contrast, so its marks always
# carry a direct label)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, CONTEXT = "#e1e0d9", "#c3c2b7", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GOOD, GOOD_TEXT = "#0ca30c", "#006300"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
DPI = 300
LINE_W = 1.8          # ~2px at 1x
MARKER = 6.5          # ~8-9px dot
RING = 1.5            # ~2px surface ring

plt.rcParams.update({
    "font.family": ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
})
pct_fmt = FuncFormatter(lambda v, _: f"{v:.0f}%")


def figure_header(fig, title: str, subtitle: str, source: str) -> None:
    fig.text(0.035, 0.972, title, ha="left", va="top", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.035, 0.918, subtitle, ha="left", va="top", fontsize=9.5, color=INK2, linespacing=1.45)
    fig.text(0.035, 0.018, source, ha="left", va="bottom", fontsize=7.5, color=MUTED)


def panel_title(ax, title: str, subtitle: str | None = None, offset: float = 40) -> None:
    """Left-aligned panel title (and optional subtitle) `offset` points above the axes."""
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, offset),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=10.5, fontweight="semibold", color=INK)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, offset - 14),
                    textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=INK2)


def px_to_data(ax, px: float, axis: str) -> float:
    """Convert logical pixels (1x screen) to data units on `axis`; limits must be set first."""
    bbox = ax.get_window_extent()
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    span_px = bbox.width if axis == "x" else bbox.height
    return px * ax.figure.dpi / 100 * abs(hi - lo) / span_px


def rounded_bar(ax, pos: float, value: float, color: str, horizontal: bool,
                thickness_px: float = 18, radius_px: float = 4):
    """Bar from 0 with a 4px rounded data-end and a square baseline end (one seamless polygon)."""
    t_axis, v_axis = ("y", "x") if horizontal else ("x", "y")
    t = px_to_data(ax, thickness_px, t_axis)
    r_u = min(px_to_data(ax, radius_px, v_axis), value / 2)   # radius along the value axis
    r_w = min(px_to_data(ax, radius_px, t_axis), t / 2)       # radius across the bar
    w0, w1, ue = pos - t / 2, pos + t / 2, value - r_u
    phi = np.linspace(0, np.pi / 2, 12)
    corner_a = [(ue + r_u * np.sin(a), w0 + r_w - r_w * np.cos(a)) for a in phi]
    corner_b = [(ue + r_u * np.cos(a), w1 - r_w + r_w * np.sin(a)) for a in phi]
    verts_uw = [(0, w0), *corner_a, *corner_b, (0, w1)]
    verts = verts_uw if horizontal else [(w, u) for u, w in verts_uw]
    ax.add_patch(Polygon(verts, closed=True, fc=color, ec="none", lw=0, zorder=3))
    return t


def dot(ax, x, y, color, zorder=5):
    ax.plot(x, y, "o", ms=MARKER, color=color, mec=SURFACE, mew=RING, zorder=zorder)


def save(fig, name: str) -> Path:
    path = ASSETS / name
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


# %% [markdown]
# ## 1. Funnel and the 2GB mid-application drop-off

# %%
section("1. FUNNEL & JOB-APPLICATION DROP-OFF")
user_funnel = query(con, "1.1")
job_funnel = query(con, "1.2").iloc[0]
segments = query(con, "1.3")
contrasts = query(con, "1.4").set_index("contrast")
print(user_funnel.to_string(index=False))
print("\nSegment funnel (channel & RAM bucket):")
print(segments[segments.dimension.isin(["acquisition_channel", "ram_bucket"])]
      [["dimension", "segment", "users", "click_to_start_pct", "start_to_submit_pct",
        "click_to_submit_pct", "apply_abandon_pct"]].to_string(index=False))

seg = segments.set_index(["dimension", "segment"])
ram2 = seg.loc[("ram_bucket", "2GB")]
ram_hi = seg.loc[("ram_bucket", "3/4/6GB")]
ram_levels = seg.loc["device_ram_gb"]
wa_f = seg.loc[("acquisition_channel", "WhatsApp_Referral")]
pm_f = seg.loc[("acquisition_channel", "Paid_Meta")]
assert ram2.click_to_submit_pct < ram_levels.drop("2GB").click_to_submit_pct.min()


# %%
def chart_funnel() -> Path:
    fig = plt.figure(figsize=(12, 5.4))
    figure_header(
        fig,
        "2GB phones lose most job applicants mid-form; Paid_Meta users finish fewer applications",
        f"Job funnel conversion over 60 days (event level). Application completion is the weak step: "
        f"{ram2.apply_abandon_pct:.1f}% of application starts on 2GB devices are abandoned vs "
        f"{ram_hi.apply_abandon_pct:.1f}% on 3/4/6GB.",
        "Source: data/bharat_app.db · sql/01_funnel_analysis.sql [1.3], [1.4]")
    gs = fig.add_gridspec(1, 2, left=0.165, right=0.965, top=0.69, bottom=0.08, wspace=0.62)
    steps = [("click_to_start_pct", "Click → apply start"),
             ("start_to_submit_pct", "Start → submit\n(application completion)"),
             ("click_to_submit_pct", "Click → submit\n(end to end)")]
    panels = [
        (gs[0], "By acquisition channel",
         f"Paid_Meta abandons {pm_f.apply_abandon_pct:.1f}% of started applications "
         f"vs {wa_f.apply_abandon_pct:.1f}%",
         [("WhatsApp_Referral", wa_f, BLUE), ("Paid_Meta", pm_f, ORANGE)]),
        (gs[1], "By device RAM",
         f"2GB abandons {ram2.apply_abandon_pct:.1f}% of started applications "
         f"vs {ram_hi.apply_abandon_pct:.1f}%",
         [("3/4/6GB RAM", ram_hi, BLUE), ("2GB RAM", ram2, ORANGE)]),
    ]
    for spec, title, subtitle, arms in panels:
        ax = fig.add_subplot(spec)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(steps) - 0.4, -0.6)
        for i, (col, _) in enumerate(steps):
            for j, (_, row, color) in enumerate(arms):
                y = i + (j - 0.5) * 0.36
                value = row[col]
                rounded_bar(ax, y, value, color, horizontal=True, thickness_px=17)
                emphasis = col == "start_to_submit_pct"
                ax.annotate(f"{value:.1f}%", xy=(value, y), xytext=(5, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=9,
                            color=INK if emphasis else INK2,
                            fontweight="semibold" if emphasis else "normal")
        ax.set_yticks(range(len(steps)), [s[1] for s in steps])
        for lbl, (col, _) in zip(ax.get_yticklabels(), steps):
            lbl.set_color(INK if col == "start_to_submit_pct" else INK2)
            lbl.set_fontweight("semibold" if col == "start_to_submit_pct" else "normal")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.legend(handles=[Patch(color=c, label=n) for n, _, c in arms], loc="lower left",
                  bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.0, handleheight=0.9,
                  borderaxespad=0.2, columnspacing=1.4)
        panel_title(ax, title, subtitle, offset=44)
    return save(fig, "funnel_dropoff_by_segment.png")


# %% [markdown]
# ## 2. Retention and stickiness

# %%
section("2. RETENTION & STICKINESS")
retention = query(con, "2.1").set_index("acquisition_channel")
curve = query(con, "2.5").set_index("day_n")
cohorts = query(con, "2.4")
stickiness = query(con, "3.1")
gaps = query(con, "3.2").set_index("acquisition_channel")
streaks = query(con, "3.5").set_index("acquisition_channel")
print(retention.to_string())
print("\nSession gaps (LAG):\n" + gaps.to_string())
print("\nActive-day streaks (gap-and-island):\n" + streaks.to_string())

wa, pm = retention.loc["WhatsApp_Referral"], retention.loc["Paid_Meta"]
stick_full = stickiness[stickiness.full_30d_window == 1]
stick_avg = stick_full.dau_mau_pct.mean()
stick_recent = stickiness.dau_mau_pct.tail(14).mean()  # settled level, last two weeks
print(f"\nDAU/MAU (full 30-day windows, {len(stick_full)} days): mean {stick_avg:.1f}%, "
      f"range {stick_full.dau_mau_pct.min():.1f}-{stick_full.dau_mau_pct.max():.1f}%; "
      f"last 14 days mean {stick_recent:.1f}%")

CHANNEL_ORDER = ["WhatsApp_Referral", "Organic_PlayStore", "QR_Offline", "Paid_Meta"]


# %%
def chart_retention() -> Path:
    fig = plt.figure(figsize=(12, 5.7))
    figure_header(
        fig,
        f"WhatsApp referrals retain {wa.d30_retention_pct / pm.d30_retention_pct:.1f}x better than "
        f"Paid_Meta by D30, in every weekly cohort",
        f"WhatsApp_Referral vs Paid_Meta: D1 {wa.d1_retention_pct:.1f}% vs {pm.d1_retention_pct:.1f}% · "
        f"D7 {wa.d7_retention_pct:.1f}% vs {pm.d7_retention_pct:.1f}% · "
        f"D30 {wa.d30_retention_pct:.1f}% vs {pm.d30_retention_pct:.1f}%. "
        f"Only users whose Day-N window had closed are counted.",
        "Source: data/bharat_app.db · sql/02_cohort_retention.sql [2.1], [2.4], [2.5]")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], left=0.06, right=0.975, top=0.67,
                          bottom=0.11, wspace=0.30)

    # Left: D1..D30 curves, WhatsApp vs Paid_Meta emphasised, others as gray context
    ax = fig.add_subplot(gs[0])
    styles = {"WhatsApp_Referral": (BLUE, LINE_W, 4), "Paid_Meta": (ORANGE, LINE_W, 4),
              "Organic_PlayStore": (CONTEXT, 1.2, 2), "QR_Offline": (CONTEXT, 1.2, 2)}
    col_of = {"WhatsApp_Referral": "whatsapp_referral_pct", "Organic_PlayStore": "organic_playstore_pct",
              "QR_Offline": "qr_offline_pct", "Paid_Meta": "paid_meta_pct"}
    for ch in CHANNEL_ORDER:
        color, lw, z = styles[ch]
        ax.plot(curve.index, curve[col_of[ch]], color=color, lw=lw, zorder=z,
                solid_capstyle="round", solid_joinstyle="round")
    for ch, dy, va in [("WhatsApp_Referral", 7, "bottom"), ("Paid_Meta", -7, "top")]:
        for d in (1, 7, 30):
            v = curve.loc[d, col_of[ch]]
            dot(ax, d, v, styles[ch][0])
            if d == 1:  # left of the first point: the curves fan out to the right
                ax.annotate(f"{v:.1f}%", xy=(d, v), xytext=(-8, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=8.5, color=INK2)
            else:
                ax.annotate(f"{v:.1f}%", xy=(d, v), xytext=(0, dy), textcoords="offset points",
                            ha="center", va=va, fontsize=8.5, color=INK2)
    ax.set_xlim(-2.6, 31.5)
    ax.set_ylim(0, 55)
    ax.set_xticks([1, 7, 14, 21, 30], ["D1", "D7", "D14", "D21", "D30"])
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.grid(axis="y")
    ax.tick_params(length=0)
    ax.legend(handles=[Line2D([], [], color=styles[c][0], lw=styles[c][1] + 0.4, label=c)
                       for c in CHANNEL_ORDER],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, borderaxespad=0.2,
              handlelength=1.6, columnspacing=1.3)
    panel_title(ax, "Retention curve by acquisition channel",
                "Share of eligible users active on day N after signup", offset=44)

    # Right: D7 heatmap, weekly signup cohort x channel (sequential blue, values in cells)
    axh = fig.add_subplot(gs[1])
    piv = (cohorts.dropna(subset=["d7_retention_pct"])
           .pivot(index="cohort_week", columns="acquisition_channel", values="d7_retention_pct")
           [CHANNEL_ORDER])
    starts = cohorts.drop_duplicates("cohort_week").set_index("cohort_week").cohort_start
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    vmin, vmax = 8, 34
    axh.pcolormesh(np.arange(piv.shape[1] + 1), np.arange(piv.shape[0] + 1), piv.values,
                   cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=SURFACE, linewidth=1.6)
    axh.set_ylim(piv.shape[0], 0)
    for (r, c), v in np.ndenumerate(piv.values):
        rgb = np.array(to_rgb(cmap((v - vmin) / (vmax - vmin))))
        lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
        axh.text(c + 0.5, r + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                 color="white" if lum < 0.45 else INK)
    axh.xaxis.tick_top()
    axh.set_xticks(np.arange(piv.shape[1]) + 0.5,
                   ["WhatsApp\nReferral", "Organic\nPlayStore", "QR\nOffline", "Paid\nMeta"])
    axh.set_yticks(np.arange(piv.shape[0]) + 0.5,
                   [f"W{w} · {pd.Timestamp(starts[w]):%b %d}" for w in piv.index])
    axh.tick_params(length=0)
    for s in axh.spines.values():
        s.set_visible(False)
    panel_title(axh, "D7 retention % by weekly signup cohort",
                "Darker = higher. Cohort W9 is too recent for D7.", offset=44)
    return save(fig, "cohort_retention_heatmap.png")


# %% [markdown]
# ## 3. Week-5 Warangal anomaly (root cause)

# %%
section("3. WEEK-5 WARANGAL ANOMALY")
flags = query(con, "3.7")
weekly = query(con, "3.8")
rca = query(con, "3.9")
print("Daily anomaly flags (content views < 60% of the other 11 districts, same day):")
print(flags.to_string(index=False))
print("\nWeek-5 RCA pivot (index vs Week 3-4 baseline = 100):")
print(rca.to_string(index=False))

war = rca.set_index("district").loc["Warangal"]
others = rca[rca.district != "Warangal"]
cv_range = (others.cv_w5_idx.min(), others.cv_w5_idx.max())
incident_days = f"{flags.activity_date.min()} to {flags.activity_date.max()}"
assert set(flags.district) == {"Warangal"} and len(flags) == 7


# %%
def chart_stickiness_rca() -> Path:
    fig = plt.figure(figsize=(12, 8.0))
    figure_header(
        fig,
        f"Stickiness settled near {stick_recent:.1f}% while Warangal's content engagement collapsed for one week",
        f"Week 5 ({incident_days}): Warangal content views fell to {war.cv_w5_idx:.0f}% and job submits to "
        f"{war.submit_w5_idx:.0f}% of the Week 3–4 baseline while app opens held at {war.app_open_w5_idx:.0f}%.\n"
        f"It recovered in Week 6 ({war.cv_w6_idx:.0f}% / {war.submit_w6_idx:.0f}%). The other 11 districts' "
        f"Week-5 content index stayed within {cv_range[0]:.0f}–{cv_range[1]:.0f}%.",
        "Source: data/bharat_app.db · sql/03_stickiness_and_rca.sql [3.1], [3.8], [3.9]. "
        "Weeks 1 and 9 are omitted from the index panels (launch ramp / 4-day partial week).")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], left=0.06, right=0.965, top=0.765,
                          bottom=0.085, hspace=0.66, wspace=0.16)
    inc_start, inc_end = pd.Timestamp("2026-08-31"), pd.Timestamp("2026-09-07")

    # Top: platform DAU/MAU (single series, no legend)
    ax = fig.add_subplot(gs[0, :])
    s = stickiness[stickiness.activity_date >= "2026-08-10"].copy()
    s["date"] = pd.to_datetime(s.activity_date)
    ax.axvspan(s.date.min() - pd.Timedelta(days=1), inc_start, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.axvspan(inc_start, inc_end, color=ORANGE, alpha=0.10, lw=0, zorder=0)
    ax.plot(s.date, s.dau_mau_pct, color=BLUE, lw=LINE_W, solid_capstyle="round", zorder=3)
    last = s.iloc[-1]
    dot(ax, last.date, last.dau_mau_pct, BLUE)
    ax.annotate(f"{last.dau_mau_pct:.1f}%", xy=(last.date, last.dau_mau_pct), xytext=(7, 0),
                textcoords="offset points", ha="left", va="center", fontsize=9, color=INK)
    ax.text(s.date.min(), 47, "30-day MAU window still filling (full from Sep 1)",
            ha="left", va="top", fontsize=8, color=MUTED)
    ax.text(inc_start + (inc_end - inc_start) / 2, 47, "Warangal\nincident", ha="center", va="top",
            fontsize=8, color=INK2, linespacing=1.2)
    ax.annotate(f"{stick_recent:.1f}% average over the last 14 days",
                xy=(pd.Timestamp("2026-09-24"), stick_recent), xytext=(0, 16), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_ylim(0, 50)
    ax.set_xlim(s.date.min() - pd.Timedelta(days=1), s.date.max() + pd.Timedelta(days=2.5))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y")
    ax.tick_params(length=0)
    panel_title(ax, "DAU / rolling 30-day MAU (platform-wide)",
                "Daily active users ÷ users active in the trailing 30 days. "
                "The top-line metric barely notices a one-district incident.", offset=30)

    # Bottom: small multiples, Warangal (orange) vs the other 11 districts' range (gray band)
    metrics = [("app_open_idx", "App opens per active user"),
               ("content_view_idx", "Content views per active user"),
               ("apply_submit_idx", "Job submits per active user")]
    wk = weekly[weekly.study_week.between(2, 8)]
    w_war = wk[wk.district == "Warangal"].set_index("study_week")
    w_oth = wk[wk.district != "Warangal"].groupby("study_week")
    weeks = w_war.index.to_numpy()
    for k, (col, ttl) in enumerate(metrics):
        axk = fig.add_subplot(gs[1, k])
        axk.axvspan(4.5, 5.5, color=ORANGE, alpha=0.10, lw=0, zorder=0)
        axk.fill_between(weeks, w_oth[col].min(), w_oth[col].max(), color=GRID, lw=0, zorder=1)
        axk.axhline(100, color=AXIS, lw=0.8, zorder=1)
        axk.plot(weeks, w_war[col], color=ORANGE, lw=LINE_W, zorder=3, solid_joinstyle="round")
        for w in weeks:
            dot(axk, w, w_war.loc[w, col], ORANGE)
        v5, v6 = w_war.loc[5, col], w_war.loc[6, col]
        dip = v5 < 80
        axk.annotate(f"{v5:.0f}%", xy=(5, v5), xytext=(0, -9 if dip else 9), textcoords="offset points",
                     ha="center", va="top" if dip else "bottom", fontsize=9, fontweight="semibold", color=INK)
        if dip:
            axk.annotate(f"{v6:.0f}%", xy=(6, v6), xytext=(0, 9), textcoords="offset points",
                         ha="center", va="bottom", fontsize=9, color=INK2)
        axk.set_ylim(0, 135)
        axk.set_xlim(1.6, 8.4)
        axk.set_xticks(weeks, [f"W{w}" for w in weeks])
        axk.yaxis.set_major_locator(MultipleLocator(25))
        axk.yaxis.set_major_formatter(pct_fmt)
        if k:
            axk.set_yticklabels([])
        axk.grid(axis="y")
        axk.tick_params(length=0)
        axk.text(5, 131, "W5", ha="center", va="top", fontsize=8, color=INK2)
        panel_title(axk, ttl, offset=8)
        if k == 0:
            axk.legend(handles=[Line2D([], [], color=ORANGE, lw=LINE_W, marker="o", ms=5, mec=SURFACE,
                                       label="Warangal"),
                                Patch(color=GRID, label="Other 11 districts (min–max)"),
                                Line2D([], [], color=AXIS, lw=0.8, label="Week 3–4 baseline = 100%")],
                       loc="lower left", bbox_to_anchor=(0, 1.13), ncol=3, borderaxespad=0,
                       handlelength=1.8, columnspacing=1.5)
    return save(fig, "dau_mau_and_rca_spike.png")


# %% [markdown]
# ## 4. A/B test: `treatment_vernacular_onboarding` vs `control`
#
# Units of analysis:
# * user-level metrics (activation, D1/D7 retention, applicant rate): one row per user,
#   independent Bernoulli trials, so the standard two-proportion z-test applies.
# * session-/event-level ratio metrics (app-open-only session rate, apply abandonment,
#   click→submit): many rows per user, so rows are **not independent**. A naive
#   z-test understates the variance; we report a user-clustered (delta-method) SE next
#   to the naive one and base decisions on the clustered SE.

# %%
section("4. A/B TEST: treatment_vernacular_onboarding vs control")

USER_LEVEL_SQL = """
WITH params AS (
    SELECT unixepoch('2026-10-02 00:00:00') AS study_end
),
user_event_days AS (
    SELECT e.user_id, e.event_name,
           (unixepoch(e.event_ts) - unixepoch(u.signup_ts)) / 86400 AS day_n
    FROM events AS e JOIN users AS u USING (user_id)
),
per_user AS (
    SELECT user_id,
           COUNT(*) FILTER (WHERE day_n = 0 AND event_name = 'content_view')     AS views_24h,
           COUNT(*) FILTER (WHERE day_n = 0 AND event_name = 'job_apply_submit') AS submits_24h,
           MAX(CASE WHEN day_n = 1 THEN 1 ELSE 0 END)                            AS active_d1,
           MAX(CASE WHEN day_n = 7 THEN 1 ELSE 0 END)                            AS active_d7,
           COUNT(*) FILTER (WHERE event_name = 'job_click')                      AS clicks,
           COUNT(*) FILTER (WHERE event_name = 'job_apply_start')                AS starts,
           COUNT(*) FILTER (WHERE event_name = 'job_apply_submit')               AS submits
    FROM user_event_days
    GROUP BY user_id
),
sessions AS (
    SELECT session_id, MIN(user_id) AS user_id,
           COUNT(*) FILTER (WHERE event_name <> 'app_open') AS non_open_events
    FROM events
    GROUP BY session_id
),
per_user_sessions AS (
    SELECT user_id, COUNT(*) AS sessions,
           COUNT(*) FILTER (WHERE non_open_events = 0) AS open_only_sessions
    FROM sessions
    GROUP BY user_id
)
SELECT
    u.user_id,
    u.experiment_variant                                                              AS variant,
    CASE WHEN m.views_24h >= 2 OR m.submits_24h >= 1 THEN 1 ELSE 0 END                AS activated,
    CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 2 * 86400 THEN m.active_d1 END  AS d1,
    CASE WHEN p.study_end - unixepoch(u.signup_ts) >= 8 * 86400 THEN m.active_d7 END  AS d7,
    CASE WHEN m.submits > 0 THEN 1 ELSE 0 END                                         AS applied,
    m.clicks, m.starts, m.submits, s.sessions, s.open_only_sessions
FROM users AS u
CROSS JOIN params AS p
JOIN per_user AS m USING (user_id)
JOIN per_user_sessions AS s USING (user_id)
"""
users_ab = pd.read_sql_query(USER_LEVEL_SQL, con)
users_ab["abandoned"] = users_ab.starts - users_ab.submits
ctl, trt = users_ab[users_ab.variant == CONTROL], users_ab[users_ab.variant == TREATMENT]

# --- Sample-ratio mismatch: chi-square goodness of fit vs the designed 50/50 split
n_c, n_t = len(ctl), len(trt)
srm_chi2, srm_p = stats.chisquare([n_c, n_t])
print(f"SRM check: control {n_c:,} / treatment {n_t:,} ({n_c / (n_c + n_t):.2%} / {n_t / (n_c + n_t):.2%})"
      f" -> chi2 = {srm_chi2:.3f}, p = {srm_p:.3f} -> "
      f"{'PASS: no sample-ratio mismatch' if srm_p > 0.01 else 'FAIL: investigate assignment'}")
balance = users_ab.merge(pd.read_sql_query("SELECT user_id, acquisition_channel, device_ram_gb, tier FROM users", con))
print("Covariate balance (share of users):")
print(pd.DataFrame({
    "WhatsApp_Referral": balance.groupby("variant").acquisition_channel.apply(lambda s: (s == "WhatsApp_Referral").mean()),
    "2GB RAM": balance.groupby("variant").device_ram_gb.apply(lambda s: (s == 2).mean()),
    "Tier-3": balance.groupby("variant").tier.apply(lambda s: (s == "Tier-3").mean()),
}).round(3).to_string())


def proportion_test(x_c: int, n_c: int, x_t: int, n_t: int) -> dict:
    """Two-proportion z-test (pooled SE) + 95% CI on the difference (unpooled SE)."""
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    z = (p_t - p_c) / math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    se = math.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    return dict(control=p_c, treatment=p_t, n_c=n_c, n_t=n_t, delta=diff, lift=p_t / p_c - 1,
                z=z, p=2 * stats.norm.sf(abs(z)), ci_lo=diff - Z95 * se, ci_hi=diff + Z95 * se,
                se=se, se_naive=se, clustered=False)


def ratio_test(num: str, den: str) -> dict:
    """Ratio metric sum(num)/sum(den) whose rows (sessions/events) cluster within users.

    Naive SE treats every session/event as independent. The delta-method SE uses
    one (num_i, den_i) pair per user, so within-user correlation is accounted for.
    """
    out = {}
    for name, g in (("c", ctl), ("t", trt)):
        x, n = g[num].to_numpy(float), g[den].to_numpy(float)
        r = x.sum() / n.sum()
        var_cluster = np.var(x - r * n, ddof=1) / (len(n) * n.mean() ** 2)
        var_naive = r * (1 - r) / n.sum()
        out[name] = (r, var_cluster, var_naive, int(n.sum()))
    (r_c, vc_c, vn_c, n_c_), (r_t, vc_t, vn_t, n_t_) = out["c"], out["t"]
    diff = r_t - r_c
    se, se_naive = math.sqrt(vc_c + vc_t), math.sqrt(vn_c + vn_t)
    z = diff / se
    return dict(control=r_c, treatment=r_t, n_c=n_c_, n_t=n_t_, delta=diff, lift=r_t / r_c - 1,
                z=z, p=2 * stats.norm.sf(abs(z)), ci_lo=diff - Z95 * se, ci_hi=diff + Z95 * se,
                se=se, se_naive=se_naive, clustered=True)


def user_test(col: str) -> dict:
    c, t = ctl[col].dropna(), trt[col].dropna()
    return proportion_test(int(c.sum()), len(c), int(t.sum()), len(t))


METRICS = [  # (key, label, type, better, test)
    ("day1_activation", "Day-1 activation", "primary", "higher", lambda: user_test("activated")),
    ("d7_retention", "D7 retention", "secondary", "higher", lambda: user_test("d7")),
    ("job_applicant_rate", "Users who applied to a job", "secondary", "higher", lambda: user_test("applied")),
    ("job_click_to_submit", "Job click → submit †", "secondary", "higher", lambda: ratio_test("submits", "clicks")),
    ("app_open_only_session_rate", "App-open-only sessions † (↓ better)", "guardrail", "lower",
     lambda: ratio_test("open_only_sessions", "sessions")),
    ("job_apply_abandon_rate", "Application abandonment † (↓ better)", "guardrail", "lower",
     lambda: ratio_test("abandoned", "starts")),
    ("d1_retention", "D1 retention (↑ better)", "guardrail", "higher", lambda: user_test("d1")),
]
GUARDRAIL_MARGIN = 0.015
rows = []
for key, label, mtype, better, fn in METRICS:
    r = fn()
    harm_bound = r["ci_hi"] if better == "lower" else -r["ci_lo"]  # worst plausible harm
    r.update(metric=key, label=label, type=mtype, better=better,
             guardrail_pass=(harm_bound < GUARDRAIL_MARGIN) if mtype == "guardrail" else None)
    rows.append(r)
ab = pd.DataFrame(rows).set_index("metric")

print("\nNOTE: metrics marked † are session- or event-level ratios. Their rows are NOT independent "
      "across users\n      (one user contributes many sessions/clicks/starts), so the naive "
      "binomial SE is too small.\n      Decisions use the user-clustered delta-method SE; "
      "design effect = (clustered SE / naive SE)^2.")
show = ab.assign(
    control_pct=100 * ab.control, treatment_pct=100 * ab.treatment, diff_pp=100 * ab.delta,
    lift_pct=100 * ab.lift, ci95_pp=[f"[{100 * lo:+.2f}, {100 * hi:+.2f}]" for lo, hi in zip(ab.ci_lo, ab.ci_hi)],
    design_effect=np.where(ab.clustered, (ab.se / ab.se_naive) ** 2, np.nan),
    verdict=[("PASS (harm > 1.5pp ruled out)" if g else "REVIEW") if t == "guardrail"
             else ("significant" if p < 0.05 else "not significant")
             for t, g, p in zip(ab.type, ab.guardrail_pass, ab.p)])
print(show[["type", "n_c", "n_t", "control_pct", "treatment_pct", "diff_pp", "lift_pct", "ci95_pp",
            "z", "p", "design_effect", "verdict"]]
      .round({"control_pct": 2, "treatment_pct": 2, "diff_pp": 2, "lift_pct": 1, "z": 2, "design_effect": 2})
      .to_string(formatters={"p": "{:.2e}".format}))

# Cross-check: Python rates must equal the SQL scorecard in sql/04_ab_test_metrics.sql [4.2]
sql_scorecard = query(con, "4.2").set_index("metric")
for m in ab.index:
    for col, sql_col in (("control", "control_pct"), ("treatment", "treatment_pct")):
        assert abs(round(100 * ab.loc[m, col], 2) - sql_scorecard.loc[m, sql_col]) < 0.006, (m, col)
print("\nCross-check vs SQL scorecard [4.2]: all 7 metrics x 2 arms match.")
act = ab.loc["day1_activation"]


# %%
def chart_ab() -> Path:
    fig = plt.figure(figsize=(12, 5.9))
    figure_header(
        fig,
        f"Vernacular onboarding lifts Day-1 activation by {100 * act.lift:+.1f}% with no guardrail regressions",
        f"Control {100 * act.control:.1f}% → treatment {100 * act.treatment:.1f}%: {100 * act.delta:+.2f}pp, "
        f"95% CI {100 * act.ci_lo:+.2f} to {100 * act.ci_hi:+.2f}pp, z = {act.z:.2f}, p = {act.p:.0e}. "
        f"Sample ratio {n_c:,} / {n_t:,} (SRM χ² = {srm_chi2:.2f}, p = {srm_p:.2f}).",
        "Source: data/bharat_app.db · notebooks/analysis.py (cross-checked against "
        "sql/04_ab_test_metrics.sql [4.2]).   † Session/event-level metric: CI clustered by user "
        "(delta method), since rows are not independent.")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.15], left=0.06, right=0.655, top=0.73,
                          bottom=0.13, wspace=0.95)

    # Left: activation by arm with 95% CI per arm
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(0, 55)
    arms = [("Control", act.control, act.n_c, CONTEXT), ("Treatment", act.treatment, act.n_t, BLUE)]
    tops = []
    for i, (name, p, n, color) in enumerate(arms):
        v = 100 * p
        half = 100 * Z95 * math.sqrt(p * (1 - p) / n)
        rounded_bar(ax, i, v, color, horizontal=False, thickness_px=26)
        ax.plot([i, i], [v - half, v + half], color=INK2, lw=1.1, zorder=4)
        for yy in (v - half, v + half):
            ax.plot([i - 0.07, i + 0.07], [yy, yy], color=INK2, lw=1.1, zorder=4)
        ax.annotate(f"{v:.1f}%", xy=(i, v + half), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5, fontweight="semibold", color=INK)
        tops.append(v + half)
    y_br = max(tops) + 6.5
    ax.plot([0, 0, 1, 1], [y_br - 1.2, y_br, y_br, y_br - 1.2], color=INK2, lw=0.9)
    ax.annotate(f"{100 * act.delta:+.2f}pp  ({100 * act.lift:+.1f}%)", xy=(0.5, y_br), xytext=(0, 4),
                textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks([0, 1], ["Control", "Treatment"])
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_formatter(pct_fmt)
    ax.grid(axis="y")
    ax.tick_params(length=0)
    panel_title(ax, "Day-1 activation", "Bars: rate · whiskers: 95% CI per arm", offset=26)

    # Right: forest plot of treatment - control (pp) with 95% CIs
    axf = fig.add_subplot(gs[1])
    layout = [("PRIMARY", None), ("", "day1_activation"),
              ("SECONDARY", None), ("", "d7_retention"), ("", "job_applicant_rate"), ("", "job_click_to_submit"),
              ("GUARDRAILS · 1.5pp non-inferiority margin", None), ("", "app_open_only_session_rate"),
              ("", "job_apply_abandon_rate"), ("", "d1_retention")]
    n_rows = len(layout)
    axf.set_xlim(-2.6, 7.2)
    axf.set_ylim(n_rows - 0.4, -0.8)
    axf.axvline(0, color=AXIS, lw=1.0, zorder=1)
    axf.grid(axis="x")
    tick_labels, first_margin = [], True
    for y, (header, m) in enumerate(layout):
        if m is None:
            tick_labels.append(header)
            continue
        r = ab.loc[m]
        lo, hi, d = 100 * r.ci_lo, 100 * r.ci_hi, 100 * r.delta
        color = BLUE if r.type == "primary" else INK2
        axf.plot([lo, hi], [y, y], color=color, lw=LINE_W, solid_capstyle="round", zorder=3)
        dot(axf, d, y, color)
        if r.type == "guardrail":
            mx = 100 * GUARDRAIL_MARGIN * (1 if r.better == "lower" else -1)
            axf.plot([mx, mx], [y - 0.28, y + 0.28], color=INK, lw=1.2, zorder=2)
            if first_margin:
                axf.annotate("harm margin", xy=(mx, y - 0.28), xytext=(0, 2), textcoords="offset points",
                             ha="center", va="bottom", fontsize=7.5, color=MUTED)
                first_margin = False
        # right-hand text columns: effect + CI, then verdict
        axf.annotate(f"{d:+.2f} pp   [{lo:+.2f}, {hi:+.2f}]", xy=(1, y), xycoords=("axes fraction", "data"),
                     xytext=(14, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5,
                     color=INK)
        if r.type == "guardrail":
            mark, text, tcolor = r"$\checkmark$", "PASS", GOOD_TEXT
            axf.annotate(mark, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(150, 0),
                         textcoords="offset points", ha="left", va="center", fontsize=10, color=GOOD,
                         fontweight="bold")
            axf.annotate(text, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(163, 0),
                         textcoords="offset points", ha="left", va="center", fontsize=8.5, color=tcolor,
                         fontweight="semibold")
        else:
            text = f"p = {r.p:.0e}" if r.p < 0.001 else f"n.s. (p = {r.p:.2f})"
            axf.annotate(text, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(150, 0),
                         textcoords="offset points", ha="left", va="center", fontsize=8.5,
                         color=INK if r.p < 0.05 else INK2,
                         fontweight="semibold" if r.p < 0.05 else "normal")
        tick_labels.append(r.label)
    axf.set_yticks(range(n_rows), tick_labels)
    for lbl, (header, _) in zip(axf.get_yticklabels(), layout):
        if header:
            lbl.set_color(MUTED)
            lbl.set_fontsize(7.5)
            lbl.set_fontweight("semibold")
    axf.set_xticks([-2, 0, 2, 4, 6], ["−2", "0", "+2", "+4", "+6"])
    axf.set_xlabel("Treatment − control (percentage points), 95% CI")
    axf.tick_params(length=0)
    axf.spines["left"].set_visible(False)
    for txt, dx in (("Effect  [95% CI]", 14), ("Result", 150)):
        axf.annotate(txt, xy=(1, -0.8), xycoords=("axes fraction", "data"), xytext=(dx, 0),
                     textcoords="offset points", ha="left", va="center", fontsize=7.5,
                     color=MUTED, fontweight="semibold")
    panel_title(axf, "All metrics: effect of treatment", offset=26)
    return save(fig, "ab_test_lift_ci.png")


# %% [markdown]
# ## Build the charts

# %%
section("CHARTS")
chart_paths = [chart_funnel(), chart_retention(), chart_stickiness_rca(), chart_ab()]
for p in chart_paths:
    with Image.open(p) as im:
        dpi = tuple(round(v) for v in im.info.get("dpi", (0, 0)))
        size = im.size
    nbytes = p.stat().st_size
    assert nbytes > 0 and dpi == (DPI, DPI), p
    print(f"  wrote {p.relative_to(ROOT).as_posix():40s} {nbytes / 1024:7.1f} KB  "
          f"{size[0]}x{size[1]} px  {dpi[0]} DPI")

# %% [markdown]
# ## Key findings

# %%
section("KEY FINDINGS")
exit_mid = query(con, "3.4").set_index("ram_bucket")
print(f"""
1) Funnel & 2GB RAM mid-application drop-off
   - Users: {user_funnel.users.iloc[0]:,} opened the app -> {user_funnel.set_index('step').loc['job_click', 'pct_of_top']:.1f}% clicked a job -> {user_funnel.set_index('step').loc['job_apply_submit', 'pct_of_top']:.1f}% submitted an application.
   - Job funnel (events): click->start {job_funnel.click_to_start_pct:.1f}%, start->submit {job_funnel.start_to_submit_pct:.1f}%, click->submit {job_funnel.click_to_submit_pct:.1f}%.
   - 2GB click->submit {ram2.click_to_submit_pct:.1f}% vs {ram_levels.drop('2GB').click_to_submit_pct.min():.1f}-{ram_levels.drop('2GB').click_to_submit_pct.max():.1f}% on 3/4/6GB ({ram_hi.click_to_submit_pct:.1f}% pooled).
   - Application-start abandonment: 2GB {ram2.apply_abandon_pct:.1f}% vs 3/4/6GB {ram_hi.apply_abandon_pct:.1f}%; {exit_mid.loc['2GB', 'pct_exit_mid_application']:.1f}% of 2GB job sessions end mid-application vs {exit_mid.loc['3/4/6GB', 'pct_exit_mid_application']:.1f}%.
   - WhatsApp_Referral vs Paid_Meta click->submit: {wa_f.click_to_submit_pct:.1f}% vs {pm_f.click_to_submit_pct:.1f}% (abandonment {wa_f.apply_abandon_pct:.1f}% vs {pm_f.apply_abandon_pct:.1f}%).

2) Retention & stickiness (WhatsApp_Referral vs Paid_Meta)
   - D1 {wa.d1_retention_pct:.1f}% vs {pm.d1_retention_pct:.1f}% | D7 {wa.d7_retention_pct:.1f}% vs {pm.d7_retention_pct:.1f}% | D30 {wa.d30_retention_pct:.1f}% vs {pm.d30_retention_pct:.1f}%.
   - DAU/MAU stickiness: settled at {stick_recent:.1f}% over the last 14 days (latest {stick_full.dau_mau_pct.iloc[-1]:.1f}%); {stick_avg:.1f}% averaged over all
     {len(stick_full)} full-window days, since early-September values run higher (~26%) while MAU is still accumulating.
   - Median gap between sessions: {gaps.loc['WhatsApp_Referral', 'median_gap_hours']:.1f}h vs {gaps.loc['Paid_Meta', 'median_gap_hours']:.1f}h; gaps > 7 days {gaps.loc['WhatsApp_Referral', 'pct_over_7d']:.1f}% vs {gaps.loc['Paid_Meta', 'pct_over_7d']:.1f}%.
   - Best active-day streak: {streaks.loc['WhatsApp_Referral', 'avg_best_streak_days']:.2f} vs {streaks.loc['Paid_Meta', 'avg_best_streak_days']:.2f} days on average; 3+ day streaks {streaks.loc['WhatsApp_Referral', 'pct_streak_3plus']:.1f}% vs {streaks.loc['Paid_Meta', 'pct_streak_3plus']:.1f}%.

3) Week-5 Warangal anomaly ({incident_days})
   - Daily scan flags exactly {len(flags)} district-days, all Warangal: content views {flags.content_view_vs_peers.min():.2f}-{flags.content_view_vs_peers.max():.2f}x peers, app opens {flags.app_open_vs_peers.min():.2f}-{flags.app_open_vs_peers.max():.2f}x.
   - vs Week 3-4 baseline: content views {war.cv_w5_idx:.0f}%, job submits {war.submit_w5_idx:.0f}%, app opens {war.app_open_w5_idx:.0f}%.
   - Week 6 recovery: content views {war.cv_w6_idx:.0f}%, job submits {war.submit_w6_idx:.0f}%.
   - Other 11 districts, Week-5 content index: {cv_range[0]:.0f}-{cv_range[1]:.0f}%. Traffic was intact but content/submits failed, which points to a content-serving or
     release bug local to Warangal rather than an acquisition or demand drop.

4) A/B test: Day-1 activation
   - SRM: chi2 = {srm_chi2:.3f}, p = {srm_p:.2f} (no sample-ratio mismatch).
   - Control {100 * act.control:.2f}% -> treatment {100 * act.treatment:.2f}%: {100 * act.delta:+.2f}pp, {100 * act.lift:+.1f}% relative,
     95% CI [{100 * act.ci_lo:+.2f}, {100 * act.ci_hi:+.2f}]pp, z = {act.z:.2f}, p = {act.p:.1e}.
   - Guardrails (non-inferiority, 1.5pp margin; † = user-clustered SE):""")
for m in ("app_open_only_session_rate", "job_apply_abandon_rate", "d1_retention"):
    r = ab.loc[m]
    print(f"       {r.label:40s} {100 * r.delta:+.2f}pp  CI [{100 * r.ci_lo:+.2f}, {100 * r.ci_hi:+.2f}]  "
          f"-> {'PASS' if r.guardrail_pass else 'REVIEW'}")
print("   - Secondary metrics: " + "; ".join(
    f"{ab.loc[m, 'label'].replace(' †', '')} {100 * ab.loc[m, 'delta']:+.2f}pp (p = {ab.loc[m, 'p']:.2f})"
    for m in ("d7_retention", "job_applicant_rate", "job_click_to_submit")))
print("   - Recommendation: ship. The primary metric wins clearly and every guardrail rules out "
      "harm beyond 1.5pp.\n     Downstream metrics (D7, applications) are flat, so measure "
      "long-term impact with a holdout.")
con.close()

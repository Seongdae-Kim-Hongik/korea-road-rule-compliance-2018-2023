#!/usr/bin/env python3
"""Figures 1-4 from the result tables written by run_analysis.py."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.environ.get("OUT_DIR", "results")
FIG = os.environ.get("FIG_DIR", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#1F7A7A"
AMBER = "#C67D1A"
SLATE = "#5B6770"

sb_t = pd.read_csv(os.path.join(RES, "seatbelt_annual_trajectories.csv"))
sb_es = pd.read_csv(os.path.join(RES, "seatbelt_ddd_event_study.csv"))
hel_t = pd.read_csv(os.path.join(RES, "helmet_annual_trajectories.csv"))
il_t = pd.read_csv(os.path.join(RES, "illegal_riding_annual_trajectories.csv"))
cg = pd.read_csv(os.path.join(RES, "table3_urban_rural_gradient.csv"))
ml = pd.read_csv(os.path.join(RES, "table4_multilevel_229dist_icc_mor.csv"))
fat = pd.read_csv(os.path.join(RES, "table5_district_fatalities_by_tier.csv"))

# =====================================================================
# FIGURE 1: Mandate-Without-Enforcement Decay (2018 All-Seat Seatbelt Law)
#           Panel A: 4 Seat x Road Series (502,885 obs)
#           Panel B: Year-by-Year Urban-Only DID vs Triple-Difference (DDD)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.8))
plt.subplots_adjust(left=0.075, right=0.965, top=0.86, bottom=0.19, wspace=0.26)

# Panel A: Observed Seatbelt Compliance (%)
ax1.axvline(2018.5, color=CRIMSON, ls='--', lw=1.1, alpha=0.8)
ax1.text(2018.58, 22.0, "Sept 2018\nAll-Seat Law", fontsize=8.0, color=CRIMSON, fontweight='bold', va='bottom')
for (u, r, lbl, clr, mk, ls) in [
    (0, 0, 'Expressway Front Driver', NAVY, 's', '--'),
    (1, 0, 'Urban Front Driver', TEAL, 'o', '-'),
    (0, 1, 'Expressway Rear (comparison)', AMBER, '^', '--'),
    (1, 1, 'Urban Rear (newly mandated)', CRIMSON, 'D', '-'),
]:
    g = sb_t[(sb_t['urban']==u) & (sb_t['rear']==r)].sort_values('year')
    ax1.plot(g['year'], g['mean'], color=clr, marker=mk, ls=ls, lw=2.2, ms=5.8, label=lbl)



ax1.set_xticks(range(2018, 2024))
ax1.set_ylim(18, 105)
ax1.set_ylabel("Observed Seatbelt Wearing Rate (%)")
ax1.set_title("A. Seatbelt wearing by road type and seat", loc='left', pad=10)
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.0)

# Panel B: Dynamic Event Study — Urban Within-Vehicle DID vs Triple-Difference (DDD)
ax2.axhline(0, color="#333333", lw=1.0)
ax2.axvline(2018.5, color=CRIMSON, ls='--', lw=1.0, alpha=0.8)
ax2.axvspan(2020.5, 2023.35, color="#FDEEE9", alpha=0.75, zorder=0)
yrs = sb_es['year'].values
ax2.errorbar(yrs - 0.08, sb_es['urb_rear_did'], yerr=1.96*sb_es['urb_se'], fmt='o-', color=NAVY, capsize=3.2, lw=2.0, ms=5.5, label='Urban Within-Vehicle DID (Rear - Front)')
ax2.errorbar(yrs + 0.08, sb_es['ddd'], yerr=1.96*sb_es['se'], fmt='D--', color=CRIMSON, capsize=3.2, lw=2.0, ms=5.5, label='Triple-Difference (Urban vs. Expr x Rear)')

ax2.set_xticks(range(2018, 2024))
ax2.set_xlim(2017.6, 2023.4)
ax2.set_ylim(-48, 46)
ax2.set_ylabel("Difference relative to 2018 (pp, cluster-robust 95% CI)")
ax2.set_title("B. Year-specific differences relative to 2018", loc='left', pad=10)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.0)


fig.savefig(os.path.join(FIG, "Figure_1.png"))
plt.close(fig)

# =====================================================================
# FIGURE 2: The Platform Delivery Safety Paradox (875,489 Motorcyclists)
#           Panel A: Self-Protection (Helmet Wearing, 2018-2023, N=509,850)
#           Panel B: Externalized Risk (Illegal Riding, 2020-2023, N=365,639)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4))
plt.subplots_adjust(left=0.075, right=0.965, top=0.85, bottom=0.14, wspace=0.26)

# Panel A: Helmet Wearing (Commercial Delivery vs Private)
ax1.axvspan(2019.5, 2023.35, color="#E8EEF5", alpha=0.75, zorder=0)
ax1.axvline(2019.5, color=SLATE, ls='--', lw=1.0)
for c_val, lbl, clr, mk in [(1, 'Commercial riders', NAVY, 'o'), (0, 'Private riders', TEAL, 's')]:
    g = hel_t[hel_t['comm']==c_val].sort_values('year')
    ax1.plot(g['year'], g['mean'], color=clr, marker=mk, lw=2.4, ms=6.0, label=lbl)
    for _, r in g.iterrows():
        off = 1.0 if c_val == 1 else -1.9
        ax1.text(r['year'], r['mean'] + off, f"{r['mean']:.1f}%", ha='center', fontsize=7.8, fontweight='bold', color=clr)


ax1.set_xticks(range(2018, 2024))
ax1.set_xlim(2017.6, 2023.4)
ax1.set_ylim(73, 102)
ax1.set_ylabel("Observed Helmet Wearing Rate (%)")
ax1.set_title("A. Helmet wearing, 2018–2023", loc='left', pad=10)
ax1.legend(loc='lower right', bbox_to_anchor=(0.99, 0.20), frameon=True, facecolor='white', framealpha=0.94, edgecolor='#CCCCCC')

# Panel B: Illegal Riding Violations (Commercial Delivery vs Private, 2020-2023)
ax2.axvspan(2021.5, 2023.35, color="#FDEEE9", alpha=0.75, zorder=0)
ax2.axvline(2021.5, color=CRIMSON, ls='--', lw=1.0)
for c_val, lbl, clr, mk in [(1, 'Commercial riders', CRIMSON, 'o'), (0, 'Private riders', TEAL, 's')]:
    g = il_t[il_t['comm']==c_val].sort_values('year')
    ax2.plot(g['year'], g['mean'], color=clr, marker=mk, lw=2.4, ms=6.2, label=lbl)
    for _, r in g.iterrows():
        off = 1.6 if c_val == 1 else -2.8
        ax2.text(r['year'], r['mean'] + off, f"{r['mean']:.1f}%", ha='center', fontsize=8.1, fontweight='bold', color=clr)



ax2.set_xticks(range(2020, 2024))
ax2.set_xlim(2019.65, 2023.35)
ax2.set_ylim(19, 63)
ax2.set_ylabel("Observed Illegal Riding Violation Rate (%)")
ax2.set_title("B. Any recorded riding violation, 2020–2023", loc='left', pad=10)
ax2.legend(loc='upper right', bbox_to_anchor=(0.99, 0.99), frameon=True, facecolor='white', framealpha=0.94, edgecolor='#CCCCCC')


fig.savefig(os.path.join(FIG, "Figure_2.png"))
plt.close(fig)

# =====================================================================
# FIGURE 3: Urban–Rural Enforcement Gradient Across 4 Municipal Tiers
#           & Multilevel 229-District Stratification (MOR)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.8))
plt.subplots_adjust(left=0.075, right=0.965, top=0.85, bottom=0.20, wspace=0.27)

# Panel A: 4 Municipal Tiers — Helmet Compliance vs Illegal Riding Gap
tier_order = ['Metro District (Gu)', 'Large City (>=300K)', 'Small/Mid City (<300K)', 'Rural County (Gun)']
tier_short = ['Metro District\n(Gu)', 'Large City\n(>=300K)', 'Small/Mid City\n(<300K)', 'Rural County\n(Gun)']
cg_s = cg.set_index('city_tier').loc[tier_order]
x = np.arange(4); w = 0.20

b1 = ax1.bar(x - 1.5*w, cg_s['helmet_comm'], width=w, color=NAVY, alpha=0.90, label='Comm. Helmet (%)')
b2 = ax1.bar(x - 0.5*w, cg_s['helmet_priv'], width=w, color=TEAL, alpha=0.88, label='Private Helmet (%)')
b3 = ax1.bar(x + 0.5*w, cg_s['illegal_comm'], width=w, color=CRIMSON, alpha=0.88, label='Comm. Illegal (%)')
b4 = ax1.bar(x + 1.5*w, cg_s['illegal_priv'], width=w, color=AMBER, alpha=0.88, label='Private Illegal (%)')
for bars, clr in [(b1, NAVY), (b2, TEAL), (b3, CRIMSON), (b4, AMBER)]:
    for b in bars:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.0f}", ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=clr)

ax1.set_xticks(x)
ax1.set_xticklabels(tier_short, fontsize=8.5)
ax1.set_ylim(0, 108)
ax1.set_ylabel("Observed Rate (%)")
ax1.set_title("A. Observed rates by municipal tier", loc='left', pad=10)
ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.0)

# Panel B: Multilevel 229-District Median Odds Ratios (MOR: Pre-2020 vs Post-2020)
oc_list = ['Motorcycle Helmet', 'Urban Rear Seatbelt', 'Urban Driver Seatbelt', 'Crosswalk Stop-Line']
oc_short = ['Motorcycle\nHelmet', 'Urban Rear\nSeatbelt', 'Urban Driver\nSeatbelt', 'Crosswalk\nStop-Line']
x2 = np.arange(4); w2 = 0.34
pre_v = [ml[(ml['period']=='Pre-2020 (2018–2019)') & (ml['outcome']==o)]['mor'].values[0] for o in oc_list]
pst_v = [ml[(ml['period']=='Post-2020 (2020–2023)') & (ml['outcome']==o)]['mor'].values[0] for o in oc_list]

bp1 = ax2.bar(x2 - w2/2, pre_v, width=w2, color=NAVY, alpha=0.88, label='Pre-2020 (2018–2019)')
bp2 = ax2.bar(x2 + w2/2, pst_v, width=w2, color=CRIMSON, alpha=0.88, label='Post-2020 (2020–2023)')
for bars, clr in [(bp1, NAVY), (bp2, CRIMSON)]:
    for b in bars:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, v + 0.05, f"{v:.2f}", ha='center', va='bottom', fontsize=8.1, fontweight='bold', color=clr)
ax2.axhline(1.0, color="#333333", lw=0.9, ls='--')
ax2.set_xticks(x2)
ax2.set_xticklabels(oc_short, fontsize=8.5)
ax2.set_ylim(0.8, 3.1)
ax2.set_ylabel("Approximate median odds ratio")
ax2.set_title("B. Between-district variation", loc='left', pad=10)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.1)


fig.savefig(os.path.join(FIG, "Figure_3.png"))
plt.close(fig)

# =====================================================================
# FIGURE 4: 229-District Traffic & Pedestrian Fatality Trajectories (2018–2023)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.6))
plt.subplots_adjust(left=0.075, right=0.965, top=0.86, bottom=0.19, wspace=0.25)

tier_styles = [
    ('Rural County (Gun)', CRIMSON, 'o', '-'),
    ('Small/Mid City (<300K)', AMBER, 's', '-'),
    ('Large City (>=300K)', TEAL, '^', '--'),
    ('Metro District (Gu)', NAVY, 'D', '-'),
]

for ax, col, title, ylab, ylim in [
    (ax1, 'mean_car_rate', 'A. Automobile-crash deaths per 100,000', 'Annual Traffic Fatalities per 100,000 Pop.', (0, 20.5)),
    (ax2, 'mean_ped_rate', 'B. Pedestrian deaths per 100,000', 'Annual Pedestrian Fatalities per 100,000 Pop.', (0, 7.6)),
]:
    ax.axvline(2019.5, color=SLATE, ls='--', lw=1.0)
    ax.axvspan(2019.5, 2023.35, color="#E8EEF5", alpha=0.65, zorder=0)
    for t_lbl, clr, mk, ls in tier_styles:
        g = fat[fat['cgrp_lbl']==t_lbl].sort_values('year')
        ax.plot(g['year'], g[col], color=clr, marker=mk, ls=ls, lw=2.3, ms=5.8, label=t_lbl)
    ax.set_xticks(range(2018, 2024))
    ax.set_xlim(2017.6, 2023.4)
    ax.set_ylim(ylim)
    ax.set_ylabel(ylab)
    ax.set_title(title, loc='left', pad=10)

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.52, 0.02), ncol=4, frameon=False, fontsize=8.5)





fig.savefig(os.path.join(FIG, "Figure_4.png"))
plt.close(fig)


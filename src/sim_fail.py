import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

# 1. Load both files and normalize column names
sim = pd.read_parquet("data/codlag_dataset.parquet", engine="pyarrow")
orig = pd.read_parquet("data/data.parquet", engine="pyarrow")

rename_map = {
    "GTT": "GT_T",
    "GTn": "GT_n",
    "GGn": "GG_n",
    "Ts": "T_s",
    "Tp": "T_p",
    "GT_compressor_decay": "kMc",
    "GT_turbine_decay": "kMt",
}
orig = orig.rename(columns=rename_map)

# 2. Align strictly on operating state (lp, kMc, kMt) rounded to avoid float mismatch
keys = ["lp", "kMc", "kMt"]
for df in (sim, orig):
    for k in keys:
        df[k] = df[k].round(3)

merged = orig.merge(sim, on=keys, suffixes=("_orig", "_sim"), how="inner")
print(f"Matched rows: {len(merged):,} / orig={len(orig):,}, sim={len(sim):,}")

# 3. Compute per-column deviation metrics (%)
features = [c for c in orig.columns if c not in keys]
rows = []
for col in features:
    o = merged[f"{col}_orig"].to_numpy()
    s = merged[f"{col}_sim"].to_numpy()

    mean_o, mean_s = np.mean(o), np.mean(s)
    med_o, med_s = np.median(o), np.median(s)

    mean_diff_pct = (mean_s - mean_o) / mean_o * 100 if abs(mean_o) > 1e-12 else np.nan
    med_diff_pct = (med_s - med_o) / med_o * 100 if abs(med_o) > 1e-12 else np.nan

    valid = np.abs(o) > 1e-12
    rel_err = (s[valid] - o[valid]) / o[valid] * 100
    mpe_pct = np.mean(rel_err)
    mape_pct = np.mean(np.abs(rel_err))
    max_ape_pct = np.max(np.abs(rel_err))
    ks_stat, _ = ks_2samp(o, s)

    rows.append({
        "column": col,
        "orig_mean": mean_o,
        "sim_mean": mean_s,
        "orig_std": np.std(o),
        "sim_std": np.std(s),
        "mean_dev_%": mean_diff_pct,
        "median_dev_%": med_diff_pct,
        "MPE_%": mpe_pct,
        "MAPE_%": mape_pct,
        "max_APE_%": max_ape_pct,
        "KS_stat": ks_stat,
    })

summary = pd.DataFrame(rows).sort_values("MAPE_%", ascending=False)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 140)
print(summary.round(3).to_string(index=False))

# 4. Overlaid distribution histograms (3 x 5 grid for all 15 features)
fig, axes = plt.subplots(3, 5, figsize=(20, 11))
for ax, col in zip(axes.flat, features):
    sns.histplot(orig[col], stat="density", bins=35, alpha=0.45, label="Original", color="#1f77b4", ax=ax)
    sns.histplot(sim[col], stat="density", bins=35, alpha=0.45, label="Simulated", color="#ff7f0e", ax=ax)
    mape = summary.loc[summary["column"] == col, "MAPE_%"].iloc[0]
    ax.set_title(f"{col} (MAPE: {mape:.1f}%)", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Distribution Comparison: Original (data.parquet) vs. Simulated (codlag_dataset.parquet)", fontsize=13)
fig.tight_layout()
plt.savefig("distribution_comparison.png", dpi=150)

# 5. Mean Signed Deviation (%) & MAPE (%) bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
ordered = summary.sort_values("MAPE_%", ascending=True)
axes[0].barh(ordered["column"], ordered["MPE_%"], color=["#d62728" if x < 0 else "#2ca02c" for x in ordered["MPE_%"]])
axes[0].axvline(0, color="black", linewidth=0.8)
axes[0].set_title("Mean Percentage Error (MPE %, Signed Bias)")
axes[0].set_xlabel("% Deviation vs. Original")

axes[1].barh(ordered["column"], ordered["MAPE_%"], color="#1f77b4")
axes[1].set_title("Mean Absolute Percentage Error (MAPE %)")
axes[1].set_xlabel("% Absolute Deviation vs. Original")
fig.tight_layout()
plt.savefig("percentage_deviation_bars.png", dpi=150)

# 6. Healthy baseline curves vs. Lever Position (kMc=1.0, kMt=1.0)
healthy = merged[(merged["kMc"] == 1.0) & (merged["kMt"] == 1.0)].sort_values("lp")
fig, axes = plt.subplots(3, 5, figsize=(20, 11), sharex=True)
for ax, col in zip(axes.flat, features):
    ax.plot(healthy["lp"], healthy[f"{col}_orig"], "o-", label="Original", color="#1f77b4")
    ax.plot(healthy["lp"], healthy[f"{col}_sim"], "s--", label="Simulated", color="#ff7f0e")
    ax.set_title(col, fontsize=10)
    ax.set_xlabel("lp")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Healthy Steady-State Curves vs. Lever Position (kMc = 1.0, kMt = 1.0)", fontsize=13)
fig.tight_layout()
plt.savefig("healthy_curves_vs_lp.png", dpi=150)
plt.show()
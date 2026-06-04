# =============================================================================
# Multivariate Statistics — Final Project
# Dataset: Diamonds (seaborn / ggplot2), n = 53,940
# Student: Luiza Stepanyan | YSU Master's Programme 2025/2026
# =============================================================================
#
# Dataset description:
#   Price and physical characteristics of 53,940 round-cut diamonds.
#   Source: ggplot2 R package (Hadley Wickham), re-distributed via seaborn.
#   Numeric variables (7): carat, depth, table, price, x, y, z
#   Categorical variables (3): cut, color, clarity
#
# To reproduce:
#   pip install numpy pandas matplotlib scipy scikit-learn statsmodels seaborn reportlab
#   python 2026-StepanyanLuiza.py
#   → figures saved to ./figures/
#   → report saved to ./2026-StepanyanLuiza_report.pdf

import warnings, os
warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import jarque_bera, f as f_dist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ---------------------------------------------------------------------------
# Global plot style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        9,
    "axes.titlesize":   9,
    "axes.labelsize":   8,
    "xtick.labelsize":  7,
    "ytick.labelsize":  7,
    "legend.fontsize":  7,
    "figure.dpi":       150,
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

BLUE   = "#2166ac"
ORANGE = "#d6604d"
GREEN  = "#4dac26"
PURPLE = "#762a83"
GREY   = "#969696"
RED    = "#b2182b"

# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------
print("=" * 60)
print("DIAMONDS DATASET — MULTIVARIATE STATISTICS FINAL PROJECT")
print("=" * 60)

df_raw = sns.load_dataset("diamonds")
print(f"\nRaw dataset: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

# Remove extreme outliers: x, y, z == 0 are measurement errors
df = df_raw[(df_raw["x"] > 0) & (df_raw["y"] > 0) & (df_raw["z"] > 0)].copy()
df = df[df["y"] < 20].copy()   # one diamond with y=58.9 (clearly a typo)
df = df[df["z"] < 20].copy()
df.reset_index(drop=True, inplace=True)
print(f"After cleaning:  {df.shape[0]} rows")

NUM_COLS   = ["carat", "depth", "table", "price", "x", "y", "z"]
NUM_LABELS = ["Carat", "Depth (%)", "Table (%)", "Price ($)", "Length (x)", "Width (y)", "Height (z)"]
CAT_COLS   = ["cut", "color", "clarity"]

Xnum = df[NUM_COLS].copy()

# ---------------------------------------------------------------------------
# 2. DESCRIPTIVE STATISTICS
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("TABLE 1 — Descriptive statistics (numeric variables)")
print("=" * 60)
desc = Xnum.agg(["mean", "std", "min", "median", "max"]).T.round(3)
desc.columns = ["Mean", "SD", "Min", "Median", "Max"]
desc.index = NUM_LABELS
print(desc.to_string())

for col in CAT_COLS:
    tab = df[col].value_counts().reset_index()
    tab.columns = [col.capitalize(), "N"]
    tab["%"] = (tab["N"] / tab["N"].sum() * 100).round(1)
    print(f"\nTABLE — {col.capitalize()} distribution")
    print(tab.to_string(index=False))

# ---------------------------------------------------------------------------
# 3. SCATTER PLOT MATRIX  (Figure 1)
# ---------------------------------------------------------------------------
n = len(NUM_COLS)
fig, axes = plt.subplots(n, n, figsize=(8, 7))
fig.subplots_adjust(hspace=0.07, wspace=0.07)

# Subsample for speed (scatter clouds become unreadable at 50k anyway)
idx_s = np.random.default_rng(42).choice(len(Xnum), size=2000, replace=False)
Xs = Xnum.iloc[idx_s]

for i in range(n):
    for j in range(n):
        ax = axes[i, j]
        ax.tick_params(labelsize=5, length=2, pad=1)
        if i == j:
            ax.hist(Xnum[NUM_COLS[i]], bins=40, color=BLUE, alpha=0.75, edgecolor="none")
        elif i > j:
            ax.scatter(Xs[NUM_COLS[j]], Xs[NUM_COLS[i]],
                       s=1.2, alpha=0.15, color=BLUE, linewidths=0)
        else:
            r, p = stats.pearsonr(Xnum[NUM_COLS[i]], Xnum[NUM_COLS[j]])
            stars = ("***" if p < 0.001 else
                     ("**" if p < 0.01 else ("*" if p < 0.05 else "")))
            ax.text(0.5, 0.5,
                    f"r = {r:.3f}{stars}",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=6.2,
                    fontweight="bold" if p < 0.05 else "normal",
                    color=RED if abs(r) > 0.8 else "black")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.axis("off")
        if i == n - 1:
            ax.set_xlabel(NUM_LABELS[j], fontsize=6, labelpad=1)
        if j == 0:
            ax.set_ylabel(NUM_LABELS[i], fontsize=6, labelpad=1)

fig.suptitle("Scatter plot matrix — Diamonds dataset (numeric variables)", fontsize=9, y=1.005)
plt.savefig("figures/01_scatter_matrix.png", bbox_inches="tight", dpi=150)
plt.close()
print("\nFigure 1 saved.")

# ---------------------------------------------------------------------------
# 4. GAUSSIAN DISTRIBUTION CHECK  — Q-Q plots + Jarque-Bera  (Figure 2)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(8, 4))
axes = axes.flatten()
for i, (col, lab) in enumerate(zip(NUM_COLS, NUM_LABELS)):
    ax = axes[i]
    (osm, osr), (slope, intercept, _) = stats.probplot(Xnum[col], dist="norm")
    ax.scatter(osm, osr, s=1.5, alpha=0.2, color=BLUE, linewidths=0)
    ax.plot([osm[0], osm[-1]],
            [slope * osm[0] + intercept, slope * osm[-1] + intercept],
            color=ORANGE, lw=1.2)
    ax.set_title(lab, fontsize=8)
    ax.set_xlabel("Theoretical", fontsize=6)
    ax.set_ylabel("Sample", fontsize=6)

axes[-1].axis("off")     # 8th panel unused
fig.suptitle("Normal Q-Q plots — Diamonds numeric variables", fontsize=9)
fig.tight_layout()
plt.savefig("figures/02_qqplots.png", bbox_inches="tight", dpi=150)
plt.close()

print("\nJarque-Bera normality tests:")
for col, lab in zip(NUM_COLS, NUM_LABELS):
    jb, p = jarque_bera(Xnum[col])
    verdict = "REJECT normality" if p < 0.05 else "fail to reject"
    print(f"  {lab:<16} JB = {jb:12,.1f}   p < 0.001   {verdict}")
print("Figure 2 saved.")

# ---------------------------------------------------------------------------
# 5. RESPONSE VARIABLE CHOICE + LINEAR REGRESSION  (Figure 3)
# ---------------------------------------------------------------------------
# Response: log(price) — log-transform normalises the heavy right skew
# Predictors: carat, depth, table, x, y, z  (all numeric except price)
# Rationale: price is the primary market outcome; the other six numeric
# variables are physical measurements that gem labs use to set value.
# We log-transform price because its distribution is strongly right-skewed
# (JB >> 0), and because a multiplicative pricing model (each unit of carat
# multiplying price by a constant factor) is more realistic than an additive one.

df["log_price"] = np.log(df["price"])

X_reg = sm.add_constant(df[["carat", "depth", "table", "x", "y", "z"]])
y_reg = df["log_price"]

model = sm.OLS(y_reg, X_reg).fit()
hc3   = model.get_robustcov_results(cov_type="HC3")

print("\n" + "=" * 60)
print("TABLE 2 — OLS regression  (outcome: log price)")
print("=" * 60)
reg_df = pd.DataFrame({
    "Estimate": hc3.params,
    "HC3 SE":   hc3.bse,
    "t":        hc3.tvalues,
    "p":        hc3.pvalues,
}).round(4)
print(reg_df.to_string())
print(f"\nR² = {model.rsquared:.4f}   Adj. R² = {model.rsquared_adj:.4f}"
      f"   AIC = {model.aic:.1f}")

# VIF
print("\nTABLE 3 — Variance Inflation Factors")
vif_df = pd.DataFrame({
    "Variable": X_reg.columns[1:],
    "VIF": [variance_inflation_factor(X_reg.values, i+1)
            for i in range(X_reg.shape[1]-1)]
}).round(2)
print(vif_df.to_string(index=False))

# Regression diagnostics plot
fitted    = model.fittedvalues
residuals = model.resid

fig, axes = plt.subplots(1, 3, figsize=(9, 3))

axes[0].scatter(fitted, residuals, s=2, alpha=0.1, color=BLUE, linewidths=0)
axes[0].axhline(0, color=ORANGE, lw=1.2)
axes[0].set_xlabel("Fitted values (log price)")
axes[0].set_ylabel("Residuals")
axes[0].set_title("Residuals vs Fitted")

(osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
axes[1].scatter(osm, osr, s=2, alpha=0.1, color=BLUE, linewidths=0)
axes[1].plot([osm[0], osm[-1]],
             [slope*osm[0]+intercept, slope*osm[-1]+intercept],
             color=ORANGE, lw=1.2)
axes[1].set_xlabel("Theoretical quantiles")
axes[1].set_ylabel("Std. residuals")
axes[1].set_title("Normal Q-Q (residuals)")

axes[2].scatter(fitted, np.sqrt(np.abs(residuals)), s=2, alpha=0.1,
                color=BLUE, linewidths=0)
axes[2].set_xlabel("Fitted values")
axes[2].set_ylabel("√|Residuals|")
axes[2].set_title("Scale-Location")

fig.tight_layout()
plt.savefig("figures/03_regression_diagnostics.png", bbox_inches="tight", dpi=150)
plt.close()
print("Figure 3 saved.")

# ---------------------------------------------------------------------------
# 6. VARIABLE SELECTION — stepwise AIC  (bidirectional)
# ---------------------------------------------------------------------------
def stepwise_aic(y, df_cands, candidates):
    """Bidirectional stepwise selection by AIC."""
    selected  = []
    remaining = list(candidates)
    null_aic  = sm.OLS(y, pd.DataFrame(
        np.ones(len(y)), index=y.index, columns=["const"])).fit().aic
    current_aic = null_aic
    changed = True
    history = []

    while changed:
        changed = False
        best_aic, best_action, best_col = current_aic, None, None

        # Try adding
        for col in remaining:
            X_try = sm.add_constant(df_cands[selected + [col]])
            aic   = sm.OLS(y, X_try).fit().aic
            if aic < best_aic:
                best_aic, best_action, best_col = aic, "add", col

        # Try dropping
        for col in selected:
            rest  = [c for c in selected if c != col]
            X_try = (sm.add_constant(df_cands[rest])
                     if rest else pd.DataFrame(
                         np.ones(len(y)), index=y.index, columns=["const"]))
            aic   = sm.OLS(y, X_try).fit().aic
            if aic < best_aic:
                best_aic, best_action, best_col = aic, "drop", col

        if best_action:
            current_aic = best_aic
            changed     = True
            if best_action == "add":
                selected.append(best_col)
                remaining.remove(best_col)
            else:
                selected.remove(best_col)
                remaining.append(best_col)
            history.append((best_action.upper(), best_col, round(best_aic, 1)))

    return selected, current_aic, history

CANDIDATES = ["carat", "depth", "table", "x", "y", "z"]
sel_cols, sel_aic, sel_history = stepwise_aic(
    y_reg, df[CANDIDATES], CANDIDATES)

print("\n" + "=" * 60)
print("TABLE 4 — Stepwise AIC variable selection")
print("=" * 60)
print(f"{'Step':<6} {'Action':<6} {'Variable':<10} {'AIC':>12}")
for i, (act, col, aic) in enumerate(sel_history, 1):
    print(f"{i:<6} {act:<6} {col:<10} {aic:>12,.1f}")
print(f"\nFull model AIC  : {model.aic:,.1f}")
print(f"Selected AIC    : {sel_aic:,.1f}")
print(f"Selected vars   : {sel_cols}")

# Fit final selected model
X_sel  = sm.add_constant(df[sel_cols])
m_sel  = sm.OLS(y_reg, X_sel).fit()
print(f"\nSelected model  R² = {m_sel.rsquared:.4f}   Adj. R² = {m_sel.rsquared_adj:.4f}")

# ---------------------------------------------------------------------------
# 7. PCA  (on all 7 numeric variables, excluding the outcome log_price)
# ---------------------------------------------------------------------------
# We standardise all seven original numeric columns before PCA.
PCA_COLS   = NUM_COLS           # all 7
PCA_LABELS = NUM_LABELS

Z = StandardScaler().fit_transform(Xnum[PCA_COLS])
pca  = PCA().fit(Z)
scores   = pca.transform(Z)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
var_exp  = pca.explained_variance_ratio_ * 100

print("\n" + "=" * 60)
print("TABLE 5 — PCA eigenvalues  (7 components)")
print("=" * 60)
eig_df = pd.DataFrame({
    "PC":           [f"PC{i+1}" for i in range(7)],
    "Eigenvalue":   pca.explained_variance_.round(3),
    "Variance %":   var_exp.round(2),
    "Cumulative %": np.cumsum(var_exp).round(2),
})
print(eig_df.to_string(index=False))

print("\nTABLE 6 — Loadings (PC1–PC3)")
load_df = pd.DataFrame(
    loadings[:, :3],
    index=PCA_LABELS,
    columns=["PC1", "PC2", "PC3"]
).round(3)
print(load_df.to_string())

# ---------------------------------------------------------------------------
# 8. CORRELATION CIRCLE + INDIVIDUAL PROJECTIONS  (Figure 4)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 3.2))
gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

# ── (a) Correlation circle
ax1 = fig.add_subplot(gs[0])
circ = plt.Circle((0, 0), 1, color=GREY, fill=False, lw=0.8, ls="--")
ax1.add_patch(circ)

arrow_colors = [ORANGE, BLUE, GREEN, PURPLE, RED, "#bf812d", "#35978f"]
for k, (lab, col) in enumerate(zip(PCA_LABELS, arrow_colors)):
    xc, yc = loadings[k, 0], loadings[k, 1]
    ax1.annotate("", xy=(xc, yc), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))
    ax1.text(xc * 1.14, yc * 1.14, lab, ha="center", va="center",
             fontsize=5.8, color=col, fontweight="bold")

ax1.set_xlim(-1.35, 1.35); ax1.set_ylim(-1.35, 1.35)
ax1.axhline(0, color=GREY, lw=0.5, ls=":")
ax1.axvline(0, color=GREY, lw=0.5, ls=":")
ax1.set_aspect("equal")
ax1.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)", fontsize=7)
ax1.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)", fontsize=7)
ax1.set_title("Correlation circle", fontsize=8)

# ── (b) Individual projections coloured by cut quality
cut_order  = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
cut_colors = ["#b2182b", "#d6604d", "#f4a582", "#4393c3", "#2166ac"]
cut_map    = dict(zip(cut_order, cut_colors))

ax2 = fig.add_subplot(gs[1])
idx_plot = np.random.default_rng(0).choice(len(df), size=3000, replace=False)
for cut in cut_order:
    mask = (df["cut"].astype(str) == cut).values
    sel  = mask[idx_plot]
    ax2.scatter(scores[idx_plot][sel, 0], scores[idx_plot][sel, 1],
                s=2, alpha=0.35, color=cut_map[cut], label=cut, linewidths=0)
ax2.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)", fontsize=7)
ax2.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)", fontsize=7)
ax2.set_title("By cut quality", fontsize=8)
ax2.legend(markerscale=2.5, handlelength=1, borderpad=0.4,
           labelspacing=0.3, framealpha=0.7, fontsize=6)

# ── (c) Individual projections coloured by log(price) quartile
ax3 = fig.add_subplot(gs[2])
quartiles = pd.qcut(df["log_price"], q=4, labels=["Q1\n(cheap)", "Q2", "Q3", "Q4\n(exp.)"])
qcolors   = ["#d1e5f0", "#92c5de", "#4393c3", "#2166ac"]
for qi, (qlabel, qcol) in enumerate(zip(quartiles.cat.categories, qcolors)):
    mask = (quartiles == qlabel).values
    sel  = mask[idx_plot]
    ax3.scatter(scores[idx_plot][sel, 0], scores[idx_plot][sel, 1],
                s=2, alpha=0.35, color=qcol, label=qlabel.replace("\n", " "),
                linewidths=0)
ax3.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)", fontsize=7)
ax3.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)", fontsize=7)
ax3.set_title("By price quartile", fontsize=8)
ax3.legend(markerscale=2.5, handlelength=1, borderpad=0.4,
           labelspacing=0.3, framealpha=0.7, fontsize=6)

plt.savefig("figures/04_pca_circle_biplots.png", bbox_inches="tight", dpi=150)
plt.close()
print("\nFigure 4 saved.")

# ---------------------------------------------------------------------------
# 9. BONUS — Price distribution by cut & colour  (Figure 5)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

# Box plots: log(price) by cut
cut_order2 = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
data_cut = [df.loc[df["cut"] == c, "log_price"].values for c in cut_order2]
bp = axes[0].boxplot(data_cut, patch_artist=True, notch=True,
                     medianprops=dict(color="white", lw=1.5),
                     whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                     flierprops=dict(marker=".", markersize=1.5, alpha=0.2, color=GREY))
for patch, col in zip(bp["boxes"], cut_colors):
    patch.set_facecolor(col); patch.set_alpha(0.8)
axes[0].set_xticks(range(1, 6)); axes[0].set_xticklabels(cut_order2, fontsize=7)
axes[0].set_xlabel("Cut quality")
axes[0].set_ylabel("log(price)")
axes[0].set_title("log(price) by cut quality")

# Mean log-price by clarity with error bars
clarity_order = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
means  = [df.loc[df["clarity"] == c, "log_price"].mean() for c in clarity_order]
sems   = [df.loc[df["clarity"] == c, "log_price"].sem()  for c in clarity_order]
x_pos  = np.arange(len(clarity_order))
axes[1].bar(x_pos, means, yerr=sems, color=BLUE, alpha=0.75, capsize=3,
            error_kw=dict(elinewidth=0.8, capthick=0.8))
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(clarity_order, fontsize=7)
axes[1].set_xlabel("Clarity grade")
axes[1].set_ylabel("Mean log(price)")
axes[1].set_title("Mean log(price) by clarity (±SE)")

fig.tight_layout()
plt.savefig("figures/05_price_by_category.png", bbox_inches="tight", dpi=150)
plt.close()
print("Figure 5 saved.")

# One-way ANOVA: log_price ~ cut
print("\n" + "=" * 60)
print("TABLE 7 — One-way ANOVA: log(price) ~ cut")
print("=" * 60)
groups_cut  = [df.loc[df["cut"] == c, "log_price"].values for c in cut_order2]
F_cut, p_cut = stats.f_oneway(*groups_cut)
print(f"  F = {F_cut:.2f},  p < 0.001" if p_cut < 0.001 else f"  F = {F_cut:.2f},  p = {p_cut:.4f}")

groups_cl = [df.loc[df["clarity"] == c, "log_price"].values for c in clarity_order]
F_cl, p_cl = stats.f_oneway(*groups_cl)
print(f"\nOne-way ANOVA: log(price) ~ clarity")
print(f"  F = {F_cl:.2f},  p < 0.001" if p_cl < 0.001 else f"  F = {F_cl:.2f},  p = {p_cl:.4f}")

# ---------------------------------------------------------------------------
# 10. SCREE PLOT  (Figure 6)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7, 3))

axes[0].plot(range(1, 8), pca.explained_variance_, "o-", color=BLUE, lw=1.5, ms=5)
axes[0].axhline(1, color=ORANGE, lw=1, ls="--", label="Kaiser criterion (λ=1)")
axes[0].set_xlabel("Principal component")
axes[0].set_ylabel("Eigenvalue")
axes[0].set_title("Scree plot")
axes[0].legend(fontsize=7)
axes[0].set_xticks(range(1, 8))

axes[1].bar(range(1, 8), var_exp, color=BLUE, alpha=0.75, label="Individual")
axes[1].step(range(1, 9), [0] + list(np.cumsum(var_exp)),
             color=ORANGE, lw=1.5, where="pre", label="Cumulative")
axes[1].axhline(80, color=GREY, lw=0.8, ls=":")
axes[1].set_xlabel("Principal component")
axes[1].set_ylabel("Variance explained (%)")
axes[1].set_title("Explained variance")
axes[1].set_xticks(range(1, 8))
axes[1].legend(fontsize=7)

fig.tight_layout()
plt.savefig("figures/06_scree_plot.png", bbox_inches="tight", dpi=150)
plt.close()
print("Figure 6 saved.")

# ---------------------------------------------------------------------------
# 11. CORRELATION HEAT MAP  (Figure 7)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 4))
corr = Xnum.corr()
im   = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(n)); ax.set_xticklabels(NUM_LABELS, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(n)); ax.set_yticklabels(NUM_LABELS, fontsize=7)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=6.5,
                color="white" if abs(corr.iloc[i, j]) > 0.7 else "black")
ax.set_title("Pearson correlation heat map", fontsize=9)
fig.tight_layout()
plt.savefig("figures/07_correlation_heatmap.png", bbox_inches="tight", dpi=150)
plt.close()
print("Figure 7 saved.")

print("\n" + "=" * 60)
print("All figures saved to ./figures/")
print("=" * 60)

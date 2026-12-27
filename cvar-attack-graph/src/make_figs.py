import csv, numpy as np, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
W = 3.4
T = {9: 2.262}
# ---- paired differences CVaR - RN
R = list(csv.DictReader(open("results_main.csv")))
def get(n, method, key):
    return np.array([float(r[key]) for r in sorted([r for r in R if int(r["n"]) == n and r["method"] == method], key=lambda r: int(r["graph"]))])
fig, axs = plt.subplots(2, 2, figsize=(W, 2.9)); axs = axs.ravel()
metrics = [("obj", "Objective"), ("total", "Spend+E[L]"), ("CVaR", "CVaR$_{90}$"), ("worst", "Worst")]
for ax, (k, name) in zip(axs, metrics):
    for i, n in enumerate((50, 100, 200)):
        d = get(n, "CVaR (ours)", k) - get(n, "Risk-neutral", k)
        m, h = d.mean(), T[9] * d.std(ddof=1) / np.sqrt(len(d))
        ax.errorbar(i, m, yerr=h, fmt="s", color="k", ms=3, capsize=2, lw=0.8)
    ax.axhline(0, color="gray", lw=0.6, ls="--"); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["50", "100", "200"], fontsize=6.5)
    ax.set_title(name, fontsize=6.5); ax.set_xlim(-0.5, 2.5)
fig.supylabel("CVaR minus risk-neutral (\\$)", fontsize=7); fig.supxlabel("nodes", fontsize=7, y=0.0)
fig.tight_layout(pad=0.4); fig.savefig("figs/fig_paired.pdf"); plt.close(fig)
# ---- pareto
P = [r for r in csv.DictReader(open("results_pareto.csv")) if r["kind"] == "lambda"]
lams = sorted({float(r["value"]) for r in P})
xs, ys = [], []
for l in lams:
    Q = [r for r in P if float(r["value"]) == l]
    xs.append(np.mean([float(r["total"]) for r in Q])); ys.append(np.mean([float(r["CVaR"]) for r in Q]))
fig, ax = plt.subplots(figsize=(W, 2.0))
ax.plot(xs, ys, "k-o", ms=3, lw=0.8)
seen = {}
for l, x, y in zip(lams, xs, ys):
    key = (round(x), round(y)); seen.setdefault(key, []).append(l)
for (x, y), ls in seen.items():
    ax.annotate("$\\lambda$=" + "/".join(f"{l:g}" for l in ls), (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6)
ax.set_xlabel("spend + expected loss (\\$)"); ax.set_ylabel("CVaR$_{90}$ of loss (\\$)"); ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.4); fig.savefig("figs/fig_pareto.pdf"); plt.close(fig)
# ---- rho regret (illustrative graph): regret matrix typed from sensitivity.py output
plan = ["0.1/0.3", "0.45/0.5", "0.7"]
true = [0.1, 0.3, 0.5, 0.7]
reg = np.array([[0, 0, 736, 2550], [286, 52, 0, 140], [1074, 671, 310, 0]])
fig, ax = plt.subplots(figsize=(W, 1.9)); w = 0.25
for i, p in enumerate(plan):
    ax.bar(np.arange(4) + (i - 1) * w, reg[i], w, label=f"plan made at $\\rho$={p}", color=["0.15", "0.55", "0.85"][i], edgecolor="k", lw=0.4)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{t}" for t in true]); ax.set_xlabel("true $\\rho$"); ax.set_ylabel("regret (\\$)")
ax.legend(fontsize=5.5, frameon=False); fig.tight_layout(pad=0.4); fig.savefig("figs/fig_rho.pdf"); plt.close(fig)
# ---- solver
S = list(csv.DictReader(open("results_solvers.csv")))
fig, ax = plt.subplots(figsize=(W, 1.8)); names = [("HiGHS extensive", "HiGHS"), ("CBC extensive", "CBC"), ("Benders (HiGHS master)", "Benders")]
ns = [50, 100, 200]; w = 0.26
for i, (k, lab) in enumerate(names):
    v = []
    for n in ns:
        Q = [float(r["secs"]) for r in S if int(r["n"]) == n and r["solver"] == k]
        v.append(np.mean(Q) if Q else np.nan)
    ax.bar(np.arange(3) + (i - 1) * w, v, w, label=lab, color=["0.15", "0.55", "0.85"][i], edgecolor="k", lw=0.4)
ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(ns); ax.set_xlabel("nodes"); ax.set_ylabel("mean time (s)")
ax.legend(fontsize=6, frameon=False); fig.tight_layout(pad=0.4); fig.savefig("figs/fig_solver.pdf"); plt.close(fig)
print("figs ok")

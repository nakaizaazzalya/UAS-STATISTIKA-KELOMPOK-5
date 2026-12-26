import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_excel("Topik08_Pathfinding_Data_Mahasiswa_blm.xlsx", sheet_name="Data_Mentah")
df.to_csv("data_topik08.csv", index=False)
D, A, Dn, An = [df[c].to_numpy(float) for c in df.columns[1:]]

# Statistik dan uji
for nama, x in zip(df.columns[1:], [D, A, Dn, An]):
    h = stats.t.ppf(.975, len(x)-1) * stats.sem(x)
    print(nama, x.mean(), np.median(x), x.std(ddof=1), (x.mean()-h, x.mean()+h), stats.shapiro(x))
for x, y in [(D, A), (Dn, An)]:
    d = x - y
    print(stats.shapiro(d), stats.ttest_rel(x, y, alternative="greater"),
          stats.wilcoxon(x, y, alternative="greater"), d.mean()/d.std(ddof=1), stats.levene(x, y))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
W, C = ["#d9776c", "#649bb0"], ["#c8554a", "#3f7f99"]
rng = np.random.default_rng(1)
pairs = [((D, A), "Waktu eksekusi (ms)"), ((Dn, An), "Jumlah node dieksplorasi")]

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, (xs, lab) in zip(ax, pairs):
    bp = a.boxplot(xs, widths=.5, patch_artist=True, medianprops={"color": "black"})
    for p, c in zip(bp["boxes"], W): p.set(facecolor=c, alpha=.8)
    for i, x in enumerate(xs, 1): a.scatter(i + rng.normal(0, .04, 30), x, s=9, c="black", alpha=.5, zorder=3)
    a.set_xticks([1, 2], ["Dijkstra", "A*"]); a.set_ylabel(lab)
fig.suptitle("Gambar 1. Boxplot sebaran data (n = 30 peta)", fontsize=10)
fig.tight_layout(); fig.savefig("fig1_boxplot.png", dpi=200)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for a, (xs, lab), dec in zip(ax, pairs, [3, 1]):
    m = [x.mean() for x in xs]; h = [stats.t.ppf(.975, 29)*stats.sem(x) for x in xs]
    a.bar(["Dijkstra", "A*"], m, yerr=h, capsize=8, color=C, width=.6)
    for i, v in enumerate(m):
        a.text(i, v + h[i], f"{v:,.{dec}f}".translate(str.maketrans(",.", ".,")), ha="center", va="bottom")
    a.set_ylabel(lab); a.set_ylim(0, max(m)*1.18)
fig.suptitle("Gambar 2. Rata-rata dengan error bar 95% CI", fontsize=10)
fig.tight_layout(); fig.savefig("fig2_ci.png", dpi=200)

d = D - A
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4))
ax[0].hist(d, bins=8, color="#8a9a5b", edgecolor="white")
ax[0].axvline(d.mean(), color="black", ls="--"); ax[0].set(title="Histogram selisih waktu", xlabel="D − A* (ms)", ylabel="Frekuensi")
(q, v), (s, i, _) = stats.probplot(d)
ax[1].scatter(q, v, s=14, c="#3f7f99"); ax[1].plot(q, s*q+i, c="#c8554a")
ax[1].set(title="Q-Q plot selisih waktu", xlabel="Kuantil teoretis", ylabel="Kuantil sampel")
ax[2].scatter(Dn, D, s=14, c=C[0], label="Dijkstra"); ax[2].scatter(An, A, s=14, c=C[1], label="A*")
r = stats.linregress(np.r_[Dn, An], np.r_[D, A]); xx = np.array([An.min(), Dn.max()])
ax[2].plot(xx, r.intercept + r.slope*xx, "k--", lw=1); ax[2].legend(frameon=False)
ax[2].set(title="Node vs waktu", xlabel="Jumlah node", ylabel="Waktu (ms)")
fig.suptitle("Gambar 3. Uji asumsi normalitas dan hubungan node–waktu", fontsize=10)
fig.tight_layout(); fig.savefig("fig3_asumsi.png", dpi=200)

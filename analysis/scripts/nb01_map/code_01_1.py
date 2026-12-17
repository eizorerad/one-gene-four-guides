# %% [follow]
cotl1 = build_map(MAIN_GENE)
FOLLOW = follow_programme(cotl1["map"])
assert FOLLOW == "HALLMARK_INTERFERON_GAMMA_RESPONSE"   # текст ноутбука называет эту программу
f = list(cotl1["names"]).index(FOLLOW)
follow_genes = np.flatnonzero((membership[:, programmes.index(FOLLOW)] > 0) & (symbols != MAIN_GENE))
S = cotl1["scores"][:, f].astype(np.float64)            # score программы в каждой клетке
top_rows = cotl1["map"].mean(axis=1).abs().sort_values(ascending=False).index[:5]
display(cotl1["map"].loc[top_rows].assign(mean=cotl1["map"].mean(axis=1)).rename(index=short))
print(f"Следим за программой {short(FOLLOW)}: {len(follow_genes)} измеряемых генов "
      f"из {len(hallmark[FOLLOW])} в списке MSigDB.")

# %% [cells_table]
cell_table = pd.DataFrame({
    "Guide": cotl1["ids"],
    "cells": [len(a) + len(b) for a, b in zip(cotl1["map_cells"], cotl1["held_out"])],
    "held_out": [len(b) for b in cotl1["held_out"]],
    "in_map": [len(a) for a in cotl1["map_cells"]]}, index=LABELS)
controls = meta.loc[meta.is_control, ["Guide"]].assign(part=pool[meta.is_control])
control_table = (controls.groupby(["Guide", "part"]).size().unstack()
                 [["calibration", "construction", "evaluation"]])
control_table.index = [name.rsplit("_", 1)[1] for name in control_table.index]
display(cell_table)
display(control_table.assign(total=control_table.sum(axis=1)))

# %% [cells_figure]
fig_cells, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained",
                                     width_ratios=[1, 1.25])
rows = np.arange(len(cell_table))
ax1.barh(rows, cell_table.in_map, height=0.55, color=GUIDE_COLOR, label="in the map")
ax1.barh(rows, cell_table.held_out, left=cell_table.in_map, height=0.55, color=UNUSED_COLOR,
         label=f"held out, {N_REF} per guide")
for row, (n_map, n_all) in enumerate(zip(cell_table.in_map, cell_table.cells)):
    ax1.text(n_all + 30, row, f"{n_map:,} + {N_REF}", va="center", fontsize=9)
ax1.set_yticks(rows, [f"{label}  {guide.split('_')[1]}" for label, guide in zip(LABELS, cotl1["ids"])],
               fontsize=8)
ax1.invert_yaxis()
ax1.set(xlabel="Cells", xlim=(0, cell_table.cells.max() * 1.35), title=f"{MAIN_GENE}: cells of each guide")
ax1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

left = np.zeros(len(control_table))
control_rows = np.arange(len(control_table))
for part, color, text in [("calibration", CALIBRATION_COLOR, "calibration: genes and scale"),
                          ("construction", CONTROL_COLOR, "construction: zero of the map"),
                          ("evaluation", UNUSED_COLOR, "evaluation: not in the map")]:
    ax2.barh(control_rows, control_table[part], left=left, height=0.62, color=color,
             edgecolor="white", linewidth=1.5, label=text)
    left += control_table[part].to_numpy()
ax2.set_yticks(control_rows, control_table.index, fontsize=7)
ax2.invert_yaxis()
ax2.set(xlabel="Cells", title="10 intergenic control guides, each split into thirds")
ax2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
plt.show()

# %% [normalisation]
depth = meta.total_counts.to_numpy()
raw_mean = np.asarray(counts[cal][:, follow_genes].mean(axis=0)).ravel()
example_gene = symbols[follow_genes[np.argmin(np.abs(raw_mean - 3))]]
j = symbols.get_loc(example_gene)
x_example = counts[:, [j]].toarray().ravel()
y_example = Y[:, [j]].toarray().ravel().astype(np.float64)
k = int(np.median(x_example[con][x_example[con] > 0]))
same_count = con[x_example[con] == k]
same_count = same_count[np.argsort(depth[same_count])]
picked = same_count[np.linspace(0, len(same_count) - 1, 5).round().astype(int)]
worked = pd.DataFrame({"UMI in cell": depth[picked], f"UMI of {example_gene}": x_example[picked]})
worked["per 10,000"] = 10_000 * worked[f"UMI of {example_gene}"] / worked["UMI in cell"]
worked["y = log(1 + per 10,000)"] = np.log1p(worked["per 10,000"])
worked["y in the matrix"] = y_example[picked]
assert np.allclose(worked["y = log(1 + per 10,000)"], worked["y in the matrix"], atol=1e-5)
display(worked)
print(f"Ген {example_gene} из программы {short(FOLLOW)}: в среднем {x_example[cal].mean():.2f} UMI "
      f"на калибровочную клетку, пойман в {(x_example[cal] > 0).mean():.0%} из них. "
      f"У всех пяти клеток таблицы ровно {k} UMI этого гена.")

# %% [normalisation_figure]
map_cells_all = np.concatenate(cotl1["map_cells"])
fig_depth, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
bins = np.logspace(np.log10(depth.min()), np.log10(depth.max()), 50)
for cells, color, text in [(con, CONTROL_COLOR, "construction controls"),
                           (map_cells_all, GUIDE_COLOR, f"{MAIN_GENE} cells in the map")]:
    ax1.hist(depth[cells], bins=bins, weights=np.full(len(cells), 1 / len(cells)), histtype="step",
             linewidth=1.8, color=color, label=f"{text}, median {np.median(depth[cells]):,.0f}")
ax1.set(xscale="log", xlabel="UMI per cell (log scale)", ylabel="Fraction of cells",
        title="Sequencing depth differs between cells")
ax1.legend(frameon=False, fontsize=8)

rng = np.random.default_rng(np.random.SeedSequence([SEED, 202]))
shown = rng.choice(con, 3000, replace=False)
jitter = rng.uniform(-0.2, 0.2, len(shown))
log_depth = np.log10(depth)
points = ax2.scatter(x_example[shown] + jitter, y_example[shown], s=7, c=log_depth[shown], cmap="Purples",
                     vmin=log_depth.min() - 0.5, vmax=log_depth.max(), linewidths=0)
grid = np.arange(0, x_example[shown].max() + 1)
for cell_depth in [2_000, 8_000]:
    ax2.plot(grid, np.log1p(10_000 * grid / cell_depth), color=INK, linewidth=0.8)
    ax2.text(grid[-1] + 0.3, np.log1p(10_000 * grid[-1] / cell_depth), f"{cell_depth:,} UMI",
             va="center", fontsize=8)
fig_depth.colorbar(points, ax=ax2, label="log10 UMI per cell")
ax2.set(xlabel=f"Raw UMI of {example_gene} (jittered)", ylabel="y = log(1 + UMI per 10,000)",
        xlim=(-0.6, grid[-1] + 2.2), title=f"{example_gene}: one count, many values of y")
ax2.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
plt.show()

# %% [programme_sizes]
sizes = pd.DataFrame({"in_GMT": [len(hallmark[p]) for p in programmes],
                      "measurable": member_counts.astype(int)}, index=programmes)
in_programmes = membership.sum(axis=1).astype(int)
multiplicity = pd.Series(in_programmes[in_programmes > 0]).value_counts().sort_index()
follow_column = membership[:, programmes.index(FOLLOW)] > 0
shared_with_follow = pd.Series({p: int((follow_column & (membership[:, i] > 0)).sum())
                                for i, p in enumerate(programmes) if p != FOLLOW})
shared_with_follow = shared_with_follow.sort_values(ascending=False).head(8)
n_in_any = int((in_programmes > 0).sum())
n_shared = int((in_programmes > 1).sum())
display(sizes.agg(["min", "median", "max"]))
print(f"Измеряемых генов хотя бы в одной программе: {n_in_any:,}; из них в двух и более: {n_shared:,} "
      f"({n_shared / n_in_any:.0%}). Больше всего программ у генов: "
      + ", ".join(f"{g} ({n})" for g, n in pd.Series(in_programmes, index=symbols).nlargest(4).items()) + ".")
print(f"{MAIN_GENE} в программах Hallmark: {[p for p in programmes if MAIN_GENE in hallmark[p]] or 'нет'}.")

# %% [programme_sizes_figure]
fig_sizes = plt.figure(figsize=(11.5, 9.8), layout="constrained")
grid_spec = fig_sizes.add_gridspec(2, 2, width_ratios=[1.25, 1])
ax1 = fig_sizes.add_subplot(grid_spec[:, 0])
ax2 = fig_sizes.add_subplot(grid_spec[0, 1])
ax3 = fig_sizes.add_subplot(grid_spec[1, 1])
rows = np.arange(len(sizes))
ax1.barh(rows, sizes.in_GMT, height=0.72, color=UNUSED_COLOR, label="genes in the Hallmark list")
ax1.barh(rows, sizes.measurable, height=0.72,
         color=[MARK_COLOR if p == FOLLOW else DARK for p in programmes],
         label="measurable: detected in ≥1% of calibration cells")
ax1.axvline(10, color=INK, linewidth=0.8)
ax1.set_yticks(rows, [short(p) for p in programmes], fontsize=8)
ax1.invert_yaxis()
ax1.set(xlabel="Genes (vertical line: minimum of 10)", title="50 Hallmark programmes (orange: followed below)")
ax1.legend(frameon=False, loc="lower right", fontsize=8)
ax2.bar(multiplicity.index, multiplicity.values, color=DARK, width=0.7)
ax2.set(xlabel="Programmes the gene belongs to", ylabel="Measurable genes",
        title="Genes shared between programmes")
ax3.barh(np.arange(len(shared_with_follow)), shared_with_follow.values, height=0.6, color=DARK)
ax3.set_yticks(np.arange(len(shared_with_follow)), [short(p) for p in shared_with_follow.index], fontsize=8)
ax3.invert_yaxis()
ax3.set(xlabel=f"Shared genes (followed programme: {int(follow_column.sum())})",
        title="Overlap with the followed programme")
plt.show()

# %% [score_strip]
best = cotl1["map"].loc[FOLLOW].abs().idxmax()        # guide с наибольшим сдвигом этой программы
best_cells = cotl1["map_cells"][LABELS.index(best)]
direct = np.asarray(Y[:, follow_genes].mean(axis=1)).ravel()
assert np.allclose(S, direct, atol=1e-5)               # score — просто среднее генов программы
rng = np.random.default_rng(np.random.SeedSequence([SEED, 404]))
show_control = rng.choice(con, 150, replace=False)
show_guide = rng.choice(best_cells, 150, replace=False)
show_control = show_control[np.argsort(S[show_control])]
show_guide = show_guide[np.argsort(S[show_guide])]
shown = np.concatenate([show_control, show_guide])
gene_order = follow_genes[np.argsort(-np.asarray(Y[cal][:, follow_genes].mean(axis=0)).ravel())]
E = Y[shown][:, gene_order].toarray().T                # гены × клетки
print(f"Нулей среди показанных значений: {(E == 0).mean():.0%}. "
      f"Score клетки: от {S[shown].min():.3f} до {S[shown].max():.3f}; "
      f"среднее по всем construction-контролям {S[con].mean():.4f}, по всем клеткам {best} {S[best_cells].mean():.4f}.")

# %% [score_strip_figure]
fig_strip, (top, bottom) = plt.subplots(2, 1, figsize=(11.5, 7.8), layout="constrained",
                                        height_ratios=[4, 1.4], sharex=True)
image = top.imshow(E, aspect="auto", cmap="Purples", vmin=0, vmax=np.quantile(E[E > 0], 0.99),
                   interpolation="nearest")
top.axvline(149.5, color="white", linewidth=4)
top.set(yticks=[], ylabel=f"{len(gene_order)} genes of the programme\n(top: highest mean expression)",
        title=f"{short(FOLLOW)}: every column is a cell, every row is a gene")
fig_strip.colorbar(image, ax=[top, bottom], shrink=0.45, label="y = log(1 + UMI per 10,000)")
bottom.bar(np.arange(len(shown)), S[shown], width=1.0,
           color=[CONTROL_COLOR] * len(show_control) + [GUIDE_COLOR] * len(show_guide))
for cells, start, text in [(con, 0, "control mean"), (best_cells, 150, f"{best} mean")]:
    bottom.hlines(S[cells].mean(), start - 0.5, start + 149.5, color=INK, linewidth=1.3)
    bottom.text(start + 3, S[cells].mean() * 1.04, f"{text} {S[cells].mean():.3f}", fontsize=8)
bottom.set(xticks=[], ylabel="Score S\n(column mean)",
           xlabel=f"150 random construction-control cells   |   150 random {MAIN_GENE} {best} cells"
                  "   (each group sorted by S)")
plt.show()

# %% [ruler]
ruler = pd.DataFrame({"genes": cotl1["n_members"].astype(int),
                      "mean_S_cal": cotl1["scores"][cal].mean(axis=0),
                      "SD_cal": cotl1["scale"]}, index=cotl1["names"])
display(ruler.loc[[FOLLOW]].rename(index=short))
print(f"SD калибровочных контролей по 50 программам: от {ruler.SD_cal.min():.4f} до {ruler.SD_cal.max():.4f} "
      f"(в {ruler.SD_cal.max() / ruler.SD_cal.min():.1f} раза). Самая шумная: {short(ruler.SD_cal.idxmax())} "
      f"({ruler.genes[ruler.SD_cal.idxmax()]} генов), самая спокойная: {short(ruler.SD_cal.idxmin())} "
      f"({ruler.genes[ruler.SD_cal.idxmin()]} генов).")

# %% [ruler_figure]
fig_ruler = plt.figure(figsize=(11.5, 9.8), layout="constrained")
grid_spec = fig_ruler.add_gridspec(2, 2, width_ratios=[1.2, 1])
ax1 = fig_ruler.add_subplot(grid_spec[:, 0])
ax2 = fig_ruler.add_subplot(grid_spec[0, 1])
ax3 = fig_ruler.add_subplot(grid_spec[1, 1])
rows = np.arange(len(ruler))
ax1.barh(rows, ruler.SD_cal, height=0.72, color=[MARK_COLOR if p == FOLLOW else DARK for p in ruler.index])
ax1.set_yticks(rows, [short(p) for p in ruler.index], fontsize=8)
ax1.invert_yaxis()
ax1.set(xlabel="SD of the score in calibration controls = 1 unit of the map",
        title="The ruler of each row of the map")
s_cal = S[cal]
ax2.hist(s_cal, bins=60, color=CALIBRATION_COLOR, alpha=0.85)
ax2.axvspan(s_cal.mean() - s_cal.std(ddof=1), s_cal.mean() + s_cal.std(ddof=1), color=INK, alpha=0.08)
ax2.axvline(s_cal.mean(), color=INK, linewidth=1)
ax2.text(s_cal.mean() + s_cal.std(ddof=1), ax2.get_ylim()[1] * 0.92, f"  ±1 SD = ±{s_cal.std(ddof=1):.4f}",
         fontsize=8)
ax2.set(xlabel="Score S (mean y of the programme genes)", ylabel="Calibration cells",
        title=f"Score of the followed programme, {len(cal):,} cells")
ax3.scatter(ruler.genes, ruler.SD_cal, s=22, color=DARK, linewidths=0)
ax3.scatter(ruler.genes[FOLLOW], ruler.SD_cal[FOLLOW], s=60, color=MARK_COLOR, edgecolors="white",
            linewidths=1.5, zorder=3)
constant = np.median(ruler.SD_cal * np.sqrt(ruler.genes))
n_grid = np.geomspace(ruler.genes.min(), ruler.genes.max(), 50)
ax3.plot(n_grid, constant / np.sqrt(n_grid), color=INK, linewidth=0.8)
ax3.text(n_grid[-1], constant / np.sqrt(n_grid[-1]), " ∝ 1/√n", fontsize=8, va="bottom")
above_line = (ruler.SD_cal * np.sqrt(ruler.genes) / constant).nlargest(2).index
for name, offset in zip(above_line, [(-40, 14), (-40, -26)]):
    ax3.annotate(short(name), (ruler.genes[name], ruler.SD_cal[name]), xytext=offset,
                 textcoords="offset points", ha="right", fontsize=7.5,
                 arrowprops={"arrowstyle": "-", "color": DARK, "linewidth": 0.6})
ax3.set(xscale="log", yscale="log", xlabel="Measurable genes in the programme",
        ylabel="SD in calibration controls", title="Fewer genes, noisier score (mostly)")
ax3.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
ax3.set_yticks([0.05, 0.1, 0.2], ["0.05", "0.1", "0.2"])
ax3.xaxis.set_minor_formatter(ticker.NullFormatter())
ax3.yaxis.set_minor_formatter(ticker.NullFormatter())
plt.show()
print("Сильнее всего над линией 1/√n: " + ", ".join(short(name) for name in above_line) + ".")

# %% [one_cell]
zero = cotl1["control_build"][f]
z_control = cotl1["Z"][con, f].astype(np.float64) - zero
arithmetic = []
for label, cells in zip(LABELS, cotl1["map_cells"]):
    z_guide = cotl1["Z"][cells, f].astype(np.float64) - zero
    arithmetic.append({"guide": label, "cells": len(cells),
                       "mean S guide": S[cells].mean(), "mean S control": S[con].mean(),
                       "ΔS": S[cells].mean() - S[con].mean(), "SD_cal": float(cotl1["scale"][f]),
                       "ΔS / SD_cal": (S[cells].mean() - S[con].mean()) / cotl1["scale"][f],
                       "map value": float(cotl1["map"].loc[FOLLOW, label]),
                       "2·SE": 2 * np.sqrt(z_guide.var(ddof=1) / len(cells) + z_control.var(ddof=1) / len(con))})
arithmetic = pd.DataFrame(arithmetic).set_index("guide")
assert np.allclose(arithmetic["ΔS / SD_cal"], arithmetic["map value"], atol=1e-5)
with pd.option_context("display.precision", 4):
    display(arithmetic)

# %% [one_cell_figure]
fig_cell, axes = plt.subplots(2, 4, figsize=(12.5, 5.8), layout="constrained", height_ratios=[2.3, 1],
                              sharex="row", sharey="row")
bins = np.linspace(-4.5, 4.5, 61)
zoom = 1.25 * max(arithmetic["map value"].abs().max() + arithmetic["2·SE"].max(), 0.1)
for i, (label, cells) in enumerate(zip(LABELS, cotl1["map_cells"])):
    z_guide = cotl1["Z"][cells, f].astype(np.float64) - zero
    ax = axes[0, i]
    ax.hist(z_control, bins=bins, density=True, color=CONTROL_COLOR, alpha=0.35, label="construction controls")
    ax.hist(z_guide, bins=bins, density=True, histtype="step", linewidth=1.8, color=GUIDE_COLOR,
            label="cells of the guide")
    ax.axvline(0, color=CONTROL_COLOR, linewidth=1.2)
    ax.axvline(z_guide.mean(), color=GUIDE_COLOR, linewidth=1.2)
    ax.set(title=f"{label}: {len(cells):,} cells", xlabel="z − control mean (control SD)")
    ax = axes[1, i]
    half_control = 2 * z_control.std(ddof=1) / np.sqrt(len(con))
    half_guide = 2 * z_guide.std(ddof=1) / np.sqrt(len(cells))
    ax.errorbar(0, 1, xerr=half_control, fmt="o", color=CONTROL_COLOR, capsize=4, markersize=7)
    ax.errorbar(z_guide.mean(), 0, xerr=half_guide, fmt="o", color=GUIDE_COLOR, capsize=4, markersize=7)
    ax.axvline(0, color=UNUSED_COLOR, linewidth=0.8)
    ax.text(z_guide.mean(), -0.55, f"map {arithmetic.loc[label, 'map value']:+.3f}", ha="center", fontsize=9)
    ax.set(xlim=(-zoom, zoom), ylim=(-0.9, 1.6), xlabel="mean ± 2 SE (zoomed)")
axes[0, 0].set_ylabel("Density")
handles, texts = axes[0, 0].get_legend_handles_labels()
fig_cell.legend(handles, texts, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
axes[1, 0].set_yticks([0, 1], ["guide", "control"])
fig_cell.suptitle(f"{MAIN_GENE} · {short(FOLLOW)}: one cell of the map = guide mean − control mean")
plt.show()
print(f"Нижний ряд растянут в {9 / (2 * zoom):.0f} раз по сравнению с верхним.")

# %% [map_check]
saved = pd.read_csv(NB01_RUN / "COTL1_programmes.csv", index_col=0)
assert list(saved.index) == list(cotl1["map"].index) and list(saved.columns) == LABELS
assert np.array_equal(saved.to_numpy().astype(np.float32), cotl1["map"].to_numpy())
two_se = pd.DataFrame(np.array([
    2 * np.sqrt(cotl1["Z"][cells].var(axis=0, ddof=1) / len(cells) + cotl1["Z"][con].var(axis=0, ddof=1) / len(con))
    for cells in cotl1["map_cells"]]).T, index=cotl1["names"], columns=LABELS)
print("Карта совпадает с сохранённой в ноутбуке 01 побитово (float32).")
display(pd.DataFrame({"cells": cell_table.in_map, "median 2·SE": two_se.median(),
                      "largest |value|": cotl1["map"].abs().max()}).T)

# %% [map_figure]
fig_map, ax = plt.subplots(figsize=(6.8, 10.5), layout="constrained")
image = draw_map(cotl1["map"], f"{MAIN_GENE}: programme responses", ax, follow=FOLLOW)
ax.set_xticks(range(4), [f"{label}\n{two_se[label].median():.3f}" for label in LABELS])
ax.set_xlabel("Guide (second line: median 2·SE over programmes)")
fig_map.colorbar(image, ax=ax, label="Response (control SD)", shrink=0.55)
plt.show()

# %% [null_maps]
sizes_in_map = [len(cells) for cells in cotl1["map_cells"]]
assert sum(sizes_in_map) <= len(eva)
draws = []
for r in range(200):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 808, r]))
    fake = np.split(rng.permutation(eva)[:sum(sizes_in_map)], np.cumsum(sizes_in_map)[:-1])
    draws.append(np.vstack([cotl1["Z"][cells].mean(axis=0) for cells in fake]) - cotl1["control_build"])
draws = np.array(draws)                       # 200 разбиений × 4 ложные guides × программы
null_map = pd.DataFrame(draws[0].T, index=cotl1["names"], columns=[f"fake {label}" for label in LABELS])
null_level = np.quantile(np.abs(draws), 0.95, axis=(0, 2))
beyond = (cotl1["map"].abs() > null_level).sum()
null_summary = pd.DataFrame({"cells": sizes_in_map, "95% of |fake value| below": null_level,
                             "programmes of the real map beyond it": beyond.to_numpy(),
                             "expected if the map were noise": 0.05 * len(cotl1["names"])}, index=LABELS)
display(null_summary)

# %% [null_figure]
limit = np.abs(cotl1["map"].to_numpy()).max()
fig_null, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 10.5), layout="constrained")
draw_map(cotl1["map"], f"{MAIN_GENE}: real guides", ax1, follow=FOLLOW, limit=limit)
image = draw_map(null_map, "Control cells split into fake guides", ax2, limit=limit, labels=False)
fig_null.colorbar(image, ax=[ax1, ax2], label="Response (control SD), same scale", shrink=0.45)
plt.show()

# %% [summary]
largest = cotl1["map"].abs().stack().idxmax()
expected = 0.05 * len(cotl1["names"])
strong = [label for label in LABELS if beyond[label] >= 3 * expected]
weak = [label for label in LABELS if beyond[label] < 2 * expected]
assert strong and weak and len(strong) + len(weak) == 4
display(Markdown(f"""
**Что получилось.** Самое большое по модулю значение карты {MAIN_GENE} —
{cotl1['map'].loc[largest]:+.3f} SD ({short(largest[0])}, {largest[1]}). Это доли разброса
контрольных клеток, а не кратные изменения. У программы {short(FOLLOW)} сдвиги равны
{', '.join(f"{label} {arithmetic.loc[label, 'map value']:+.3f}" for label in LABELS)};
медианная величина 2·SE по столбцам — от {two_se.median().min():.3f} до {two_se.median().max():.3f}.

**Сравнение с ложными guides.** Если бы карта была только шумом выбора клеток, за 95-процентный
уровень ложных карт выходило бы около {expected:.1f} программы из {len(cotl1['names'])} в каждом столбце.
На настоящей карте: {', '.join(f"{label} — {int(beyond[label])}" for label in LABELS)}.
У {' и '.join(strong)} выходов во много раз больше ожидаемого: клетки этих guides действительно сдвинуты
во многих программах сразу. Чем именно — подавлением мишени, другим действием guide или, например,
глубиной клеток, — эта проверка не различает. У {' и '.join(weak)} число выходов около ожидаемого:
по окраске эти столбцы от шума не отличить.
"""))

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_1")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
tables = {"cells_per_guide": cell_table, "control_parts": control_table, "normalisation_example": worked,
          "programme_sizes": sizes, "programme_ruler": ruler, "one_cell_arithmetic": arithmetic,
          "COTL1_map": cotl1["map"], "COTL1_two_se": two_se, "fake_guides_map": null_map,
          "fake_guides_summary": null_summary}
for name, table in tables.items():
    table.to_csv(out / f"{name}.csv", index=True)
figures = {"1_cells": fig_cells, "2_normalisation": fig_depth, "3_programmes": fig_sizes,
           "4_genes_to_score": fig_strip, "5_ruler": fig_ruler, "6_one_cell": fig_cell,
           "7_map": fig_map, "8_fake_guides": fig_null}
for name, figure in figures.items():
    figure.savefig(out / f"{name}.png", dpi=150)
print("Результаты:", out.relative_to(ROOT))

# %% [gene_functions]
measured = np.flatnonzero(measurable)
measured_names = symbols[measured]
control_matrix = Y[con][:, measured].toarray().astype(np.float64)
control_mean = control_matrix.mean(axis=0)
control_detected = (control_matrix > 0).mean(axis=0)


def gene_tests(cells):
    """Каждый измеряемый ген: клетки одной guide против контролей construction."""
    a = Y[cells][:, measured].toarray().astype(np.float64)
    test = stats.mannwhitneyu(a, control_matrix, axis=0, method="asymptotic")
    return pd.DataFrame({"delta": a.mean(axis=0) - control_mean, "p": test.pvalue,
                         "q": stats.false_discovery_control(test.pvalue),
                         "detected_guide": (a > 0).mean(axis=0), "detected_control": control_detected},
                        index=measured_names)


def programme_ranking(table, top=6):
    """Программы по модулю среднего значения карты по четырём guides."""
    ranked = table.assign(mean=table.mean(axis=1), same_sign=np.sign(table[LABELS]).nunique(axis=1) == 1)
    return ranked.reindex(ranked["mean"].abs().sort_values(ascending=False).index).head(top)


def drill_down(target, programme=None):
    """Карта мишени → программа → тесты её генов в каждой guide → самый сдвинутый ген."""
    result = build_map(target)
    programme = follow_programme(result["map"]) if programme is None else programme
    column = programmes.index(programme)
    members = [g for g, inside in zip(symbols, membership[:, column] > 0) if inside and g != target]
    tests = {label: gene_tests(cells) for label, cells in zip(LABELS, result["map_cells"])}
    delta = pd.DataFrame({label: t.delta for label, t in tests.items()}).loc[members]
    q = pd.DataFrame({label: t.q for label, t in tests.items()}).loc[members]
    gene = delta.mean(axis=1).abs().idxmax()     # правило выбора гена: наибольший |средний Δ|
    two_se = pd.DataFrame(np.array([
        2 * np.sqrt(result["Z"][cells].var(axis=0, ddof=1) / len(cells)
                    + result["Z"][con].var(axis=0, ddof=1) / len(con))
        for cells in result["map_cells"]]).T, index=result["names"], columns=LABELS)
    return {**result, "target": target, "programme": programme, "members": members,
            "tests": tests, "delta": delta, "q": q, "gene": gene, "two_se": two_se}


def gene_ranking(result, top=10):
    """Гены программы по модулю среднего Δ четырёх guides."""
    d, q = result["delta"], result["q"]
    table = d.add_prefix("Δ ").join(q.add_prefix("q "))
    table["mean Δ"] = d.mean(axis=1)
    table["guides with q<0.05"] = (q < 0.05).sum(axis=1)
    return table.reindex(table["mean Δ"].abs().sort_values(ascending=False).index).head(top)


def programme_from_genes(result):
    """Клетка карты = средний Δ генов программы / SD калибровочных контролей."""
    f = list(result["names"]).index(result["programme"])
    mean_delta = result["delta"].mean(axis=0)
    table = pd.DataFrame({"genes": len(result["members"]), "mean Δ of the genes": mean_delta,
                          "SD_cal of the score": float(result["scale"][f]),
                          "mean Δ / SD_cal": mean_delta / result["scale"][f],
                          "map value": result["map"].loc[result["programme"]]})
    assert np.allclose(table["mean Δ / SD_cal"], table["map value"], atol=1e-4)
    return table


def cell_summary(result):
    """Мишень и выбранный ген: среднее y, 2·SE и доля клеток с UMI в контролях и в каждой guide."""
    rows = []
    for gene in [result["target"], result["gene"]]:
        values = Y[:, [symbols.get_loc(gene)]].toarray().ravel().astype(np.float64)
        for group, cells in [("control", con)] + list(zip(LABELS, result["map_cells"])):
            rows.append({"gene": gene, "group": group, "cells": len(cells), "mean y": values[cells].mean(),
                         "2·SE": 2 * values[cells].std(ddof=1) / np.sqrt(len(cells)),
                         "detected": (values[cells] > 0).mean()})
    return pd.DataFrame(rows).set_index(["gene", "group"])


def compact(result):
    """Одна строка сводки: программа, значения карты, ген и его Δ по guides."""
    return pd.Series({"programme": short(result["programme"]),
                      **{f"map {label}": result["map"].loc[result["programme"], label] for label in LABELS},
                      "gene": result["gene"],
                      **{f"Δ {label}": result["delta"].loc[result["gene"], label] for label in LABELS},
                      "guides with q<0.05": int((result["q"].loc[result["gene"]] < 0.05).sum())},
                     name=result["target"])


def listing(values, digits=3):
    """«g1 +0.034, g2 +0.160, …» для текста."""
    return ", ".join(f"{label} {value:+.{digits}f}" for label, value in values.items())


def show_table(table):
    """Таблица генов: Δ со знаком, q в научной записи."""
    return (table.style.format("{:+.3f}", subset=[f"Δ {label}" for label in LABELS] + ["mean Δ"])
            .format("{:.1e}", subset=[f"q {label}" for label in LABELS]))

# %% [figure_functions]
def show_map(result):
    fig, ax = plt.subplots(figsize=(6.8, 10.5), layout="constrained")
    image = draw_map(result["map"], f"{result['target']}: programme responses", ax, follow=result["programme"])
    fig.colorbar(image, ax=ax, label="Response (control SD)", shrink=0.55)
    plt.show()
    return fig


def volcano_limits(result):
    """Оси вмещают все гены программы и 99,5 % остальных генов; дальние точки прижимаются к краю."""
    inside_x, inside_y, outside_x, outside_y = [], [], [], []
    for t in result["tests"].values():
        logp = -np.log10(np.maximum(t.p, 1e-300))
        inside = t.index.isin(result["members"])
        outside = ~inside & (t.index != result["target"])
        inside_x.append(t.delta[inside].abs())
        inside_y.append(logp[inside])
        outside_x.append(t.delta[outside].abs())
        outside_y.append(logp[outside])
    xmax = 1.15 * max(pd.concat(inside_x).max(), np.quantile(pd.concat(outside_x), 0.995))
    ymax = 1.15 * max(pd.concat(inside_y).max(), np.quantile(pd.concat(outside_y), 0.995))
    return xmax, ymax


def volcano(result):
    target, members, gene = result["target"], result["members"], result["gene"]
    xmax, ymax = volcano_limits(result)
    off_scale = []
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), layout="constrained", sharex=True, sharey=True)
    for ax, label, cells in zip(axes.flat, LABELS, result["map_cells"]):
        t = result["tests"][label]
        logp = -np.log10(np.maximum(t.p, 1e-300))
        x, y = t.delta.clip(-0.98 * xmax, 0.98 * xmax), logp.clip(upper=0.98 * ymax)
        moved = (x != t.delta) | (y != logp)
        inside = t.index.isin(members)
        outside = ~inside & (t.index != target)
        ax.axvline(0, color=UNUSED_COLOR, linewidth=0.8)
        ax.scatter(x[outside & ~moved], y[outside & ~moved], s=6, color=UNUSED_COLOR, linewidths=0,
                   rasterized=True)
        ax.scatter(x[outside & moved], y[outside & moved], s=16, marker="^", color=UNUSED_COLOR, linewidths=0)
        ax.scatter(x[inside], y[inside], s=18, color=GUIDE_COLOR, linewidths=0)
        ax.axvline(t.delta[inside].mean(), color=GUIDE_COLOR, linewidth=1.3)
        if (t.q < 0.05).any():
            threshold = -np.log10(max(t.p[t.q < 0.05].max(), 1e-300))
            if threshold < ymax:
                ax.axhline(threshold, color=INK, linewidth=0.8, linestyle="--")
        ax.scatter(x[gene], y[gene], s=95, color=MARK_COLOR, edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(gene, (x[gene], y[gene]), xytext=(7, 5), textcoords="offset points",
                    fontsize=9, fontweight="bold")
        ax.scatter(x[target], y[target], marker="D", s=42, color=INK, zorder=5)
        ax.annotate(target + (f"\nΔ {t.delta[target]:+.2f}, −log10 p {logp[target]:.0f}" if moved[target] else ""),
                    (x[target], y[target]), xytext=(7, -14), textcoords="offset points", fontsize=8)
        ax.set_title(f"{label}: {len(cells):,} cells; {int((t.q[inside] < 0.05).sum())} of {len(members)} "
                     f"programme genes at q < 0.05", fontsize=9)
        far = t.loc[outside & moved].assign(**{"−log10 p": logp[outside & moved]})
        for name, row in far.sort_values("−log10 p", ascending=False).head(3).iterrows():
            off_scale.append({"guide": label, "gene": name, "Δ": row.delta, "−log10 p": row["−log10 p"]})
    axes[0, 0].set(xlim=(-xmax, xmax), ylim=(0, ymax))
    for ax in axes[1]:
        ax.set_xlabel("Δ mean log-expression, guide − control")
    for ax in axes[:, 0]:
        ax.set_ylabel("−log10 p (Wilcoxon rank-sum, cells)")
    handles = [Line2D([], [], marker="o", linestyle="", color=UNUSED_COLOR, markersize=5,
                      label="other measured Hallmark genes"),
               Line2D([], [], marker="^", linestyle="", color=UNUSED_COLOR, markersize=6,
                      label="beyond the axes, pinned to the edge"),
               Line2D([], [], marker="o", linestyle="", color=GUIDE_COLOR, markersize=6,
                      label=f"{len(members)} genes of {short(result['programme'])}"),
               Line2D([], [], color=GUIDE_COLOR, linewidth=1.3, label="mean Δ of the programme genes"),
               Line2D([], [], marker="o", linestyle="", color=MARK_COLOR, markersize=9,
                      label=f"{gene}: largest mean Δ over the 4 guides"),
               Line2D([], [], marker="D", linestyle="", color=INK, markersize=6, label=f"target {target}"),
               Line2D([], [], color=INK, linewidth=0.8, linestyle="--", label="BH q = 0.05 (all measured genes)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{target}: genes of {short(result['programme'])}, one panel per guide")
    plt.show()
    return fig, pd.DataFrame(off_scale)


def inside_programme(result):
    d, q = result["delta"], result["q"]
    order = d.mean(axis=1).sort_values(ascending=False).index
    d, q = d.loc[order], q.loc[order]
    n = len(d)
    fig, ax = plt.subplots(figsize=(5.8, min(15.5, max(5.5, 0.11 * n + 2.8))), layout="constrained")
    limit = np.quantile(np.abs(d.to_numpy()), 0.99)          # один-два крайних гена не забирают всю шкалу
    image = ax.imshow(d.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    rows, columns = np.nonzero(q.to_numpy() < 0.05)
    ax.scatter(columns, rows, s=10 if n <= 110 else 5, color=INK, linewidths=0)
    shown = list(order) if n <= 110 else list(dict.fromkeys(list(order[:20]) + list(order[-20:]) + [result["gene"]]))
    ax.set_yticks([order.get_loc(g) for g in shown], shown, fontsize=6.5 if n > 60 else 8)
    for tick in ax.get_yticklabels():
        if tick.get_text() == result["gene"]:
            tick.set_fontweight("bold")
    row = order.get_loc(result["gene"])
    ax.add_patch(Rectangle((-0.5, row - 0.5), 4, 1, fill=False, edgecolor=MARK_COLOR, linewidth=2.4))
    values = result["map"].loc[result["programme"]]
    ax.set_xticks(range(4), [f"{label}\nmean Δ {m:+.4f}\nmap {v:+.3f}"
                             for label, m, v in zip(LABELS, d.mean(axis=0), values)], fontsize=8)
    ax.tick_params(axis="x", length=0)
    labelled = "" if n <= 110 else "; labels: top and bottom 20"
    ax.set_title(f"{result['target']} · {short(result['programme'])}\n{n} genes sorted by mean Δ{labelled}\n"
                 f"dot: q < 0.05; box: {result['gene']}", fontsize=9)
    fig.colorbar(image, ax=ax, label=f"Δ mean log-expression (colour capped at ±{limit:.2f})",
                 shrink=0.35, extend="both")
    plt.show()
    return fig


def cell_view(result, summary):
    groups = ["control"] + LABELS
    colors = [CONTROL_COLOR] + [GUIDE_COLOR] * 4
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), layout="constrained", width_ratios=[1.5, 1])
    for row, (gene, role) in enumerate([(result["target"], "target"),
                                        (result["gene"], f"most shifted gene of {short(result['programme'])}")]):
        table = summary.loc[gene].loc[groups]
        ax = axes[row, 0]
        ax.axhline(table.loc["control", "mean y"], color=CONTROL_COLOR, linewidth=0.8)
        for x, (group, color) in enumerate(zip(groups, colors)):
            ax.errorbar(x, table.loc[group, "mean y"], yerr=table.loc[group, "2·SE"], fmt="o", color=color,
                        markersize=7, capsize=4, linewidth=1.5)
        ax.set_xticks(range(5), groups)
        ax.set(ylabel="Mean y ± 2 SE", title=f"{gene} ({role})")
        ax = axes[row, 1]
        ax.bar(range(5), table["detected"], color=colors, width=0.6)
        ax.set_xticks(range(5), groups)
        ax.set(ylabel="Cells with ≥1 UMI", ylim=(0, table["detected"].max() * 1.25), title="Detection")
    plt.show()
    return fig

# %% [cotl1_map]
cotl1 = drill_down(MAIN_GENE)
saved = pd.read_csv(NB01_RUN / "COTL1_programmes.csv", index_col=0)
assert np.array_equal(saved.to_numpy().astype(np.float32), cotl1["map"].to_numpy())
assert cotl1["programme"] == "HALLMARK_INTERFERON_GAMMA_RESPONSE"   # текст ниже называет эту программу
display(programme_ranking(cotl1["map"]).rename(index=short).round(3))
fig_cotl1_map = show_map(cotl1)

# %% [cotl1_map_text]
values = cotl1["map"].loc[cotl1["programme"]]
lead = values.abs().idxmax()
display(Markdown(f"""
Правило выбрало **{short(cotl1['programme'])}**: значения карты {listing(values)}, среднее {values.mean():+.3f}.
Знак у всех четырёх guides один, но величина неравная: {lead} даёт {values[lead]:+.3f}, остальные три —
от {values.drop(lead).min():+.3f} до {values.drop(lead).max():+.3f}. Для сравнения, 2·SE этой программы
(раздел 6 ноутбука 01.1): {', '.join(f"{label} {cotl1['two_se'].loc[cotl1['programme'], label]:.3f}" for label in LABELS)}.
"""))

# %% [cotl1_volcano]
fig_cotl1_volcano, cotl1_far = volcano(cotl1)
significant = pd.DataFrame({label: [int((t.q < 0.05).sum()), int((t.loc[cotl1["members"], "q"] < 0.05).sum())]
                            for label, t in cotl1["tests"].items()},
                           index=["measured genes at q < 0.05", "programme genes at q < 0.05"])
display(significant)
print("Гены за пределами осей, прижатые к краю (до трёх на панель):")
display(cotl1_far.round(3))

# %% [cotl1_volcano_text]
target_delta = pd.Series({label: t.loc[MAIN_GENE, "delta"] for label, t in cotl1["tests"].items()})
counts_q = significant.loc["measured genes at q < 0.05"]
display(Markdown(f"""
**Что видно.** Мишень (ромб) подавлена всеми guides, но в разной степени: Δ {listing(target_delta, 2)}.
Синие точки программы у всех guides лежат в облаке серых, недалеко от нуля, а синяя линия (средний Δ генов
программы) отходит от нуля лишь на тысячные–сотые. Значение карты складывается из множества маленьких сдвигов.
Число измеряемых генов с q < 0,05: {', '.join(f'{label} — {n}' for label, n in counts_q.items())}.
Больше всего таких генов у {counts_q.idxmax()}.
"""))

# %% [cotl1_genes]
cotl1_genes = gene_ranking(cotl1)
display(show_table(cotl1_genes))

# %% [cotl1_genes_text]
gene = cotl1["gene"]
row = cotl1["delta"].loc[gene]
display(Markdown(f"""
Самый сдвинутый в среднем по четырём guides ген — **{gene}**: Δ {listing(row)}.
Порог q < 0,05 он проходит в {int((cotl1['q'].loc[gene] < 0.05).sum())} из четырёх guides.
Среднее по четырём guides легко тянется одной guide, поэтому столбец `guides with q<0.05` важен не меньше
среднего. Сдвиг, который держится на одной guide, говорит о самом реагенте и не обязательно о мишени.
"""))

# %% [cotl1_inside]
fig_cotl1_inside = inside_programme(cotl1)
cotl1_identity = programme_from_genes(cotl1)
display(cotl1_identity.round(4))

# %% [cotl1_inside_text]
d = cotl1["delta"]
assert (d.sum() > 0).all()        # доли ниже имеют смысл только при положительной сумме
display(Markdown(f"""
**Тождество выполняется:** средний Δ {len(cotl1['members'])} генов, делённый на SD калибровочных контролей
({cotl1_identity['SD_cal of the score'].iloc[0]:.4f}), даёт значение карты во всех четырёх столбцах.
Клетка карты — это ровно средний сдвиг генов программы, переведённый в единицы разброса.

**Из чего складывается среднее.** Число генов с Δ > 0 из {len(d)}: {', '.join(f'{label} — {int((d[label] > 0).sum())}' for label in LABELS)}.
Доля суммы Δ, которую даёт один {gene}: {', '.join(f"{label} — {d.loc[gene, label] / d[label].sum():.0%}" for label in LABELS)}.
Положительных сдвигов немного больше, чем отрицательных, и каждый мал: так и получается сдвиг программы
в несколько сотых SD.
"""))

# %% [cotl1_cells]
cotl1_cells = cell_summary(cotl1)
fig_cotl1_cells = cell_view(cotl1, cotl1_cells)
display(cotl1_cells.round(3))

# %% [cotl1_cells_text]
target_mean = cotl1_cells.loc[MAIN_GENE, "mean y"]
gene_mean = cotl1_cells.loc[gene, "mean y"]
gene_lead = (gene_mean[LABELS] - gene_mean["control"]).abs().idxmax()
deeper = [label for label in LABELS if label != gene_lead and target_mean[label] <= target_mean[gene_lead] * 1.5]
assert gene_lead == "g2" and target_mean["g1"] > target_mean[LABELS].min() * 3 and deeper
display(Markdown(f"""
**Мишень.** Средний $y$ COTL1 в контролях {target_mean['control']:.2f}; в клетках guides
{', '.join(f'{label} {target_mean[label]:.2f}' for label in LABELS)}. g1 подавляет мишень заметно слабее трёх
остальных guides.

**Выбранный ген.** {gene} растёт только в клетках {gene_lead}: {gene_mean[gene_lead]:.2f} против
{gene_mean['control']:.2f} в контролях; у остальных guides — от {gene_mean[LABELS].drop(gene_lead).min():.2f}
до {gene_mean[LABELS].drop(gene_lead).max():.2f}. При этом {' и '.join(deeper)} подавляют COTL1 примерно так же
глубоко, как {gene_lead}. Значит, сдвиг {gene} не следует за подавлением мишени: это свойство
реагента {gene_lead}, а не COTL1. Это согласуется с ноутбуком [01.5](01_5_open_questions.ipynb),
где у g2 найдены собственные изменения генов, которых нет у трёх других guides.
"""))

# %% [pdha1]
pdha1 = drill_down("PDHA1")
display(programme_ranking(pdha1["map"]).rename(index=short).round(3))
fig_pdha1_map = show_map(pdha1)

# %% [pdha1_volcano]
fig_pdha1_volcano, pdha1_far = volcano(pdha1)
pdha1_genes = gene_ranking(pdha1)
display(show_table(pdha1_genes))

# %% [pdha1_inside]
fig_pdha1_inside = inside_programme(pdha1)
display(programme_from_genes(pdha1).round(4))

# %% [pdha1_cells]
pdha1_cells = cell_summary(pdha1)
fig_pdha1_cells = cell_view(pdha1, pdha1_cells)

# %% [pdha1_text]
values = pdha1["map"].loc[pdha1["programme"]]
up = [g for g in pdha1_genes.index
      if pdha1_genes.loc[g, "mean Δ"] > 0 and pdha1_genes.loc[g, "guides with q<0.05"] >= 3]
all_four = [g for g in pdha1["members"] if (pdha1["q"].loc[g] < 0.05).all()]
target_delta = pd.Series({label: t.loc["PDHA1", "delta"] for label, t in pdha1["tests"].items()})
assert pdha1["programme"] == "HALLMARK_CHOLESTEROL_HOMEOSTASIS" and (values > 0).all()
display(Markdown(f"""
**PDHA1.** Правило выбрало **{short(pdha1['programme'])}**: значения карты {listing(values)}. Знак у всех
четырёх guides один, а величина различается в {values.max() / values.min():.1f} раза. Внутри программы растут
одни и те же гены, в основном ферменты синтеза холестерина: {', '.join(up)} (порог q < 0,05 в трёх или
четырёх guides). Во всех четырёх guides порог проходят: {', '.join(all_four) or 'ни один ген'}.
Выбранный ген **{pdha1['gene']}**: Δ {listing(pdha1['delta'].loc[pdha1['gene']])}.

Подавление самой PDHA1 при этом почти одинаково: Δ {listing(target_delta, 2)}. Значит, при сходной глубине
подавления guides сдвигают одни и те же гены холестерина с разной силой. У g1 в карте всего
{len(pdha1['map_cells'][0])} клеток, поэтому при тех же Δ её q выше.
"""))

# %% [ctbp1]
ctbp1 = drill_down("CTBP1")
display(programme_ranking(ctbp1["map"]).rename(index=short).round(3))
fig_ctbp1_map = show_map(ctbp1)

# %% [ctbp1_volcano]
fig_ctbp1_volcano, ctbp1_far = volcano(ctbp1)
ctbp1_genes = gene_ranking(ctbp1)
display(show_table(ctbp1_genes))

# %% [ctbp1_inside]
fig_ctbp1_inside = inside_programme(ctbp1)
display(programme_from_genes(ctbp1).round(4))

# %% [ctbp1_cells]
ctbp1_cells = cell_summary(ctbp1)
fig_ctbp1_cells = cell_view(ctbp1, ctbp1_cells)

# %% [ctbp1_text]
values = ctbp1["map"].loc[ctbp1["programme"]]
all_four = [g for g in ctbp1["members"] if (ctbp1["q"].loc[g] < 0.05).all()]
target_delta = pd.Series({label: t.loc["CTBP1", "delta"] for label, t in ctbp1["tests"].items()})
other_rows = ctbp1["map"].loc[["HALLMARK_MYC_TARGETS_V1", "HALLMARK_E2F_TARGETS"]]
assert ctbp1["programme"] == "HALLMARK_HEME_METABOLISM" and ctbp1["gene"] == "HBZ"
display(Markdown(f"""
**CTBP1.** Правило выбрало **{short(ctbp1['programme'])}**: значения карты {listing(values)}, почти
одинаковые у четырёх guides. Внутри программы картина та же. Глобин HBZ растёт во всех четырёх guides на
Δ ≈ {ctbp1['delta'].loc['HBZ'].mean():.1f}; для хорошо экспрессируемого гена это рост примерно
в {np.exp(ctbp1['delta'].loc['HBZ'].mean()):.1f} раза. Порог q < 0,05 во всех четырёх guides проходят
{len(all_four)} из {len(ctbp1['members'])} генов программы. Подавление CTBP1 тоже одинаково:
Δ {listing(target_delta, 2)}.

Но совпадение в одной программе ещё не означает совпадения всего ответа. На той же карте g4 отличается
от трёх других guides в других строках: MYC TARGETS V1 — {listing(other_rows.iloc[0], 2)};
E2F TARGETS — {listing(other_rows.iloc[1], 2)}. Разбор одной программы показывает, из каких генов сложена
одна клетка карты. Чтобы сравнить guides целиком, нужны сравнения всего профиля, как в ноутбуке 01.
"""))

# %% [summary]
summary = pd.DataFrame([compact(result) for result in [cotl1, pdha1, ctbp1]])
display(summary.round(3))

# %% [save]
run_id = os.environ.get("OGFG_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_notebook01_2")
out = ROOT / "results/runs" / run_id
out.mkdir(parents=True, exist_ok=True)
for result, cells_table, far in [(cotl1, cotl1_cells, cotl1_far), (pdha1, pdha1_cells, pdha1_far),
                                 (ctbp1, ctbp1_cells, ctbp1_far)]:
    name = result["target"]
    result["map"].to_csv(out / f"{name}_map.csv")
    programme_ranking(result["map"], top=len(result["map"])).to_csv(out / f"{name}_programme_ranking.csv")
    genes_table = pd.concat({label: t.loc[result["members"], ["delta", "p", "q", "detected_guide",
                                                              "detected_control"]]
                             for label, t in result["tests"].items()}, axis=1)
    genes_table.to_csv(out / f"{name}_{short(result['programme']).replace(' ', '_')}_genes.csv")
    programme_from_genes(result).to_csv(out / f"{name}_programme_from_genes.csv")
    cells_table.to_csv(out / f"{name}_target_and_gene_cells.csv")
    far.to_csv(out / f"{name}_volcano_off_scale.csv", index=False)
summary.to_csv(out / "summary.csv")
figures = {"COTL1_map": fig_cotl1_map, "COTL1_volcano": fig_cotl1_volcano, "COTL1_inside": fig_cotl1_inside,
           "COTL1_cells": fig_cotl1_cells, "PDHA1_map": fig_pdha1_map, "PDHA1_volcano": fig_pdha1_volcano,
           "PDHA1_inside": fig_pdha1_inside, "PDHA1_cells": fig_pdha1_cells, "CTBP1_map": fig_ctbp1_map,
           "CTBP1_volcano": fig_ctbp1_volcano, "CTBP1_inside": fig_ctbp1_inside, "CTBP1_cells": fig_ctbp1_cells}
for name, figure in figures.items():
    figure.savefig(out / f"{name}.png", dpi=150)
print("Результаты:", out.relative_to(ROOT))

"""Matched within-modality guide transfer with a common control-defined space."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse

from .guide_transfer import METRICS, expected_mse, pair_metrics
from .io import load_cells, load_counts_csc, load_genes, load_yaml, read_gmt

DELTA = ('delta_cosine', 'delta_mse', 'delta_rmse')
VALUES = [*METRICS, *DELTA]
LABELS = ['g1', 'g2', 'g3', 'g4']


def control_roles(meta, seed, modality_index):
    roles = pd.Series('perturbation', index=meta.index)
    for j, (_, sub) in enumerate(meta.loc[meta.is_control].groupby('Guide', sort=True)):
        order = np.random.default_rng(np.random.SeedSequence([seed, 7100, modality_index, j])).permutation(sub.index)
        for name, rows in zip(['calibration', 'construction', 'evaluation'], np.array_split(order, 3)):
            roles.loc[rows] = name
    return roles


def common_scale(scores, calibration):
    """Equal-modality root mean within-control variance; no between-mean term."""
    variances = np.stack([s[ix].var(axis=0, ddof=1) for s, ix in zip(scores, calibration)])
    valid = np.isfinite(variances).all(axis=0) & (variances > 0).all(axis=0)
    return np.sqrt(variances.mean(axis=0)), variances, valid


def prepare_pair(root, spec):
    """Audit whole objects, then construct common members and calibration scales."""
    targets = spec['targets']
    old_cohort = load_yaml(root / spec['previous_cohort'])['genes']
    hallmark = {p: set(gs) for p, gs in read_gmt(root / spec['gmt']).items()}
    names = sorted(hallmark)
    metadata, gene_tables, coverage, audit = {}, {}, [], {}
    eligible = {}
    for m, modality in enumerate(spec['modalities']):
        source = root / spec['interim'][modality]
        meta, genes = load_cells(source), load_genes(source)['gene']
        assert meta.cell.is_unique and genes.is_unique and not genes.isna().any()
        assert np.array_equal(meta.is_control, meta.Guide.str.contains('CONTROL'))
        assert np.array_equal(meta.target, meta.Guide.str.replace(r'_[ACGT]+$', '', regex=True))
        published = pd.read_csv(root / spec['coverage'][modality]).set_index('Guide')['n'].sort_index()
        actual = meta.groupby('Guide').size().sort_index()
        pd.testing.assert_series_equal(actual, published, check_names=False)
        meta = meta.assign(source_row=np.arange(len(meta)), role=control_roles(meta, spec['seed'], m),
                           cell_uid=modality + ':' + meta.cell.astype(str))
        metadata[modality], gene_tables[modality] = meta, pd.Index(genes)
        eligible[modality] = set()
        for t in sorted(old_cohort):
            sub = actual[actual.index.str.replace(r'_[ACGT]+$', '', regex=True) == t]
            enough = len(sub) == 4 and sub.min() >= spec['budget'] + spec['reference']
            if enough:
                eligible[modality].add(t)
            coverage.append(dict(modality=modality, target=t, guides=len(sub), cells=int(sub.sum()),
                minimum_cells=int(sub.min()), eligible=bool(enough)))
        audit[modality] = dict(source_cells=len(meta), source_genes=len(genes), guides=len(actual),
            controls=int(meta.is_control.sum()), control_guides=int(meta.loc[meta.is_control, 'Guide'].nunique()),
            metadata_modality_counts={str(k): int(v) for k, v in meta['modality'].value_counts(dropna=False).items()},
            source_assignment='The source object defines the experimental modality; metadata flags are audited, not filtered.')
    if sorted(set.intersection(*eligible.values())) != targets:
        raise ValueError('Actual common eligibility differs from the prespecified 12-target cohort.')
    shared_symbols = set.intersection(*(set(g) for g in gene_tables.values()))
    symbols = pd.Index(sorted((set.union(*hallmark.values()) | set(targets)) & shared_symbols))
    if not set(targets) <= set(symbols):
        raise ValueError('A target transcript is absent from one source object.')
    norm, detection, selected_meta, calibration = {}, {}, {}, {}
    for modality in spec['modalities']:
        meta = metadata[modality]
        counts = load_counts_csc(root / spec['interim'][modality])
        assert counts.shape == (len(gene_tables[modality]), len(meta))
        assert counts.has_sorted_indices and (counts.data > 0).all()
        total = np.asarray(counts.sum(axis=0)).ravel()
        assert np.array_equal(total, meta.total_counts) and (total > 0).all()
        assert np.array_equal(np.diff(counts.indptr), meta.n_genes_detected)
        select = (meta.is_control | meta.target.isin(targets)).to_numpy()
        X = counts[:, select].T.tocsr()[:, gene_tables[modality].get_indexer(symbols)]
        del counts
        sm = meta.loc[select].reset_index(drop=True)
        cal = np.flatnonzero(sm.role == 'calibration')
        detection[modality] = np.asarray((X[cal] > 0).sum(axis=0)).ravel() / len(cal)
        Y = sparse.diags(spec['normalization']['target_sum'] / sm.total_counts.to_numpy()) @ X.astype(np.float64)
        Y.data = np.log1p(Y.data)
        norm[modality], selected_meta[modality], calibration[modality] = Y.tocsr(), sm, cal
        audit[modality].update(selected_cells=len(sm), selected_input_genes=len(symbols),
            pool_counts=sm.loc[sm.is_control, 'role'].value_counts().to_dict())
    measurable = np.logical_and.reduce([d >= spec['detection_fraction'] for d in detection.values()])
    base_membership = np.array([[measurable[i] and g in hallmark[p] for p in names]
                                for i, g in enumerate(symbols)], dtype=np.float64)
    data, membership_rows, scales, diagnostics, maps, guide_rows, programme_coverage = {}, [], [], [], [], [], []
    for ti, target in enumerate(targets):
        member = base_membership.copy()
        member[symbols.get_loc(target)] = 0
        sizes = member.sum(axis=0)
        keep = sizes >= spec['programme_min_genes']
        if not keep.any():
            raise ValueError(f'No common programmes: {target}')
        scores = {m: (Y @ sparse.csr_matrix(member[:, keep])).toarray() / sizes[keep] for m, Y in norm.items()}
        scale, variances, valid = common_scale(list(scores.values()), list(calibration.values()))
        if not valid.any():
            raise ValueError(f'No programmes with positive control variance: {target}')
        retained = np.array(names)[keep][valid]
        all_valid = np.zeros(len(names), dtype=bool)
        all_valid[np.flatnonzero(keep)[valid]] = True
        for pi, p in enumerate(names):
            programme_coverage.append(dict(target=target, programme=p, common_members=int(sizes[pi]),
                                           retained=bool(all_valid[pi])))
            for gene in symbols[member[:, pi] > 0]:
                membership_rows.append(dict(target=target, programme=p, gene=gene, retained=bool(all_valid[pi])))
        for j, p in enumerate(retained):
            scales.append(dict(target=target, programme=p, member_count=int(sizes[keep][valid][j]),
                common_scale=scale[valid][j], sd_CRISPRi=np.sqrt(variances[0, valid][j]), sd_CRISPRko=np.sqrt(variances[1, valid][j])))
        for mi, modality in enumerate(spec['modalities']):
            meta = selected_meta[modality]
            S = scores[modality][:, valid]
            z = S / scale[valid]
            roles = {role: np.flatnonzero(meta.role == role) for role in ['calibration', 'construction', 'evaluation']}
            ids = sorted(meta.loc[meta.target == target, 'Guide'].unique())
            rows = [np.flatnonzero(meta.Guide == guide) for guide in ids]
            relevant = np.flatnonzero(meta.is_control | (meta.target == target))
            d = dict(target=target, target_index=ti, modality=modality, modality_index=mi,
                ids=ids, names=retained, groups=[z[r] for r in rows],
                cells=[meta.cell_uid.iloc[r].to_numpy() for r in rows],
                source_rows=[meta.source_row.iloc[r].to_numpy() for r in rows],
                cal=z[roles['calibration']].mean(axis=0), build=z[roles['construction']].mean(axis=0),
                eval=z[roles['evaluation']].mean(axis=0), scale=scale[valid],
                score_rows=meta.source_row.iloc[relevant].to_numpy(), raw_scores=S[relevant])
            data[(modality, target)] = d
            target_y = norm[modality][:, symbols.get_loc(target)].toarray().ravel()
            ctrl = target_y[roles['calibration']]
            for g, row in enumerate(rows):
                values = target_y[row]
                diagnostics.append(dict(modality=modality, target=target, guide=LABELS[g], Guide=ids[g],
                    n=len(row), mean_log_expression=values.mean(), control_mean_log_expression=ctrl.mean(),
                    fraction_detected=float((values > 0).mean()), control_fraction_detected=float((ctrl > 0).mean()),
                    normalized_expression_ratio=(np.expm1(values).mean() + 1e-9) / (np.expm1(ctrl).mean() + 1e-9)))
                response = d['groups'][g].mean(axis=0) - d['cal']
                for p, v in zip(retained, response):
                    maps.append(dict(modality=modality, target=target, guide=LABELS[g], programme=p, response=v))
                for pos, original in enumerate(d['source_rows'][g]):
                    guide_rows.append(dict(modality=modality, target=target, guide=LABELS[g], Guide=ids[g],
                        position=pos, source_row=int(original), cell_uid=d['cells'][g][pos]))
    tables = dict(eligibility=pd.DataFrame(coverage), membership=pd.DataFrame(membership_rows),
        programme_coverage=pd.DataFrame(programme_coverage),
        control_scales=pd.DataFrame(scales), target_expression=pd.DataFrame(diagnostics),
        programme_responses=pd.DataFrame(maps), cell_index=pd.DataFrame(guide_rows),
        gene_detection=pd.DataFrame(dict(gene=symbols, common_measurable=measurable,
            **{m: d for m, d in detection.items()})),
        control_pools=pd.concat([meta.loc[meta.is_control, ['source_row', 'cell_uid', 'Guide', 'role']].assign(modality=m)
                                for m, meta in metadata.items()], ignore_index=True))
    return data, tables, audit


def draw_indices(size, modality_index, target_index, batch, guide, spec):
    count = spec['budget'] + spec['reference']
    if size < count:
        raise ValueError('Not enough cells for disjoint source and reference samples.')
    return np.array([np.random.default_rng(np.random.SeedSequence(
        [spec['seed'], 7200, modality_index, target_index, batch, r, guide])).permutation(size)[:count]
        for r in range(spec['repeats'])], dtype=np.int32)


def same_expected_mse(group, budget, reference, build, evaluation):
    if len(group) < budget + reference:
        raise ValueError('Same-guide draws must be disjoint.')
    return np.mean((build - evaluation) ** 2) + group.var(axis=0, ddof=1).mean() * (1 / budget + 1 / reference)


def run_pair(d, spec):
    groups, budget, nr = d['groups'], spec['budget'], spec['reference']
    parts, combos, decompositions, same_rows, orders = [], [], [], [], {}
    for h in range(4):
        same_rows.append(dict(heldout=LABELS[h], expected_same_mse=same_expected_mse(groups[h], budget, nr, d['build'], d['eval'])))
        for k in (1, 2, 3):
            for sources in combinations([g for g in range(4) if g != h], k):
                decompositions.append(dict(heldout=LABELS[h], k=k, sources='+'.join(LABELS[g] for g in sources),
                    **expected_mse(groups, sources, h, budget, nr, d['build'], d['eval'])))
    for batch in range(spec['batches']):
        ix = [draw_indices(len(g), d['modality_index'], d['target_index'], batch, j, spec) for j, g in enumerate(groups)]
        for j, a in enumerate(ix):
            assert all(len(np.unique(row)) == budget + nr for row in a)
            orders[f'batch{batch:02d}_{LABELS[j]}'] = a
        means = {k: [g[a[:, nr:nr + budget // k]].mean(axis=1) for g, a in zip(groups, ix)] for k in (1, 2, 3)}
        refs = [g[a[:, :nr]].mean(axis=1) - d['eval'] for g, a in zip(groups, ix)]
        for h in range(4):
            same = pair_metrics(means[1][h] - d['build'], refs[h])
            baseline = None
            for k in (1, 2, 3):
                members = []
                for sources in combinations([g for g in range(4) if g != h], k):
                    query = np.mean([means[k][g] for g in sources], axis=0) - d['build']
                    metrics = pair_metrics(query, refs[h])
                    metrics.update(same_cosine=same['cosine'], same_mse=same['mse'], same_rmse=same['rmse'],
                                   excess_cosine=metrics['cosine'] - same['cosine'])
                    values = np.column_stack([metrics[x] for x in METRICS])
                    if not np.isfinite(values).all():
                        raise ValueError(f'Undefined metric: {d["modality"]}/{d["target"]}/{batch}/{h}/{sources}')
                    members.append(values)
                    combos.append(dict(batch=batch, heldout=LABELS[h], k=k,
                        sources='+'.join(LABELS[g] for g in sources), **dict(zip(METRICS, values.mean(axis=0)))))
                arm = np.mean(members, axis=0)
                if k == 1:
                    baseline = arm[:, :3].copy()
                frame = pd.DataFrame(np.column_stack([arm, arm[:, :3] - baseline]), columns=VALUES)
                frame = frame.assign(batch=batch, repeat=np.arange(spec['repeats']), heldout=LABELS[h], k=k)
                parts.append(frame)
    return dict(partitions=pd.concat(parts, ignore_index=True), combination_summary=pd.DataFrame(combos),
                decomposition=pd.DataFrame(decompositions), same_expectation=pd.DataFrame(same_rows)), orders


def summarize(partitions):
    keys = ['modality', 'target']
    heldout = partitions.groupby([*keys, 'batch', 'heldout', 'k'], as_index=False)[VALUES].mean()
    batches = heldout.groupby([*keys, 'batch', 'k'], as_index=False)[VALUES].mean()
    rows = []
    for level, frame, groupkeys in [('target', batches, [*keys, 'k']),
                                   ('heldout', heldout, [*keys, 'heldout', 'k'])]:
        for identity, sub in frame.groupby(groupkeys, sort=True):
            row = dict(zip(groupkeys, identity), level=level, batches=len(sub))
            for metric in VALUES:
                row.update({metric + '_mean': sub[metric].mean(), metric + '_min': sub[metric].min(),
                            metric + '_max': sub[metric].max()})
            for metric in DELTA:
                row[metric + '_negative_batches'] = int((sub[metric] < 0).sum())
            rows.append(row)
    return heldout, batches, pd.DataFrame(rows)

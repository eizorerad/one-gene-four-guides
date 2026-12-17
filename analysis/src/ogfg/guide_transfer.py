"""Fixed-budget transfer to a withheld guide; no model fitting or guide selection."""
from itertools import combinations

import numpy as np
import pandas as pd

from .common_direction import LABELS, sample_weights

METRICS = ('cosine', 'mse', 'rmse', 'query_norm', 'reference_norm',
           'same_cosine', 'same_mse', 'same_rmse', 'excess_cosine')


def pair_metrics(query, reference):
    """Arrays ending in programme coordinates; undefined direction remains NaN."""
    qn, rn = np.linalg.norm(query, axis=-1), np.linalg.norm(reference, axis=-1)
    valid = (qn > 1e-12) & (rn > 1e-12)
    similarity = np.divide((query * reference).sum(axis=-1), qn * rn,
                           out=np.full_like(qn, np.nan), where=valid)
    mse = ((query - reference) ** 2).mean(axis=-1)
    return dict(cosine=1 - np.clip(similarity, -1, 1), mse=mse, rmse=np.sqrt(mse),
                query_norm=qn, reference_norm=rn)


def source_sets(heldout, k, n_guides=4):
    if n_guides not in (3, 4) or heldout not in range(n_guides) or k not in range(1, n_guides):
        raise ValueError('Three or four guides and 1 <= k < n_guides are required.')
    return list(combinations([g for g in range(n_guides) if g != heldout], k))


def expected_mse(groups, sources, heldout, budget, reference, build, evaluation):
    """Conditional finite-population identity, not an estimate of biological bias."""
    k = len(sources)
    if budget % k or heldout in sources or len(set(sources)) != k:
        raise ValueError('Invalid budget or source design.')
    n = budget // k
    if any(len(groups[g]) < n for g in sources) or len(groups[heldout]) < reference:
        raise ValueError('Sample exceeds finite population.')
    means = [g.mean(axis=0) for g in groups]
    variances = [g.var(axis=0, ddof=1).mean() for g in groups]
    mismatch = ((np.mean([means[g] for g in sources], axis=0) - means[heldout] - build + evaluation) ** 2).mean()
    source_noise = sum((1 - n / len(groups[g])) * variances[g] / (k * k * n) for g in sources)
    reference_noise = (1 - reference / len(groups[heldout])) * variances[heldout] / reference
    return dict(mean_mismatch=mismatch, source_sampling=source_noise,
                reference_sampling=reference_noise, expected_mse=mismatch + source_noise + reference_noise)


def run_target(d, cfg, previous):
    """Use saved memberships; retain repeat/arm and split/combination summaries."""
    if cfg.construction != 60 or cfg.reference != 60:
        raise ValueError('This protocol fixes source/reference budgets at 60/60.')
    n_guides = len(d['groups'])
    if n_guides not in (3, 4):
        raise ValueError('Three or four guides are required.')
    labels = tuple(f'g{i + 1}' for i in range(n_guides))
    pooling_arms = tuple(range(1, n_guides))
    saved = pd.read_csv(previous / 'cell_index.csv')
    for i, label in enumerate(labels):
        cells = saved.loc[saved.guide == label].sort_values('position_in_source')
        if not np.array_equal(cells.cell.to_numpy(), d['cells'][i]):
            raise ValueError(f'Cell order changed: {d["target"]}/{label}')
    old = pd.read_csv(previous / 'observed_partitions.csv').set_index(['split', 'repeat'])
    orders = np.load(previous / 'split_orders.npz', allow_pickle=False)
    sizes = [len(g) - int(np.floor(cfg.fit_fraction * len(g))) for g in d['groups']]
    indices = [sample_weights(size, d['target_index'], i, cfg)[1] for i, size in enumerate(sizes)]
    for size, (construction, reference) in zip(sizes, indices):
        assert construction.shape == reference.shape == (cfg.repeats, 60)
        assert construction.min() >= 0 and construction.max() < size
        assert all(len(np.unique(np.r_[a, b])) == 120 for a, b in zip(construction, reference))
    partitions, combinations_out, decomposition, bridges = [], [], [], []
    for split in range(cfg.splits):
        groups = []
        for i, g in enumerate(d['groups']):
            order = orders[f'split{split:02d}_{labels[i]}']
            assert np.array_equal(np.sort(order), np.arange(len(g)))
            groups.append(g[order[int(np.floor(cfg.fit_fraction * len(g))):]])
        source_means = {k: [g[ix[0][:, :60 // k]].mean(axis=1) for g, ix in zip(groups, indices)] for k in pooling_arms}
        refs = [g[ix[1]].mean(axis=1) - d['eval'] for g, ix in zip(groups, indices)]
        split_parts = []
        for h in range(n_guides):
            same = pair_metrics(source_means[1][h] - d['build'], refs[h])
            for k in pooling_arms:
                members = []
                for sources in source_sets(h, k, n_guides):
                    query = np.mean([source_means[k][g] for g in sources], axis=0) - d['build']
                    measures = pair_metrics(query, refs[h])
                    measures.update(same_cosine=same['cosine'], same_mse=same['mse'], same_rmse=same['rmse'],
                                    excess_cosine=measures['cosine'] - same['cosine'])
                    frame = pd.DataFrame(measures)
                    if not np.isfinite(frame.to_numpy()).all():
                        raise ValueError(f'Undefined comparison: {d["target"]}/{split}/{h}/{sources}')
                    members.append(frame)
                    identity = dict(split=split, heldout=labels[h], k=k, sources='+'.join(labels[g] for g in sources))
                    combinations_out.append({**identity, **frame.mean().to_dict()})
                    decomposition.append({**identity, **expected_mse(groups, sources, h, 60, 60, d['build'], d['eval'])})
                # Equal weights over all combinations, never choose using the reference.
                arm = pd.DataFrame(np.mean([m.to_numpy() for m in members], axis=0), columns=METRICS)
                arm.insert(0, 'repeat', np.arange(cfg.repeats))
                arm = arm.assign(split=split, heldout=labels[h], k=k)
                split_parts.append(arm)
        part = pd.concat(split_parts, ignore_index=True)
        single = part.loc[part.k == 1].groupby('repeat')[list(METRICS)].mean()
        prior = old.loc[split].sort_index()
        mapping = dict(cosine='other', same_cosine='same', excess_cosine='E',
                       rmse='other_RMSE', same_rmse='same_RMSE', query_norm='construction_norm', reference_norm='reference_norm')
        for new, former in mapping.items():
            error = np.max(np.abs(single[new].to_numpy() - prior[former].to_numpy()))
            assert error < 1e-10, f'Panel bridge failed: {d["target"]}/{split}/{new}: {error}'
            bridges.append(dict(split=split, metric=new, records=cfg.repeats, maximum_absolute_error=error))
        partitions.append(part)
    orders.close()
    repeated = pd.concat(partitions, ignore_index=True)
    base = repeated.loc[repeated.k == 1, ['split', 'repeat', 'heldout', *METRICS]]
    paired = repeated.merge(base, on=['split', 'repeat', 'heldout'], suffixes=('', '_k1'), validate='many_to_one')
    for m in ('cosine', 'mse', 'rmse'):
        repeated['delta_' + m] = paired[m] - paired[m + '_k1']
    return dict(partitions=repeated, combination_summary=pd.DataFrame(combinations_out),
                decomposition=pd.DataFrame(decomposition), panel_bridge=pd.DataFrame(bridges))


def summaries(partitions):
    columns = [*METRICS, 'delta_cosine', 'delta_mse', 'delta_rmse']
    heldout = partitions.groupby(['target', 'split', 'heldout', 'k'], as_index=False)[columns].mean()
    target = heldout.groupby(['target', 'split', 'k'], as_index=False)[columns].mean()
    rows = []
    for level, table, keys in [('target', target, ['target', 'k']), ('heldout', heldout, ['target', 'heldout', 'k'])]:
        for identity, frame in table.groupby(keys, sort=True):
            row = dict(zip(keys, identity))
            row.update(level=level, splits=len(frame))
            for metric in columns:
                row.update({metric + '_median': frame[metric].median(), metric + '_min': frame[metric].min(), metric + '_max': frame[metric].max()})
            for metric in ('delta_cosine', 'delta_mse', 'delta_rmse'):
                row[metric + '_negative_splits'] = int((frame[metric] < 0).sum())
                row[metric + '_positive_splits'] = int((frame[metric] > 0).sum())
            rows.append(row)
    return heldout, target, pd.DataFrame(rows)

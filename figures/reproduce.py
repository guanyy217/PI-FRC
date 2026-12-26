"""Recompute and draw all five figures from the four local run tables."""
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from scipy.stats import studentized_range

DATA = Path(__file__).resolve().parent / 'data'
DATASETS = ('20news_comp_vs_rec', 'mushroom', 'page_blocks_nontext_vs_text',
            'qsar_biodegradation', 'sonar', 'spambase', 'statlog_heart', 'wine')
RATES = (0, 5, 10, 20, 25, 30, 40)
METHODS = ['Robust-PU', 'PUET', 'nnPUSB', 'NcPU', 'AUC-Barrier', 'RESVM', 'PI-FRC']
METRICS = ['accuracy', 'precision', 'f1', 'roc_auc', 'average_precision']
IDS = ['dataset', 'rate', 'seed']
GRID = {'rho': [0.25, 0.5, 0.75, 1.0], 'h': [0.125, 0.25, 0.5, 1.0],
        'lr': [0.0003, 0.001, 0.003], 'wd': [0.0, 0.0001, 0.001], 'width': [16, 32, 64]}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_keys(df, keys, axes):
    expected = set(product(*axes))
    actual = set(df[keys].itertuples(index=False, name=None))
    require(actual == expected and len(df) == len(expected), 'Missing, duplicate or unexpected records in '+str(keys))
    require(not df.isna().any().any(), 'Missing entries')
    require(np.isfinite(df.select_dtypes('number').values).all(), 'Non-finite values')


def ratio(a, b):
    return a.div(b.where(b > 0)).fillna(0)


def check_scores(frame):
    tp, fp, fn = frame.tp, frame.fp, frame.fn
    checks = {'f1': ratio(2*tp, 2*tp + fp + fn)}
    if 'tn' in frame:
        checks['accuracy'] = ratio(tp + frame.tn, tp + fp + fn + frame.tn)
        checks['precision'] = ratio(tp, tp + fp)
    for key, calc in checks.items():
        require(np.allclose(calc, frame[key], rtol=0, atol=1e-12), 'Mismatch in '+key)


def ranks(out):
    runs = pd.read_csv(DATA/'test_runs.csv', float_precision='round_trip')
    check_keys(runs, IDS+['method'], [DATASETS, RATES, range(5), METHODS])
    check_scores(runs)
    require(((runs[METRICS] >= 0) & (runs[METRICS] <= 1)).all().all(), 'Score out of range')
    require((runs.zero_positive == (runs.tp+runs.fp==0)).all(), 'Positive counts')
    require((runs.zero_negative == (runs.tn+runs.fn==0)).all(), 'Negative counts')
    # Match the reference protocol: average percentages, round only when resolving rank ties.
    means = runs.groupby(['dataset', 'rate', 'method'])[METRICS].mean()
    by_data = means.groupby(['dataset', 'method']).mean()
    ranking = (100*runs[METRICS]).groupby([runs.dataset,runs.rate,runs.method]).mean()
    each = ranking.groupby(['dataset','method']).mean().round(10).groupby('dataset').rank(method='average', ascending=False)
    table = each.groupby('method').mean().T[METHODS]
    means.to_csv(out/'test_by_condition.csv')
    by_data.to_csv(out/'test_by_dataset.csv')
    each.to_csv(out/'rank_by_dataset.csv')
    table.to_csv(out/'ranks.csv')
    k, n = len(METHODS), len(DATASETS)
    q = studentized_range.ppf(0.95, k, np.inf)/np.sqrt(2)
    cd = q*np.sqrt(k*(k+1)/(6*n))
    (out/'CD.txt').write_text(str(cd), encoding='ascii')
    print(f'Figure 3: {len(runs)} scores -> {len(means)} means -> {len(each)} ranks -> {table.size} plotted values. CD={cd:.9f}')


def sensitivity(out):
    # Match the original grid aggregation's pandas CSV parser; raw decimal strings are preserved.
    runs = pd.read_csv(DATA/'validation_grid.csv')
    check_keys(runs, IDS+['idx'], [DATASETS[:3], (10, 40), range(5), range(432)])
    check_scores(runs)
    require(runs.epoch.between(1, 120).all(), 'Bad checkpoint')
    unique = runs[['idx', *GRID]].drop_duplicates()
    check_keys(unique, list(GRID), list(GRID.values()))
    rows = []
    # Preserve trace order. At one fixed x the other four coordinates and all five splits vary.
    for ds, rate in product(DATASETS[:3], (10, 40)):
        group = runs[(runs.dataset == ds) & (runs.rate == rate)]
        for key in ('h', 'rho', 'lr', 'wd', 'width'):
            grouped = group.groupby(key).f1
            for value, mean in grouped.mean().items():
                rows.append([ds, rate, key, value, mean*100])
    table = pd.DataFrame(rows, columns=['dataset', 'rate', 'param', 'value', 'f1'])
    table.to_csv(out/'sensitivity.csv', index=False)
    print(f'Figure 4: {len(runs)} validation records -> {len(table)} points on 30 traces.')


def efficiency(out):
    t = pd.read_csv(DATA/'operator_time.csv', float_precision='round_trip')
    versions = ['Original', 'Sym']
    check_keys(t, IDS+['h','version','round'],
               [DATASETS, RATES, [0], [0.25, 0.5], versions, range(1, 11)])
    require((t.seconds > 0).all() and (t.rho == 1).all(), 'Invalid timing record')
    metadata = ['trial', 'dataset', 'rate', 'n', 'h', 'seed', 'rho', 'ties', 'touch', 'gradient_gap']
    info = t[metadata].drop_duplicates().sort_values('trial').set_index('trial')
    require(info.index.tolist() == list(range(1,113)), 'Missing or inconsistent inputs')
    require((t.groupby(['trial','round']).order.agg(lambda x: sorted(x)==[1,2])).all(),
            'Each input and round must have both calls')
    require((t.groupby(['trial','version','order']).size() == 5).all(),
            'Expected five calls in each position per input and version')
    require(info.n.nunique() == 8 and (info.groupby('n').size()==14).all(), 'Unexpected sizes')
    # First take the median over calls on exactly the same input. Times on disk are seconds.
    calls = t.groupby(['trial','version']).seconds.median().unstack('version')[versions]*1000
    info = info.join(calls)
    info['ratio'] = info.Sym/info.Original
    # Then aggregate the 14 inputs by size. Ratio is computed separately within each pair.
    timing = info.groupby('n')[versions+['ratio']].median()
    timing.insert(0, 'dataset', info.groupby('n').dataset.first())
    timing.insert(1, 'tied', info.ties.gt(0).groupby(info.n).sum())
    timing.insert(2, 'gradient_changed', info.gradient_gap.gt(1e-10).groupby(info.n).sum())
    for frame, name in [(info,'operator_inputs'), (timing,'operator_summary')]:
        ref = pd.read_csv(DATA/(name+'.csv'),float_precision='round_trip')
        pd.testing.assert_frame_equal(frame.reset_index(),ref,check_dtype=False,rtol=0,atol=1e-12)
    info.to_csv(out/'timing_by_input.csv')
    timing.to_csv(out/'timing.csv')
    by_tie = info.assign(has_ties=info.ties.gt(0),changed=info.gradient_gap.gt(1e-10)).groupby('has_ties')
    by_tie.agg(inputs=('ratio','size'),median_ratio=('ratio','median'),
               changed=('changed','sum')).to_csv(out/'timing_by_ties.csv')
    hist = pd.read_csv(DATA/'gain_runs.csv', float_precision='round_trip')
    check_keys(hist, IDS, [DATASETS, RATES, range(5)])
    epochs = np.arange(1, 121)
    matrix = hist[[f'epoch_{j:03d}' for j in epochs]].to_numpy()
    q1, med, q3 = np.quantile(matrix, [0.25, 0.5, 0.75], axis=0, method='linear')
    pd.DataFrame(dict(epoch=epochs, q1=q1, median=med, q3=q3)).to_csv(out/'gain.csv', index=False)
    print(f'Figure 5: {len(t)} calls -> 112 paired medians -> 8 pairs of bars. {len(hist)} histories -> {len(epochs)} medians and quartiles.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Output directory')
    p.add_argument('--dpi', type=int, default=300, help='PNG resolution')
    p.add_argument('--portable-font', action='store_true', help='Force Matplotlib STIXGeneral')
    args = p.parse_args()
    root = args.out.expanduser().resolve()
    require(root != DATA and DATA not in root.parents, 'Keep the input data directory read-only.')
    require(args.dpi > 0, 'DPI should be positive')
    out = root/'tables'
    out.mkdir(exist_ok=True, parents=True)
    ranks(out)
    sensitivity(out)
    efficiency(out)
    with TemporaryDirectory(dir=root, prefix='.mpl-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        os.environ['MPLBACKEND'] = 'Agg'
        from matplotlib import font_manager as fm, rcdefaults
        from draw import draw_all
        rcdefaults()
        font = 'STIXGeneral'
        if not args.portable_font:
            try:
                fm.findfont('Times New Roman', fallback_to_default=False)
                font = 'Times New Roman'
            except ValueError:
                pass
        print('Font:', font)
        draw_all(root, out, font, args.dpi)
    names = ('problem', 'framework', 'ranks', 'parameter', 'efficiency')
    results = [root/(name+'.'+ext) for name in names for ext in ('pdf', 'png')]
    require(all(path.is_file() and path.stat().st_size for path in results), 'Incomplete output')
    def hashes(files):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    info = dict(font=font, dpi=args.dpi, inputs=hashes(DATA.glob('*.csv')), figures=hashes(results))
    (root/'manifest.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

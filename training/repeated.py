"""Train or load paired models, then evaluate row splits or process noise.

Inputs: project sam.xlsx and training_results/embeddings/qwen3-14b_embeddings.npy.
Existing weights are loaded; otherwise the requested models are fitted.
Noise affects continuous process inputs only; targets and embeddings stay fixed.
The noise summary averages four-target R² over repeated perturbations. The
residual table contains PCE errors from clean inputs and the first 100% draw.
"""
from pathlib import Path
import os
import sys

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
sys.dont_write_bytecode = True

import argparse
import importlib.metadata
import subprocess

HERE = Path(__file__).resolve().parent
DEFAULT_TASK = 'seeds'
VERSIONS = {
    'numpy': '2.5.5', 'pandas': '2.3.3', 'scipy': '1.18.1',
    'joblib': '1.6.0', 'scikit-learn': '1.7.2', 'ngboost': '0.5.7',
    'xgboost': '3.4.1',
}


def check_environment():
    mismatches = []
    for package, expected in VERSIONS.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            mismatches.append(f'{package}=={expected} (installed: {actual})')
    if not mismatches:
        return
    for parent in HERE.parents:
        candidate = parent / '.runtime/opv312/Scripts/python.exe'
        if candidate.is_file() and candidate.resolve() != Path(sys.executable).resolve():
            raise SystemExit(subprocess.run([str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]], check=False).returncode)
    raise SystemExit('Use compatible dependencies:\n' + '\n'.join(mismatches))


check_environment()

from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import joblib
import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

TARGETS = ['PCE（%）', 'VOC（V）', 'JSC(mA·cm⁻²)', 'FF']
PROCESS = [
    'SAM Solution Concentration (mM)', 'Soak Time', 'Spin Coating Time (s)',
    'Spin Coating Speed (rpm)', 'Initial Annealing Temperature for SAM (°C)',
    'Post-washing Annealing Temperature (°C)', '：Initial Annealing Time for SAM (min)',
    'Post-washing Annealing Time (min)', 'UV-Ozone Treatment Time (min)',
]
NOISE_LEVELS = [0., 5., 10., 20., 40., 60., 80., 100.]
CACHE = None


def normalize(value):
    if pd.isna(value):
        return 'not reported'
    value = str(value).strip()
    return 'not reported' if not value or value.lower() in {'nan', 'none'} else value


def load_inputs(data_path, embeddings_path):
    data = pd.read_excel(data_path, engine='openpyxl')
    data.columns = [str(column).replace('\n', ' ').strip() for column in data.columns]
    if data.columns.duplicated().any():
        raise ValueError('Input column names are duplicated.')
    embeddings = np.load(embeddings_path, mmap_mode='r')
    if embeddings.ndim != 2 or len(data) != len(embeddings):
        raise ValueError('The embedding rows must match the workbook rows.')
    excluded = set(TARGETS + ['name', 'SMILES', 'doi', 'row_index', 'split'])
    columns = [column for column in data if column not in excluded]
    numeric = [column for column in columns if column in PROCESS or column.startswith('Bit_')
               or pd.to_numeric(data[column], errors='coerce').notna().mean() >= .75]
    features = data[columns].copy()
    numeric_set = set(numeric)
    for column in columns:
        features[column] = (pd.to_numeric(features[column], errors='coerce') if column in numeric_set
                            else features[column].map(normalize))
    y = data[TARGETS].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(embeddings).all():
        raise ValueError('Targets and embeddings must be finite.')
    return data, features, embeddings, numeric, y


def initialize_worker(data_path, embeddings_path):
    global CACHE
    CACHE = load_inputs(data_path, embeddings_path)


def preprocessor(columns, numeric):
    numeric = [column for column in columns if column in set(numeric)]
    categorical = [column for column in columns if column not in set(numeric)]
    return ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scaler', StandardScaler())]), numeric),
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                                  ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical),
    ], sparse_threshold=0., verbose_feature_names_out=False)


def enhanced_inputs(features, embeddings, pca):
    reduced = pca.transform(embeddings)
    llm = pd.DataFrame(reduced, columns=[f'llm_pca_{i:04d}' for i in range(reduced.shape[1])], index=features.index)
    return pd.concat([features, llm], axis=1)


def train_pair(seed):
    started = time.monotonic()
    np.random.seed(seed)
    data, features, embeddings, numeric, y = CACHE
    train, test = train_test_split(np.arange(len(data)), test_size=.1, random_state=seed)
    pca = PCA(n_components=min(32, len(train), embeddings.shape[1]), svd_solver='randomized',
              iterated_power=7, random_state=seed).fit(embeddings[train])
    # Fix precision and layout before fitting models so saved inference is stable.
    for name in ('components_', 'mean_', 'explained_variance_', 'explained_variance_ratio_', 'singular_values_'):
        setattr(pca, name, np.ascontiguousarray(getattr(pca, name), dtype=np.float64))
    enhanced = enhanced_inputs(features, embeddings, pca)
    baseline = Pipeline([
        ('preprocessor', preprocessor(list(features), numeric)),
        ('model', XGBRegressor(n_estimators=100, max_depth=3, learning_rate=.03,
                               subsample=.7, colsample_bytree=.7, reg_alpha=1., reg_lambda=2.,
                               objective='reg:squarederror', tree_method='hist', random_state=seed, n_jobs=1)),
    ])
    enhanced_numeric = numeric + [column for column in enhanced if column.startswith('llm_pca_')]
    enhanced_model = Pipeline([
        ('preprocessor', preprocessor(list(enhanced), enhanced_numeric)),
        ('variance', VarianceThreshold(0.)),
        ('model', MultiOutputRegressor(NGBRegressor(
            Base=DecisionTreeRegressor(max_depth=3, random_state=seed),
            n_estimators=400, learning_rate=.09677465300596834,
            random_state=seed, verbose=False,
        ), n_jobs=1)),
    ])
    scales = {column: float(features.iloc[train][column].std(ddof=0))
              for column in PROCESS if column in numeric and np.isfinite(features.iloc[train][column].std(ddof=0))}
    baseline.fit(features.iloc[train], y[train])
    enhanced_model.fit(enhanced.iloc[train], y[train])
    pair = {'pca': pca, 'baseline': baseline, 'enhanced': enhanced_model, 'process_scale': scales}
    print(f'Fitted seed {seed}: {len(train)}/{len(test)} rows, {time.monotonic() - started:.1f}s', flush=True)
    return seed, pair


def save_weights(bundle, path):
    # Share identical feature-index arrays to keep multi-seed files compact.
    for pair in bundle['models'].values():
        for estimator in pair['enhanced']['model'].estimators_:
            estimator.__dict__.pop('evals_result', None)
            if estimator.col_idxs:
                first = estimator.col_idxs[0]
                if all(np.array_equal(columns, first) for columns in estimator.col_idxs):
                    estimator.col_idxs = [first] * len(estimator.col_idxs)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    joblib.dump(bundle, temporary, compress=3)
    os.replace(temporary, path)


def write_csv(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    table.to_csv(temporary, index=False, encoding='utf-8-sig')
    os.replace(temporary, path)


def predictions(pair, features, enhanced):
    baseline = np.maximum(pair['baseline'].predict(features), 0.)
    llm = np.maximum(pair['enhanced'].predict(enhanced), 0.)
    return baseline, llm


def evaluate_splits(bundle, inputs, seeds, output):
    data, features, embeddings, numeric, y = inputs
    records = []
    for seed in seeds:
        _, test = train_test_split(np.arange(len(data)), test_size=.1, random_state=seed)
        pair = bundle['models'][seed]
        enhanced = enhanced_inputs(features, embeddings, pair['pca'])
        base, llm = predictions(pair, features.iloc[test], enhanced.iloc[test])
        base_r2 = r2_score(y[test], base, multioutput='raw_values')
        llm_r2 = r2_score(y[test], llm, multioutput='raw_values')
        records.append({'seed': seed, 'qwen_ngboost_pce_r2': float(llm_r2[0]),
                        'qwen_ngboost_mean_r2': float(llm_r2.mean()),
                        'baseline_xgb_pce_r2': float(base_r2[0]), 'baseline_xgb_mean_r2': float(base_r2.mean())})
    result = pd.DataFrame(records)
    write_csv(result, output / 'repeated_splits_r2_comparison.csv')
    print(result.to_string(index=False), flush=True)
    return result


def evaluate_noise(bundle, inputs, seed, repeats, output):
    data, features, embeddings, numeric, y = inputs
    _, test = train_test_split(np.arange(len(data)), test_size=.1, random_state=seed)
    pair = bundle['models'][seed]
    base_clean = features.iloc[test].copy()
    llm_clean = enhanced_inputs(features, embeddings, pair['pca']).iloc[test].copy()
    clean_base, clean_llm = predictions(pair, base_clean, llm_clean)
    clean_scores = (float(r2_score(y[test], clean_base)), float(r2_score(y[test], clean_llm)))
    records = []
    example = None
    for level in NOISE_LEVELS:
        scores = []
        for trial in range(repeats if level else 1):
            if not level:
                scores.append(clean_scores)
                continue
            generator = np.random.default_rng(np.random.SeedSequence([seed, trial, 104729]))
            noisy_base = base_clean.copy()
            noisy_llm = llm_clean.copy()
            for column, scale in pair['process_scale'].items():
                delta = generator.normal(0., scale * level / 100., size=len(test))
                values = np.maximum(base_clean[column].to_numpy(dtype=float) + delta, 0.)
                noisy_base[column] = values
                noisy_llm[column] = values
            base, llm = predictions(pair, noisy_base, noisy_llm)
            scores.append((float(r2_score(y[test], base)), float(r2_score(y[test], llm))))
            if level == 100. and trial == 0:
                example = (base, llm)
        scores = np.asarray(scores)
        std = scores.std(axis=0, ddof=1) if len(scores) > 1 else np.zeros(2)
        records.append({'Noise_Percent': level, 'Baseline_R2_mean': float(scores[:, 0].mean()),
                        'Baseline_R2_std': float(std[0]), 'LLM_Enhanced_R2_mean': float(scores[:, 1].mean()),
                        'LLM_Enhanced_R2_std': float(std[1])})
        print(f'Noise {level:g}%: baseline={scores[:, 0].mean():.6f}, enhanced={scores[:, 1].mean():.6f}', flush=True)
    result = pd.DataFrame(records)
    residuals = pd.DataFrame({
        'XGBoost_Clean_AbsResidual': np.abs(y[test, 0] - clean_base[:, 0]),
        'XGBoost_100Noise_AbsResidual': np.abs(y[test, 0] - example[0][:, 0]),
        'LLM_Enhanced_Clean_AbsResidual': np.abs(y[test, 0] - clean_llm[:, 0]),
        'LLM_Enhanced_100Noise_AbsResidual': np.abs(y[test, 0] - example[1][:, 0]),
    })
    write_csv(result, output / 'robust-r2.csv')
    write_csv(residuals, output / 'robust-residuals_density.csv')
    return result, residuals


def parse_seeds(text):
    if ':' in text:
        start, end = map(int, text.split(':'))
        return list(range(start, end + 1))
    return sorted(set(int(value) for value in text.split(',')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('noise', 'seeds'), default=DEFAULT_TASK)
    parser.add_argument('--data', type=Path, default=HERE.parent / 'sam.xlsx')
    parser.add_argument('--embeddings', type=Path, default=HERE.parent / 'training_results/embeddings/qwen3-14b_embeddings.npy')
    parser.add_argument('--weights', type=Path, default=HERE.parent / 'training_results/models/repeated.joblib')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seeds', default='1:50')
    parser.add_argument('--noise-repeats', type=int, default=30)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or args.noise_repeats < 2:
        raise ValueError('workers must be positive and noise-repeats must be at least 2.')
    requested = [args.seed] if args.task == 'noise' else parse_seeds(args.seeds)
    bundle = joblib.load(args.weights) if args.weights.is_file() else None
    inputs = load_inputs(args.data, args.embeddings)
    _, features, _, numeric, _ = inputs
    if bundle is not None:
        if bundle['feature_columns'] != list(features) or bundle['targets'] != TARGETS:
            raise ValueError('The weight schema and input columns differ.')
    else:
        bundle = {'feature_columns': list(features), 'numeric_columns': numeric, 'targets': TARGETS,
                  'models': {}}
    missing = [seed for seed in requested if seed not in bundle['models']]
    if missing:
        if args.workers == 1 or len(missing) == 1:
            initialize_worker(args.data, args.embeddings)
            for seed in missing:
                key, pair = train_pair(seed)
                bundle['models'][key] = pair
                save_weights(bundle, args.weights)
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(missing)), initializer=initialize_worker,
                                     initargs=(args.data, args.embeddings)) as executor:
                futures = {executor.submit(train_pair, seed): seed for seed in missing}
                for completed in as_completed(futures):
                    key, pair = completed.result()
                    bundle['models'][key] = pair
                    print(f'Models ready: {len(bundle["models"])}/{len(requested)}', flush=True)
                    if len(bundle['models']) % 10 == 0:
                        save_weights(bundle, args.weights)
            if len(bundle['models']) % 10:
                save_weights(bundle, args.weights)
        bundle = joblib.load(args.weights)
    output = args.output_dir or (HERE.parent / 'training_results/data/robustness_raw_data' if args.task == 'noise' else HERE.parent / 'training_results/data')
    if args.task == 'noise':
        evaluate_noise(bundle, inputs, args.seed, args.noise_repeats, output)
    else:
        evaluate_splits(bundle, inputs, requested, output)


if __name__ == '__main__':
    main()

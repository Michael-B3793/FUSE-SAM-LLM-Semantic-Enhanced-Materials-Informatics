"""加载已有权重，严格分组后评估训练集和测试集，保存预测和指标。

默认加载项目 training_results/models/group.joblib 和 training_results/data/group.csv。
数据需要包含权重要求的输入列，32维PCA特征已包含在配套数据中。
运行：python training/group.py；可用 --weight、--data 和 --output-dir 指定路径。
"""
import os
import sys
import subprocess
import importlib.metadata
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
VERSIONS = {
    "numpy": "2.5.5", "pandas": "2.3.3", "scipy": "1.18.1",
    "joblib": "1.6.0", "scikit-learn": "1.7.2", "ngboost": "0.5.7",
    "rdkit": "2026.9.3",
}


def check_environment():
    differences = []
    for package, expected in VERSIONS.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            differences.append(f"{package}: {actual}, required {expected}")
    if not differences:
        return
    for parent in HERE.parents:
        candidate = parent / ".runtime/opv312/Scripts/python.exe"
        if candidate.is_file() and candidate.resolve() != Path(sys.executable).resolve():
            completed = subprocess.run([str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]], check=False)
            raise SystemExit(completed.returncode)
    raise SystemExit("Please use the compatible Python environment:\n" + "\n".join(differences))


check_environment()

import argparse
import re
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def normalize(value):
    if pd.isna(value):
        return "not reported"
    value = str(value).strip()
    return "not reported" if not value or value.lower() in {"nan", "none"} else re.sub(r"\s+", " ", value)


def canonical_smiles(value):
    molecule = Chem.MolFromSmiles(str(value))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {value}")
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def strict_molecular_split(data, test_fraction, seed):
    """合并同名或同结构记录；只用身份和记录数确定分组，不使用真值。"""
    name_column = "sam_name" if "sam_name" in data else "name"
    names = data[name_column].map(normalize).str.casefold().to_numpy()
    structures = data.SMILES.map(canonical_smiles).to_numpy()
    parents = {}

    def find(value):
        parents.setdefault(value, value)
        if parents[value] != value:
            parents[value] = find(parents[value])
        return parents[value]

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parents[right] = left

    for name, structure in zip(names, structures):
        union("name:" + name, "structure:" + structure)
    roots = np.array([find("structure:" + structure) for structure in structures])
    labels = {root: min(names[roots == root]) for root in set(roots)}
    identities = np.array([labels[root] for root in roots])
    keys = np.array(sorted(set(identities)))
    sizes = {key: (len(set(structures[identities == key])), int((identities == key).sum())) for key in keys}
    goal = (int(np.ceil(len(keys) * test_fraction)),
            int(np.ceil(len(set(structures)) * test_fraction)),
            int(np.ceil(len(data) * test_fraction)))
    # 固定随机优先级，选择完整分组，兼顾分子数和记录数约9:1。
    states = {(0, 0, 0): ()}
    for key in np.random.RandomState(seed).permutation(keys):
        molecular_count, row_count = sizes[key]
        for (number, molecules, rows), selected in list(states.items()):
            destination = (number + 1, molecules + molecular_count, rows + row_count)
            if all(value <= limit for value, limit in zip(destination, goal)):
                states.setdefault(destination, selected + (key,))
        if goal in states:
            break
    if goal not in states:
        raise ValueError("Cannot satisfy the requested ratio without separating linked molecular records.")
    selected = set(states[goal])
    mask = np.array([identity in selected for identity in identities])
    train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    if set(names[train]) & set(names[test]) or set(structures[train]) & set(structures[test]):
        raise ValueError("Molecular names or structures cross the train/test boundary.")
    return train, test, structures


def model_inputs(bundle, data):
    columns = bundle["feature_columns"]
    forbidden = set(bundle["targets"]) | {"name", "sam_name", "SMILES", "split", "row_index"}
    if forbidden.intersection(columns) or any("_Pred_" in column or column.endswith("_True") for column in columns):
        raise ValueError("Model input schema contains an output or identity column.")
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    features = data[columns].copy()
    numeric = set(bundle["numeric_columns"])
    for column in columns:
        features[column] = (pd.to_numeric(features[column], errors="coerce")
                            if column in numeric else features[column].map(normalize))
    return features


def predict_part(bundle, data, features, indices, split):
    pipeline = bundle["pipeline"]
    selected = features.iloc[indices]
    raw = pipeline.predict(selected)
    mean = np.clip(raw, 0.0, None)
    matrix = pipeline["preprocessor"].transform(selected)
    sigma = np.column_stack([estimator.pred_dist(matrix).scale for estimator in pipeline["model"].estimators_])
    identity_columns = [column for column in ("row_index", "sam_name", "name", "SMILES") if column in data]
    output = data.iloc[indices][identity_columns].copy()
    if "row_index" not in output:
        output.insert(0, "row_index", indices)
    output["split"] = split
    for j, target in enumerate(bundle["targets"]):
        source_column = f"{target}_True" if f"{target}_True" in data else target
        output[f"{target}_True"] = pd.to_numeric(data.iloc[indices][source_column], errors="raise").to_numpy()
        output[f"{target}_Pred_Mu"] = mean[:, j]
        output[f"{target}_Pred_Sigma"] = sigma[:, j]
    return output.reset_index(drop=True)


def calculate_metrics(table, targets, split, n_molecules):
    records = []
    for target in targets:
        truth = table[f"{target}_True"].to_numpy()
        mean = table[f"{target}_Pred_Mu"].to_numpy()
        records.append({"split": split, "target": target, "n_samples": len(table), "n_molecules": n_molecules,
                        "r2": float(r2_score(truth, mean)), "mae": float(mean_absolute_error(truth, mean)),
                        "rmse": float(mean_squared_error(truth, mean) ** .5)})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=Path, default=HERE.parent / "training_results/models/group.joblib")
    parser.add_argument("--data", type=Path, default=HERE.parent / "training_results/data/group.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "结果")
    parser.add_argument("--test-size", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("test-size must lie between zero and one.")

    # 先加载已训练权重，再读取输入并进行固定分组评估。
    bundle = joblib.load(args.weight)
    required = {"pipeline", "feature_columns", "numeric_columns", "targets"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Weight file lacks the fitted pipeline or feature schema.")
    data = pd.read_csv(args.data, float_precision="round_trip")
    train, test, structures = strict_molecular_split(data, args.test_size, args.seed)
    features = model_inputs(bundle, data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for split, indices, csv_name in [
        ("train", train, "训练集预测.csv"),
        ("test", test, "测试集预测.csv"),
    ]:
        table = predict_part(bundle, data, features, indices, split)
        table.to_csv(args.output_dir / csv_name, index=False, encoding="utf-8-sig")
        count = len(set(structures[indices]))
        records.extend(calculate_metrics(table, bundle["targets"], split, count))
    metrics = pd.DataFrame(records)
    metrics.to_csv(args.output_dir / "指标.csv", index=False, encoding="utf-8-sig")
    print(f"Train/test: {len(train)}/{len(test)} records; {len(set(structures[train]))}/{len(set(structures[test]))} structures.")
    print("Name overlap: 0; structure overlap: 0.")
    print(metrics[["split", "target", "r2", "mae", "rmse"]].to_string(index=False))
    print(f"Saved results: {args.output_dir}")


if __name__ == "__main__":
    main()

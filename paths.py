from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

# Check for preferred dataset location: Dataset/ vs all_data/ vs root
if (ROOT_DIR / "Dataset").exists():
    DATASET_DIR = ROOT_DIR / "Dataset"
elif (ROOT_DIR / "all_data").exists():
    DATASET_DIR = ROOT_DIR / "all_data"
else:
    DATASET_DIR = ROOT_DIR

MISSING_DATASET_DIR = ROOT_DIR / "Dataset_missing"
MODELS_DIR = ROOT_DIR / "models"

ANALYSIS_DIR = ROOT_DIR / "analysis"

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_ANALYSIS_DIR = RESULTS_DIR / "analysis"
RESULTS_BENCHMARKS_DIR = RESULTS_DIR / "benchmarks"
RESULTS_EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_LOGS_DIR = RESULTS_DIR / "logs"
RESULTS_REPORTS_DIR = RESULTS_DIR / "reports"
RESULTS_SEED_RUNS_DIR = RESULTS_DIR / "seed_runs"

DOCS_DIR = ROOT_DIR / "docs"
DOCS_ASSETS_DIR = DOCS_DIR / "assets"
DOCS_NOTEBOOKS_DIR = DOCS_DIR / "notebooks"


def ensure_dir(path: Path | str) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_dataset_paths(data_name: str | Path, root_path: str | Path | None = None) -> tuple[Path, Path, Path]:
    """
    Resolves (dataset_dir, data_path, adj_path) for a given dataset name.
    Supports:
      - Dataset/<data_name>
      - <data_name> (directly at project root or current working directory)
      - all_data/<data_name>
      - Dataset_missing/<data_name>
      - Custom root_path containing <data_name> or pointing directly to <data_name>
      
    Returns:
      (dataset_dir, data_path, adj_path)
        - dataset_dir: Base directory for the dataset (e.g. /path/to/dhaka or /path/to/Dataset/dhaka)
        - data_path: Directory containing train.npz, val.npz, test.npz (e.g. dataset_dir/processed or dataset_dir)
        - adj_path: Path to adj_mx.pkl
    """
    raw_name = str(data_name).strip()
    candidates = []
    
    # If root_path is provided
    if root_path is not None and str(root_path).strip():
        rpath = Path(root_path)
        candidates.append(rpath / raw_name)
        candidates.append(rpath)
        if not rpath.is_absolute():
            candidates.append(ROOT_DIR / rpath / raw_name)
            candidates.append(ROOT_DIR / rpath)

    # If raw_name is already a path (e.g., 'Dataset/dhaka' or 'dhaka')
    p_name = Path(raw_name)
    candidates.append(p_name)
    if not p_name.is_absolute():
        candidates.append(ROOT_DIR / p_name)
    
    # Standard locations relative to ROOT_DIR and current directory
    data_basename = p_name.name
    candidates.extend([
        ROOT_DIR / "Dataset" / data_basename,
        Path("Dataset") / data_basename,
        ROOT_DIR / data_basename,
        Path(data_basename),
        ROOT_DIR / "all_data" / data_basename,
        Path("all_data") / data_basename,
        ROOT_DIR / "Dataset_missing" / data_basename,
        Path("Dataset_missing") / data_basename,
    ])
    
    dataset_dir = None
    data_path = None
    
    # Priority 1: Check candidates for actual train.npz existence
    for cand in candidates:
        try:
            cand_res = cand.resolve()
        except Exception:
            continue
            
        if not cand_res.exists():
            continue
            
        if (cand_res / "processed" / "train.npz").is_file():
            dataset_dir = cand_res
            data_path = cand_res / "processed"
            break
        elif (cand_res / "train.npz").is_file():
            dataset_dir = cand_res
            data_path = cand_res
            break
        elif (cand_res / data_basename / "processed" / "train.npz").is_file():
            dataset_dir = cand_res / data_basename
            data_path = cand_res / data_basename / "processed"
            break
        elif (cand_res / data_basename / "train.npz").is_file():
            dataset_dir = cand_res / data_basename
            data_path = cand_res / data_basename
            break

    # Priority 2: Recursive search if not found directly
    if data_path is None:
        for cand in candidates:
            try:
                cand_res = cand.resolve()
            except Exception:
                continue
            if cand_res.exists() and cand_res.is_dir():
                found_train = list(cand_res.rglob("train.npz"))
                if found_train:
                    data_path = found_train[0].parent
                    dataset_dir = data_path.parent if data_path.name == "processed" else data_path
                    break

    # Fallback to standard layout
    if dataset_dir is None:
        dataset_dir = (ROOT_DIR / "Dataset" / data_basename).resolve()
    if data_path is None:
        if (dataset_dir / "processed").is_dir():
            data_path = dataset_dir / "processed"
        elif (dataset_dir / "train.npz").is_file():
            data_path = dataset_dir
        else:
            data_path = dataset_dir / "processed"
        
    # Determine adj_path
    adj_candidates = [
        dataset_dir / "adj_mx.pkl",
        data_path / "adj_mx.pkl",
        dataset_dir.parent / "adj_mx.pkl",
        dataset_dir / f"{data_basename}_adj_mx.pkl",
        data_path / f"{data_basename}_adj_mx.pkl",
    ]
    adj_path = None
    for cand in adj_candidates:
        if cand.is_file():
            adj_path = cand
            break
            
    if adj_path is None and dataset_dir.exists():
        found_adj = list(dataset_dir.rglob("*adj*.pkl"))
        if found_adj:
            adj_path = found_adj[0]
            
    if adj_path is None:
        adj_path = dataset_dir / "adj_mx.pkl"
        
    return dataset_dir, data_path, adj_path

#!/usr/bin/env python3.14
"""EEG revision analysis. Linux and Python 3.14.

Installation:
    python3.14 -m venv .venv
    .venv/bin/python revizyon_tek_dosya.py --requirements | .venv/bin/python -m pip install -r /dev/stdin

Run:
    .venv/bin/python revizyon_tek_dosya.py plan --data /veri/ds004504
    .venv/bin/python revizyon_tek_dosya.py run --data /veri/ds004504
    .venv/bin/python revizyon_tek_dosya.py status --data /veri/ds004504

The data path must contain participants.tsv and derivatives/sub-*/eeg/.
The number of CPU workers is determined from the available processors and RAM.
An upper limit can be set with the EEG_WORKERS variable. --profile check runs a
small test using real EEG data. After an interruption, rerunning the same run
command resumes from completed steps.
In segment-level reports, metrics are averaged with equal weight across outer folds.
For sensitivity, precision, and F1, the first group in each diagnostic pair is positive.
"""
from pathlib import Path
import os
import sys

REQUIREMENTS = """antropy==0.2.3
certifi==2026.11.20
charset-normalizer==3.5.3
cloudpickle==3.1.3
contourpy==1.4.0
cuda-pathfinder==1.9.1
cupy-cuda13x==14.2.0
cycler==0.12.1
decorator==5.3.2
fonttools==4.68.0
idna==3.20
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
lazy-loader==0.6
llvmlite==0.50.0
MarkupSafe==3.0.4
matplotlib==3.11.2
mne==1.13.2
narwhals==2.29.0
neurokit2==0.3.0
numba==0.68.1
nvidia-nccl-cu13==2.32.6
numpy==2.5.5
packaging==26.3
pandas==3.1.1
pillow==13.0.0
platformdirs==4.14.8
pooch==1.9.0
pyparsing==3.3.3
python-dateutil==4.0.0
PyWavelets==1.10.0
requests==2.34.2
scikit-learn==1.9.1
scipy==1.18.1
setuptools==81.0.0
threadpoolctl==3.8.0
tqdm==4.70.1
tzdata==2026.6
urllib3==2.8.0
xgboost==3.4.1"""

if __name__ == "__main__" and sys.argv[1:] == ["--requirements"]:
    print(REQUIREMENTS)
    raise SystemExit(0)

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / "Projeler/bci/bci_project"
for key, folder in (
    ("XDG_CACHE_HOME", "xdg"), ("MPLCONFIGDIR", "mpl"), ("NUMBA_CACHE_DIR", "numba"),
    ("CUPY_CACHE_DIR", "cupy"), ("_MNE_FAKE_HOME_DIR", "mne"),
):
    path = ROOT / ".cache_rev_tek" / folder
    path.mkdir(exist_ok=True, parents=True)
    os.environ[key] = str(path)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from contextlib import contextmanager
from tempfile import TemporaryDirectory, NamedTemporaryFile
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, roc_auc_score
import logging
import time
import antropy as ant
import mne
import neurokit2 as nk
from scipy import signal as sp_signal
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from copy import copy
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import zipfile
import shutil
import threading
from datetime import datetime, timezone
import joblib
from itertools import combinations
from scipy.stats import beta, binomtest
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import argparse
import fcntl
import signal
import importlib.metadata
import warnings

DEFAULT_CONFIG_JSON = r'''{
  "dataset": "ds004504",
  "eeg_selection_metric": "mean_inner_segment_accuracy",
  "pairs": [
    "AC",
    "AF",
    "CF"
  ],
  "holdout_seeds": [
    42,
    123,
    7
  ],
  "split_seed": 42,
  "outer_folds": 10,
  "inner_folds": 5,
  "sampling_hz": 500,
  "channels": [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "Fz",
    "Cz",
    "Pz"
  ],
  "epoch_seconds": 5,
  "bands": {
    "alpha": [
      8,
      13
    ],
    "beta": [
      13,
      30
    ],
    "theta": [
      4,
      8
    ],
    "delta": [
      0.5,
      4
    ],
    "gamma": [
      30,
      45
    ],
    "broad": [
      1,
      40
    ]
  },
  "k": 4,
  "peak_cap": 20000,
  "restarts": 50,
  "max_iter": 5000,
  "bootstrap_draws": 2000,
  "subjects_per_class": null,
  "epochs_per_subject": null,
  "feature_selection": {
    "k_points": 50,
    "reference_params": {
      "rf": {
        "n_estimators": 100
      },
      "svm": {
        "C": 1
      },
      "xgb": {
        "max_depth": 4
      },
      "lr": {
        "C": 1
      }
    }
  },
  "model_grid": {
    "rf": {
      "n_estimators": [
        100,
        200,
        300,
        500
      ]
    },
    "svm": {
      "C": [
        0.1,
        1,
        10
      ]
    },
    "xgb": {
      "max_depth": [
        2,
        4,
        6
      ]
    },
    "lr": {
      "C": [
        0.1,
        1,
        10
      ]
    }
  }
}'''

MARCH_HOLDOUTS_JSON = r'''{
  "source": "3_leakage_free_pipeline_20260314_135858.log",
  "sha256": "ae97a1f718e8e57641aa9d0b46b82e1121179b8f06e74aa9965f5f977baa297d",
  "members": {
    "AC-42": [
      "sub-029",
      "sub-055",
      "sub-015",
      "sub-051",
      "sub-008",
      "sub-048"
    ],
    "AC-123": [
      "sub-057",
      "sub-003",
      "sub-018",
      "sub-065",
      "sub-029",
      "sub-043"
    ],
    "AC-7": [
      "sub-005",
      "sub-004",
      "sub-051",
      "sub-061",
      "sub-026",
      "sub-046"
    ],
    "AF-42": [
      "sub-084",
      "sub-029",
      "sub-008",
      "sub-080",
      "sub-015",
      "sub-021"
    ],
    "AF-123": [
      "sub-072",
      "sub-029",
      "sub-086",
      "sub-018",
      "sub-020",
      "sub-003"
    ],
    "AF-7": [
      "sub-026",
      "sub-075",
      "sub-004",
      "sub-020",
      "sub-080",
      "sub-005"
    ],
    "CF-42": [
      "sub-056",
      "sub-081",
      "sub-075",
      "sub-080",
      "sub-051",
      "sub-043"
    ],
    "CF-123": [
      "sub-081",
      "sub-064",
      "sub-050",
      "sub-082",
      "sub-039",
      "sub-073"
    ],
    "CF-7": [
      "sub-066",
      "sub-041",
      "sub-075",
      "sub-068",
      "sub-052",
      "sub-062"
    ]
  }
}'''

# Experimental protocol and data splits

def sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

HISTORICAL_CRITERIA={
    "holdout_best_outer":"accuracy",
    "holdout_best_gev":"train_gev",
    "holdout_best_composite":"accuracy_times_gev",
}
HOLDOUT_METHODS={
    "holdout":"inner_mean",
    "holdout_best_outer":"best_outer",
    "holdout_best_gev":"best_gev",
    "holdout_best_composite":"best_composite",
}

def write_json(path, value):
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        try:
            json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False,
                      default=lambda x: x.item() if isinstance(x,np.generic) else str(x))
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name,path)
    sync_directory(path.parent)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

@contextmanager
def build_dir(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent,prefix=".part-") as tmp:
        folder=Path(tmp)/"payload"
        folder.mkdir()
        yield folder
        for f in folder.iterdir():
            if f.is_file():
                with f.open("rb") as stream:
                    os.fsync(stream.fileno())
        sync_directory(folder)
        folder.rename(path)
        sync_directory(path.parent)

def configuration(check):
    cfg=json.loads(DEFAULT_CONFIG_JSON)
    if cfg["eeg_selection_metric"]!="mean_inner_segment_accuracy":
        raise ValueError("Unsupported EEG selection metric")
    cfg["historical"]=json.loads(MARCH_HOLDOUTS_JSON)
    if check:
        cfg.update(pairs=["AF"],holdout_seeds=[42],outer_folds=2,inner_folds=2,
                   restarts=1,max_iter=100,peak_cap=512,
                   feature_selection={"k_points":3,"reference_params":{"rf":{"n_estimators":4},
                                      "svm":{"C":1.},"xgb":{"max_depth":2},"lr":{"C":1.}}},
                   model_grid={"rf":{"n_estimators":[4,6]},"svm":{"C":[.1,1.]},
                               "xgb":{"max_depth":[2,3]},"lr":{"C":[.1,1.]}},
                   bootstrap_draws=100,subjects_per_class=9,epochs_per_subject=3)
    if len(set(cfg["channels"]))!=len(cfg["channels"]):
        raise ValueError("Duplicate EEG channel")
    required={"rf":"n_estimators","svm":"C","xgb":"max_depth","lr":"C"}
    if set(cfg["model_grid"])!=required.keys() or any(
        set(cfg["model_grid"][m])!={p} or not cfg["model_grid"][m][p] for m,p in required.items()
    ):
        raise ValueError("Exactly one supported parameter is required for each classifier")
    fs=cfg["feature_selection"]
    references=fs["reference_params"]
    if type(fs["k_points"]) is not int or fs["k_points"]<1 or references.keys()!=required.keys() or any(
        set(references[model])!={parameter}
        or references[model][parameter] not in cfg["model_grid"][model][parameter]
        for model,parameter in required.items()
    ):
        raise ValueError("Invalid feature count search settings")
    if cfg["k"]!=4 or cfg["bands"]["broad"]!=[1,40]:
        raise ValueError("The revision fixes K=4 and broadband at 1–40 Hz")
    return cfg

def subjects(data,cfg):
    df=pd.read_csv(data/"participants.tsv",sep="\t",usecols=["participant_id","Group"]).set_index("participant_id").sort_index()
    if not df.index.is_unique:
        raise ValueError("Duplicate participant identifiers")
    if not df.index.str.fullmatch(r"sub-[A-Za-z0-9]+").all():
        raise ValueError("Unexpected participant identifier")
    if cfg["subjects_per_class"]:
        keep={s for p in cfg["pairs"] for seed in cfg["holdout_seeds"] for s in cfg["historical"]["members"][f"{p}-{seed}"]}
        for g,part in df[df.Group.isin(set("".join(cfg["pairs"])))].groupby("Group"):
            rest=part.loc[~part.index.isin(keep)]
            n=cfg["subjects_per_class"]-(len(part)-len(rest))
            keep.update(rest.sample(n=n,random_state=42).index)
        df=df.loc[sorted(keep)]
    return df

def epoch_counts(data,df,cfg):
    """Count windows from recording headers, before learning any EEG features."""
    width=round(cfg["sampling_hz"]*cfg["epoch_seconds"])
    counts={}
    for sid in df.index:
        path=data/"derivatives"/sid/"eeg"/f"{sid}_task-eyesclosed_eeg.set"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",message="The data contains 'boundary' events",category=RuntimeWarning)
            raw=mne.io.read_raw_eeglab(path,preload=False,verbose=False)
        count=raw.n_times//width
        if raw.info["sfreq"]!=cfg["sampling_hz"] or not count:
            raise ValueError(f"{sid}: unexpected sample rate or no full epochs")
        counts[sid]=min(count,cfg["epochs_per_subject"] or count)
    return counts

def partition(ids,y,n,seed,counts=None):
    """Split participants directly or group epoch indices by participant."""
    ids=np.asarray(ids)
    if len(set(ids))!=len(ids) or np.bincount(y,minlength=2).min()<n:
        raise ValueError("Insufficient unique participants per class")
    if counts is None:
        splits=StratifiedKFold(n,shuffle=True,random_state=seed).split(ids,y)
    else:
        rows=np.repeat(np.arange(len(ids)),[counts[s] for s in ids])
        epoch_splits=StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(rows,y[rows],ids[rows])
        splits=((np.unique(rows[tr]),np.unique(rows[va])) for tr,va in epoch_splits)
    parts=[]
    for tr,va in splits:
        if set(ids[tr]) & set(ids[va]) or len(set(y[tr]))!=2 or len(set(y[va]))!=2:
            raise ValueError("Invalid participant split")
        parts.append((ids[tr].tolist(),ids[va].tolist()))
    if sorted(s for _,va in parts for s in va)!=sorted(ids):
        raise ValueError("Incomplete OOF allocation")
    return parts

def plan(df,cfg,pair,seed,counts):
    ids=np.concatenate([df.index[df.Group==group].to_numpy() for group in pair])
    labels=(df.loc[ids,"Group"]==pair[1]).to_numpy(int)
    hold=cfg["historical"]["members"][f"{pair}-{seed}"]
    expected={"AC":{"A":3,"C":3},"AF":{"A":4,"F":2},"CF":{"C":3,"F":3}}
    if len(set(hold))!=6 or df.loc[hold,"Group"].value_counts().to_dict()!=expected[pair]:
        raise ValueError(f"Historical holdout mismatch for {pair}/{seed}")
    if cfg["subjects_per_class"]:
        dev=[sid for sid in ids if sid not in hold]
    else:
        development,held_out=train_test_split(ids,test_size=len(hold),stratify=labels,random_state=seed)
        if set(held_out)!=set(hold):
            raise ValueError(f"Cannot reproduce the March holdout split for {pair}/{seed}")
        dev=development.tolist()
    def split(ids,n,group_counts=None):
        return partition(ids,(df.loc[ids,"Group"]==pair[1]).to_numpy(int),n,cfg["split_seed"],group_counts)
    tasks={}
    for i,(tr,te) in enumerate(split(dev,cfg["outer_folds"])):
        tasks[f"outer-{i+1:02}"]={"train":tr,"test":te,"inner":split(tr,cfg["inner_folds"],counts)}
    tasks["holdout"]={"train":dev,"test":hold,"inner":split(dev,cfg["inner_folds"],counts)}
    for stage in HISTORICAL_CRITERIA:
        tasks[stage]={"train":dev,"test":hold,"inner":[]}
    return tasks

def variants(cfg):
    primary={"name":"narrow","bands":[b for b in cfg["bands"] if b!="broad"],"k":cfg["k"],
             "reference":"native"}
    return [primary,dict(primary,name="broad",bands=["broad"]),
            dict(primary,name="combined",bands=[*primary["bands"],"broad"])]

def evaluation_role(stage):
    return "oof" if stage.startswith("outer-") else stage

def feature_modes(variant):
    return ("micro","classic","mixed") if variant=="narrow" else ("micro",)

def best_outer_source(run,pair,seed,variant,fold_count,stage):
    """Carry the winning outer fold's settings to the historical holdout fit."""
    criterion=HISTORICAL_CRITERIA[stage]
    home=run/"units"/f"{pair}-{seed}"
    mode="mixed" if variant=="narrow" else "micro"
    ranking=[]
    for i in range(1,fold_count+1):
        stage=f"outer-{i:02}"
        folder=home/stage/variant
        manifest=json.loads((folder/"complete.json").read_text())
        for name in ("epochs.csv.gz","maps_and_splits.json","models.json"):
            if digest(folder/name)!=manifest[name]:
                raise ValueError(f"Invalid source fold artifact: {folder/name}")
        epochs=pd.read_csv(folder/"epochs.csv.gz",usecols=["mode","model","truth","prediction"])
        selected=epochs[(epochs["mode"]==mode)&(epochs.model=="rf")]
        if selected.empty:
            raise ValueError(f"Missing reference predictions for {stage}/{variant}")
        correct=int((selected.truth==selected.prediction).sum())
        accuracy=round(correct/len(selected),4)
        refit=json.loads((folder/"maps_and_splits.json").read_text())[-1]
        by_band={}
        for band,token in refit["maps"].items():
            path=run/"maps"/token
            meta=json.loads((path/"fit.json").read_text())
            if meta["band"]!=band or meta["train_ids"]!=refit["train"]:
                raise ValueError(f"Invalid training GEV provenance for {folder}/{band}")
            gev=float(meta["peak_mean_r2"])
            if not np.isfinite(gev) or not 0<=gev<=1+1e-12:
                raise ValueError(f"Invalid training GEV for {folder}/{band}")
            by_band[band]=gev
        if not by_band:
            raise ValueError(f"No fitted template GEVs for {folder}")
        train_gev=float(np.mean(list(by_band.values())))
        ranking.append(dict(stage=stage,correct=correct,n_segments=len(selected),
                            accuracy=accuracy,train_gev=train_gev,gev_by_band=by_band,
                            accuracy_times_gev=accuracy*train_gev))
    # Iteration is in fold-number order, so ties resolve to the earliest fold.
    winner=max(ranking,key=lambda row:row[criterion])["stage"]
    folder=home/winner/variant
    refit=json.loads((folder/"maps_and_splits.json").read_text())[-1]
    chosen=json.loads((folder/"models.json").read_text())
    return dict(source_stage=winner,criterion=criterion,reference_model="rf",reference_mode=mode,
                ranking=ranking,template_train=refit["train"],maps=refit["maps"],
                selected=[{k:r[k] for k in ("mode","model","params","best_k")} for r in chosen])


# EEG processing and microstate features

logger = logging.getLogger(__name__)


_CLASSIC_BANDS = {
    "DELTA": (0.5, 3.5),
    "THETA": (4.0, 7.0),
    "ALPHA": (8.0, 13.0),
    "BETA": (13.0, 25.0),
    "GAMMA": (25.0, 48.0),
}


N_K_SCHEDULE_POINTS = 50   # log-spaced k values tested in SelectKBest sweep


def load_eeg_data(subject_id, data_dir):
    """Load a single subject's EEG recording (.set format via MNE)."""
    eeg_file = os.path.join(
        data_dir, subject_id, "eeg", f"{subject_id}_task-eyesclosed_eeg.set"
    )
    if not os.path.exists(eeg_file):
        raise FileNotFoundError(f"EEG file not found: {eeg_file}")

    raw = mne.io.read_raw_eeglab(eeg_file, preload=True, verbose=False)
    return raw


def apply_bandpass_filter(raw, l_freq, h_freq):
    """
    Apply a bandpass filter to a raw EEG recording (in-place copy).

    Uses MNE's FIR filter.  Filtering is applied to the continuous recording
    BEFORE segmentation so that edge effects are minimal.

    Parameters
    ----------
    raw : mne.io.Raw
        The EEG recording to filter.
    l_freq : float
        Lower cutoff frequency (Hz).
    h_freq : float
        Upper cutoff frequency (Hz).

    Returns
    -------
    filtered_raw : mne.io.Raw
        Band-pass filtered copy of the input.
    """
    filtered = raw.copy().filter(
        l_freq=l_freq, h_freq=h_freq,
        method="fir", fir_design="firwin",
        verbose=False,
    )
    return filtered


def _normalize_rows(X):
    """Normalize each row of X to unit Euclidean length.  Rows with zero
    norm are left as-is (avoids division by zero)."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid NaN
    return X / norms


def modified_kmeans(
    topographies,
    n_microstates=4,
    n_runs=50,
    max_iterations=5000,
    random_state=42,
):
    """
    Polarity-invariant modified k-means for microstate template estimation.

    This is the standard algorithm used in the EEG microstate literature
    (Pascual-Marqui et al., 1995; Murray et al., 2008).

    Why polarity-invariant?
    -----------------------
    EEG microstate maps can appear with inverted polarity (positive becomes
    negative) while representing the same underlying brain-state generator.
    Standard k-means that uses Euclidean distance would treat +map and -map
    as different clusters.  Modified k-means uses the absolute value of the
    spatial correlation for assignment, so a topography and its polarity-
    inverted version are always assigned to the same cluster.

    Algorithm (single run)
    ----------------------
    1. Normalize every topography to unit length.
    2. Randomly pick *n_microstates* distinct topographies as initial
       centroids (templates).
    3. **Assignment step**: for each topography compute the absolute spatial
       correlation with every centroid; assign it to the centroid with the
       highest value.
    4. **Update step**: for each cluster compute the covariance matrix of
       the assigned topographies and take its first eigenvector as the new
       centroid.  This is equivalent to the first principal component and
       captures the dominant orientation while ignoring polarity.
    5. Repeat steps 3-4 until convergence or *max_iterations*.
    6. Compute GEV (Global Explained Variance).

    The whole procedure is repeated *n_runs* times with different random
    seeds, and the run with the highest GEV is returned.

    Parameters
    ----------
    topographies : np.ndarray, shape (n_samples, n_channels)
        Pooled GFP-peak topographies from the training subjects.
    n_microstates : int
        Number of microstate classes to extract.
    n_runs : int
        Number of random restarts.
    max_iterations : int
        Maximum iterations per run.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    best_templates : np.ndarray, shape (n_microstates, n_channels)
        The microstate template maps.
    best_labels : np.ndarray, shape (n_samples,)
        Cluster assignment for each input topography.
    best_gev : float
        Global Explained Variance of the best run.
    """
    rng = np.random.RandomState(random_state)
    n_samples, n_channels = topographies.shape

    logger.info(
        f"    [KMEANS] Input: {n_samples} topographies, {n_channels} channels, "
        f"target {n_microstates} clusters"
    )

    if n_samples < n_microstates:
        raise ValueError(
            f"Not enough peak topographies ({n_samples}) to form "
            f"{n_microstates} clusters."
        )

    # Normalize topographies to unit vectors
    X = _normalize_rows(topographies.copy())

    best_gev = -np.inf
    best_templates = None
    best_labels = None
    t0 = time.time()

    # How often to print progress (every 10% of runs, at least every 5 runs)
    log_every = max(1, min(5, n_runs // 10))

    for run_idx in range(n_runs):
        # --- Initialisation: pick n_microstates random topographies ---
        init_indices = rng.choice(n_samples, size=n_microstates, replace=False)
        centroids = _normalize_rows(X[init_indices].copy())  # (K, C)

        labels = np.zeros(n_samples, dtype=int)
        converged = False
        final_iter = 0

        for iteration in range(max_iterations):
            final_iter = iteration
            # ---------- Assignment step ----------
            correlations = X @ centroids.T  # (N, K)
            abs_corr = np.abs(correlations)
            new_labels = np.argmax(abs_corr, axis=1)

            if np.array_equal(new_labels, labels):
                converged = True
                labels = new_labels
                break

            labels = new_labels

            # ---------- Update step ----------
            new_centroids = np.zeros_like(centroids)
            for k in range(n_microstates):
                members = X[labels == k]
                if len(members) == 0:
                    new_centroids[k] = X[rng.randint(n_samples)]
                    continue

                cov = members.T @ members
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                new_centroids[k] = eigenvectors[:, -1]

            centroids = _normalize_rows(new_centroids)

        # --- Compute GEV for this run ---
        assigned_corr = np.array(
            [correlations[i, labels[i]] for i in range(n_samples)]
        )
        gev = float(np.mean(assigned_corr ** 2))

        improved = ""
        if gev > best_gev:
            best_gev = gev
            best_templates = centroids.copy()
            best_labels = labels.copy()
            improved = " ** NEW BEST **"

        # Periodic progress
        if (run_idx + 1) % log_every == 0 or run_idx == 0 or (run_idx + 1) == n_runs:
            elapsed = time.time() - t0
            logger.info(
                f"    [KMEANS] Run {run_idx + 1}/{n_runs}: "
                f"GEV={gev:.4f}, iters={final_iter + 1}, "
                f"{'converged' if converged else 'max_iter'}, "
                f"best_so_far={best_gev:.4f}, "
                f"elapsed={elapsed:.1f}s{improved}"
            )

    total_elapsed = time.time() - t0
    logger.info(
        f"  [KMEANS DONE] Best GEV = {best_gev:.4f} after {n_runs} runs "
        f"in {total_elapsed:.1f}s"
    )
    return best_templates, best_labels, best_gev


def backfit_templates(raw, templates):
    """
    Assign every EEG time-point to the microstate template with the highest
    absolute spatial correlation (polarity-invariant back-fitting).

    This function takes pre-computed templates (from the TRAIN set only) and
    applies them to any raw EEG recording (train OR test), ensuring no
    information from the test set was used to derive the templates.

    Algorithm
    ---------
    For each time point *t*:
      1. Extract the multi-channel topography vector ``eeg[:, t]``.
      2. Normalise it to unit length.
      3. Compute the absolute dot product (= absolute spatial correlation)
         with each of the K template vectors.
      4. Assign the label of the template with the highest value.

    Parameters
    ----------
    raw : mne.io.Raw
        EEG recording to label.
    templates : np.ndarray, shape (n_microstates, n_channels)
        Unit-normalised template maps (from modified k-means on train data).

    Returns
    -------
    sequence : np.ndarray, shape (n_times,), dtype int
        Microstate label for every time point.
    correlations_max : np.ndarray, shape (n_times,)
        The absolute correlation value at each time point for the winning
        template.  Useful for computing per-segment GEV.
    """
    data = raw.get_data()  # (n_channels, n_times)
    n_channels, n_times = data.shape

    # Normalise each time-point topography to unit length
    norms = np.linalg.norm(data, axis=0, keepdims=True)  # (1, n_times)
    norms[norms == 0] = 1.0
    data_norm = data / norms  # (n_channels, n_times)

    # Ensure templates are unit-normalised
    templates_norm = _normalize_rows(templates.copy())  # (K, n_channels)

    # Correlation: (K, n_times) = templates_norm @ data_norm
    corr_matrix = templates_norm @ data_norm  # (K, n_times)
    abs_corr = np.abs(corr_matrix)

    # Assignment: pick the template with max |correlation| at each time
    sequence = np.argmax(abs_corr, axis=0).astype(int)          # (n_times,)
    correlations_max = np.max(abs_corr, axis=0)                  # (n_times,)

    return sequence, correlations_max


def compute_segment_gev(gfp, correlations_max):
    """
    Compute Global Explained Variance for a segment given its GFP and
    the per-timepoint winning correlation from back-fitting.

    GEV = sum(GFP_t^2 * corr_t^2) / sum(GFP_t^2)
    """
    gfp2 = gfp ** 2
    denom = np.sum(gfp2)
    if denom == 0:
        return 0.0
    return float(np.sum(gfp2 * correlations_max ** 2) / denom)


def extract_microstate_features(sequence, n_microstates=4, sampling_rate=500):
    """
    Extract microstate-derived features from a label sequence.

    This is adapted from the original pipeline's feature extraction but
    deliberately EXCLUDES:
      - n-gram features (2-gram, 3-gram transition counts)
      - classical EEG features (band powers, HFD, SVD, Hjorth)

    Included features
    -----------------
    Per-state (x4 states):
      - Mean duration (ms)
      - Duration std, min, max, median
      - Number of contiguous segments (occurrences)
      - Coverage (fraction of total time in this state)

    Global:
      - Shannon entropy of the microstate sequence
      - Normalised transition probabilities (off-diagonal + self-transitions)
      - First-order transition entropy (SVD entropy of the transition matrix)
      - Lempel-Ziv complexity
      - Persistence statistics (mean, std, max of run lengths)
      - Number of active states, state coverage ratio
      - Transition rate / state-change frequency

    Parameters
    ----------
    sequence : np.ndarray of int
        Microstate label for each time-point.
    n_microstates : int
        Number of possible states.
    sampling_rate : float
        EEG sampling rate (Hz) to convert sample counts to durations.

    Returns
    -------
    features : dict
        Feature name -> value.
    """
    sequence = np.asarray(sequence, dtype=int)
    features = {}

    # ---- 1. Shannon Entropy ----
    unique, counts = np.unique(sequence, return_counts=True)
    probabilities = counts / len(sequence)
    shannon_entropy = -np.sum(probabilities * np.log2(probabilities + 1e-8))
    features["Shannon_Entropy"] = shannon_entropy

    # ---- 2. Per-state statistics ----
    for state in range(n_microstates):
        mask = sequence == state

        if np.any(mask):
            # Find contiguous runs of this state
            diff = np.diff(np.concatenate(([False], mask, [False])).astype(int))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            durations = (ends - starts) / sampling_rate * 1000  # ms

            proportion = np.sum(mask) / len(sequence)

            features[f"Mean_Microstate_{state}_Duration"] = (
                np.mean(durations) if len(durations) > 0 else 0.0
            )
            features[f"Microstate_{state}_Coverage"] = proportion
            features[f"Microstate_{state}_Occurrences"] = len(durations)

            if len(durations) > 0:
                features[f"Microstate_{state}_Duration_Std"] = np.std(durations)
                features[f"Microstate_{state}_Duration_Min"] = np.min(durations)
                features[f"Microstate_{state}_Duration_Max"] = np.max(durations)
                features[f"Microstate_{state}_Duration_Median"] = np.median(durations)
            else:
                features[f"Microstate_{state}_Duration_Std"] = 0.0
                features[f"Microstate_{state}_Duration_Min"] = 0.0
                features[f"Microstate_{state}_Duration_Max"] = 0.0
                features[f"Microstate_{state}_Duration_Median"] = 0.0
        else:
            # State never appears in this segment
            features[f"Mean_Microstate_{state}_Duration"] = 0.0
            features[f"Microstate_{state}_Coverage"] = 0.0
            features[f"Microstate_{state}_Occurrences"] = 0
            features[f"Microstate_{state}_Duration_Std"] = 0.0
            features[f"Microstate_{state}_Duration_Min"] = 0.0
            features[f"Microstate_{state}_Duration_Max"] = 0.0
            features[f"Microstate_{state}_Duration_Median"] = 0.0

    # ---- 3. Transition matrix ----
    transition_matrix = np.zeros((n_microstates, n_microstates))
    for i in range(len(sequence) - 1):
        from_state = int(sequence[i])
        to_state = int(sequence[i + 1])
        transition_matrix[from_state, to_state] += 1

    # Row-normalise
    row_sums = transition_matrix.sum(axis=1)
    transition_matrix_norm = transition_matrix / (row_sums[:, np.newaxis] + 1e-8)

    # Off-diagonal transitions
    for i in range(n_microstates):
        for j in range(n_microstates):
            if i != j:
                features[f"Microstate_{i}_to_{j}"] = transition_matrix_norm[i, j]

    # Self-transitions
    for i in range(n_microstates):
        features[f"Microstate_{i}_Self_Transition"] = transition_matrix_norm[i, i]

    # ---- 4. Transition entropy ----
    transition_flat = transition_matrix_norm.flatten()
    if len(transition_flat) > 0:
        features["First_Order_Transition_Entropy"] = ant.svd_entropy(transition_flat)

    # ---- 5. Lempel-Ziv complexity ----
    try:
        features["Lempel_Ziv_Complexity"] = ant.lziv_complexity(sequence)
    except Exception:
        features["Lempel_Ziv_Complexity"] = 0.0

    # ---- 6. Persistence (run-length) statistics ----
    persistence_lengths = []
    current_state = sequence[0]
    current_length = 1
    for i in range(1, len(sequence)):
        if sequence[i] == current_state:
            current_length += 1
        else:
            persistence_lengths.append(current_length)
            current_state = sequence[i]
            current_length = 1
    persistence_lengths.append(current_length)

    if len(persistence_lengths) > 0:
        features["Mean_Persistence"] = np.mean(persistence_lengths)
        features["Std_Persistence"] = np.std(persistence_lengths)
        features["Max_Persistence"] = float(np.max(persistence_lengths))
    else:
        features["Mean_Persistence"] = 0.0
        features["Std_Persistence"] = 0.0
        features["Max_Persistence"] = 0.0

    # ---- 7. State coverage ratio ----
    unique_states = np.unique(sequence)
    features["N_Active_States"] = len(unique_states)
    features["State_Coverage_Ratio"] = len(unique_states) / n_microstates

    # ---- 8. Transition rate / State-change frequency ----
    n_transitions = np.sum(np.diff(sequence) != 0)
    features["Transition_Rate"] = n_transitions / len(sequence)
    features["State_Change_Frequency"] = n_transitions / len(sequence)

    return features


def extract_classic_features(segment_raw, band_name=None):
    """
    Extract classic EEG features (band powers + complexity measures)
    **per channel**.  No aggregation across channels.

    When *band_name* is set (e.g. ``"alpha"``), the signal is assumed to
    be already band-pass filtered; only power for that band is computed.
    When *band_name* is None (broadband), all five band powers are computed.

    Per channel (N_ch channels):
      - Band power(s)            →  1 or 5 per channel
      - Higuchi Fractal Dim.     →  1 per channel
      - SVD Entropy              →  1 per channel
      - Hjorth Mobility          →  1 per channel
      - Hjorth Complexity        →  1 per channel

    All feature names are prefixed with ``Classic_`` so the comparison
    mode can separate them from microstate features.

    Parameters
    ----------
    segment_raw : mne.io.Raw
        One 5-second EEG segment.
    band_name : str or None
        If set (e.g. "alpha"), only that band's power is computed.
        If None, all band powers are computed (broadband signal).

    Returns
    -------
    features : dict
        Feature name → scalar value.
    """
    data = segment_raw.get_data()          # (n_channels, n_samples), Volts
    fs = float(segment_raw.info["sfreq"])
    ch_names = segment_raw.ch_names
    data_uv = data * 1e6                   # convert to µV

    # Decide which bands to compute power for
    if band_name is not None and band_name.lower() not in ("all", "broadband"):
        band_key = band_name.upper()
        if band_key not in _CLASSIC_BANDS:
            raise ValueError(
                f"Unknown band_name '{band_name}'. "
                f"Available: {list(_CLASSIC_BANDS.keys())}"
            )
        bands_for_power = {band_key: _CLASSIC_BANDS[band_key]}
    else:
        bands_for_power = _CLASSIC_BANDS

    nperseg = int(max(8, min(data_uv.shape[1], int(fs * 2.0))))

    features = {}

    for ch_idx, ch_name in enumerate(ch_names):
        x = data_uv[ch_idx, :]

        # ---- Band powers ----
        f, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg)
        for bname, (f_low, f_high) in bands_for_power.items():
            mask = (f >= f_low) & (f <= f_high)
            power = float(np.trapezoid(psd[mask], f[mask])) if np.any(mask) else 0.0
            features[f"Classic_{bname}_{ch_name}"] = power

        # ---- Higuchi Fractal Dimension ----
        try:
            features[f"Classic_HFD_{ch_name}"] = float(ant.higuchi_fd(x))
        except Exception:
            features[f"Classic_HFD_{ch_name}"] = 0.0

        # ---- SVD Entropy ----
        try:
            features[f"Classic_SVD_{ch_name}"] = float(ant.svd_entropy(x))
        except Exception:
            features[f"Classic_SVD_{ch_name}"] = 0.0

        # ---- Hjorth parameters ----
        try:
            mobility, complexity = ant.hjorth_params(x)
            features[f"Classic_Mobility_{ch_name}"] = float(mobility)
            features[f"Classic_Complexity_{ch_name}"] = float(complexity)
        except Exception:
            features[f"Classic_Mobility_{ch_name}"] = 0.0
            features[f"Classic_Complexity_{ch_name}"] = 0.0

    return features


def generate_k_schedule(n_features, n_points=None):
    """Return a sorted list of unique k values log-spaced from 1 to *n_features*."""
    if n_points is None:
        n_points = N_K_SCHEDULE_POINTS
    if n_features <= n_points:
        return list(range(1, n_features + 1))
    schedule = set(np.geomspace(1, n_features, num=n_points).astype(int))
    schedule.add(1)
    schedule.add(n_features)
    return sorted(schedule)


class Epoch:
    """EEG window view used by the array-based feature functions."""
    def __init__(self, data, names, sfreq):
        self.data = data
        self.info = {"sfreq":sfreq}
        self.ch_names = names
    def get_data(self):
        return self.data


def gpu_backfit(cp, block, maps):
    # End-to-end block timing includes H2D, D2H, device math and synchronization.
    x = cp.asarray(block)
    norms = cp.linalg.norm(x,axis=1,keepdims=True)
    x /= cp.where(norms==0,1.,norms)
    centers = cp.asarray(_normalize_rows(maps.copy()))
    corr = cp.abs(centers @ x)
    return cp.asnumpy(cp.argmax(corr, axis=1)), cp.asnumpy(cp.max(corr,axis=1))


# Signal cache and EEG representation

def compute_gfp(eeg):
    # Match the March pipeline's NeuroKit GFP, including its default method.
    return np.asarray(nk.eeg_gfp(eeg), dtype=float).ravel()


# Fixed channel contrasts only index otherwise arbitrary cluster labels; no clinical classes implied.
CONTRASTS=[("Fp1","O2"),("Fp2","O1"),("T3","T4"),("Fz","Pz"),("Cz","F7")]

def aligned(maps,ch):
    if len(maps)>len(CONTRASTS):
        raise ValueError("Configure fixed label anchors for this K")
    anchors=np.zeros_like(maps)
    for i,(a,b) in enumerate(CONTRASTS[:len(maps)]):
        anchors[i,ch.index(a)]=1
        anchors[i,ch.index(b)]=-1
    clean=_normalize_rows(maps-maps.mean(axis=1,keepdims=True))
    similarity=_normalize_rows(anchors) @ clean.T
    target,source=linear_sum_assignment(-abs(similarity))
    weights=similarity[target,source]
    return maps[source]*np.where(weights<0,-1.,1.)[:,None],abs(weights)

class Signals:
    def __init__(self,data,root,cfg,backend):
        self.data,self.root,self.cfg,self.backend=data,root,cfg,backend
        self.fs=cfg["sampling_hz"]
        self.ch=cfg["channels"]
        self.width=round(self.fs*cfg["epoch_seconds"])

    @lru_cache(maxsize=16)
    def design(self,band):
        lo,hi=self.cfg["bands"][band]
        args=dict(sfreq=self.fs,l_freq=lo,h_freq=hi,method="fir",phase="zero",
                  fir_window="hamming",fir_design="firwin",verbose=False)
        taps=mne.filter.create_filter(None,**args)
        return args,taps

    @lru_cache(maxsize=None)
    def prepare(self,s,ref,b):
        folder=self.root/"signals"/ref/b/s
        if folder.exists():
            try:
                expected=json.loads((folder/"hashes.json").read_text())
                if expected and all(digest(folder/name)==h for name,h in expected.items()):
                    return folder
            except (OSError,ValueError):
                pass
            folder.rename(folder.with_name(folder.name+".damaged-"+str(time.time_ns())))
        logger.info("prepare recording subject=%s reference=%s band=%s",s,ref,b)
        raw=load_eeg_data(s,self.data/"derivatives")
        if raw.info["sfreq"]!=self.fs or set(raw.ch_names)!=set(self.ch):
            raise ValueError(f"{s}: unexpected montage or sample rate")
        raw.reorder_channels(self.ch)
        if ref!="native":
            raise ValueError("This protocol uses the reference in the supplied EEG derivative")
        args,taps=self.design(b)
        filtered=apply_bandpass_filter(raw,*self.cfg["bands"][b]).get_data()
        offsets=np.arange(0,raw.n_times-self.width+1,self.width,dtype=int)
        if not len(offsets):
            raise ValueError(f"{s} has no full epochs")
        cap=self.cfg["epochs_per_subject"]
        take=np.linspace(0,len(offsets)-1,min(cap or len(offsets),len(offsets)),dtype=int)
        starts=offsets[take]
        epochs=np.stack([filtered[:,i:i+self.width] for i in starts])

        # The alternative filtered windows are diagnostics only. The classifier uses epochs above.
        j=len(starts)//2
        start=int(starts[j])
        stop=start+self.width
        raw_epoch=raw.get_data(start=start,stop=stop)
        isolated=mne.filter.filter_data(raw_epoch,**args)
        half=(len(taps)-1)//2
        lo,hi=max(0,start-half),min(raw.n_times,stop+half)
        padded=mne.filter.filter_data(raw.get_data(start=lo,stop=hi),**args)
        padded=padded[:,start-lo:stop-lo]
        positions=[]
        for i,x in enumerate(epochs):
            peaks=nk.microstates_peaks(x,gfp=compute_gfp(x),sampling_rate=self.fs)
            positions.extend(i*self.width+peaks)
        with build_dir(folder) as tmp:
            np.save(tmp/"epochs.npy",epochs)
            np.save(tmp/"positions.npy",np.asarray(positions,dtype=int))
            np.save(tmp/"isolated.npy",isolated)
            np.save(tmp/"padded.npy",padded)
            np.save(tmp/"fir.npy",taps)
            meta=dict(subject=s,channels=self.ch,reference=ref,fs=self.fs,band=b,
                      starts=starts.tolist(),recording_seconds=raw.n_times/self.fs,
                      fir_taps=len(taps),trim_samples=0,diagnostic_padding_samples=[start-lo,hi-stop],
                      low_high=self.cfg["bands"][b],welch_power_bounds=_CLASSIC_BANDS.get(b.upper()),
                      gfp_peak_count=len(positions),isolated_index=j)
            if b!="broad":
                rows=[extract_classic_features(Epoch(x,self.ch,self.fs),b) for x in epochs]
                np.save(tmp/"classic.npy",np.asarray([list(r.values()) for r in rows]))
                meta["classic_names"]=[f"{b}_{key}" for key in rows[0]]
            write_json(tmp/"meta.json",meta)
            write_json(tmp/"hashes.json",{f.name:digest(f) for f in tmp.iterdir()})
        return folder

    @lru_cache(maxsize=1024)
    def arrays(self,s,ref,b):
        p=self.prepare(s,ref,b)
        return (np.load(p/"epochs.npy",mmap_mode="r"),np.load(p/"positions.npy",mmap_mode="r"),
                json.loads((p/"meta.json").read_text()))

    def fit_maps(self,ids,variant,b):
        ref,k=variant["reference"],variant["k"]
        ids=list(ids)
        token=signature([ids,ref,k,b])
        path=self.root/"maps"/token
        if path.exists():
            try:
                if digest(path/"maps.npy")!=json.loads((path/"fit.json").read_text())["sha256"]:
                    raise ValueError("Map integrity mismatch")
            except (KeyError,OSError,ValueError):
                path.rename(path.with_name(path.name+".damaged-"+str(time.time_ns())))
        if not path.exists():
            pools=[self.arrays(s,ref,b)[:2] for s in ids]
            stops=np.cumsum([len(ix) for _,ix in pools])
            if stops[-1]>self.cfg["peak_cap"]:
                rng=np.random.RandomState(self.cfg["split_seed"])
                picks=rng.choice(stops[-1],self.cfg["peak_cap"],replace=False)
            else:
                picks=np.arange(stops[-1])
            owner=np.searchsorted(stops,picks,side="right")
            selected=np.empty((len(picks),len(self.ch)))
            for i,(data,indices) in enumerate(pools):
                mask=owner==i
                ix=indices[picks[mask]-(stops[i-1] if i else 0)]
                selected[mask]=data[ix//self.width,:,ix%self.width]
            maps,_,gev=modified_kmeans(selected,n_microstates=k,n_runs=self.cfg["restarts"],
                        max_iterations=self.cfg["max_iter"],random_state=self.cfg["split_seed"])
            maps,similar=aligned(maps,self.ch)
            with build_dir(path) as tmp:
                np.save(tmp/"maps.npy",maps)
                write_json(tmp/"fit.json",dict(train_ids=ids,reference=ref,band=b,k=k,
                    sha256=digest(tmp/"maps.npy"),anchor_similarity=similar.tolist(),peak_mean_r2=gev,n_peaks=len(picks)))
        return token,np.load(path/"maps.npy")

    def labels(self,epochs,maps):
        # Limit device memory and include host transfer. Downstream statistics remain on CPU.
        if self.backend=="gpu":
            import cupy as cp
            seq,cor=gpu_backfit(cp,epochs,maps)
        else:
            pair=[backfit_templates(Epoch(x,self.ch,self.fs),maps) for x in epochs]
            seq,cor=map(np.stack,zip(*pair))
        return seq,cor

    def features(self,x,maps,seq,cor):
        k=len(maps)
        values=extract_microstate_features(seq,k,self.fs)
        g=compute_gfp(x)
        w=g*g
        denom=w.sum()
        weights=w*cor**2/(denom or 1.)
        values.update(GFP_Mean=g.mean(),GFP_Std=g.std(),GFP_Max=g.max(),GFP_Min=g.min(),
                      Segment_GEV=weights.sum())
        for j in range(k):
            values[f"Microstate_{j}_GEV"]=weights[seq==j].sum()
        return values

    def matrix(self,ids,variant,maps,diagnostics=False):
        all_rows,keys,edge_rows=[],[],[]
        names=None
        for s in ids:
            blocks=[]
            columns=[]
            offsets=None
            for b,m in maps.items():
                ref=variant["reference"]
                epochs,_,meta=self.arrays(s,ref,b)
                if offsets is not None and offsets!=meta["starts"]:
                    raise ValueError("Epoch offsets differ across bands")
                offsets=meta["starts"]
                rows=[]
                for i in range(0,len(epochs),32):
                    batch=epochs[i:i+32]
                    seq,cor=self.labels(batch,m)
                    rows.extend(self.features(x,m,q,r) for x,q,r in zip(batch,seq,cor))
                blocks.append(np.asarray([list(r.values()) for r in rows]))
                columns.extend(f"{b}_{key}" for key in rows[0])
                folder=self.prepare(s,ref,b)
                if variant["name"]=="narrow":
                    blocks.append(np.load(folder/"classic.npy",mmap_mode="r"))
                    columns.extend(meta["classic_names"])
                if diagnostics:
                    ix=meta["isolated_index"]
                    cont=epochs[ix]
                    other=np.load(folder/"isolated.npy")
                    padded=np.load(folder/"padded.npy")
                    aq,aqc=self.labels(padded[None],m)
                    a,ac=self.labels(cont[None],m)
                    z,zc=self.labels(other[None],m)
                    edge=np.arange(self.width)<self.fs//2
                    edge |= edge[::-1].copy()
                    for region,mask in (("ends_0.5s",edge),("interior",~edge)):
                        mse=np.mean((cont[:,mask]-other[:,mask])**2)
                        rms=np.sqrt(np.mean(cont[:,mask]**2))
                        edge_rows.append(dict(subject=s,band=b,region=region,epoch_start=offsets[ix],
                            padded_relative_rms=np.sqrt(np.mean((padded[:,mask]-cont[:,mask])**2))/max(rms,1e-30),
                            padded_agreement=np.mean(a[0,mask]==aq[0,mask]),
                            padded_gev=compute_segment_gev(compute_gfp(padded[:,mask]),aqc[0,mask]),
                            relative_rms=np.sqrt(mse)/max(rms,1e-30),agreement=np.mean(a[0,mask]==z[0,mask]),
                            continuous_gev=compute_segment_gev(compute_gfp(cont[:,mask]),ac[0,mask]),
                            isolated_gev=compute_segment_gev(compute_gfp(other[:,mask]),zc[0,mask]),
                            mean_epoch_gev=np.mean([r["Segment_GEV"] for r in rows]),
                            epochs=len(epochs),fir_taps=meta["fir_taps"],
                            **{key:float(np.mean([r[key] for r in rows])) for key in rows[0]
                               if key.startswith("Mean_Microstate_") or key.endswith(("_Coverage","_Occurrences"))}))
            if names is not None and columns!=names:
                raise ValueError("Feature column mismatch")
            names=columns
            all_rows.append(np.column_stack(blocks))
            keys.extend((s,t) for t in offsets)
        return np.vstack(all_rows),keys,names,edge_rows


# Feature and model selection

MODEL_NAMES=("rf","svm","xgb","lr")

@dataclass
class Block:
    x: np.ndarray
    subjects: np.ndarray
    starts: np.ndarray
    y: np.ndarray
    names: list

def block(x,keys,names,df,pair):
    people=np.array([s for s,_ in keys])
    x=np.asarray(x,dtype=float)
    infinite=np.isinf(x)
    if infinite.any():
        x=x.copy()
        x[infinite]=np.nan
    return Block(x,people,np.asarray([v for _,v in keys]),(df.loc[people,"Group"].values==pair[1]).astype(int),names)

class Transform:
    def __init__(self,mode):
        self.mode=mode

    def fit(self,b):
        self.cols=np.array([i for i,name in enumerate(b.names) if self.mode=="mixed" or
                  (("_Classic_" in name)==(self.mode=="classic"))])
        raw=b.x[:,self.cols]
        keep=VarianceThreshold(threshold=0).fit(raw).get_support()
        self.cols=self.cols[keep]
        self.names=[b.names[i] for i in self.cols]
        self.imputer=SimpleImputer(strategy="mean").fit(raw[:,keep])
        return self.imputer.transform(raw[:,keep])

    def apply(self,b):
        return self.imputer.transform(b.x[:,self.cols])

def threshold(model):
    return 0. if model=="svm" else .5

def predict_labels(score,model):
    if model=="rf":
        return score>threshold(model)
    return score>=threshold(model)

def aggregate(b,score,model):
    rows=pd.DataFrame(dict(subject=b.subjects,truth=b.y,score=score))
    persons=rows.groupby("subject",sort=True).agg(truth=("truth","first"),score=("score","mean"),
                                                n_epochs=("score","size")).reset_index()
    persons["prediction"]=predict_labels(persons.score,model).astype(int)
    return persons

class Prepared:
    def __init__(self,tr,va,mode):
        if set(tr.subjects)&set(va.subjects):
            raise ValueError("Subject overlap")
        self.transform=Transform(mode)
        self.a=self.transform.fit(tr)
        self.b=self.transform.apply(va)
        self.tr,self.va=tr,va
        self.scalers={}
        self.selector=None

    def predict(self,model,params,seed,k):
        if self.selector is None:
            self.selector=SelectKBest(f_classif).fit(self.a,self.tr.y)
        selector=copy(self.selector)
        selector.k=min(k,self.a.shape[1])
        a,b=selector.transform(self.a),selector.transform(self.b)
        features=[self.transform.names[i] for i in selector.get_support(indices=True)]
        scaler=None
        if model=="rf":
            clf=RandomForestClassifier(**params,max_features="sqrt",random_state=seed,n_jobs=-1)
        elif model=="xgb":
            clf=XGBClassifier(**params,n_estimators=100,learning_rate=.1,tree_method="hist",
                              objective="binary:logistic",eval_metric="logloss",random_state=seed,n_jobs=-1)
        else:
            if selector.k not in self.scalers:
                self.scalers[selector.k]=StandardScaler().fit(a)
            scaler=self.scalers[selector.k]
            a,b=scaler.transform(a),scaler.transform(b)
            if model=="svm":
                clf=LinearSVC(**params,dual="auto",max_iter=10000,random_state=seed)
            else:
                clf=LogisticRegression(**params,solver="liblinear",max_iter=2000,random_state=seed)
        clf.fit(a,self.tr.y)
        scale=1.
        if model=="svm":
            scale=max(float(np.sqrt(np.mean(clf.decision_function(a)**2))),1e-12)
            score=clf.decision_function(b)/scale
        else:
            score=clf.predict_proba(b)[:,1]
        score=np.asarray(score,dtype=np.float64)
        if not np.isfinite(score).all():
            raise ValueError("Non-finite prediction score")
        return score,dict(classifier=clf,scaler=scaler,margin_scale=scale,
                          transform=self.transform,selector=selector,features=features)

def tune(prepared,model,cfg,checkpoint_candidate):
    seed=cfg["split_seed"]
    (parameter,values),=cfg["model_grid"][model].items()
    def evaluate(params,k):
        scores=[]
        for split in prepared:
            score,_=split.predict(model,params,seed,k=k)
            scores.append(float(np.mean(predict_labels(score,model)==split.va.y)))
        return scores

    fs=cfg["feature_selection"]
    reference=fs["reference_params"][model]
    # Shared candidate counts depend only on available inner-training features.
    width=min(split.a.shape[1] for split in prepared)
    feature_trace=[]
    for k in generate_k_schedule(width,fs["k_points"]):
        k=int(k)
        scores=checkpoint_candidate(f"features-k-{k}",lambda: evaluate(reference,k))
        feature_trace.append(dict(k=k,fold_segment_accuracy=scores,
                                  mean_segment_accuracy=float(np.mean(scores))))
    best_k=max(feature_trace,key=lambda row:row["mean_segment_accuracy"])["k"]

    trace=[]
    for index,value in enumerate(values):
        params={parameter:value}
        scores=checkpoint_candidate(f"{parameter}-{index:03}",lambda: evaluate(params,best_k))
        trace.append(dict(params=params,fold_segment_accuracy=scores,mean_segment_accuracy=float(np.mean(scores))))
    best=max(trace,key=lambda candidate:candidate["mean_segment_accuracy"])
    return best["params"],trace,best_k,feature_trace


# Local parallelism and memory limits

def available_memory_mib():
    info = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(line.split()[1] for line in info if line.startswith("MemAvailable:"))) / 1024
    groups = Path("/proc/self/cgroup").read_text().splitlines()
    root = Path("/sys/fs/cgroup")
    for entry in groups:
        _, controller, group = entry.split(":", 2)
        if controller == "":
            folder = root / group.lstrip("/")
            names = ("memory.max", "memory.current")
        elif "memory" in controller.split(","):
            folder = root / "memory" / group.lstrip("/")
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes")
        else:
            continue
        for path in (folder, *folder.parents):
            if not path.is_relative_to(root):
                break
            try:
                limit = (path / names[0]).read_text().strip()
                if limit != "max":
                    headroom = int(limit) - int((path / names[1]).read_text())
                    available = min(available, max(0, headroom / 1024**2))
            except FileNotFoundError:
                continue
    return available


# Progress, checkpoints, and backups

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def checkpoint(path,compute,progress):
    start=time.monotonic()
    if path.is_dir():
        try:
            if digest(path/"data")!=(path/"sha256").read_text():
                raise ValueError("checkpoint checksum mismatch")
            value=joblib.load(path/"data")
            progress("checkpoint_loaded",step=path.name)
            return value
        except Exception:
            path.rename(path.with_name(path.name+".damaged-"+str(time.time_ns())))
            progress("checkpoint_rebuild",step=path.name)
    progress("step_started",step=path.name)
    value=compute()
    with build_dir(path) as tmp:
        joblib.dump(value,tmp/"data",compress=1)
        (tmp/"sha256").write_text(digest(tmp/"data"))
        for f in tmp.iterdir():
            with f.open("rb") as stream:
                os.fsync(stream.fileno())
    progress("checkpoint_saved",step=path.name,seconds=round(time.monotonic()-start,2))
    return value

def result_archive(run,folder):
    external=os.environ.get("EEG_BACKUP_DIR")
    root=Path(external).expanduser().resolve()/run.name if external else run/"backups"
    return root/folder.relative_to(run).with_suffix(".zip")

def backup(run,folder,extra=()):
    archive=result_archive(run,folder)
    archive.parent.mkdir(parents=True,exist_ok=True)
    tmp=archive.with_suffix(".tmp")
    files=list(folder.iterdir())+list(extra)
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sorted(set(files)):
            z.write(f,f.relative_to(run))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise IOError("Backup failed CRC verification")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp,archive)
    write_json(archive.with_suffix(".sha256.json"),digest(archive))

def restore(run,folder):
    archive=result_archive(run,folder)
    checksum=archive.with_suffix(".sha256.json")
    if not archive.exists() or not checksum.exists():
        return False
    if digest(archive)!=json.loads(checksum.read_text()):
        raise IOError(f"Backup checksum mismatch: {archive}")
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            dest=run/name
            if not dest.resolve().is_relative_to(run.resolve()):
                raise ValueError("Invalid archive member")
            data=z.read(name)
            if dest.is_file() and digest(dest)==hashlib.sha256(data).hexdigest():
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".restoring")
            tmp.write_bytes(data)
            os.replace(tmp,dest)
    return True

class Progress:
    def __init__(self,run,jobs,cfg,scope,total_weight):
        self.run=run
        self.path=run/("progress.json" if not scope else "progress-"+scope.replace("/","_")+".json")
        self.log=run/"events.jsonl"
        self.weights={}
        self.done=set()
        self.seconds={}
        self.current=None
        self.started=time.monotonic()
        self.step=""
        self.unit_started=self.started
        self.lock=threading.RLock()
        for folder,task,var,*_ in jobs:
            key=str(folder.relative_to(run/"units"))
            self.weights[key]=(5 if var["name"]=="narrow" else .6 if var["name"]=="broad" else 1.5)*len(task["train"])
            t=folder/"timing.json"
            if (folder/"complete.json").exists() and t.is_file():
                try:
                    self.seconds[key]=json.loads(t.read_text())["active_seconds"]
                    self.done.add(key)
                except (ValueError,KeyError,OSError):
                    pass
        self.prior=(64*3600/total_weight if cfg["subjects_per_class"] is None else .09)
        self.event("session_started",pid=os.getpid(),scope=scope or "all")

    @contextmanager
    def heartbeat(self):
        stop=threading.Event()
        def pulse():
            while not stop.wait(60):
                self.event("heartbeat")
        worker=threading.Thread(target=pulse,daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()
    def event(self,event,**detail):
        with self.lock:
            self._event(event,detail)
    def _event(self,event,detail):
        if event=="unit_start":
            self.unit_started=time.monotonic()
            self.step=""
        self.step=detail.pop("step",self.step)
        weight=sum(self.weights.values())
        finished=sum(self.weights[k] for k in self.done)
        rate=sum(self.seconds.values())/finished if finished and self.seconds else self.prior
        elapsed=time.monotonic()-self.started
        pending=(weight-finished)*rate
        spent=time.monotonic()-self.unit_started
        credit=min(.9*self.weights.get(self.current,0)*rate,spent) if self.current not in self.done else 0
        remaining=max(0,pending-credit)
        state=dict(time=now(),event=event,unit=self.current,step=self.step,completed=len(self.done),total=len(self.weights),
                   percent=round(100*len(self.done)/len(self.weights),2),estimated_remaining_hours=round(remaining/3600,3),
                   eta_basis="observed weighted units" if finished else "pilot prior",session_seconds=round(elapsed,1),**detail)
        with self.log.open("a") as f:
            f.write(json.dumps(state,ensure_ascii=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
        write_json(self.path,state)
        print(f"{state['time']} {event} {self.current or ''} {self.step} "
              f"{state['completed']}/{state['total']} ({state['percent']}%) ETA ~{remaining/3600:.2f} h",flush=True)


# Result validation and reports

GROUP=["pair","seed","role","variant","mode","model"]

def verify(jobs,df,run,cfg):
    rows=[]
    for folder,task,var,pair,seed,stage in jobs:
        if not (folder/"complete.json").is_file():
            raise RuntimeError(f"Missing completed unit: {folder}")
        for name,h in json.loads((folder/"complete.json").read_text()).items():
            if digest(folder/name)!=h:
                raise RuntimeError(f"Damaged artifact: {folder/name}")
        historical=None
        if stage in HISTORICAL_CRITERIA:
            historical=best_outer_source(run,pair,seed,var["name"],cfg["outer_folds"],stage)
            if historical!=json.loads((folder/"historical_selection.json").read_text()):
                raise ValueError("Historical source changed since evaluation")
        records=json.loads((folder/"maps_and_splits.json").read_text())
        expected=list(task["inner"])+[(task["train"],task["test"])]
        if len(expected)!=len(records):
            raise ValueError("Missing fit record")
        for (a,b),r in zip(expected,records):
            if r["train"]!=a or r["evaluate"]!=b or set(a)&set(b) or set(r["maps"])!=set(var["bands"]):
                raise ValueError("Split or band mismatch")
            fit_ids=historical["template_train"] if historical else a
            if r.get("template_train", a)!=fit_ids or not set(fit_ids)<=set(a) or set(fit_ids)&set(b):
                raise ValueError("Invalid template training membership")
            if historical and r["maps"]!=historical["maps"]:
                raise ValueError("Historical maps differ from the winning outer fold")
            for band,token in r["maps"].items():
                template=run/"maps"/token
                meta=json.loads((template/"fit.json").read_text())
                maps=np.load(template/"maps.npy")
                if digest(template/"maps.npy")!=meta["sha256"] or meta["reference"]!=var["reference"] or meta["train_ids"]!=fit_ids or meta["band"]!=band or meta["k"]!=var["k"] or maps.shape[0]!=var["k"]:
                    raise ValueError("Template provenance mismatch")
        p=pd.read_csv(folder/"participants.csv.gz",float_precision="round_trip")
        e=pd.read_csv(folder/"epochs.csv.gz",float_precision="round_trip")
        expected_modes={(m,c) for m in feature_modes(var["name"]) for c in MODEL_NAMES}
        for frame in (p,e):
            if set(frame[["mode","model"]].itertuples(index=False,name=None))!=expected_modes:
                raise ValueError("Incomplete classifier set")
            if (set(frame.pair)!={pair} or set(frame.seed)!={seed} or set(frame.stage)!={stage}
                    or set(frame.variant)!={var["name"]} or not np.isfinite(frame.score).all()
                    or not np.array_equal(frame.truth,(df.loc[frame.subject,"Group"]==pair[1]).astype(int))):
                raise ValueError("Prediction role, labels or scores disagree with protocol")
        selected=json.loads((folder/"models.json").read_text())
        if {(r["mode"],r["model"]) for r in selected}!=expected_modes or len(selected)!=len(expected_modes):
            raise ValueError("Incomplete model selection records")
        if historical:
            actual=[{k:r[k] for k in ("mode","model","params","best_k")} for r in selected]
            if actual!=historical["selected"] or any(r["inner_search"] or r["feature_search"] for r in selected):
                raise ValueError("Historical model settings differ from the winning outer fold")
        else:
            for row in selected:
                model=row["model"]
                (name,values),=cfg["model_grid"][model].items()
                trace=row["inner_search"]
                if [r["params"] for r in trace]!=[{name:value} for value in values]:
                    raise ValueError("Inner search grid mismatch")
                if any(len(r["fold_segment_accuracy"])!=len(task["inner"])
                       or not np.isclose(np.mean(r["fold_segment_accuracy"]),r["mean_segment_accuracy"])
                       for r in trace):
                    raise ValueError("Incomplete inner fold scores")
                if row["params"]!=max(trace,key=lambda r:r["mean_segment_accuracy"])["params"]:
                    raise ValueError("Winning inner parameters mismatch")
                candidates=row["feature_search"]
                if not candidates or any(len(c["fold_segment_accuracy"])!=len(task["inner"])
                        or not np.isclose(np.mean(c["fold_segment_accuracy"]),c["mean_segment_accuracy"])
                        for c in candidates):
                    raise ValueError("Incomplete inner feature count search")
                if row["best_k"]!=max(candidates,key=lambda c:c["mean_segment_accuracy"])["k"]:
                    raise ValueError("Winning feature count mismatch")
            for mode in feature_modes(var["name"]):
                grids={tuple(c["k"] for c in r["feature_search"]) for r in selected if r["mode"]==mode}
                if len(grids)!=1:
                    raise ValueError("Classifier feature count grids differ within a feature mode")
        for row in selected:
            if row["n_features"]!=len(row["features"]) or not 1<=row["n_features"]<=row["best_k"]:
                raise ValueError("Invalid refit feature subset")
        if e.duplicated(["mode","model","subject","start_sample"]).any():
            raise ValueError("Duplicate epoch prediction")
        for (mode,model),part in p.groupby(["mode","model"]):
            if part.subject.duplicated().any() or set(part.subject)!=set(task["test"]):
                raise ValueError("Missing or duplicated test participant")
            if not np.array_equal(predict_labels(part.score,model),part.prediction):
                raise ValueError("Wrong participant-level threshold")
            group=e[(e["mode"]==mode)&(e.model==model)]
            if not np.array_equal(predict_labels(group.score,model),group.prediction):
                raise ValueError("Wrong segment-level threshold")
            by_person=group.groupby("subject").score
            values=part.set_index("subject").sort_index()
            if not by_person.size().index.equals(values.index) or not np.allclose(
                by_person.mean(),values.score,rtol=1e-12,atol=1e-12
            ) or not np.array_equal(by_person.size(),values.n_epochs):
                raise ValueError("Participant aggregation mismatch")
        rows.append(p.assign(role=evaluation_role(stage)))
    all_rows=pd.concat(rows,ignore_index=True)
    if all_rows.duplicated(GROUP+["subject"]).any():
        raise ValueError("Participant repeated within seed/role")
    return all_rows

def cp_interval(ok,n,alpha=.05):
    return ((float(beta.ppf(alpha/2,ok,n-ok+1)) if ok else 0.),
            (float(beta.ppf(1-alpha/2,ok+1,n-ok)) if ok<n else 1.))

def draws(y,B,seed):
    rng=np.random.default_rng(seed)
    g=[np.flatnonzero(y==c) for c in (0,1)]
    return [rng.choice(a,(B,len(a)),replace=True) for a in g]

def scores(pred,score,indices):
    i,j=indices
    tnr=(pred[i]==0).mean(axis=1)
    tpr=(pred[j]==1).mean(axis=1)
    a,b=score[i][:,:,None],score[j][:,None,:]
    auc=((b>a)+.5*(b==a)).mean(axis=(1,2))
    return np.stack([(tnr*i.shape[1]+tpr*j.shape[1])/(i.shape[1]+j.shape[1]),(tnr+tpr)/2,auc],axis=1)

def estimates(p,indices):
    y=p.truth.to_numpy()
    args=(p.prediction.to_numpy(),p.score.to_numpy())
    return scores(*args,[np.flatnonzero(y==c)[None,:] for c in (0,1)])[0], scores(*args,indices)

def summary(group,B,seed):
    p=group.sort_values("subject")
    y=p.truth.to_numpy()
    point,boot=estimates(p,draws(y,B,seed))
    tp,fn,fp,tn=np.bincount(2*y+p.prediction.to_numpy(),minlength=4)
    n=len(y)
    row=dict(n=n,correct=tn+tp,tn=tn,fp=fp,fn=fn,tp=tp,n_negative=tn+fp,n_positive=tp+fn,
             positive_class=p.pair.iloc[0][0],negative_class=p.pair.iloc[0][1],
             f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp))
    for i,name in enumerate(["accuracy","balanced_accuracy","auc"]):
        row[name]=point[i]
        row[name+"_lo"],row[name+"_hi"]=np.quantile(boot[:,i],[.025,.975])
    for ok,total,label in [(tp,tp+fn,"sensitivity"),(tn,tn+fp,"specificity")]:
        row[label]=ok/total
        row[label+"_lo"],row[label+"_hi"]=cp_interval(ok,total)
    if p.role.iloc[0].startswith("holdout"):
        neg=np.array(cp_interval(tn,tn+fp,.025))
        pos=np.array(cp_interval(tp,tp+fn,.025))
        row["accuracy_lo"],row["accuracy_hi"]=(neg*(tn+fp)+pos*(tp+fn))/n
        row["balanced_accuracy_lo"],row["balanced_accuracy_hi"]=(neg+pos)/2
    return row

def pairwise(p,B,seed):
    sets={(var,mode,model):v.set_index("subject").sort_index() for (var,mode,model),v in p.groupby(["variant","mode","model"])}
    checks=[]
    for classifier in MODEL_NAMES:
        narrow_micro=("narrow","micro",classifier)
        broad_micro=("broad","micro",classifier)
        combined_micro=("combined","micro",classifier)
        narrow_mixed=("narrow","mixed",classifier)
        checks.extend(((narrow_mixed,("narrow","classic",classifier)),(narrow_mixed,narrow_micro),
                       (narrow_micro,broad_micro),(combined_micro,narrow_micro),(combined_micro,broad_micro)))
    checks.extend(((variant,mode,"rf"),(variant,mode,model))
                  for variant,mode,reference in sets if reference=="rf" for model in MODEL_NAMES if model!="rf")
    out=[]
    for first,second in checks:
        a,b=sets[first],sets[second]
        if not a.index.equals(b.index) or not a.truth.equals(b.truth):
            raise ValueError("Unpaired participants in contrast")
        indices=draws(a.truth.to_numpy(),B,seed)
        pa,ba=estimates(a,indices)
        pb,bb=estimates(b,indices)
        left=(a.prediction==a.truth)&(b.prediction!=b.truth)
        right=(b.prediction==b.truth)&(a.prediction!=a.truth)
        n=int(left.sum()+right.sum())
        row=dict(first="/".join(first),second="/".join(second),n=len(a),wins=int(left.sum()),losses=int(right.sum()),
                 mcnemar_p=binomtest(int(left.sum()),n,.5).pvalue if n else 1.)
        for i,name in enumerate(("accuracy","balanced_accuracy","auc")):
            row["delta_"+name]=pa[i]-pb[i]
            row[name+"_lo"],row[name+"_hi"]=np.quantile((ba-bb)[:,i],[.025,.975])
        out.append(row)
    return out

def report(run,people,jobs,cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=run/"report"
    if out.is_dir():
        # Reports are immutable inside a versioned run. Check every file on resume.
        for name,h in json.loads((out/"complete.json").read_text()).items():
            if digest(out/name)!=h:
                raise ValueError(f"Report integrity failure: {out/name}")
        return
    with build_dir(out) as dest:
        people.to_csv(dest/"participant_predictions.csv.gz",index=False)
        summary_rows=[]
        for key,part in people.groupby(GROUP):
            summary_rows.append(dict(zip(GROUP,key))|summary(part,cfg["bootstrap_draws"],cfg["split_seed"]))
        metrics=pd.DataFrame(summary_rows)
        metrics.to_csv(dest/"participant_metrics_and_confusion.csv",index=False)
        paired=[]
        for key,part in people.groupby(GROUP[:3]):
            paired.extend(dict(zip(GROUP[:3],key))|r for r in pairwise(part,cfg["bootstrap_draws"],cfg["split_seed"]))
        pd.DataFrame(paired).to_csv(dest/"paired_differences.csv",index=False)
        split_people=people.drop_duplicates(["pair","seed","role","subject"])[["pair","seed","role","subject","truth"]]
        overlap=split_people.groupby(["pair","role","subject"],as_index=False).seed.nunique()
        overlap.to_csv(dest/"repeat_membership.csv",index=False)
        edge,selected,maps,epoch_summary=[],[],[],[]
        for folder,task,var,pair,seed,stage in jobs:
            keys=dict(pair=pair,seed=seed,stage=stage,variant=var["name"])
            ef=pd.read_csv(folder/"epochs.csv.gz")
            for (mode,model),grp in ef.groupby(["mode","model"]):
                y,pred=grp.truth.to_numpy(),grp.prediction.to_numpy()
                tp,fn,fp,tn=np.bincount(2*y+pred,minlength=4)
                sensitivity,specificity=tp/(tp+fn),tn/(tn+fp)
                epoch_summary.append(keys|dict(mode=mode,model=model,n_epochs=len(grp),
                    tn=tn,fp=fp,fn=fn,tp=tp,correct=tn+tp,accuracy=(tn+tp)/len(grp),
                    balanced_accuracy=(sensitivity+specificity)/2,auc=roc_auc_score(y,grp.score),
                    f1=2*tp/max(1,2*tp+fp+fn),precision=tp/max(1,tp+fp),
                    sensitivity=sensitivity,specificity=specificity,
                    cohen_kappa=cohen_kappa_score(y,pred),mcc=matthews_corrcoef(y,pred),
                    negative_class=pair[1],positive_class=pair[0]))
            edge.append(pd.read_csv(folder/"filter_gev.csv").assign(**keys))
            for r in json.loads((folder/"models.json").read_text()):
                if r["model"]=="rf":
                    selected.extend(keys|dict(mode=r["mode"],feature=f) for f in r["features"])
            audit=json.loads((folder/"maps_and_splits.json").read_text())[-1]
            for band,token in audit["maps"].items():
                maps.append(keys|dict(band=band,token=token))
        diag=pd.concat(edge,ignore_index=True)
        diag.to_csv(dest/"filter_edge_and_states.csv.gz",index=False)
        oof=diag[(diag.region=="interior")&diag.stage.str.startswith("outer")]
        grouped=oof.groupby(["pair","seed","variant","band"]).mean_epoch_gev
        grouped.agg(["mean","std","count"]).to_csv(dest/"oof_subject_gev.csv")
        features=pd.DataFrame(selected)
        features.to_csv(dest/"selected_rf_features.csv.gz",index=False)
        features[features.stage.str.startswith("outer")].groupby(["pair","seed","variant","mode","feature"]).size().rename("outer_selections").to_csv(dest/"feature_frequency.csv.gz")
        segments=pd.DataFrame(epoch_summary)
        segments.to_csv(dest/"segment_accuracy_by_fold.csv",index=False)
        segments["role"]=segments.stage.map(evaluation_role)
        segments_group=GROUP+["negative_class","positive_class"]
        pooled=segments.groupby(segments_group)[["correct","n_epochs","tn","fp","fn","tp"]].sum()
        pooled["accuracy_pooled"]=pooled.correct/pooled.n_epochs
        segment_metrics=["accuracy","balanced_accuracy","auc","f1","precision","sensitivity","specificity","cohen_kappa","mcc"]
        rounded=segments.round(dict.fromkeys(segment_metrics,4))
        fold_metrics=rounded.groupby(segments_group)[segment_metrics]
        pooled=pooled.join(fold_metrics.mean()).join(fold_metrics.std().add_suffix("_fold_sd")).reset_index()
        pooled.to_csv(dest/"segment_accuracy.csv",index=False)
        comparison_key=["pair","seed","variant","mode","model"]
        measures=["accuracy","balanced_accuracy","auc"]
        holdout=metrics[metrics.role.isin(HOLDOUT_METHODS)][comparison_key+["role",*measures]]
        with_segments=holdout.merge(pooled[pooled.role.isin(HOLDOUT_METHODS)][comparison_key+["role","accuracy_pooled"]].rename(
            columns={"accuracy_pooled":"segment_accuracy"}),on=comparison_key+["role"],validate="one_to_one")
        measures.append("segment_accuracy")
        with_segments["method"]=with_segments.role.map(HOLDOUT_METHODS)
        contrast=with_segments.pivot(index=comparison_key,columns="method",values=measures)
        contrast=contrast.reindex(columns=pd.MultiIndex.from_product([measures,HOLDOUT_METHODS.values()]))
        if contrast.isna().any().any():
            raise ValueError("Incomplete holdout strategy comparison")
        contrast.columns=[f"{metric}_{method}" for metric,method in contrast.columns]
        contrast.to_csv(dest/"holdout_strategy_comparison.csv")
        stability=[]
        for key,group in pd.DataFrame(maps).groupby(["pair","seed","variant","band"]):
            for a,b in combinations(group[group.stage.str.startswith("outer")].itertuples(),2):
                x,y=[np.load(run/"maps"/t/"maps.npy") for t in (a.token,b.token)]
                x=x-x.mean(axis=1,keepdims=True)
                y=y-y.mean(axis=1,keepdims=True)
                corr=abs((x*y).sum(axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)))
                stability.extend(dict(zip(["pair","seed","variant","band"],key))|
                    dict(fold_a=a.stage,fold_b=b.stage,state=i,abs_spatial_r=c) for i,c in enumerate(corr))
        pd.DataFrame(stability).to_csv(dest/"map_stability.csv.gz",index=False)
        main=metrics[(metrics.variant=="narrow")&(metrics.model=="rf")&(metrics["mode"]=="mixed")]
        fig,ax=plt.subplots(figsize=(9,4))
        offsets=dict(zip(["oof",*HOLDOUT_METHODS],np.linspace(-.28,.28,len(HOLDOUT_METHODS)+1)))
        for role,group in main.groupby("role"):
            group=group.sort_values(["pair","seed"])
            x=np.arange(len(group))+offsets[role]
            ax.vlines(x,group.balanced_accuracy_lo,group.balanced_accuracy_hi,alpha=.55)
            ax.scatter(x,group.balanced_accuracy,label=role)
        ax.set_xticks(np.arange(len(group)),[f"{p}/{s}" for p,s in zip(group.pair,group.seed)],rotation=35)
        ax.set(ylabel="Participant balanced accuracy (95% intervals)",ylim=(-.02,1.02))
        ax.legend()
        fig.tight_layout()
        fig.savefig(dest/"participant_balanced_accuracy.pdf")
        plt.close(fig)
        for level,table in (("participant",main),("segment",pooled)):
            ref=table[(table.variant=="narrow")&(table.model=="rf")&(table["mode"]=="mixed")]
            for pair,subset in ref[ref.role.str.startswith("holdout")].groupby("pair"):
                seed_values=sorted(subset.seed.unique())
                width=len(seed_values)
                fig,axes=plt.subplots(len(HOLDOUT_METHODS),width,squeeze=False,figsize=(3*width,3*len(HOLDOUT_METHODS)))
                for i,(role,method) in enumerate(HOLDOUT_METHODS.items()):
                    for j,seed in enumerate(seed_values):
                        ax=axes[i,j]
                        row=subset[(subset.role==role)&(subset.seed==seed)].iloc[0]
                        cm=np.array([[row.tp,row.fn],[row.fp,row.tn]])
                        ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
                        for (r,c),value in np.ndenumerate(cm):
                            ax.text(c,r,str(value),ha="center",va="center",color="white" if value>.65*cm.max() else "black")
                        name=method.replace("_"," ").title()
                        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=list(pair),yticklabels=list(pair),
                               xlabel="Predicted",ylabel="Observed",title=f"{name}, seed {seed}: {row.correct}/{cm.sum()}")
                fig.tight_layout()
                fig.savefig(dest/f"holdout_confusion_{level}_{pair}.pdf")
                plt.close(fig)
        band_order=list(cfg["bands"])
        fig,ax=plt.subplots(figsize=(7,4))
        shown=oof[oof.variant.isin(["narrow","broad"])]
        for i,(pair,task) in enumerate(shown.groupby("pair")):
            # Display one point per seed; repeated evaluations stay identifiable.
            for seed,t in task.groupby("seed"):
                avg=t.groupby("band").mean_epoch_gev.mean().reindex(band_order)
                ax.scatter(np.arange(len(band_order))+.07*i,avg,label=f"{pair}/{seed}",s=16)
        ax.set(xticks=np.arange(len(band_order)),xticklabels=band_order,ylabel="Mean OOF participant GEV",
               ylim=(0,1))
        ax.legend(fontsize=7,ncol=3)
        fig.tight_layout()
        fig.savefig(dest/"outer_subject_gev.pdf")
        plt.close(fig)
        write_json(dest/"complete.json",{p.name:digest(p) for p in dest.iterdir()})


# Parallel EEG executor

_worker_signals = None


def initialize_worker(data, root, cfg):
    global _worker_signals
    _worker_signals = Signals(data, root, cfg, "cpu")
    path = root / "parallel_workers"
    path.mkdir(exist_ok=True)
    handler = logging.FileHandler(path / f"{os.getpid()}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)


def prepare_recording(task):
    subject, reference, band = task
    _worker_signals.prepare(subject, reference, band)
    return task


def learn_maps(task):
    train, variant, band = task
    return _worker_signals.fit_maps(train, variant, band)


def extract_subject(task):
    subject, variant, maps, diagnostics = task
    return _worker_signals.matrix([subject], variant, maps, diagnostics)


class ParallelSignals(Signals):
    def __init__(self, data, root, cfg, backend):
        super().__init__(data, root, cfg, backend)
        max_cpus = joblib.cpu_count()
        requested = int(os.environ.get("EEG_WORKERS", max_cpus))
        if requested < 1:
            raise ValueError("EEG_WORKERS must be a positive integer")
        available = available_memory_mib()
        # Budget private worker memory, plus room for the parent model and OS.
        memory_workers = max(1, int((available - 4096) // 640))
        self.workers = min(max_cpus, requested, memory_workers) if backend == "cpu" else 1
        self.pool = None
        self.prepared = set()
        self.logger = logger
        record = dict(pid=os.getpid(), time=time.time(), backend=backend, workers=self.workers,
                      cpu_limit=max_cpus, requested=requested, available_mib=round(available),
                      single_file_sha256=digest(Path(__file__)))
        with (root / "execution.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"CPU workers: {self.workers}/{max_cpus} | available RAM: {available/1024:.1f} GiB", flush=True)
        active_signals.append(self)

    def close(self):
        if self.pool is not None:
            self.pool.terminate_workers()
            self.pool = None

    def dispatch(self, fn, tasks):
        if self.pool is None:
            ctx = mp.get_context("forkserver")
            ctx.set_forkserver_preload([Path(__file__).stem])
            self.pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx,
                                            initializer=initialize_worker,
                                            initargs=(self.data, self.root, self.cfg))
        yield from self.pool.map(fn, tasks, chunksize=1, buffersize=2 * self.workers)

    def prime(self, train, test, variant):
        tasks = [(s, variant["reference"], b) for b in variant["bands"] for s in (*train, *test)
                 if (s, variant["reference"], b) not in self.prepared]
        if tasks:
            self.logger.info("Parallel signal preparation: %s recordings/bands, %s workers", len(tasks), self.workers)
            self.prepared.update(self.dispatch(prepare_recording, tasks))

    def matrix(self, ids, variant, maps, diagnostics=False):
        if self.workers == 1:
            return super().matrix(ids, variant, maps, diagnostics)
        results = self.dispatch(extract_subject, [(s, variant, maps, diagnostics) for s in ids])
        matrices, keys, edge = [], [], []
        names = None
        for matrix, subject_keys, columns, subject_edge in results:
            if names is not None and names != columns:
                raise ValueError("Feature column mismatch")
            names = columns
            matrices.append(matrix)
            keys.extend(subject_keys)
            edge.extend(subject_edge)
        return np.vstack(matrices), keys, names, edge


active_signals = []


def parallel_representation(signals, train, test, variant, df, pair, diagnostics):
    if signals.workers == 1:
        return serial_representation(signals, train, test, variant, df, pair, diagnostics)
    if not train or not test or set(train) & set(test):
        raise ValueError("Empty or overlapping participant sets")
    signals.prime(train, test, variant)
    bands = variant["bands"]
    fits = signals.dispatch(learn_maps, [(train, variant, b) for b in bands])
    keys, maps = {}, {}
    for band, (key, templates) in zip(bands, fits, strict=True):
        keys[band], maps[band] = key, templates
    signals.logger.info("Parallel feature extraction: %s training, %s evaluation subjects, %s bands",
                        len(train), len(test), len(bands))
    a, ia, cols, _ = signals.matrix(train, variant, maps)
    v, iv, vcols, edge = signals.matrix(test, variant, maps, diagnostics)
    if cols != vcols:
        raise ValueError("Features differ between train and validation")
    return block(a, ia, cols, df, pair), block(v, iv, cols, df, pair), keys, edge


# Experiment execution and command-line interface

def provenance(data,cfg,df,backend):
    inputs=[data/"participants.tsv"]
    for s in df.index:
        folder=data/"derivatives"/s/"eeg"
        inputs.append(folder/f"{s}_task-eyesclosed_eeg.set")
        inputs.extend(sorted(folder.glob("*.fdt")))
    versions={}
    for line in REQUIREMENTS.splitlines():
        if "==" in line:
            name=line.split("==")[0]
            try:
                versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name]=None
    return dict(config=cfg,backend=backend,python=sys.version,versions=versions,
                input_sha256={str(p.relative_to(data)):digest(p) for p in inputs},
                source_sha256={Path(__file__).name:digest(Path(__file__))})

def serial_representation(signals,train,test,variant,df,pair,diagnostics):
    if not train or not test or set(train)&set(test):
        raise ValueError("Empty or overlapping participant sets")
    maps={}
    keys={}
    for b in variant["bands"]:
        keys[b],maps[b]=signals.fit_maps(train,variant,b)
    a,ia,cols,_=signals.matrix(train,variant,maps)
    v,iv,vcols,edge=signals.matrix(test,variant,maps,diagnostics)
    if cols!=vcols:
        raise ValueError("Features differ between train and validation")
    return block(a,ia,cols,df,pair),block(v,iv,cols,df,pair),keys,edge

def complete(path):
    if not path.exists():
        return False
    info=json.loads((path/"complete.json").read_text())
    if not info or any(not (path/k).is_file() or digest(path/k)!=v for k,v in info.items()):
        raise RuntimeError(f"Checkpoint failed integrity check: {path}")
    return True

def unit(folder,signals,task,variant,df,cfg,pair,seed,stage,monitor):
    run=signals.root
    work=run/"in_progress"/folder.relative_to(run/"units")
    event=monitor.event
    start=time.monotonic()
    def maps_ok():
        for r in json.loads((folder/"maps_and_splits.json").read_text()):
            for token in r["maps"].values():
                path=run/"maps"/token
                if digest(path/"maps.npy")!=json.loads((path/"fit.json").read_text())["sha256"]:
                    return False
        return True
    try:
        ready=complete(folder) and maps_ok()
    except (RuntimeError,ValueError,OSError):
        ready=False
    if not ready and restore(run,folder):
        ready=complete(folder) and maps_ok()
        event("backup_restored")
    def archive_unit():
        refs={v for row in json.loads((folder/"maps_and_splits.json").read_text()) for v in row["maps"].values()}
        extra=[p for v in refs for p in (run/"maps"/v).iterdir()]
        backup(run,folder,extra+[run/"splits.json",run/"provenance.json"])
    if ready:
        archive=result_archive(run,folder)
        if not archive.exists() or not archive.with_suffix(".sha256.json").exists() or digest(archive)!=json.loads(archive.with_suffix(".sha256.json").read_text()):
            archive_unit()
        if work.exists():
            shutil.rmtree(work)
        return
    if folder.exists():
        folder.rename(folder.with_name(folder.name+".damaged-"+str(time.time_ns())))
    def step(key,fn):
        return checkpoint(work/key,fn,event)
    modes=feature_modes(variant["name"])
    audit=[]
    historical=None
    settings={}
    if stage in HISTORICAL_CRITERIA:
        historical=best_outer_source(run,pair,seed,variant["name"],cfg["outer_folds"],stage)
        event("historical_fold_selected",criterion=historical["criterion"],source_stage=historical["source_stage"])
        keys=historical["maps"]
        if set(historical["template_train"]) - set(task["train"]):
            raise ValueError("Historical template includes a holdout participant")
        maps={band:np.load(run/"maps"/key/"maps.npy") for band,key in keys.items()}
        def evaluate_historical():
            a,ia,cols,_=signals.matrix(task["train"],variant,maps)
            v,iv,vcols,edge=signals.matrix(task["test"],variant,maps,True)
            if cols!=vcols:
                raise ValueError("Features differ between train and holdout")
            return block(a,ia,cols,df,pair),block(v,iv,cols,df,pair),edge
        tr,te,edge=step("historical-representation",evaluate_historical)
        for row in historical["selected"]:
            settings[row["mode"],row["model"]]=(row["params"],[],row["best_k"],[])
    else:
        inner=[]
        for i,(a,b) in enumerate(task["inner"]):
            if set(a)|set(b)!=set(task["train"]) or set(b)&set(task["test"]):
                raise ValueError("Inner split escapes outer training cohort")
            tr,va,keys,_=step(f"inner-{i+1}",lambda: parallel_representation(signals,a,b,variant,df,pair,False))
            inner.append((tr,va))
            audit.append(dict(stage=f"inner-{i+1}",train=a,evaluate=b,maps=keys))
        for mode in modes:
            splits=[Prepared(a,b,mode) for a,b in inner]
            for model in MODEL_NAMES:
                def score_candidate(key,fn):
                    return step(f"search-{mode}-{model}-{key}",fn)
                settings[mode,model]=step(f"selected-{mode}-{model}",lambda: tune(splits,model,cfg,score_candidate))
            del splits
        del inner
        tr,te,keys,edge=step("outer-representation",lambda:
            parallel_representation(signals,task["train"],task["test"],variant,df,pair,True))
    audit.append(dict(stage="refit",train=task["train"],evaluate=task["test"],maps=keys,
                      template_train=historical["template_train"] if historical else task["train"]))
    persons=[]
    epochs=[]
    with build_dir(folder) as tmp:
        if historical:
            write_json(tmp/"historical_selection.json",historical)
        selections=[]
        prepared={}
        for (mode,model),(params,trace,best_k,feature_trace) in settings.items():
            if mode not in prepared:
                prepared[mode]=Prepared(tr,te,mode)
            refit=prepared[mode]
            score,bundle=step(f"refit-{mode}-{model}",lambda: refit.predict(model,params,cfg["split_seed"],k=best_k))
            p=aggregate(te,score,model).assign(mode=mode,model=model)
            persons.append(p)
            epochs.append(pd.DataFrame(dict(subject=te.subjects,start_sample=te.starts,truth=te.y,score=score,
                prediction=predict_labels(score,model).astype(int),mode=mode,model=model)))
            selections.append(dict(mode=mode,model=model,params=params,features=bundle["features"],
                                   selection_metric=historical["criterion"] if historical else cfg["eeg_selection_metric"],
                                   best_k=best_k,n_features=len(bundle["features"]),
                                   feature_search=feature_trace,inner_search=trace))
            if stage.startswith("holdout"):
                bundle.update(raw_column_order=tr.names,threshold=threshold(model),
                              positive_at_threshold=model!="rf",maps=keys,variant=variant)
                joblib.dump(bundle,tmp/f"final_{mode}_{model}.joblib",compress=2)
        for name,frames in (("participants",persons),("epochs",epochs)):
            table=pd.concat(frames,ignore_index=True).assign(pair=pair,seed=seed,variant=variant["name"],stage=stage)
            table.to_csv(tmp/f"{name}.csv.gz",index=False)
        pd.DataFrame(edge).to_csv(tmp/"filter_gev.csv",index=False)
        write_json(tmp/"maps_and_splits.json",audit)
        write_json(tmp/"models.json",selections)
        write_json(tmp/"timing.json",{"active_seconds":time.monotonic()-start})
        write_json(tmp/"complete.json",{p.name:digest(p) for p in tmp.iterdir()})

    archive_unit()
    event("backup_verified")
    shutil.rmtree(work)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["plan","run","report","verify","status"])
    parser.add_argument("--profile",choices=["full","check"],default="full")
    parser.add_argument("--data",type=Path,default=PROJECT/"data/raw")
    parser.add_argument("--unit",help="Run and verify one outer evaluation, e.g. AF-42/outer-01/broad")
    parser.add_argument("--backend",choices=["cpu","gpu"],default="cpu")
    args=parser.parse_args()
    cfg=configuration(args.profile=="check")
    data=args.data.resolve()
    df=subjects(data,cfg)
    info=provenance(data,cfg,df,args.backend)
    run=ROOT/"revision_runs_tek_dosya"/(args.profile+"-"+signature(info)[:16])
    if args.action=="status":
        path=run/("progress-"+args.unit.replace("/","_")+".json" if args.unit else "progress.json")
        if path.is_file():
            status=json.loads(path.read_text())
            with (run/"run.lock").open("r") as probe:
                try:
                    fcntl.flock(probe,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    status["writer_active"]=False
                except BlockingIOError:
                    status["writer_active"]=True
            print(json.dumps(status,indent=2,ensure_ascii=False))
        else:
            print(f"No run status yet: {run}")
        return
    run.mkdir(parents=True,exist_ok=True)
    lock=(run/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    logging.getLogger().setLevel(logging.ERROR)
    counts=epoch_counts(data,df,cfg)
    manifest={f"{p}-{s}":plan(df,cfg,p,s,counts) for p in cfg["pairs"] for s in cfg["holdout_seeds"]}
    write_json(run/"provenance.json",info)
    write_json(run/"splits.json",manifest)
    jobs=[]
    for pair in cfg["pairs"]:
        for seed in cfg["holdout_seeds"]:
            for stage,task in manifest[f"{pair}-{seed}"].items():
                for var in variants(cfg):
                    folder=run/"units"/f"{pair}-{seed}"/stage/var["name"]
                    jobs.append((folder,task,var,pair,seed,stage))
    print(f"{args.profile}: {len(jobs)} evaluation units; {run}",flush=True)
    total_weight=sum((5 if j[2]["name"]=="narrow" else .6 if j[2]["name"]=="broad" else 1.5)*len(j[1]["train"]) for j in jobs)
    if args.unit:
        jobs=[j for j in jobs if str(j[0].relative_to(run/"units"))==args.unit]
        if len(jobs)!=1 or jobs[0][-1].startswith("holdout") or args.action not in ("run","verify"):
            parser.error("--unit requires an existing outer unit and run or verify")
    if args.action=="plan":
        return
    monitor=None
    try:
        if args.action=="run":
            signals=ParallelSignals(data,run,cfg,args.backend)
            def interrupted(signum,frame):
                raise KeyboardInterrupt(f"signal {signum}")
            signal.signal(signal.SIGTERM,interrupted)
            signal.signal(signal.SIGHUP,interrupted)
            monitor=Progress(run,jobs,cfg,args.unit,total_weight)
            handler=logging.FileHandler(run/"analysis.log",encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
            signals_logger=logger
            signals_logger.setLevel(logging.INFO)
            signals_logger.propagate=False
            signals_logger.addHandler(handler)
            for folder,task,var,pair,seed,stage in jobs:
                key=str(folder.relative_to(run/"units"))
                monitor.current=key
                monitor.event("unit_start",train_subjects=len(task["train"]),test_subjects=len(task["test"]),backend=args.backend)
                with monitor.heartbeat():
                    unit(folder,signals,task,var,df,cfg,pair,seed,stage,monitor)
                monitor.done.add(key)
                monitor.seconds[key]=json.loads((folder/"timing.json").read_text())["active_seconds"]
                monitor.event("unit_verified")
            monitor.current=None
            monitor.event("verifying_participants")
        people=verify(jobs,df,run,cfg)
        if args.action!="verify" and not args.unit:
            if not (run/"report"/"complete.json").is_file():
                restore(run,run/"report")
            try:
                report(run,people,jobs,cfg)
            except (ValueError,OSError):
                if not restore(run,run/"report"):
                    raise
                report(run,people,jobs,cfg)
            backup(run,run/"report")
        if monitor:
            monitor.event("complete")
    except BaseException as exc:
        if monitor:
            import traceback
            monitor.event("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",
                          error=str(exc),traceback=traceback.format_exc())
        raise
    print("Participant checks passed.",flush=True)


# Pickled checkpoints and model objects use the stable standalone module name.
sys.modules.setdefault("revizyon_tek_dosya",sys.modules[__name__])
Block.__module__="revizyon_tek_dosya"
Transform.__module__="revizyon_tek_dosya"

if __name__=="__main__":
    try:
        main()
    finally:
        for signals in active_signals:
            signals.close()

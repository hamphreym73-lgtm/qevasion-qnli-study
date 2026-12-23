"""Read official snapshots, audit missing data, and isolate splits by group."""
import os, sys, random, json, hashlib, shutil
from pathlib import Path
from time import perf_counter

START = perf_counter()
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "results"
SEED = 42
sys.path.insert(0, str(ROOT / "deps"))
for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(HF_HOME=str(ROOT / "cache"), HF_HUB_OFFLINE="1",
                  HF_DATASETS_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1",
                  MPLCONFIGDIR=str(ROOT / "cache" / "mpl"))
import numpy as np
import pandas as pd
from datasets import load_dataset, disable_progress_bars
disable_progress_bars()
random.seed(SEED)
np.random.seed(SEED)
OUT.mkdir(exist_ok=True)
RUN = len(list(OUT.glob("run_*.json"))) + 1
LOG = []
AUDIT = {}

def log(msg):
    LOG.append(str(msg))
    print(msg, flush=True)
    (OUT / f"run_{RUN}.log").write_text("\n".join(LOG)+"\n", encoding="utf8")

def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
        default=lambda v: v.item()), encoding="utf8")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    manifest = {}
    for name in ["qe_train.parquet","qe_test.parquet","qn_train.parquet",
                 "qn_test.parquet","minilm.onnx","tokenizer.json"]:
        info = json.loads((RAW / (name + ".meta")).read_text())
        assert digest(RAW / name) == info["sha256"], name
        manifest[name] = info
    manifest["revision"] = {f.stem:f.read_text().strip() for f in RAW.glob("*.version")}
    write("sources.json", manifest)

def read_qe():
    verify()
    # Reproduce the repository layout locally for the datasets loader.
    mirror = ROOT / "cache" / "ailsntua" / "QEvasion" / "data"
    mirror.mkdir(exist_ok=True, parents=True)
    for part in ["train", "test"]:
        src = RAW / f"qe_{part}.parquet"
        dest = mirror / f"{part}-00000-of-00001.parquet"
        if not dest.exists() or digest(src) != digest(dest):
            shutil.copyfile(src, dest)
    old = Path.cwd()
    try:
        os.chdir(ROOT / "cache")
        dataset = load_dataset("ailsntua/QEvasion")
        return [dataset[k].to_pandas() for k in ["train", "test"]]
    finally:
        os.chdir(old)

def profile(d, name):
    missing = {}
    for col in d:
        s = d[col]
        nulls = s.isna() | s.astype("string").str.strip().eq("").fillna(True)
        missing[col] = dict(dtype=str(s.dtype), count=int(nulls.sum()), pct=100*nulls.mean())
    raw = dict(n=len(d), columns=missing, counts=d.label.value_counts().sort_index().to_dict())
    for c in ["text_a","text_b"]:
        lengths = d[c].str.split().str.len()
        raw[c] = lengths.describe(percentiles=[.25,.5,.75,.95]).to_dict()
    raw["duplicates"] = int(d.duplicated(["text_a","text_b"]).sum())
    AUDIT[name] = raw
    return raw

def adapt(d, answer, labels, group, idx):
    x = d.copy()
    for col, source in [("text_a", "question"), ("text_b", answer)]:
        x[col] = x[source].str.replace(r"\s+", " ", regex=True).str.strip()
        assert x[col].notna().all() and x[col].ne("").all()
    x["label"] = labels
    assert x.label.notna().all()
    x["group"] = x[group].str.lower().str.strip()
    x["row_id"] = x[idx]
    assert x.row_id.is_unique
    return x

def prepare_qe(pair, ids):
    train, test = [adapt(d, "interview_answer", d.clarity_label.map(ids), "url", "index")
                   for d in pair]
    for tag, d in [("train", train), ("test", test)]:
        info = profile(d, "qe_"+tag)
        info.update(president=d.president.value_counts().to_dict(), urls=d.group.nunique(),
                    titles=d.title.nunique(), fine=d.evasion_label.value_counts().to_dict())
    keys = ["text_a","text_b"]
    conflicts = train.groupby(keys).label.transform("nunique").gt(1)
    shared = train.group.isin(test.group)
    safe = train.loc[~shared & ~conflicts].drop_duplicates(keys).copy()
    assert not set(safe.group) & set(test.group)
    assert test.merge(safe, on=keys).empty
    AUDIT["audit"] = dict(shared_urls=len(set(train.group)&set(test.group)),
        affected_test=test.group.isin(train.group).sum(), removed_url=shared.sum(),
        conflict_groups=train.loc[conflicts].drop_duplicates(keys).shape[0],
        removed_conflicts=(~shared & conflicts).sum(),
        removed_repeats=len(train[~shared & ~conflicts])-len(safe))
    profile(safe,"qe_fit")
    log(f"QEvasion | raw {len(train)}/{len(test)} | fit {len(safe)} | test {len(test)}")
    log(f"IDs {ids} | test counts {np.bincount(test.label).tolist()}")
    return safe, test, train

def prepare_qnli():
    sample = []
    for split, size in [("train",4000),("test",1000)]:
        raw = pd.read_parquet(RAW / f"qn_{split}.parquet")
        x = adapt(raw, "sentence", raw.label, "text_a", "idx")
        profile(x,"qn_"+split+"_full")
        x = x.sample(frac=1,random_state=SEED).drop_duplicates("group")
        if sample:
            x = x[~x.group.isin(sample[0].group) & ~x.text_b.isin(sample[0].text_b)]
        x = pd.concat([x[x.label==k].head(size//2) for k in [0,1]]).sort_index()
        assert len(x)==size
        sample.append(x)
        profile(x,"qn_"+split)
    log("QNLI     | fit 4000 | validation 1000 | 0 entailment, 1 not_entailment")
    write("audit.json", AUDIT)
    return tuple(sample)

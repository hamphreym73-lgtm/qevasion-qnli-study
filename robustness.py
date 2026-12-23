"""Reproduce diagnostics and paired intervals for the QEvasion/QNLI study.

Run python robustness.py from a copy of the repository. QNLI results need only
the published CSV files and numpy/pandas. Run restore.py first for the original
QEvasion URLs, both text corpora and tokenization. To use newly trained models,
supply --results results. No questions, answers or URLs are printed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED, REPEATS, BATCH = 42, 10_000, 100
SEEDS = [7, 19, 42, 73, 101]
QE = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
QN = ["entailment", "not_entailment"]


def align(df, task, labels):
    records = df[df.task == task]
    assert records.groupby("row_id").gold.nunique().eq(1).all()
    table = records.pivot(index="row_id", columns="model", values="prediction")
    table["gold"] = records.groupby("row_id").gold.first()
    assert table.isin(labels).all().all()
    return table.sort_index().apply(lambda col: col.map(labels.index)).astype(int)


def resample(data, models, classes, groups=None):
    """Resample whole URL clusters or rows within each class; reuse draws across models."""
    rng = np.random.default_rng(SEED)
    y = data.gold.to_numpy()
    eye = np.eye(classes**2, dtype=np.int32)
    cells = np.stack([eye[y * classes + data[m].to_numpy()] for m in models], axis=1)
    if groups is not None:
        assert groups.index.equals(data.index) and not groups.isna().any()
        units = [np.stack([cells[groups.to_numpy() == g].sum(axis=0)
                           for g in sorted(groups.unique())])]
    else:
        units = [cells[y == c] for c in range(classes)]

    def scores(counts):
        cm = counts.reshape(-1, len(models), classes, classes)
        den = cm.sum(axis=-2) + cm.sum(axis=-1)
        tp = cm.diagonal(axis1=-2, axis2=-1)
        out = np.zeros_like(tp, dtype=float)
        return np.divide(2 * tp, den, where=den != 0, out=out).mean(axis=-1)

    draws = [rng.integers(len(u), size=(REPEATS, len(u))) for u in units]
    result = [scores(cells.sum(axis=0))]
    for start in range(0, REPEATS, BATCH):
        counts = sum(u[ids[start:start+BATCH]].sum(axis=1) for u, ids in zip(units, draws))
        result.append(scores(counts))
    return pd.DataFrame(np.concatenate(result), columns=models)


def interval(diff):
    lo, hi = np.quantile(diff.iloc[1:], [0.025, 0.975])
    return {"delta": float(diff.iloc[0]), "p025": float(lo), "p975": float(hi)}


def qnli(data, directory):
    votes = pd.read_csv(directory/"budget_prob0.csv").set_index("idx").sort_index()
    assert data.index.equals(votes.index) and np.array_equal(data.gold, votes.gold)
    models = ["QNLI direct", "QNLI adapted"]
    pair = {}
    for size in (400, 1200):
        cols = [f"MiniLM+pair_{size}_{s}" for s in SEEDS]
        assert votes[cols].ge(0).all().all() and votes[cols].le(1).all().all()
        data[cols] = (votes[cols] < 0.5).astype(int)
        models.extend(cols)
        pair[size] = cols
    assert np.array_equal(data["QNLI adapted"], (votes["MiniLM+pair_4000_42"] < 0.5).astype(int))
    scores = resample(data, models, 2)
    a, b = [scores[pair[n]].mean(axis=1) for n in (400, 1200)]
    full, direct = scores["QNLI adapted"], scores["QNLI direct"]
    result = {"adapted_minus_direct": interval(full - direct),
              "400_minus_direct": interval(a - direct),
              "1200_minus_400": interval(b - a),
              "4000_minus_400": interval(full - a)}
    # Count correct answers over all five draws, never ensemble the predictions.
    def state(cols):
        count = data[cols].eq(data.gold, axis=0).sum(axis=1)
        return np.where(count == 5, 2, np.where(count == 0, 0, 1))
    u, v = state(pair[400]), state(pair[1200])
    result["transition_order"] = ["0/5 correct", "1-4/5 correct", "5/5 correct"]
    result["rows400_cols1200"] = np.bincount(3*u+v, minlength=9).reshape(3,3).tolist()
    wrong = (u == 0) & (v == 0) & data["QNLI adapted"].ne(data.gold)
    result["wrong_all_11"] = int(wrong.sum())
    result["wrong_all_11_by_label"] = data[wrong].gold.value_counts().sort_index().tolist()
    result["direct_correct_of_wrong_all_11"] = int((wrong & data["QNLI direct"].eq(data.gold)).sum())
    return result


def interviews(data, questions, raw):
    from tokenizers import Tokenizer
    qe = pd.read_parquet(raw/"qe_test.parquet").set_index("index").loc[data.index]
    qn = pd.read_parquet(raw/"qn_test.parquet").set_index("idx").loc[questions.index]
    assert np.array_equal(qe.clarity_label.map(QE.index), data.gold)
    assert np.array_equal(qn.label, questions.gold)
    groups = qe.url.str.strip().str.lower()
    word, pair = "QE uni+bigram", "QE MiniLM+pair"
    score = resample(data, [word, pair], 3, groups)
    result = {"urls": int(groups.nunique()), "tfidf_minus_pair": interval(score[word]-score[pair])}
    answer = qe.interview_answer.str.split().str.join(" ")
    labels = data.gold.groupby(answer).nunique()
    keep = answer.isin(labels[labels > 1].index)
    result["answers_with_multiple_labels"] = int(labels.gt(1).sum())
    result["rows_with_multiple_labels"] = int(keep.sum())
    for name in [word, pair]:
        varying = data[name][keep].groupby(answer[keep]).nunique().gt(1)
        result[name] = {"varying_groups": int(varying.sum()),
                        "correct": int((keep & data[name].eq(data.gold)).sum())}
    tok = Tokenizer.from_file(str(raw/"tokenizer.json"))
    tok.truncation, tok.padding = None, None
    tok = tok.compile()
    lengths = np.array([len(tok.encode(a).ids) for a in answer])
    result["over128_by_length"] = np.bincount(
        np.digitize(answer.str.split().str.len().to_numpy(), [101, 301])[lengths > 128],
        minlength=3).tolist()
    result["qnli_over128"] = int(sum(len(tok.encode(" ".join(x.split())).ids) > 128
                                    for x in qn.sentence))
    long = answer.str.split().str.len().gt(300)
    for name in [word, pair]:
        result[name]["long_answer_correct_by_class"] = [
            int((long & data.gold.eq(c) & data[name].eq(c)).sum()) for c in range(3)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--raw", type=Path, default=ROOT/"raw")
    args = parser.parse_args()
    df = pd.read_csv(args.results/"predictions.csv")
    qe, qn = align(df, "QEvasion", QE), align(df, "QNLI", QN)
    assert len(qe) == 308 and len(qn) == 1000
    report = {"paired_draws": REPEATS, "seed": SEED, "QNLI": qnli(qn, args.results)}
    files = ["qe_test.parquet", "qn_test.parquet", "tokenizer.json"]
    if all((args.raw/f).is_file() for f in files):
        report["QEvasion"] = interviews(qe, qn, args.raw)
    else:
        report["QEvasion"] = "Run restore.py for URL groups, answer texts and tokenizer."
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

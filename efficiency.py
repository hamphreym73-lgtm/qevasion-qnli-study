"""Nested label budgets on the original QNLI pool. Run main.py first."""
from lab_data import np, pd, OUT, RAW, ROOT
from models import pairs, lr, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import json

SEEDS = [7, 19, 42, 73, 101]
BUDGETS = [400, 1200, 4000]


def select(y, seed, size):
    rng = np.random.default_rng(seed)
    folds = [rng.permutation(np.flatnonzero(y == k)) for k in (0, 1)]
    return np.sort(np.concatenate([f[:size // 2] for f in folds]))


def read(part, split):
    x = pd.read_parquet(RAW / f"qn_{part}.parquet").set_index("idx")
    ids = pd.read_csv(OUT / "splits.csv").query("split == @split")
    d = x.loc[ids.row_id].copy()
    assert np.array_equal(d.label.to_numpy(), ids.label.to_numpy())
    for key, col in [("text_a", "question"), ("text_b", "sentence")]:
        d[key] = d[col].str.replace(r"\s+", " ", regex=True).str.strip()
    return d


def run():
    tr, te = read("train", "qn_train"), read("test", "qn_validation")
    assert not set(tr.text_a.str.lower()) & set(te.text_a.str.lower())
    assert not set(tr.text_b) & set(te.text_b)
    assert tr.label.value_counts().tolist() == [2000, 2000]
    print("QNLI | fit pool 4000 | evaluation 1000 | nested stratified sampling", flush=True)
    X, Z = pairs(tr)[1], pairs(te)[1]
    y, gold = tr.label.to_numpy(), te.label.to_numpy()
    joined = lambda d: d.text_a + " [SEP] " + d.text_b
    scores, indexes, votes = [], [], pd.DataFrame({"idx":te.index, "gold":gold})
    original = json.loads((OUT / "metrics.json").read_text())
    print("labels   model        runs     Accuracy        Macro-F1", flush=True)
    for n in BUDGETS:
        seeds = SEEDS if n < len(y) else [42]
        for seed in seeds:
            idx = select(y, seed, n)
            if n > 400:
                assert set(select(y, seed, 400)) <= set(idx)
            indexes.extend((n,seed,i) for i in tr.index[idx])
            vec = TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True,
                                  max_features=35000)
            A = vec.fit_transform(joined(tr.iloc[idx]))
            B = vec.transform(joined(te))
            for name, a, b in [("TF-IDF",A,B), ("MiniLM+pair",X[idx],Z)]:
                p = lr(a, y[idx]).predict_proba(b)
                pred = p.argmax(axis=1)
                votes[f"{name}_{n}_{seed}"] = p[:,0]
                cm = confusion_matrix(gold, pred)
                acc = accuracy_score(gold, pred)
                f = f1_score(gold, pred, average="macro")
                scores.append([n, name, seed, acc, f, *cm.ravel()])
                if n == 4000:
                    key = "QNLI adapted" if name == "MiniLM+pair" else "QNLI uni+bigram"
                    assert np.array_equal(cm, original[key]["cm"])
        for name in ("TF-IDF","MiniLM+pair"):
            rows = np.array([s[3:5] for s in scores if s[:2]==[n,name]])
            vals = [f"{v:.4f} +/- {sd:.4f}" if len(rows)>1 else f"{v:.4f}           "
                    for v,sd in zip(rows.mean(0),rows.std(0,ddof=1 if len(rows)>1 else 0))]
            print(f"{n:5}    {name:12} {len(rows):3}   "+"   ".join(vals),flush=True)
    df = pd.DataFrame(scores,columns="n model seed acc macro_f1 c00 c01 c10 c11".split())
    df.to_csv(OUT / "budgets.csv",index=False)
    votes.to_csv(OUT / "budget_prob0.csv",index=False,float_format="%.10f")
    pd.DataFrame(indexes,columns=["n","seed","idx"]).to_csv(OUT / "budget_ids.csv",index=False)
    print("Full-pool confusion matrices match the original experiment.")


if __name__ == "__main__":
    run()

"""Verify nested subsets, per-row predictions and reported scores without extra packages."""
import csv, math, statistics
from pathlib import Path
def check(path):
    def rows(name):
        with (path/name).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    gold={int(r["row_id"]):int(r["label"]) for r in rows("splits.csv") if r["split"]=="qn_validation"}
    fit={int(r["row_id"]):int(r["label"]) for r in rows("splits.csv") if r["split"]=="qn_train"}
    subsets={}
    for r in rows("budget_ids.csv"):
        subsets.setdefault((int(r["n"]),int(r["seed"])),set()).add(int(r["idx"]))
    for (n,seed),ids in subsets.items():
        assert len(ids)==n and sum(fit[i] for i in ids)==n//2
        if n==1200: assert subsets[400,seed]<ids<subsets[4000,42]
    votes=rows("budget_prob0.csv")
    assert len(votes)==1000 and {int(r["idx"]):int(r["gold"]) for r in votes}==gold
    scores=rows("budgets.csv")
    assert len(scores)==22
    groups={}
    for s in scores:
        k="_".join(s[x] for x in ("model","n","seed"))
        cm=[0]*4
        for r in votes:
            assert 0<=float(r[k])<=1
            cm[int(r["gold"])*2+int(float(r[k])<.5)]+=1
        assert cm==[int(s[x]) for x in ("c00","c01","c10","c11")]
        a,b,c,d=cm
        f1=a/(2*a+b+c)+d/(2*d+b+c)
        assert math.isclose(f1,float(s["macro_f1"])) and math.isclose((a+d)/1000,float(s["acc"]))
        groups.setdefault((s["n"],s["model"]),[]).append(f1)
    for k,v in groups.items():
        print(*k, round(statistics.mean(v),5), round(statistics.stdev(v),5) if len(v)>1 else "-")
    print("All 22 fits verified.")
if __name__=="__main__":
    root=Path(__file__).resolve().parent
    check(root)
    if (root/"results"/"budgets.csv").exists(): check(root/"results")

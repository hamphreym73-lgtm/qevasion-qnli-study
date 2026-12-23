"""Generate the report figures from the data and predictions."""
from lab_data import (pd, np, SEED, OUT, START, RUN, digest, log, write, perf_counter)
import json, os, sys, platform, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter
from importlib.metadata import version
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans CJK SC","DejaVu Sans"],
                     "font.size":12,"axes.spines.top":False,"axes.spines.right":False,
                     "text.color":"#173551","axes.labelcolor":"#173551",
                     "ytick.color":"#173551","xtick.color":"#173551",
                     "axes.edgecolor":"#B8C6D4","axes.unicode_minus":False})
C = ["#255B89","#168379","#B36726"]
L = ["明确回答","模糊回答","明确不答"]

def save(fig, name):
    fig.savefig(OUT / (name+".png"),dpi=220,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)

def draw(qe,results):
    _,test,train = qe
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4),layout="constrained",width_ratios=[1,1.18])
    x = np.arange(3)
    for j,d in enumerate([train,test]):
        counts = d.label.value_counts().reindex(range(3))
        v = a.bar(x+.35*(j-.5),counts/len(d)*100,width=.34,color=C[j],
                  label=["训练集","测试集"][j])
        a.bar_label(v,labels=[f"{p:.1f}%" for p in counts/len(d)*100],padding=4,fontsize=10)
    a.set(xticks=x,xticklabels=L,ylabel="样本占比（%）",ylim=(0,86))
    a.set_title("清晰度分类",loc="left",weight="bold")
    a.legend(ncol=2,frameon=False,loc="upper center",fontsize=11)
    fine = {"Explicit":"显式回答","Dodging":"回避问题","Implicit":"隐式回答",
            "General":"笼统作答","Deflection":"转移话题","Declining to answer":"拒绝回答",
            "Claims ignorance":"声称不知","Clarification":"请求澄清","Partial/half-answer":"部分回答"}
    counts = train.evasion_label.value_counts().sort_values(ascending=True)
    v = b.barh([fine[k] for k in counts.index],counts,color="#3B718F",height=.62)
    b.bar_label(v,padding=5,fontsize=11)
    b.set(xlim=(0,1240),xlabel="样本数（条）")
    b.set_title("训练集的九种回答策略",loc="left",weight="bold")
    save(fig,"labels")
    fig,axes = plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for col,a,title in zip(["text_a","text_b"],axes,["目标子问题","完整回答"]):
        data = [train.loc[train.label==k,col].str.split().str.len().to_numpy() for k in range(3)]
        a.set_xscale("log")
        plot = a.boxplot(data,orientation="horizontal",showfliers=False,patch_artist=True,
                         whis=(5,95),widths=.46,medianprops=dict(color="#142A3E",linewidth=2))
        for k,(patch,z) in enumerate(zip(plot["boxes"],data)):
            patch.set(color=C[k],alpha=.7)
            a.text(np.median(z),k+1-.32,f"{np.median(z):g}",ha="center",va="bottom",fontsize=11)
        ticks = [1,3,10,30,100] if col=="text_a" else [1,5,20,100,500,2000]
        a.set(yticks=[1,2,3],yticklabels=L,xticks=ticks,ylim=(3.55,.3),xlabel="词数（对数刻度）")
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.grid(axis="x",alpha=.18)
        a.set_title(title+" · 训练集",loc="left",weight="bold")
    save(fig,"lengths")
    fig,axes=plt.subplots(1,3,figsize=(12,3.75),layout="constrained")
    cmap=LinearSegmentedColormap.from_list("blue",["#F0F6FA","#12537E"])
    for a,key,title in zip(axes,["QE uni+bigram","QE MiniLM","QE MiniLM+pair"],
                           ["TF-IDF（1–2 元）","MiniLM","MiniLM + 句对特征"]):
        cm = np.array(results[key]["cm"])
        rat = cm / cm.sum(1,keepdims=True)
        a.imshow(rat,cmap=cmap,vmin=0,vmax=1)
        for (i,j),v in np.ndenumerate(cm):
            a.text(j,i,f"{v}\n{rat[i,j]:.1%}",ha="center",va="center",fontsize=12,
                   color="white" if rat[i,j]>.55 else "#142A3E")
        a.set(xticks=range(3),yticks=range(3),xticklabels=["明确","模糊","不答"],
              yticklabels=["明确","模糊","不答"],xlabel="预测类别")
        a.set_title(title,weight="bold",pad=10)
        a.tick_params(length=0)
    axes[0].set_ylabel("真实类别")
    save(fig,"confusion")

def finish(results,times):
    pkg = ["numpy","pandas","datasets","scikit-learn","matplotlib","onnxruntime","tokenizers","pyarrow"]
    times["total"] = perf_counter()-START
    run = dict(seed=SEED, run=RUN, pid=os.getpid(), python=sys.version.split()[0],
               os=platform.platform(), versions={p:version(p) for p in pkg},
               when=datetime.datetime.now().astimezone().isoformat(), seconds=times,
               hashes={x:digest(OUT/x) for x in ["metrics.json","metrics.csv","predictions.csv","splits.csv"]},
               models={k:[m[x] for x in ["accuracy","macro_p","macro_r","macro_f1"]] for k,m in results.items()})
    write(f"run_{RUN}.json",run)
    log(f"Run {RUN} | seed {SEED} | CPU | {times['total']:.1f} s | predictions.csv: {run['hashes']['predictions.csv'][:16]}")
    if RUN>1:
        prev = json.loads((OUT/f"run_{RUN-1}.json").read_text(encoding="utf8"))
        match = run["hashes"]==prev["hashes"]
        log(f"Recheck: metrics, splits and predictions identical = {match}")
        same = [json.loads(p.read_text(encoding="utf8")) for p in OUT.glob("run_*.json")]
        summary = {}
        for key in results:
            a = np.array([r["models"][key] for r in same])
            summary[key] = dict(mean=a.mean(axis=0).tolist(),std=a.std(axis=0).tolist())
        write("repeat.json",summary)

"""Fixed MiniLM sentence embeddings, pair features and linear baselines."""
import re
from lab_data import RAW, SEED, np, pd, OUT, write, log, digest, RUN, START, perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
import onnxruntime as ort
from tokenizers import Tokenizer

NAMES = [["Clear Reply","Ambivalent","Clear Non-Reply"],["entailment","not_entailment"]]
scores, predictions, details = {}, [], {}
tok = Tokenizer.from_file(str(RAW / "tokenizer.json"))
# Repository tokenizer.json already sets a 128-token limit and batch-longest padding.
tok = tok.compile()
opt = ort.SessionOptions()
opt.intra_op_num_threads = 6
opt.inter_op_num_threads = 1
session = ort.InferenceSession(str(RAW / "minilm.onnx"), sess_options=opt,
                               providers=["CPUExecutionProvider"])

def encode(items, batch=32):
    """Each split is encoded independently. Sort by length to minimize PAD."""
    unique = sorted(set(items), key=lambda x:(len(x),x))
    vectors = {}
    for i in range(0,len(unique),batch):
        block = unique[i:i+batch]
        tokens = tok.encode_batch(block)
        ids = np.array([x.ids for x in tokens], dtype="int64")
        mask = np.array([x.attention_mask for x in tokens], dtype="int64")
        hidden = session.run(None, {"input_ids":ids, "attention_mask":mask,
                                    "token_type_ids":np.zeros_like(ids)})[0]
        pooled = (hidden * mask[:,:,None]).sum(1) / mask.sum(1,keepdims=True)
        pooled /= np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9)
        vectors.update(zip(block, pooled))
    return np.stack([vectors[t] for t in items])

def cues(q,a):
    qwords, awords = [re.findall(r"[a-z0-9]+", x.lower()) for x in [q,a]]
    common = set(qwords) & set(awords)
    head = a.lower().replace("’","'")[:350]
    refusal = r"\b(can't|cannot|won't|not going to|no comment|decline)\b"
    uncertain = r"\b(don't know|do not know|not sure|no idea|not aware)\b"
    return [len(common)/max(len(set(qwords)),1), len(common)/max(len(set(awords)),1),
            np.log1p(len(qwords))/4, np.log1p(len(awords))/6,
            bool(re.match(r"^(yes|no|yeah|absolutely)\b",head)),
            bool(re.search(refusal,head)), bool(re.search(uncertain,head)),
            "?" in head, bool(re.search(r"\b(well|look|listen)\b",head[:30]))]

def pairs(d):
    q, a = d.text_a.tolist(), d.text_b.tolist()
    u,v = np.split(encode(q+a),2)
    base = np.hstack([u,v])
    hand = np.asarray([cues(x,y) for x,y in zip(q,a)],dtype=float)
    interaction = np.hstack([base,abs(u-v),u*v*12,(u*v).sum(1,keepdims=True),hand])
    return base, interaction

def lr(x,y):
    return LogisticRegression(alpha=1.0, class_weight="balanced", solver="lbfgs",
        max_iter=600, random_state=SEED, tol=1e-4).fit(x,y)

def evaluate(name, d, proba, clf=None, dim=0):
    y = d.label.to_numpy()
    pred = proba.argmax(1)
    assert np.allclose(proba.sum(1),1)
    p,r,f,n = precision_recall_fscore_support(y,pred,average=None,zero_division=0)
    cm = confusion_matrix(y,pred)
    labels = NAMES[int(len(n)==2)]
    acc = accuracy_score(y,pred)
    metrics = [acc,p.mean(),r.mean(),f.mean()]
    scores[name] = dict(zip(["accuracy","macro_p","macro_r","macro_f1"],metrics))
    details[name] = dict(scores[name], cm=cm.tolist(),dim=dim,
        iterations=int(clf.n_iter_.max()) if clf is not None else 0,
        classes={s:dict(p=p[j],r=r[j],f1=f[j],n=int(n[j])) for j,s in enumerate(labels)})
    log(f"{name:20s}"+"".join(f"{v:10.4f}" for v in metrics))
    for i,(idx,gold,guess) in enumerate(zip(d.row_id,y,pred)):
        record = dict(task="QEvasion" if len(n)==3 else "QNLI",model=name,
                      row_id=int(idx),gold=labels[gold],prediction=labels[guess])
        record.update({"p_"+s:proba[i,j] for j,s in enumerate(labels)})
        predictions.append(record)
    if len(n)==3:
        lengths = d.text_b.str.split().str.len().to_numpy()
        details[name]["length_accuracy"] = {}
        for key, mask in [("1-100",lengths<=100),("101-300",(lengths>100)&(lengths<=300)),
                          ("301+",lengths>300)]:
            details[name]["length_accuracy"][key] = [int(mask.sum()),int((pred[mask]==y[mask]).sum())]

def lexical(train,test,name,ngram):
    vec = TfidfVectorizer(ngram_range=(1,ngram),lowercase=True,sublinear_tf=True,
                          min_df=2,max_features=35000)
    def joined(d):
        return d.text_a+" [SEP] "+d.text_b
    x = vec.fit_transform(joined(train))
    clf = lr(x,train.label)
    evaluate(name,test,clf.predict_proba(vec.transform(joined(test))),clf,x.shape[1])
    details[name]["top_words"] = [vec.get_feature_names_out()[np.argsort(-w)[:10]].tolist()
                                   for w in clf.coef_]

def experiment(qe,qn):
    tr,te,_ = qe
    qt,qv = qn
    t = perf_counter()
    log("Model                      Acc   Macro-P   Macro-R  Macro-F1")
    evaluate("QE majority",te,np.eye(3)[np.repeat(tr.label.mode()[0],len(te))])
    lexical(tr,te,"QE unigram",1)
    lexical(tr,te,"QE uni+bigram",2)
    t1 = perf_counter()
    x,z = pairs(tr)
    y,w = pairs(te)
    head = lr(x,tr.label)
    evaluate("QE MiniLM",te,head.predict_proba(y),head,x.shape[1])
    improved = lr(z,tr.label)
    evaluate("QE MiniLM+pair",te,improved.predict_proba(w),improved,z.shape[1])
    t2 = perf_counter()
    lexical(qt,qv,"QNLI uni+bigram",2)
    _,target_test = pairs(qv)
    source_p = improved.predict_proba(target_test)
    direct = np.column_stack([source_p[:,0],source_p[:,1:].sum(axis=1)])
    evaluate("QNLI direct",qv,direct,dim=target_test.shape[1])
    _,target_train = pairs(qt)
    adapted = lr(target_train,qt.label)
    evaluate("QNLI adapted",qv,adapted.predict_proba(target_test),adapted,target_train.shape[1])
    t3 = perf_counter()
    write("metrics.json",details)
    pd.DataFrame(scores).T.to_csv(OUT/"metrics.csv",index_label="model")
    pd.DataFrame(predictions).to_csv(OUT/"predictions.csv",index=False,float_format="%.10f")
    indexes = []
    for k,d in zip(["qe_train","qe_test","qn_train","qn_validation"],[tr,te,qt,qv]):
        indexes.extend([dict(split=k,row_id=int(i),label=int(l)) for i,l in zip(d.row_id,d.label)])
    pd.DataFrame(indexes).to_csv(OUT/"splits.csv",index=False)
    return details, dict(lexical=t1-t,qe_encoder_lr=t2-t1,transfer=t3-t2)


from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request as http
import hashlib, json, datetime, time, sys, traceback, os

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
MODEL = 'sentence-transformers/paraphrase-MiniLM-L3-v2'
QE = 'ailsntua/QEvasion'
QN = 'nyu-mll/glue'
HF = "https://huggingface.co"
files = {
    'qe_train.parquet': ('datasets/'+QE, 'data/train-00000-of-00001.parquet'),
    'qe_test.parquet': ('datasets/'+QE, 'data/test-00000-of-00001.parquet'),
    'qn_train.parquet': ('datasets/'+QN, 'qnli/train-00000-of-00001.parquet'),
    'qn_test.parquet': ('datasets/'+QN, 'qnli/validation-00000-of-00001.parquet'),
    'tokenizer.json': (MODEL, 'tokenizer.json'),
    'minilm.onnx': (MODEL, 'onnx/model_quint8_avx2.onnx'),
}
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
def log(*msg):
    line = " ".join(str(m) for m in msg)
    print(line, flush=True)
    with (ROOT/'download.log').open('a', encoding='utf-8') as f:
        f.write(now()+' '+line+'\n')

def get(url, timeout=45):
    req = http.Request(url,headers={'User-Agent':'NLP-course-lab/1.0'})
    return http.urlopen(req,timeout=timeout)

def check_data(name,p):
    with p.open("rb") as f: start = f.read(5)
    if name.endswith('parquet'): assert start[:4]==b'PAR1' and p.stat().st_size>50000
    if name.endswith('onnx'): assert p.stat().st_size>16000000 and start[:1]==b'\x08'
    if name.endswith('json'): assert 'model' in json.loads(p.read_bytes())

def fetch(name):
    repo, path = files[name]
    dest = RAW/name
    existing = RAW/(name+'.meta')
    if dest.exists() and existing.exists():
        check_data(name,dest)
        return
    url = f'{HF}/{repo}/resolve/main/{path}'
    for i in range(3):
        try:
            tmp = RAW/(name+'.part')
            with get(url+('' if not i else '?download=true'),65) as f, tmp.open('wb') as out:
                while buf:=f.read(256*1024): out.write(buf)
            check_data(name,tmp)
            tmp.replace(dest)
            info = dict(url=url, time=now(), sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                        bytes=dest.stat().st_size)
            existing.write_text(json.dumps(info,indent=2))
            log('OK',name,info['bytes'],info['sha256'][:12])
            return
        except Exception as e:
            log('attempt',i+1,name,str(e)[:180])
            time.sleep(1+i)
def version(repo):
    try:
        url=HF+'/api/'+(('models/'+repo) if repo==MODEL else repo)
        data = json.load(get(url,25))
        (RAW/(repo.split('/')[-1]+'.version')).write_text(data['sha'])
        log(repo,data['sha'])
    except Exception as e: log('API',repo,str(e)[:160])
def main():
    RAW.mkdir(exist_ok=True)
    log("Python",sys.version.split()[0], 'download starting')
    with ThreadPoolExecutor(max_workers=6) as th:
        tasks = [th.submit(fetch,k) for k in files]
        tasks.extend(th.submit(version,k) for k in ['datasets/'+QE,'datasets/'+QN,MODEL])
        for t in tasks: t.result()
    log('Available files', sum((RAW/k).exists() for k in files),'of',len(files))
if __name__=='__main__':
    main()

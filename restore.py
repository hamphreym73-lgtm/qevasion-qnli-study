"""Fetch the six original input files by revision, verifying each downloaded byte stream."""
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from download import ROOT, RAW, files, get, check_data, now, HF

def matches(p, meta):
    return (p.is_file() and p.stat().st_size == meta['bytes']
            and sha256(p.read_bytes()).hexdigest() == meta['sha256'])

def restore(directory=RAW, manifest=ROOT/'sources.json'):
    info = json.loads(manifest.read_text(encoding='utf8'))
    directory.mkdir(exist_ok=True)
    for name, (repo, path) in files.items():
        dst = directory / name
        record = info[name]
        revision = info['revision'][repo.split('/')[-1]]
        url = f'{HF}/{repo}/resolve/{revision}/{path}'
        if dst.exists() and not matches(dst, record):
            raise ValueError(f'Unexpected local file. Move it aside before retrying: {dst}')
        if not dst.exists():
            tmp = directory / (name + '.download')
            for source in [url, url+'?download=true', f'{HF}/{repo}/resolve/main/{path}']:
                try:
                    with get(source, 100) as resp, tmp.open('wb') as out:
                        copyfileobj(resp, out, length=262144)
                    if not matches(tmp, record):
                        raise ValueError(f'Unexpected SHA-256 for {name}')
                    check_data(name, tmp)
                    tmp.replace(dst)
                    meta = dict(record, url=source, time=now())
                    break
                except (OSError, ValueError, AssertionError) as error:
                    print(f'{name} - {error}', flush=True)
                    tmp.unlink(missing_ok=True)
            else:
                raise RuntimeError(f'Unable to restore {name}. Check access to huggingface.co.')
        else:
            meta = dict(record, verified_at=now())
        check_data(name, dst)
        (directory/(name+'.meta')).write_text(json.dumps(meta, indent=2), encoding='utf8')
        print(f'OK  {name}  {record["bytes"]:,} bytes', flush=True)
    for key, revision in info['revision'].items():
        (directory / (key+'.version')).write_text(revision, encoding='utf8')
    print('All six inputs verified. Run main.py in PyCharm.')

if __name__ == '__main__':
    restore()

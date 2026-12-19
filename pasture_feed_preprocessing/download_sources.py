"""Download a pinned manifest without replacing verified source bytes.

Usage: python download_sources.py --root .. [--max-bytes 800000000]
URLs/checksums are in metadata/download_requests.json. Large archives remain
listed as deferred_size, rather than being misreported as access failures.
"""
from pathlib import Path
import argparse, concurrent.futures, datetime, hashlib, json, urllib.request

def digest(path, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def download(row, root, max_bytes):
    r=dict(row); p=root/r['path']; p.parent.mkdir(parents=True,exist_ok=True)
    r['checked_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    if int(r.get('expected_bytes',0))>max_bytes:
        r['status']='deferred_size'; return r
    try:
        checksum=r.get('checksum')
        if p.exists() and (not checksum or digest(p,checksum.split(':')[0])==checksum.split(':')[1]):
            r['status']='reused_verified' if checksum else 'reused_local'
        else:
            req=urllib.request.Request(r['url'],headers={'User-Agent':'SEEDS research data preparation/1.0'})
            with urllib.request.urlopen(req,timeout=60) as response, open(str(p)+'.part','wb') as out:
                n=0
                while True:
                    b=response.read(1024*1024)
                    if not b: break
                    n+=len(b)
                    if n>max_bytes: raise ValueError('File exceeded configured download size limit')
                    out.write(b)
            Path(str(p)+'.part').replace(p); r['status']='downloaded'
        if r.get('expected_bytes') and p.stat().st_size!=r['expected_bytes']:
            raise ValueError('Published file size mismatch')
        if checksum and digest(p,checksum.split(':')[0])!=checksum.split(':')[1]:
            raise ValueError('Published checksum mismatch')
        r.update(bytes=p.stat().st_size,sha256=digest(p))
    except Exception as e:
        r['status']='download_failed'; r['error']=str(e)
        Path(str(p)+'.part').unlink(missing_ok=True)
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--max-bytes',type=int,default=1_600_000_000);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--source-id',action='append')
    a=ap.parse_args(); rows=json.loads((a.root/'metadata/download_requests.json').read_text())
    if a.source_id:rows=[r for r in rows if r['source_id'] in a.source_id]
    results=[]
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        futures=[pool.submit(download,r,a.root,a.max_bytes) for r in rows]
        for f in concurrent.futures.as_completed(futures):
            r=f.result();results.append(r)
            print(r['status'],r['path'],r.get('bytes',r.get('error','')),flush=True)
            (a.root/'metadata/download_receipt.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0
if __name__=='__main__':raise SystemExit(main())

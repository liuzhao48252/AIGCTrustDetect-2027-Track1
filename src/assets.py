"""Provision and verify public inputs for a fresh checkout. No upload or model calls."""
from pathlib import Path
import hashlib, json, shutil, sys, urllib.request
ROOT=Path(__file__).resolve().parents[1]
BASE='https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/'
DATA={
    'task1-training-v1/train.json':'621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b',
    'task1-phase2-v1/testp2.json':'755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139'
}
def verify(path,digest):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError(f'Bad SHA256 for {path.name}')
def fetch(url,path,digest,offline):
    if not path.exists() and not offline:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.part')
        with urllib.request.urlopen(url,timeout=240) as response,tmp.open('wb') as out:
            shutil.copyfileobj(response,out)
        verify(tmp,digest)
        tmp.replace(path)
    verify(path,digest)
    print('Verified',path.relative_to(ROOT))
def provision(offline=True,include_test=False):
    for k,digest in DATA.items():
        if 'phase2' in k and not include_test:continue
        fetch(BASE+k,ROOT/'input'/k.split('/')[-1],digest,offline)
    for key in ['mini','xlmr']:
        meta=json.loads((ROOT/'evidence'/('weights_'+key+'.json')).read_text(encoding='utf8'))
        for file,digest in meta['sha256'].items():
            url='https://huggingface.co/'+meta['model']+'/resolve/'+meta['revision']+'/'+file
            fetch(url,ROOT/'weights'/key/file,digest,offline)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--download',action='store_true',help='Get missing assets from the official URLs')
    p.add_argument('--include-test',action='store_true',help='Also fetch/check the Phase 2 file')
    args=p.parse_args()
    provision(not args.download,args.include_test)

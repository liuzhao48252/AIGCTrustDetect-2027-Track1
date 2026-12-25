"""Check Phase 2 predictions locally. Optionally check the complete competition ZIP."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def strict(obj):
    if len(obj)!=len(dict(obj)):raise ValueError('Duplicate JSON keys')
    return dict(obj)
def check(test,pred):
    if not __debug__:raise ValueError('Do not use -O')
    assert hashlib.sha256(test).hexdigest()=='755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139'
    inputs,rows=[json.loads(b.decode('utf-8'),object_pairs_hook=strict) for b in (test,pred)]
    assert type(rows)==list and len(rows)==len(inputs)==1000
    ids=set()
    for a,b in zip(inputs,rows):
        assert set(a)=={'id','text'} and set(b)=={'id','label'}
        assert type(a['id'])==type(b['id']) and a['id']==b['id'] and a['id'] not in ids
        ids.add(a['id'])
        assert type(b['label'])==int and 0<=b['label']<=2
    print('PASS 1000 unique IDs, original type and order, integer labels and exact keys')
    print('Prediction SHA-256',hashlib.sha256(pred).hexdigest())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--test',type=Path,default=ROOT/'input/testp2.json')
    p.add_argument('--prediction',type=Path,default=ROOT/'output/prediction.json')
    p.add_argument('--zip',type=Path)
    args=p.parse_args()
    b=args.prediction.read_bytes()
    check(args.test.read_bytes(),b)
    if args.zip:
        with zipfile.ZipFile(args.zip) as z:
            assert sorted(z.namelist())==['github_url.txt','prediction.json','technical_report.pdf']
            assert z.testzip() is None and z.read('prediction.json')==b
            f=z.read('technical_report.pdf')
            assert f.startswith(b'%PDF-') and f.rstrip().endswith(b'%%EOF') and f==(ROOT/'technical_report.pdf').read_bytes()
            url=z.read('github_url.txt').decode('utf8')
            assert re.fullmatch(r'https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+\n?',url)
            print('PASS file set, CRCs, identical report and repository URL syntax')
if __name__=='__main__':main()

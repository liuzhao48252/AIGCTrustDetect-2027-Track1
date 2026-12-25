from data import *
import argparse,csv,functools,shutil
sys.path.insert(0,str(ROOT/'tools'/'py'))


def rd(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def writecsv(path,header,items):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(items)
    temp.replace(path)

def stablejs(path,obj):
    dest=Path(path)
    if dest.exists():assert rd(dest)==json.loads(json.dumps(obj)),path
    else:js(dest,obj)

def protected():
    assert __debug__ and sha('evidence/model_lock.json')=='727f27ea8d613ea27c23409bc6723252a5e9665cc659083b292731a97cd3cebb'
    return rd('evidence/model_lock.json')

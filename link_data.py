"""取 LINK 公开会话并验证 DANDI 的文件摘要，只保留压缩后的解码输入与标签。"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import io

import h5py
import numpy as np
import requests

ROOT = Path('round3')
CACHE = ROOT/'cache'
SPLIT = json.loads((ROOT/'split.json').read_text())
BASE = 'https://api.dandiarchive.org/api/dandisets/001201/versions/0.261026.1912/assets/'
days = [r['day'] for group in SPLIT.values() for r in group]
assert len(set(days)) == len(days) == 29 and days == sorted(days)
assert days[0] >= '20210101' and days[8] < '20210401' <= days[9]


def fetch(row):
    path = CACHE/(row['day']+'.npz')
    if path.exists():
        return
    url = BASE+row['id']+'/'
    for attempt in range(3):
        try:
            meta = requests.get(url, timeout=40)
            meta.raise_for_status()
            sha = meta.json()['digest']['dandi:sha2-256']
            assert meta.json()['path'] == row['path']
            r = requests.get(url+'download/', timeout=120)
            r.raise_for_status()
            if len(r.content)!=row['size'] or hashlib.sha256(r.content).hexdigest()!=sha:
                raise ValueError('DANDI digest mismatch '+row['day'])
            break
        except requests.RequestException:
            if attempt==2:
                raise
            time.sleep(2**attempt)
    with h5py.File(io.BytesIO(r.content),'r') as f:
        a = f['analysis']
        t = a['ThresholdCrossings/timestamps'][:]
        x = a['ThresholdCrossings/data'][:]
        y = np.column_stack([a[k+'/data'][:].ravel() for k in ('index_velocity','mrs_velocity')])
        for k in ('index_velocity','mrs_velocity'):
            np.testing.assert_allclose(a[k+'/timestamps'][:],t,rtol=0,atol=1e-6)
        assert x.shape==(len(t),96) and y.shape==(len(t),2)
        assert np.isfinite(t).all() and np.isfinite(y).all()
        assert (x>=0).all() and (x<256).all() and (x==np.floor(x)).all()
        starts = np.flatnonzero((np.diff(t)<.015)|(np.diff(t)>.025))+1
        style = f['intervals/trials/target_style'][0].decode()
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,x=x.astype('uint8'),y=y,starts=starts,sha=sha,style=style)
    tmp.replace(path)
    print(row['day'],'verified',flush=True)


def prepare(roles, split=SPLIT):
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,[r for role in roles for r in split[role]]))


if __name__=='__main__':
    prepare(['train','valid'])

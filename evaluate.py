"""Reconstruct only public DANDI 000953 runs and match the pinned BrainPilotBench array hashes."""
import io
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import requests
import torch
from threadpoolctl import threadpool_limits

from train import SOURCE, checked, features, load_entry, metrics


class RangeFile(io.RawIOBase):
    """Read only the required HDF5 blocks. The broadband signals are unused."""
    def __init__(self, row):
        self.size = row['source_bytes']
        self.pos = 0
        self.url = f"https://api.dandiarchive.org/api/assets/{row['source_asset_id']}/download/"
        self.blocks = {}
        self.session = requests.Session()
        self.session.mount('https://', requests.adapters.HTTPAdapter(max_retries=3))

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0,self.pos,self.size][whence]+offset
        return self.pos

    def readinto(self, buf):
        count = 0
        while count < len(buf) and self.pos < self.size:
            start = self.pos // 131072 * 131072
            end = min(start+131072,self.size)-1
            if start not in self.blocks:
                with self.session.get(self.url, headers={'Range':f'bytes={start}-{end}'},
                                      timeout=45, stream=True) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise IOError(f'Unexpected range response {r.status_code} {start}')
                    self.url = r.url
                    self.blocks[start] = r.content
                    if len(self.blocks[start])!=end-start+1:
                        raise IOError('short block')
            n = min(len(buf)-count,end+1-self.pos)
            buf[count:count+n] = self.blocks[start][self.pos-start:self.pos-start+n]
            self.pos += n
            count += n
        return count

    def close(self):
        self.session.close()
        super().close()


def reconstruct(row):
    with RangeFile(row) as raw, h5py.File(raw,'r') as f:
        series = f['acquisition/finger_vel']
        t = series[next(iter(series))]['timestamps'][:]
        y = np.stack([series[k]['data'][:] for k in series],axis=1).astype(float)
        mask = f['acquisition/eval_mask/data'][:].astype(bool)
        times = f['units/spike_times'][:]
        ends = f['units/spike_times_index'][:]
    # Match the native 20 ms bin convention, dropping bins that span gaps.
    right = t + .02
    gaps = np.flatnonzero((np.diff(right)>.02) & ~np.isclose(np.diff(right),.02))+1
    edges = np.r_[right[0]-.02, np.insert(right,gaps,right[gaps]-.02)]
    leftover = gaps+np.arange(len(gaps))
    neurons = np.split(times,ends[:-1].astype(int))
    x = np.stack([np.delete(np.histogram(spikes,bins=edges)[0],leftover) for spikes in neurons],axis=1)
    for name, array in [('x',x.astype('uint8')),('y',y),('mask',mask)]:
        buf = io.BytesIO()
        np.save(buf,array,allow_pickle=False)
        if hashlib.sha256(buf.getvalue()).hexdigest()!=row['files'][name+'.npy']['sha256']:
            raise ValueError(f"{row['id']} mismatch: {name}")
    print(row['id'],row['session_id'],'x, y, mask verified',flush=True)
    return row['session_id'],x,y,mask


def contract():
    blob = checked(SOURCE+'contract.json','d9194451b26c13d5e08cdebc49dbec5e03bbf7bc80c8b7f603b1462dc3c5a9a4')
    return json.loads(blob)['exported_runs']


def entries(folder):
    models = {}
    for i in (1,2,3):
        for family in ('astra', 'claude'):
            key = f'{family}_{i}'
            info = json.loads((folder/(key+'.json')).read_text())
            if info.get('failure'):
                raise ValueError(f'failed submission {key}')
            file = Path('submissions')/(key+'.py')
            weights = folder/(key+'.pt')
            if (hashlib.sha256(file.read_bytes()).hexdigest()!=info['sha256'] or
                    hashlib.sha256(weights.read_bytes()).hexdigest()!=info['weights_sha256']):
                raise ValueError(f'unfrozen submission {key}')
            net = load_entry(key).Model()
            net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
            models[key] = net.eval()
    return models


@torch.inference_mode()
def stream(x, models, fit):
    # Each model receives a private copy of the current window. Cold start at every run.
    coef, bias, mu, sigma = (fit[k] for k in ('coef','intercept','mean','scale'))
    preds = {k: np.empty((len(x),2)) for k in ['ridge', *models]}
    elapsed = {k: [] for k in preds}
    recent, history = np.zeros((250,96)), np.zeros((98,32),dtype='float32')
    for i,frame in enumerate(x):
        start = time.perf_counter_ns()
        recent[:-1] = recent[1:]
        recent[-1] = frame
        used = recent[-min(i+1,250):]
        center, spread = used.mean(0), np.sqrt(used.var(0)+.02)
        bins = recent[-20:].reshape(5,4,96).mean(1)[::-1]
        p = coef @ ((bins-center)/spread).ravel() + bias
        preds['ridge'][i] = p
        elapsed['ridge'].append(time.perf_counter_ns()-start)
        history[:,:-1] = history[:,1:]
        history[:96,-1] = (frame-center)/spread
        history[96:,-1] = (p-mu)/sigma
        window = torch.frombuffer(history,dtype=torch.float32).view(1,98,32)
        shared = time.perf_counter_ns()-start
        for key,model in models.items():
            start = time.perf_counter_ns()
            value = model(window.clone())[0]
            preds[key][i] = np.array(value.tolist())*sigma+mu
            elapsed[key].append(shared+time.perf_counter_ns()-start)
    np.testing.assert_allclose(preds['ridge'],features(x)[1]@coef.T+bias,atol=1e-10)
    return preds, elapsed


def evaluate(folder):
    torch.set_num_threads(1)
    models = entries(folder)
    fit = dict(np.load(folder/'ridge.npz',allow_pickle=False))
    data = [r for r in contract() if r['role']=='test']
    assert len(data)==6
    days = sorted({r['session_id'] for r in data})
    assert days == ['2020-10-30','2020-11-18','2020-11-19','2020-11-24']
    result = {k: {'days':{}} for k in ['ridge', *models]}
    timings = {k: [] for k in result}
    for day in days:
        labels = []
        predicted = {k: [] for k in result}
        for row in (r for r in data if r['session_id']==day):
            _, x, y, mask = reconstruct(row)
            batch, times = stream(x,models,fit)
            labels.append(y[mask])
            for key in result:
                predicted[key].append(batch[key][mask])
                timings[key].extend(times[key])
        assert len(labels) == sum(r['session_id']==day for r in data)
        for key in result:
            result[key]['days'][day] = metrics(np.vstack(labels),np.vstack(predicted[key]),fit['threshold'])
    for key,obj in result.items():
        scores = list(obj['days'].values())
        assert len(timings[key]) == sum(r['files']['x.npy']['shape'][0] for r in data)
        obj['r2'] = float(np.mean([s['r2'] for s in scores]))
        obj['peak_mae'] = float(np.mean([s['peak_mae'] for s in scores]))
        obj['worst'] = min(s['r2'] for s in scores)
        obj['p99_ms'] = float(np.percentile(timings[key],99)/1e6)
        obj['over_20ms'] = sum(t>=20_000_000 for t in timings[key])
        print(key, {k:round(v,6) for k,v in obj.items() if k!='days'},flush=True)
    (folder/'test.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate(Path(sys.argv[1] if len(sys.argv)>1 else 'runs'))

"""M2 common runner. Run from the directory containing submissions/."""
import argparse
import hashlib
import importlib.util
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

SOURCE = 'https://raw.githubusercontent.com/NeuroAIHub/BrainPilotBench/7f85fcd8d334cdc673d452ce12e519edc1e865fb/tasks/intracortical/falcon-m2-finger-velocity/'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True


def checked(url, sha):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if hashlib.sha256(r.content).hexdigest() != sha:
        raise ValueError(f'SHA256 mismatch: {url}')
    return r.content


def public_runs():
    lock = checked(SOURCE+'data.lock', '6ce374f87d8547fd3cb5129c07f7bc8962bcac0d3226b5539083164ab3e04929')
    files = [f for f in json.loads(lock)['datasets'] if f['scope']=='public' and f['path'].startswith(('train/', 'valid/'))]

    def fetch(f):
        url = f['uri'].replace('hf://', 'https://huggingface.co/').replace('@', '/resolve/')
        raw = checked(url, f['sha256'])
        return f['path'], json.loads(raw) if f['format']=='json' else np.load(io.BytesIO(raw), allow_pickle=False)

    with ThreadPoolExecutor(4) as pool:
        data = dict(pool.map(fetch, files))
    def runs(role):
        return [(r['session_id'], *(data[role+'/'+r['files'][k+'.npy']['path']] for k in ('x','y','mask')))
                for r in data[role+'/manifest.json']['runs']]
    return runs('train'), runs('valid')


def features(x):
    x = x.astype(float)
    t = np.arange(1, len(x)+1)
    lo = (t-250).clip(0)
    n = (t-lo)[:, None]
    s = np.vstack((np.zeros((1,96)), x.cumsum(0)))
    sq = np.vstack((np.zeros((1,96)), (x*x).cumsum(0)))
    mean = (s[t]-s[lo])/n
    scale = np.sqrt((sq[t]-sq[lo])/n - mean**2 + 0.02)
    history = [(s[(t-k).clip(0)]-s[(t-k-4).clip(0)])/4 for k in range(0,20,4)]
    return (x-mean)/scale, np.hstack([(h-mean)/scale for h in history])


def tensor(a):
    # 本机 PyTorch 2.2 的 NumPy 接口与 NumPy 2 不兼容，使用标准缓冲区接口。
    a = np.ascontiguousarray(a, dtype=np.float32)
    return torch.frombuffer(a, dtype=torch.float32).reshape(a.shape).to(DEVICE)


def windows(x, ridge, mean, scale):
    z, history = features(x)
    prior = (ridge.predict(history)-mean)/scale
    seq = tensor(np.vstack([np.zeros((31,98)), np.hstack([z,prior])]))
    return seq.unfold(0,32,1)


def metrics(y, p, threshold):
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError('invalid predictions')
    fast = np.abs(y) > threshold
    return dict(r2=float(r2_score(y,p,multioutput='variance_weighted')),
                peak_mae=float(np.abs(y-p)[fast].mean()), n=len(y), fast=int(fast.sum()))


def load_entry(name):
    path = Path('submissions')/(name+'.py')
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_one(mod, X, Y, seed):
    torch.manual_seed(seed)
    model = mod.Model().to(DEVICE)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params > 60000:
        raise ValueError(f'{params} trainable parameters')
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,12*((len(Y)+1023)//1024),eta_min=.00015)
    order = torch.Generator(device=DEVICE).manual_seed(seed)
    losses = []
    for _ in range(12):
        total = 0.
        for idx in torch.randperm(len(Y),device=DEVICE,generator=order).split(1024):
            opt.zero_grad(set_to_none=True)
            pred = model(X[idx])
            if pred.shape != Y[idx].shape:
                raise ValueError('output shape')
            cost = mod.loss(pred,Y[idx])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            sched.step()
            total = total + cost.detach()*len(idx)
        losses.append(float(total/len(Y)))
        if not np.isfinite(losses[-1]):
            raise ValueError('nonfinite loss')
    return model.eval(), params, losses


@torch.inference_mode()
def predict(model, w, mean, scale):
    z = torch.cat([model(batch.contiguous()) for batch in w.split(1024)])
    if z.shape != (len(w),2) or not torch.isfinite(z).all():
        raise ValueError('invalid predictions')
    return np.array(z.tolist())*scale+mean


@torch.inference_mode()
def latency(model, sample):
    model = model.cpu()
    sample = sample[:1100].cpu().contiguous()
    times = []
    for x in sample:
        t = time.perf_counter_ns()
        model(x[None])
        times.append((time.perf_counter_ns()-t)/1e6)
    return float(np.percentile(times[100:],99))


def main(names, out):
    out.mkdir(exist_ok=True)
    train, valid = public_runs()
    _, x, y, m = valid[0]
    raw_y = np.vstack([y0[mask] for _,_,y0,mask in train])
    mean, scale = raw_y.mean(0), raw_y.std(0)
    threshold = np.percentile(abs(raw_y),95,axis=0)
    ridge = Ridge(alpha=10000,solver='cholesky').fit(
        np.vstack([features(x0)[1][mask] for _,x0,_,mask in train]),raw_y)
    val = windows(x,ridge,mean,scale)
    baseline = metrics(y[m],ridge.predict(features(x)[1])[m],threshold)
    np.testing.assert_allclose(baseline['r2'],.237106,atol=1e-6)
    torch.testing.assert_close(windows(x[:307],ridge,mean,scale),val[:307])
    assert not val[0,:,:31].any() and int(m.sum())==17782
    gpu = torch.cuda.get_device_name() if DEVICE=='cuda' else 'CPU'
    print(gpu, torch.__version__, 'Ridge', baseline, flush=True)
    np.savez(out/'ridge.npz',coef=ridge.coef_,intercept=ridge.intercept_,mean=mean,scale=scale,threshold=threshold)
    X = torch.cat([windows(x0,ridge,mean,scale)[torch.tensor(mask.tolist(),device=DEVICE)] for _,x0,_,mask in train])
    Y = tensor((raw_y-mean)/scale)
    assert len(X)==len(Y)
    for name in names:
        seed = 2400+int(name[-1])
        file = Path('submissions')/(name+'.py')
        info = dict(name=name, seed=seed, device=gpu, torch=str(torch.__version__), baseline=baseline,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        start=time.perf_counter()
        try:
            model, params, losses = train_one(load_entry(name), X, Y, seed)
            pred = predict(model,val,mean,scale)
            info.update(valid=metrics(y[m],pred[m],threshold), params=params, losses=losses,
                        train_valid_seconds=round(time.perf_counter()-start,2))
            info['cpu_model_p99_ms'] = latency(model,val)
            weights = out/(name+'.pt')
            torch.save(model.state_dict(), weights)
            info['weights_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
        except Exception as e:
            info['failure'] = f'{type(e).__name__}: {e}'
        print(name,info,flush=True)
        (out/(name+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('names',nargs='*',default=[f'{a}_{i}' for i in (1,2,3) for a in ('astra','claude')])
    parser.add_argument('--out',type=Path,default=Path('runs'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.names,args.out)

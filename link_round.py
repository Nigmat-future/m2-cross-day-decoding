"""LINK date transfer. Train on early data only and freeze parameters before testing."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from iterate import SEEDS, digest
from link_data import CACHE, ROOT, SPLIT, prepare
from train import DEVICE, features, latency, load_entry, metrics, predict, tensor, train_one, windows

NAMES = ('astra_v3', 'claude_v3', 'astra_v2', 'claude_v2')
CONTROLS = ()


def peaks(y, threshold, breaks):
    """只由计分器按方向、阈值与记录断点划分事件。并列峰取首次。"""
    sign = np.where(np.abs(y)>threshold, np.sign(y), 0)
    events = []
    for col, direction in enumerate(sign.T):
        cut = np.r_[True, direction[1:]!=direction[:-1], True]
        cut[breaks] = True
        bounds = np.flatnonzero(cut)
        for i,j in zip(bounds[:-1],bounds[1:]):
            if direction[i]:
                events.append((i+np.abs(y[i:j,col]).argmax(),col))
    if not events:
        raise ValueError('No high-speed events on this date')
    return tuple(np.array(events).T)


def score(y, p, threshold, events):
    result = metrics(y,p,threshold)
    if events is not None:
        v, pred = y[events], p[events]
        amp = np.abs(v)
        gap = amp - np.maximum(np.sign(v)*pred,0)
        result.update(events=len(v), deficit=float(gap.clip(min=0).sum()/amp.sum()),
                      overshoot=float((-gap).clip(min=0).sum()/amp.sum()),
                      event_mae=float(np.abs(v-pred).mean()))
    return result


def check_peaks():
    y = np.array([[0,2],[3,0],[3,0],[-4,0],[-2,0],[1,0]],float)
    threshold = np.array([1,1])
    events = peaks(y,threshold,[4])
    assert list(zip(*events))==[(1,0),(3,0),(4,0),(0,1)]
    pred = y.copy()
    pred[events] = [1,-5,2,2]
    s = score(y,pred,threshold,events)
    np.testing.assert_allclose([s['deficit'],s['overshoot'],s['event_mae']],[4/11,1/11,7/4])


def session(row):
    with np.load(CACHE/(row['day']+'.npz'),allow_pickle=False) as f:
        x,y = f['x'],f['y']
        return np.split(x,f['starts']), y, dict(sha256=str(f['sha']),style=str(f['style']),n=len(y))


def fit():
    prepare(['train', 'valid'], SPLIT)
    xs, ys, sources = [], [], {}
    for row in SPLIT['train']:
        parts, y, sources[row['day']] = session(row)
        xs.extend(parts)
        ys.append(y)
    Y = np.vstack(ys)
    mean, scale = Y.mean(0), Y.std(0)
    threshold = np.percentile(np.abs(Y),95,axis=0)
    ridge = Ridge(alpha=10000,solver='cholesky').fit(np.vstack([features(x)[1] for x in xs]),Y)
    baseline = Path('round3/baseline.npz') if CONTROLS else ROOT/'baseline.npz'
    if CONTROLS:
        with np.load(baseline,allow_pickle=False) as old:
            for key,value in zip(('coef','intercept','mean','scale','threshold'),
                                 (ridge.coef_,ridge.intercept_,mean,scale,threshold)):
                np.testing.assert_allclose(old[key],value,rtol=1e-6,atol=1e-9)
            ridge.coef_,ridge.intercept_ = old['coef'],old['intercept']
            mean,scale,threshold = old['mean'],old['scale'],old['threshold']
    else:
        np.savez(baseline,coef=ridge.coef_,intercept=ridge.intercept_,
                 mean=mean,scale=scale,threshold=threshold)
    X = torch.cat([windows(x,ridge,mean,scale) for x in xs])
    targets = tensor((Y-mean)/scale)
    valid = SPLIT['valid'][0]
    parts, y, sources[valid['day']] = session(valid)
    w = torch.cat([windows(x,ridge,mean,scale) for x in parts])
    ref = np.vstack([ridge.predict(features(x)[1]) for x in parts])
    assert len(w)==len(y) and len(X)==len(targets)
    torch.testing.assert_close(w[:400],windows(parts[0][:400],ridge,mean,scale))
    assert not w[0,:,:31].any()
    device = torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE
    log = dict(sources=sources, device=device, torch=str(torch.__version__),
               ridge=metrics(y,ref,threshold), n_train=len(Y),entries={},
               baseline_sha=digest(baseline),split_sha=digest(ROOT/'split.json'))
    if CONTROLS:
        old = json.loads(Path('round3/train.json').read_text())
        assert old['sources']==sources and old['baseline_sha']==log['baseline_sha']
        log['controls'] = {k:v for k,v in old['entries'].items() if k.split('-')[0] in CONTROLS}
    print('Training',device,len(Y),len(y),log['ridge'],flush=True)
    for seed in SEEDS:
        for name in NAMES:
            key = f'{name}-{seed}'
            output = ROOT/(key+'.pt')
            source = Path('submissions')/(name+'.py')
            start = time.perf_counter()
            model, params, losses = train_one(load_entry(name),X,targets,seed)
            pred = predict(model,w,mean,scale)
            scores = metrics(y,pred,threshold)
            duration = time.perf_counter()-start
            p99 = latency(model,w)
            torch.save(model.state_dict(),output)
            log['entries'][key] = dict(params=params,train_valid_seconds=round(duration,2),
                model_p99_ms=p99,losses=losses,valid=scores,source_sha=digest(source),
                weights_sha=digest(output))
            print(key,params,scores,round(p99,3),'ms',flush=True)
            (ROOT/'train.json').write_text(json.dumps(log,indent=2,allow_nan=False),encoding='utf8')
    print('FROZEN',digest(ROOT/'train.json'),flush=True)


def test():
    log = json.loads((ROOT/'train.json').read_text())
    baseline = Path('round3/baseline.npz') if CONTROLS else ROOT/'baseline.npz'
    assert log['split_sha']==digest(ROOT/'split.json') and log['baseline_sha']==digest(baseline)
    fit = dict(np.load(baseline,allow_pickle=False))
    mean, scale, threshold = fit['mean'], fit['scale'], fit['threshold']
    ridge = Ridge()
    ridge.coef_, ridge.intercept_ = fit['coef'],fit['intercept']
    ridge.n_features_in_ = ridge.coef_.shape[1]
    models = {}
    for name in NAMES + CONTROLS:
        for seed in SEEDS:
            k = f'{name}-{seed}'
            path = (Path('round3') if name in CONTROLS else ROOT)/(k+'.pt')
            row = log['controls' if name in CONTROLS else 'entries'][k]
            assert row['weights_sha']==digest(path)
            assert row['source_sha']==digest(Path('submissions')/(name+'.py'))
            net = load_entry(name).Model()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models[k] = net.to(DEVICE).eval()
    assert len(models)==12 and len(log['sources'])==9
    prepare(['test'], SPLIT)
    report = {}
    for row in SPLIT['test']:
        day = row['day']
        assert day not in report and day not in log['sources']
        parts, y, info = session(row)
        w = torch.cat([windows(x,ridge,mean,scale) for x in parts])
        assert len(w)==len(y)
        ref = np.vstack([ridge.predict(features(x)[1]) for x in parts])
        events = peaks(y,threshold,np.cumsum([len(x) for x in parts])[:-1]) if CONTROLS else None
        scores = {'ridge':score(y,ref,threshold,events)}
        for k, net in models.items():
            p = predict(net,w,mean,scale)
            # 单独重算前 37 帧，防止对同批后续样本的依赖。
            np.testing.assert_allclose(p[:37],predict(net,w[:37],mean,scale),rtol=1e-4,atol=2e-6)
            scores[k] = score(y,p,threshold,events)
        report[day] = dict(**info,scores=scores)
        print(day,'scored',flush=True)
    assert len(report)==20
    (ROOT/'test.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    action = sys.argv[1]
    if action in ('train4','test4','check4'):
        check_peaks()
        ROOT = Path('round4')
        new = json.loads((ROOT/'split.json').read_text())
        assert all(new[k]==SPLIT[k] for k in ('train','valid'))
        dates = [r['day'] for r in new['test']]
        assert dates==sorted(set(dates)) and len(dates)==20 and dates[0]>='20220401'
        assert not set(dates).intersection(r['day'] for r in SPLIT['test'])
        SPLIT = new
        NAMES, CONTROLS = ('astra_v4','claude_v4'), ('astra_v3','claude_v2')
        action = action[:-1]
    with threadpool_limits(limits=2):
        {'train':fit,'test':test,'check':check_peaks}[action]()

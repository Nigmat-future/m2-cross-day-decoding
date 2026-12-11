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


def session(row):
    with np.load(CACHE/(row['day']+'.npz'),allow_pickle=False) as f:
        x,y = f['x'],f['y']
        return np.split(x,f['starts']), y, dict(sha256=str(f['sha']),style=str(f['style']),n=len(y))


def fit():
    prepare(['train', 'valid'])
    xs, ys, sources = [], [], {}
    for row in SPLIT['train']:
        parts, y, sources[row['day']] = session(row)
        xs.extend(parts)
        ys.append(y)
    Y = np.vstack(ys)
    mean, scale = Y.mean(0), Y.std(0)
    threshold = np.percentile(np.abs(Y),95,axis=0)
    ridge = Ridge(alpha=10000,solver='cholesky').fit(np.vstack([features(x)[1] for x in xs]),Y)
    np.savez(ROOT/'baseline.npz',coef=ridge.coef_,intercept=ridge.intercept_,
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
               baseline_sha=digest(ROOT/'baseline.npz'),split_sha=digest(ROOT/'split.json'))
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
    assert log['split_sha']==digest(ROOT/'split.json') and log['baseline_sha']==digest(ROOT/'baseline.npz')
    fit = dict(np.load(ROOT/'baseline.npz',allow_pickle=False))
    mean, scale, threshold = fit['mean'], fit['scale'], fit['threshold']
    ridge = Ridge()
    ridge.coef_, ridge.intercept_ = fit['coef'],fit['intercept']
    ridge.n_features_in_ = ridge.coef_.shape[1]
    models = {}
    for name in NAMES:
        for seed in SEEDS:
            k = f'{name}-{seed}'
            path = ROOT/(k+'.pt')
            assert log['entries'][k]['weights_sha']==digest(path)
            assert log['entries'][k]['source_sha']==digest(Path('submissions')/(name+'.py'))
            net = load_entry(name).Model()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models[k] = net.to(DEVICE).eval()
    assert len(models)==12 and len(log['sources'])==9
    prepare(['test'])
    report = {}
    for row in SPLIT['test']:
        day = row['day']
        assert day not in report and day not in log['sources']
        parts, y, info = session(row)
        w = torch.cat([windows(x,ridge,mean,scale) for x in parts])
        assert len(w)==len(y)
        ref = np.vstack([ridge.predict(features(x)[1]) for x in parts])
        scores = {'ridge':metrics(y,ref,threshold)}
        for k, net in models.items():
            p = predict(net,w,mean,scale)
            # 单独重算前 37 帧，防止对同批后续样本的依赖。
            np.testing.assert_allclose(p[:37],predict(net,w[:37],mean,scale),rtol=1e-4,atol=2e-6)
            scores[k] = metrics(y,p,threshold)
        report[day] = dict(**info,scores=scores)
        print(day,'scored',flush=True)
    assert len(report)==20
    (ROOT/'test.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        {'train':fit,'test':test}[sys.argv[1]]()

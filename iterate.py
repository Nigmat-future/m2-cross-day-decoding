"""Paired re-training for the second iteration. Uses no replay data during fitting."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from train import (DEVICE, features, latency, load_entry, metrics, predict, public_runs,
                   tensor, train_one, windows)

OUT = Path('round2')
SEEDS = (2401, 2402, 2403)
DAYS = ['2020-10-20','2020-10-27','2020-10-28']
NAMES = ('astra_2','claude_2','astra_v2','claude_v2')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(names):
    train, valid = public_runs()
    for day in DAYS:
        before = [r for r in train if r[0]<day]
        after = [r for r in train+valid if r[0]==day]
        raw = np.vstack([y[m] for _,_,y,m in before])
        mean, scale = raw.mean(0),raw.std(0)
        threshold = np.percentile(abs(raw),95,axis=0)
        ridge = Ridge(alpha=10000,solver='cholesky').fit(
            np.vstack([features(x)[1][m] for _,x,_,m in before]),raw)
        X = torch.cat([windows(x,ridge,mean,scale)[torch.tensor(m.tolist(),device=DEVICE)]
                       for _,x,_,m in before])
        Y = tensor((raw-mean)/scale)
        w = torch.cat([windows(x,ridge,mean,scale) for _,x,_,_ in after])
        truth = np.vstack([y for _,_,y,_ in after])
        mask = np.concatenate([m for _,_,_,m in after])
        seeds = SEEDS if day==DAYS[-1] else (2402,)
        for seed in seeds:
            for name in names:
                k = f'{name}-{seed}'
                net, n, losses = train_one(load_entry(name), X, Y, seed)
                val = predict(net,w,mean,scale)
                metric = metrics(truth[mask],val[mask],threshold)
                print(day,k,round(metric['r2'],5),round(metric['peak_mae'],6),n,flush=True)
                file = OUT/(k+'.json')
                row = json.loads(file.read_text()) if day!=DAYS[0] and seed==2402 else {}
                row[day] = metric
                if day==DAYS[-1]:
                    path = OUT/(k+'.pt')
                    row.update(params=n, seed=seed, device=torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',
                               sha256=digest(Path('submissions')/(name+'.py')),losses=losses,
                               model_p99=latency(net,w))
                    torch.save(net.state_dict(),path)
                    row['weights_sha256'] = digest(path)
                    if name.endswith('_2') and seed==2402:
                        frozen = json.loads((Path('results')/(name+'.json')).read_text())
                        np.testing.assert_allclose(metric['r2'],frozen['valid']['r2'],atol=2e-5)
                file.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf8')
        del X, Y, w


def replay():
    from evaluate import contract, reconstruct
    saved = dict(np.load('results/ridge.npz',allow_pickle=False))
    ridge = Ridge()
    ridge.coef_, ridge.intercept_ = saved['coef'], saved['intercept']
    ridge.n_features_in_ = ridge.coef_.shape[1]
    mean, scale, threshold = saved['mean'],saved['scale'],saved['threshold']
    models = {}
    for name in NAMES:
        for seed in SEEDS:
            key = f'{name}-{seed}'
            log = json.loads((OUT/(key+'.json')).read_text())
            path = OUT/(key+'.pt')
            assert digest(path)==log['weights_sha256']
            assert digest(Path('submissions')/(name+'.py'))==log['sha256']
            net = load_entry(name).Model()
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            models[key] = net.to(DEVICE).eval()
    reference = json.loads(Path('results/test.json').read_text())
    rows = [r for r in contract() if r['role']=='test']
    assert len(rows)==6 and len({r['id'] for r in rows})==6
    report = {k: {} for k in models}
    paired = {str(seed): {} for seed in SEEDS}
    for day, ref in reference['ridge']['days'].items():
        targets, batches = [], []
        for row in rows:
            if row['session_id'] != day:
                continue
            _, x, y, m = reconstruct(row)
            # All causal features are computed before applying the scoring mask.
            batches.append(windows(x,ridge,mean,scale)[torch.tensor(m.tolist(),device=DEVICE)])
            targets.append(y[m])
        w, y = torch.cat(batches), np.vstack(targets)
        assert len(w)==len(y)==ref['n']
        predictions = {k: predict(net,w,mean,scale) for k,net in models.items()}
        for seed in SEEDS:
            blend = (predictions[f'astra_v2-{seed}'] + predictions[f'claude_v2-{seed}']) / 2
            paired[str(seed)][day] = metrics(y,blend,threshold)
        for k, pred in predictions.items():
            values = metrics(y,pred,threshold)
            report[k][day] = values
            if k.endswith('_2-2402'):
                original = reference[k.split('-')[0]]['days'][day]
                for metric in ('r2','peak_mae'):
                    np.testing.assert_allclose(values[metric],original[metric],atol=2e-5)
    for k, days in report.items():
        assert len(days)==4
        print(k,round(np.mean([v['r2'] for v in days.values()]),6),
              round(np.mean([v['peak_mae'] for v in days.values()]),6),flush=True)
    (OUT/'replay.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    (OUT/'paired.json').write_text(json.dumps(paired,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        if sys.argv[1:] == ['replay']:
            replay()
        else:
            fit(sys.argv[1:] or NAMES)

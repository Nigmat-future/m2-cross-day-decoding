"""Check and plot the frozen LINK benchmark. Requires only aggregate measurements."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

round4 = sys.argv[1:]==['4']
folder = Path('round4' if round4 else 'round3')
read = lambda name: json.loads((folder/name).read_text(encoding='utf8'))
split, train, test = map(read,['split.json','train.json','test.json'])
days = [r['day'] for r in split['test']]
assert list(test)==days and len(set(days))==20
assert not set(train['sources']).intersection(days)
assert len({r['sha256'] for r in [*test.values(),*train['sources'].values()]})==29
names = ['astra_v3','claude_v3','astra_v2','claude_v2']
if round4:
    names = ['astra_v4','claude_v4','astra_v3','claude_v2']
    previous = json.loads(Path('round3/test.json').read_text())
    assert not set(days).intersection(previous)
    assert not {r['sha256'] for r in test.values()}.intersection(r['sha256'] for r in previous.values())
    assert len(train['entries'])==len(train['controls'])==6
    train['entries'].update(train['controls'])
allkeys = {f'{m}-{i}' for m in names for i in [2401,2402,2403]}
assert set(train['entries'])==allkeys
for date,r in test.items():
    assert set(r['scores']) == allkeys | {'ridge'}
    for score in r['scores'].values():
        assert score['n']==r['n'] and score['fast']==r['scores']['ridge']['fast']
        assert np.isfinite(score['r2']) and np.isfinite(score['peak_mae'])
        if round4:
            assert score['events']==r['scores']['ridge']['events']>0
            assert 0<=score['deficit']<=1 and 0<=score['overshoot']<np.inf and 0<=score['event_mae']<np.inf


def matrix(name,metric='r2'):
    keys = ['ridge'] if name=='ridge' else [f'{name}-{i}' for i in (2401,2402,2403)]
    return np.array([[test[d]['scores'][k][metric] for d in days] for k in keys])


def primary(a):
    return float(np.median(a.mean(axis=1)))


out = {}
for name in names+['ridge']:
    a = matrix(name)
    out[name] = dict(r2=primary(a), seeds=a.mean(1).tolist(),
                     worst5=primary(np.sort(a,axis=1)[:,:5]),fast=primary(matrix(name,'peak_mae')),
                     negative_days=int((np.median(a,axis=0)<0).sum()))
    if name!='ridge':
        rows = [train['entries'][f'{name}-{i}'] for i in (2401,2402,2403)]
        out[name].update(valid=float(np.median([r['valid']['r2'] for r in rows])),
                         p99=[r['model_p99_ms'] for r in rows],params=rows[0]['params'])
    if round4:
        out[name].update({m:primary(matrix(name,m)) for m in ['deficit','overshoot','event_mae']})
        out[name].update(early=primary(a[:,:10]),late=primary(a[:,10:]))
    print(name, out[name])
a,b = map(matrix,names[:2])
delta = primary(a)-primary(b)
daily = np.median(a,axis=0)-np.median(b,axis=0)
# ponytail: 以 4 个相邻记录日为块做配对自助抽样。日期间隔不等，区间只作稳定性诊断。
rng = np.random.default_rng(2403)
ids = (rng.integers(0,20,(10000,5,1))+np.arange(4)).reshape(10000,20)%20
boot = np.median(a[:,ids].mean(-1),axis=0)-np.median(b[:,ids].mean(-1),axis=0)
lo,hi = np.percentile(boot,[2.5,97.5])
print('delta, block range',delta,lo,hi,'wins',int((daily>0).sum()),int((daily<0).sum()))
print('frames',sum(test[d]['n'] for d in days),'fast',sum(test[d]['scores']['ridge']['fast'] for d in days))
if round4:
    print('events',sum(d['scores']['ridge']['events'] for d in test.values()))
    for i in range(2):
        new,other,own,prior = [names[k] for k in (i,1-i,i+2,3-i)]
        for rival in (other,own,prior):
            diff = np.median(matrix(new),axis=0)-np.median(matrix(rival),axis=0)
            print(new,'vs',rival,out[new]['r2']-out[rival]['r2'],int((diff>0).sum()),'wins')
        print(new,'peak improvement',out[new]['deficit']<out[own]['deficit'] and
              all(out[new][m]<=out[own][m] for m in ('event_mae','fast')))
for i,d in enumerate(days):
    print(d,test[d]['style'],*[f'{np.median(matrix(k)[:,i]):.4f}' for k in names+['ridge']])
green,orange,grey,ink = '#007663','#BF501A','#778599','#122D42'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink})
fig,(ax,gap) = plt.subplots(2,1,figsize=(13.2,7.8),sharex=True,gridspec_kw={'height_ratios':[2.2,1]})
fig.subplots_adjust(left=.079,right=.972,top=.765,bottom=.19,hspace=.32)
fig.patch.set_facecolor('#F8FAFC')
fig.text(.07,.924,'LINK    /    20 UNSEEN RECORDING DAYS                                        96 CHANNELS      +      20 ms BINS      +      3 SEEDS',weight='bold',fontsize=11,color='#506477')
title = 'Decoding movement a year or more after training' if round4 else 'How well do the decoders hold up over two years?'
fig.text(.07,.845,title,fontsize=24,weight='bold')
for panel in (ax,gap):
    panel.set_facecolor('#F8FAFC')
    panel.spines[:].set_visible(False)
    panel.grid(axis='y',color='#DCE4EA')
    panel.set_axisbelow(True)
    panel.tick_params(length=0,pad=7)
for key,label,c in [(names[0],'GPT-6.3 Astra',green),(names[1],'Claude Opus 5.5',orange),('ridge','Ridge',grey)]:
    ax.plot(range(20),np.median(matrix(key),axis=0),color=c,marker='o',markersize=4,
            lw=2.1 if key!='ridge' else 1.25,ls='-' if key!='ridge' else '--',
            label=f"{label}   {out[key]['r2']:.4f}")
ax.legend(loc='lower left',bbox_to_anchor=(0,1.00),ncol=3,frameon=False,borderaxespad=0)
ax.set_ylabel('Daily R²')
if round4:
    for key,c in zip(names[:2],(green,orange)):
        gap.plot(range(20),100*np.median(matrix(key,'deficit'),axis=0),color=c,lw=2,marker='o',ms=4)
    gap.set_ylabel('Peak deficit (%)')
else:
    gap.bar(range(20),daily,color=np.where(daily>0,green,orange),width=.64)
    gap.axhline(0,color=ink,lw=.75)
    gap.set_ylabel('Astra minus Claude')
gap.set_xlim(-.5,19.5)
gap.set_xticks(range(20),[f'{d[4:6]}/{d[6:]}\n{d[:4]}' for d in days],fontsize=9)
fig.text(.075,.067,'Lines show daily medians across three seeds. Legend values show medians of 20-day means. Dates are evenly spaced on the chart.',fontsize=10,color='#476078')
fig.text(.075,.035,'One macaque, two finger-group velocities. New training on eight early dates. DANDI 001201  /  Temmar et al., LINK.',fontsize=10,color='#476078')
fig.savefig(folder/'comparison.png',dpi=148)

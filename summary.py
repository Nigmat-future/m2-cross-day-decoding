"""Render the published plot from aggregate measurements only."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
data = json.loads((folder/'test.json').read_text())
days = list(data['ridge']['days'])
assert len(days)==4 and len(data)==7
colors = ['#758699','#007568','#B54E25']
names = ['Ridge', 'GPT-6.3 Astra', 'Claude Opus 5.5']
keys = [['ridge'], [f'astra_{i}' for i in (1,2,3)], [f'claude_{i}' for i in (1,2,3)]]
medians = []
for group in keys:
    values = []
    for k in group:
        entry = data[k]
        v = [entry['days'][d]['r2'] for d in days]
        np.testing.assert_allclose(np.mean(v),entry['r2'],atol=1e-10)
        assert all(entry['days'][d]['n']==data['ridge']['days'][d]['n'] for d in days)
        values.append([entry['r2'],entry['peak_mae'],entry['p99_ms'],*v])
        print(k, ' '.join(f'{n:.6f}' for n in values[-1]), 'over20',entry['over_20ms'])
    medians.append(np.median(values,axis=0))
medians = np.array(medians)
print('median rows',medians.tolist())
print('Astra wins',int((medians[1,3:] > medians[2,3:]).sum()),'R2 delta',medians[1,0]-medians[2,0])
print('daily counts',[(k,v['n'],v['fast']) for k,v in data['ridge']['days'].items()])

ink = '#122E40'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig = plt.figure(figsize=(12,6.2),facecolor='#F8FAFC')
fig.text(.052,.92,'M2     /     NEURAL DECODING                                        96 CHANNELS     +     20 ms BINS     +     4 HELD-OUT DATES',fontsize=10,color='#4C6276',weight='bold')
fig.text(.05,.82,'Can a decoder keep up on a new day?',fontsize=25,weight='bold')
fig.text(.052,.757,'Finger-group velocity from one macaque  ·  Same training data and compute budget  ·  Three designs per AI system',fontsize=11)
left = fig.add_axes([.055,.235,.35,.42])
right = fig.add_axes([.505,.235,.44,.42])
for ax in (left,right):
    ax.set_facecolor('#F8FAFC')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
left.set_title('Four-day mean R²',loc='left',fontsize=14,pad=15,weight='bold')
left.set_xlim(0,1)
left.set_ylim(-.4,2.65)
left.set_xticks([])
left.set_yticks([])
for i, color in enumerate(colors):
    y=2-i
    left.text(0,y+.20,names[i],color=color,fontsize=12,weight='bold')
    left.text(.99,y+.20,f'{medians[i,0]:.4f}',ha='right',fontsize=14,weight='bold')
    left.plot([0,1],[y-.16,y-.16],lw=1,color='#D4DEE6')
    group = [data[k]['r2'] for k in keys[i]]
    lo = min(0,min(v['r2'] for v in data.values())-.04)
    hi = max(v['r2'] for v in data.values())+.06
    pos = (np.array(group)-lo)/(hi-lo)
    left.plot([min(pos),max(pos)],[y-.16]*2,color=color,lw=2)
    left.scatter(pos,[y-.16]*len(pos),s=64,edgecolors=color,facecolors='#F8FAFC',linewidths=2)
    left.scatter([np.median(pos)],[y-.16],s=52,color=color,zorder=4)
    if i==2:
        left.text(0,-.395,f'{lo:.2f}',fontsize=9,color='#587080')
        left.text(1,-.395,f'{hi:.2f}',fontsize=9,ha='right',color='#587080')
right.set_title('R² by recording date',loc='left',fontsize=14,pad=15,weight='bold')
for row,color,marker in zip(medians,colors,['s','o','D']):
    right.plot(range(4),row[3:],lw=2.3,marker=marker,ms=7,color=color)
right.grid(axis='y',color='#DCE6ED')
right.set_xticks(range(4),['Oct 30','Nov 18','Nov 19','Nov 24'])
right.set_xlim(-.18,3.18)
right.margins(y=.14)
fig.text(.055,.114,'Each dot is a submission. Filled dots show medians.',fontsize=10,color='#476176')
fig.text(.505,.114,'Each AI point is the median of three submissions.',fontsize=10,color='#476176')
fig.text(.055,.042,'Local replay on public DANDI 000953 recordings using the BrainPilotBench split. Independent of the official FALCON leaderboard.',fontsize=9.5,color='#476176')
fig.savefig(folder/'comparison.png',dpi=155)

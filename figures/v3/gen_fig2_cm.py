"""Fig. 2 (v3): confusion matrices, full 11-feature vs k=7 models (held-out test)."""
import os; os.environ['REALISE_FEATSET'] = '11'
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments'))
import run_experiments as r
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = ROOT / 'figures' / 'v3'
cache = OUT / 'fig2_cms.json'
e2 = json.load(open(ROOT / 'experiments/feat11/e2/results.json'))
e4 = json.load(open(ROOT / 'experiments/feat11/e4/results.json'))
sets = {'Full (11 features)': None,
        'REALISE ($k$=7)': e4['top10_features'],
        'SHAP-only ($k$=7)': e2['SHAP_k7']['features'],
        'RFE ($k$=7)': e2['RFE_k7']['features']}
if cache.exists():
    cms = json.load(open(cache))
else:
    Xtr, ytr, Xte, yte, fn, folds, cn = r.load_data()
    cms = {}
    for name, feats in sets.items():
        idx = list(range(len(fn))) if feats is None else [fn.index(f) for f in feats]
        p = r.make_classifier().fit(Xtr[:, idx], ytr).predict(Xte[:, idx])
        m = r.evaluate(yte, p, cn)
        cms[name] = {'cm': m['cm'], 'macro_f1': m['macro_f1'], 'classes': cn}
        print(name, round(m['macro_f1'], 4), m['cm'], flush=True)
    json.dump(cms, open(cache, 'w'), indent=2)

classes = ['Flooding', 'Impersonation', 'Normal', 'State']
short = ['Flood', 'Imp', 'Norm', 'State']

def fmt(c):
    return f"{c/1e6:.2f}M" if c >= 1e6 else (f"{c/1e3:.1f}k" if c >= 1e4 else f"{c:,}")

def pct(v):
    return "<0.1%" if 0 < v < 0.001 else f"{v*100:.1f}%"
plt.rcParams.update({'font.family': 'serif', 'font.size': 7})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.6), constrained_layout=True)
for ax, (name, d) in zip(axes.flat, cms.items()):
    cm = np.array(d['cm'], float)
    rn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(rn, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            c = int(cm[i, j])
            txt = f"{fmt(c)}\n({pct(rn[i, j])})" if c else "0"
            ax.text(j, i, txt, ha='center', va='center', fontsize=4.6,
                    color='white' if rn[i, j] > 0.6 else 'black')
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(short, fontsize=5.5); ax.set_yticklabels(short, fontsize=5.5)
    ax.set_title(f"{name}\nMacro-F1 = {d['macro_f1']:.4f}", fontsize=6.5)
    ax.tick_params(length=0)
for ax in axes[1]: ax.set_xlabel('Predicted', fontsize=6)
for ax in axes[:, 0]: ax.set_ylabel('True', fontsize=6)
cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
cb.set_label('Row-normalised recall', fontsize=6); cb.ax.tick_params(labelsize=5)
fig.savefig(OUT / 'figure2_confusion_matrices.pdf')
fig.savefig(OUT / 'figure2_confusion_matrices.png', dpi=300)
print('saved')

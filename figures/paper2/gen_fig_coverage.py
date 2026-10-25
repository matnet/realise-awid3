"""Paper 2 Fig: share of attack and normal frames observable by the victim client."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "experiments/feat11/e11/results_e11_frames.json"))["recordings"]
order = [("1.Deauth", "Deauth"), ("2.Disas", "Disas"), ("3.(Re)Assoc", "(Re)Assoc"),
         ("4.Rogue_AP", "Rogue AP"), ("12.Evil_Twin", "Evil Twin")]
v1 = [100 * d[k]["V1"]["attack_coverage"] for k, _ in order]
v2 = [100 * d[k]["V2"]["attack_coverage"] for k, _ in order]
nv = [100 * d[k]["V1"]["normal_coverage"] for k, _ in order]
plt.rcParams.update({"font.family": "serif", "font.size": 7})
fig, ax = plt.subplots(figsize=(3.5, 2.3), constrained_layout=True)
x = np.arange(len(order)); w = 0.27
b1 = ax.bar(x - w, v1, w, label="Attack frames, V1 (MAC filter)", color="#1f4e79")
b2 = ax.bar(x, v2, w, label="Attack frames, V2 (mgmt to userspace)", color="#6fa8dc")
b3 = ax.bar(x + w, nv, w, label="Normal frames, V1", color="#bbbbbb")
for bars in (b1, b2, b3):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}",
                ha="center", va="bottom", fontsize=5.2)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in order])
ax.set_ylabel("Observable by victim client (%)"); ax.set_ylim(0, 112)
ax.legend(fontsize=5.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "figures/paper2/fig_coverage.pdf"); fig.savefig(ROOT / "figures/paper2/fig_coverage.png", dpi=300)
print("saved")

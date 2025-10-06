#!/usr/bin/env python3
# plot-attentions-transposed-fixed-order.py (adjusted spacing)
import os
import re
import math
import h5py
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

def find_attention_files(folder):
    pattern = os.path.join(folder, "attention_weights_*.h5")
    files = sorted(glob.glob(pattern))
    return files

def infer_temperature_from_filename(fname, known_temps=None):
    m = re.search(r'_(\d+)\.h5$', fname)
    if not m:
        return None
    idx = int(m.group(1))
    if known_temps is not None and 0 <= idx < len(known_temps):
        return float(known_temps[idx])
    return float(idx)

def main():
    folder = 'attention-h5'
    outdir = 'attention-plots'
    os.makedirs(outdir, exist_ok=True)

    KNOWN_TEMPS = [1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,
                   2.6,2.7,2.8,2.9,3.0,3.1,3.2,3.3,3.4,3.5,
                   4.0,4.5,5.0,5.5,6.0,8.0,10.0,15.0,20.0]

    files = find_attention_files(folder)
    if len(files) == 0:
        raise SystemExit(f"No attention files found in {folder}")

    files_with_temps = []
    for p in files:
        fname = os.path.basename(p)
        t = infer_temperature_from_filename(fname, KNOWN_TEMPS)
        t_sort = t if t is not None else float('inf')
        files_with_temps.append((p, t_sort, fname))
    files_with_temps = sorted(files_with_temps, key=lambda x: (math.inf if (x[1] is None or np.isnan(x[1])) else x[1]))

    n_files = len(files_with_temps)
    print(f"Found {n_files} attention files (sorted by temperature).")

    epsilon = 1e-6
    vmin = -13.816
    vmax = -5.878
    print(f"Using fixed log vmin/vmax: {vmin:.3f} / {vmax:.3f}")

    norm = PowerNorm(gamma=0.6, vmin=vmin, vmax=vmax)
    cmap = 'magma_r'

    n_rows = 4
    n_cols = n_files

    # reduce per-column width so the figure is more compact
    col_w = 0.9
    width = min(40, max(6, n_cols * col_w))
    height = 4.0
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width, height), squeeze=False)

    temps_for_labels = []
    last_im = None
    for col, (path, t_sort, fname) in enumerate(files_with_temps):
        temp_label = None if (t_sort == float('inf')) else float(t_sort)
        temps_for_labels.append(temp_label)

        with h5py.File(path, 'r') as hf:
            attn = hf['attn'][...]
        if attn.ndim == 4:
            attn = attn.mean(axis=0)
        attn = np.maximum(attn.astype(np.float32), 0.0)
        attn_log = np.log(attn + epsilon).astype(np.float32)

        for head in range(n_rows):
            ax = axes[head, col]
            last_im = ax.imshow(attn_log[head], aspect='equal', norm=norm, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("")

    # head labels
    head_labels = ["Head 1", "Head 2", "Head 3", "Head 4"]
    head_fontsize = 13
    head_labelpad = 18
    for r in range(n_rows):
        ax = axes[r, 0]
        ax.set_ylabel(head_labels[r], rotation=90, labelpad=head_labelpad, fontsize=head_fontsize, va='center')

    # temperature labels under bottom row
    temp_fontsize = 15
    for col, t in enumerate(temps_for_labels):
        lbl = f"T={t:.2g}" if (t is not None and not np.isinf(t)) else ""
        axbot = axes[-1, col]
        axbot.set_xlabel(lbl, fontsize=temp_fontsize, labelpad=6)
        axbot.set_xticks([])
        axbot.set_yticks([])

    # tighten spacing
    plt.subplots_adjust(left=0.01, right=0.98, top=0.86, bottom=0.06, wspace=0.002, hspace=0.05)

    # horizontal colorbar at top
    cbar_ax = fig.add_axes([0.10, 0.94, 0.80, 0.035])
    cb = fig.colorbar(last_im, cax=cbar_ax, orientation='horizontal')
    fig.text(0.5, 0.98, 'log(attention)', ha='center', va='bottom', fontsize=12)


    outpath = os.path.join(outdir, 'attentions.png')
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {outpath}")
    plt.close(fig)

if __name__ == "__main__":
    main()

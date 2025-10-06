#!/usr/bin/env python3

from __future__ import annotations
import os
import re
import sys
import glob
import csv
import math
import h5py
import numpy as np


import matplotlib.pyplot as plt

# ---------------------------
# Config
# ---------------------------
ATTN_DIR = "attention-h5"
OUT_DIR = "attention-plots"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(OUT_DIR, "attention_entropies.csv")
EPS = 1e-12  # numeric safety for log in entropy

# Map file index -> actual temperature used in training (if filenames follow
# attention_weights_{i}.h5 where i indexes KNOWN_TEMPS)
KNOWN_TEMPS = [1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,
               2.6,2.7,2.8,2.9,3.0,3.1,3.2,3.3,3.4,3.5,
               4.0,4.5,5.0,5.5,6.0,8.0,10.0,15.0,20.0]

# Phase transition marking for plotting
PHASE_T = 2.27

# ---------------------------
# Helpers
# ---------------------------
def find_attention_files(attn_dir: str):
    pattern = os.path.join(attn_dir, "attention_weights_*.h5")
    files = sorted(glob.glob(pattern))
    return files

def infer_temperature_from_filename(fname: str, known_temps=None):
    
    m = re.search(r'_(\d+)\.h5$', fname)
    if not m:
        return None
    idx = int(m.group(1))
    if known_temps is not None and 0 <= idx < len(known_temps):
        return float(known_temps[idx])
    return float(idx)

def load_attention_from_h5(path: str):
    
    with h5py.File(path, 'r') as hf:
        keys = list(hf.keys())
        if 'attn' in hf:
            arr = np.asarray(hf['attn'][...])
            
            if arr.ndim == 3:
                return arr, dict(hf.attrs)
            elif arr.ndim == 4:
                if arr.shape[0] <= 8:
                    return arr, dict(hf.attrs)
                else:
                    return arr.mean(axis=0), dict(hf.attrs)
            else:
                raise RuntimeError(f"Unexpected 'attn' shape {arr.shape} in {path}")

        
        layers = []
        for k in keys:
            if k.startswith('attn_layer_') and not k.endswith('_vmin') and not k.endswith('_vmax'):
                toks = k.split('_')
                try:
                    L = int(toks[2])
                    layers.append((L, k))
                except Exception:
                    continue
        if not layers:
            raise RuntimeError(f"No attention dataset found in {path}. Keys: {keys}")

        layers = sorted(layers, key=lambda x: x[0])
        loaded = []
        for L, key in layers:
            ds = hf[key]
            arr = np.asarray(ds[...])
            
            if arr.dtype == np.uint16 and ('log' in key or 'u16' in key):
                vmin_key = f"attn_layer_{L}_vmin"
                vmax_key = f"attn_layer_{L}_vmax"
                if vmin_key in hf and vmax_key in hf:
                    vmin = float(hf[vmin_key][...].astype(np.float32).item())
                    vmax = float(hf[vmax_key][...].astype(np.float32).item())
                    q = arr.astype(np.float32)
                    scale = 65535.0 / (vmax - vmin) if vmax > vmin else 1.0
                    attn_log = q / scale + vmin
                    attn_float = np.exp(attn_log).astype(np.float32)
                    loaded.append(attn_float)
                else:
                    raise RuntimeError(f"Quantized layer {key} found but vmin/vmax missing in {path}")
            else:
                
                if arr.ndim == 3:
                    loaded.append(arr.astype(np.float32))
                elif arr.ndim == 4:
                    loaded.append(arr.mean(axis=0).astype(np.float32))
                else:
                    raise RuntimeError(f"Unexpected dataset shape {arr.shape} for key {key} in {path}")

        
        if len(loaded) == 1:
            return loaded[0][np.newaxis, ...], dict(hf.attrs)
        else:
            return np.stack(loaded, axis=0), dict(hf.attrs)

def entropy_of_attention_matrix(a: np.ndarray, eps: float = EPS) -> float:
    arr = np.asarray(a, dtype=np.float64)
    total = arr.sum()
    if not np.isfinite(total) or total <= 0.0:
        return float('nan')
    p = arr / (total + eps)
    ent = -float((p * np.log(p + eps)).sum())
    return ent

# ---------------------------
# Main compute & plot
# ---------------------------
def main():
    files = find_attention_files(ATTN_DIR)
    if not files:
        print("No attention files found in", ATTN_DIR)
        sys.exit(1)
    print(f"Found {len(files)} attention files in {ATTN_DIR}")

    # Compute entropies and write CSV
    rows = []
    for path in files:
        fname = os.path.basename(path)
        try:
            attn_arr, attrs = load_attention_from_h5(path)
        except Exception as e:
            print(f"Skipping {fname}: failed to load -> {e}")
            continue

        if attn_arr.ndim == 3:            
            attn_arr = attn_arr[np.newaxis, ...]  # (1,heads,S,S)

        temperature = None
        if isinstance(attrs, dict) and 'temperature' in attrs:
            try:
                temperature = float(attrs['temperature'])
            except Exception:
                try:
                    temperature = float(attrs['temperature'].item())
                except Exception:
                    temperature = None
        if temperature is None:
            temperature = infer_temperature_from_filename(fname, KNOWN_TEMPS)

        for L in range(attn_arr.shape[0]):
            layer_arr = attn_arr[L]  # (heads, S, S)
            n_heads = layer_arr.shape[0]
            for h in range(n_heads):
                mat = layer_arr[h]
                # ensure non-negative
                mat = np.maximum(mat.astype(np.float64), 0.0)
                ent = entropy_of_attention_matrix(mat, eps=EPS)
                rows.append((fname, temperature if temperature is not None else float('nan'),
                             int(L), int(h), float(ent)))
        print(f"Processed {fname}: layers={attn_arr.shape[0]} heads={attn_arr.shape[1]}")

    # write CSV
    header = ["file", "temperature", "layer", "head", "entropy"]
    with open(OUT_CSV, "w", newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in rows:
            writer.writerow(r)
    print(f"Wrote entropy results to {OUT_CSV}")

    # ---------------------------
    # Plotting: read CSV and make entropy vs Temperature plot
    # ---------------------------
    try:
        import pandas as pd
    except Exception:
        print("pandas is required for plotting; please install pandas.")
        sys.exit(1)

    df = pd.read_csv(OUT_CSV, usecols=["file", "entropy"])
    df["T_index"] = df["file"].str.extract(r"_(\d+)(?:\.[^.]+)?$")[0].astype(float)
    df = df.dropna(subset=["T_index"])
    df["T_index"] = df["T_index"].astype(int)

    agg = df.groupby("T_index", sort=True, as_index=False)["entropy"].mean()

    def map_index_to_temp(idx):
        if 0 <= idx < len(KNOWN_TEMPS):
            return float(KNOWN_TEMPS[idx])
        return float(idx)

    agg["T"] = agg["T_index"].apply(map_index_to_temp)

    agg = agg.sort_values("T").reset_index(drop=True)

    agg_plot = agg[agg["T"] <= 3.5].copy()

    # --- Plot styling ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })

    fig, ax = plt.subplots(figsize=(6.5, 4.0))

    x = agg_plot["T"].values
    y = agg_plot["entropy"].values

    ax.plot(x, y, linestyle='-', linewidth=0.9, alpha=0.9, zorder=2, color='black')
    ax.scatter(x, y, s=64, marker='o', edgecolor='k', facecolor='darkred', zorder=3)

    ax.axvline(PHASE_T, color='0.2', linestyle='--', linewidth=1.2, zorder=1)

    if len(y) > 0:
        ax.text(PHASE_T + 0.048, 0.937 * y.max(), r'$T_c \approx 2.27$',
                fontsize=10, color='0.2', va='top')


    for spine in ['left', 'right', 'top', 'bottom']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(0.9)

    ax.tick_params(direction='out', length=4, width=1)

    ax.set_xlabel('Temperature', fontsize=12)
    ax.set_ylabel('Attention entropy', fontsize=12)

    xmin = float(x.min()) - 0.2 if len(x) > 0 else 0.0
    xmax = 3.5 + 0.2
    ax.set_xlim(xmin, xmax)

    plt.tight_layout()
    outplot = os.path.join(OUT_DIR, "entropy_vs_T.png")
    plt.savefig(outplot, bbox_inches='tight')
    print("Saved plot to", outplot)
    plt.close(fig)

if __name__ == "__main__":
    main()

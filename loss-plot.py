#!/usr/bin/env python3
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe

BATCH_SIZE = 4
NUM_SAMPLES = 100
EPOCHS = 10
TEMPERATURES = [1.6,1.7,1.8,1.9,2.0,2.1,2.2,2.3,2.4,2.5,
                2.6,2.7,2.8,2.9,3.0,3.1,3.2,3.3,3.4,3.5,
                4.0,4.5,5.0,5.5,6.0,8.0,10,15,20]

OUT_DIR = "attention-plots"
os.makedirs(OUT_DIR, exist_ok=True)

history = np.loadtxt('attention-h5/loss_history_all.csv', delimiter=',')
batches_per_epoch = int(math.ceil(NUM_SAMPLES / BATCH_SIZE))
runs = len(TEMPERATURES)
loss_array = history.reshape((runs, EPOCHS, batches_per_epoch))
avg_loss_per_epoch = loss_array.mean(axis=2)

N_EPOCHS_TO_PLOT = 5
epochs = np.arange(1, N_EPOCHS_TO_PLOT + 1)

plt.figure(figsize=(7.2, 4))
for i in range(runs):
    T = TEMPERATURES[i]
    color = '#1f77b4' if T < 2.3 else '#ff7f0e'
    plt.plot(epochs, avg_loss_per_epoch[i][:N_EPOCHS_TO_PLOT],
             label=f"T={T}", color=color, alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('Training Loss')
ax = plt.gca()
ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
ax.set_xlim(1, 6.6)
ymax = np.nanmax(avg_loss_per_epoch[:, :N_EPOCHS_TO_PLOT])
ymin = np.nanmin(avg_loss_per_epoch[:, :N_EPOCHS_TO_PLOT])
y_pos = ymin + 0.979 * (ymax - ymin)
ax.legend(loc='upper left',
          bbox_to_anchor=(5.05, y_pos + 0.1),
          bbox_transform=ax.transData,
          fontsize='small', ncol=2, framealpha=0.9,
          handlelength=1.2, columnspacing=0.8, borderaxespad=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'training_loss_curves.png'), dpi=300, bbox_inches='tight')
plt.close()

losses = avg_loss_per_epoch[:, N_EPOCHS_TO_PLOT-1].round(2)
temperatures = np.array(TEMPERATURES, dtype=float)
mask = temperatures <= 3.5
x = temperatures[mask]
y = losses[mask]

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

fig, ax = plt.subplots(figsize=(5.5, 4.0))
line_color = "#2b7fb6"
ax.plot(x, y, linestyle='-', linewidth=0.9, alpha=0.7, zorder=2, color=line_color)
dot_colors = ['#1f77b4' if t <= 2.2 else '#ff7f0e' for t in x]
ax.scatter(x, y, s=64, marker='o', edgecolor='k', c=dot_colors, zorder=3)

for tx, ty in zip(x, y):
    if np.isclose(tx, 2.2):
        t = ax.annotate(f"{tx:g}",
                        xy=(tx, ty), xycoords='data',
                        xytext=(-25, 0), textcoords='offset points',
                        ha='right', va='center', fontsize=9, color='0.1',
                        arrowprops=dict(arrowstyle='-', color='0.35', lw=0.8,
                                        shrinkA=0, shrinkB=0, connectionstyle='arc3,rad=0.0'),
                        zorder=4)
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground='white')])
    elif np.isclose(tx, 2.3):
        t = ax.annotate(f"{tx:g}",
                        xy=(tx, ty), xycoords='data',
                        xytext=(15, 15), textcoords='offset points',
                        ha='left', va='bottom', fontsize=9, color='0.1',
                        arrowprops=dict(arrowstyle='-', color='0.35', lw=0.8,
                                        shrinkA=0, shrinkB=0, connectionstyle='arc3,rad=0.0'),
                        zorder=4)
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground='white')])

Tc = 2.27
ax.axvline(Tc, color='0.2', linestyle='--', linewidth=1.2, zorder=1)
ax.text(Tc + 0.044, 0.77 * (y.max() if len(y) > 0 else 1.0), r'$T_c \approx 2.27$',
        fontsize=10, color='0.2', va='top')

for spine in ['left', 'right', 'top', 'bottom']:
    ax.spines[spine].set_visible(True)
    ax.spines[spine].set_linewidth(0.9)
ax.tick_params(direction='out', length=4, width=1)

ax.set_xlabel('Temperature')
ax.set_ylabel('Train Loss at Epoch 5')
xmin = x.min() - 0.2 if len(x) > 0 else 0.0
xmax = 3.5 + 0.2
ax.set_xlim(xmin, xmax)
ymin = max(0.0, y.min() - 0.02)
ax.set_ylim(ymin, 0.9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'training_loss_at_epoch_5.png'), dpi=300, bbox_inches='tight')
plt.close()
print("Saved: training_loss_curves.png and training_loss_at_epoch_5.png in", OUT_DIR)

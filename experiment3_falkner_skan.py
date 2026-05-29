"""Experiment 3: Falkner-Skan Family — shooting reference solutions"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from utils import falkner_skan_shooting, trapz_bl_integrals, plot_style
os.makedirs('results', exist_ok=True)
plot_style()

ETA_MAX   = 10.0
beta_vals = [-0.15, -0.05, 0.0, 0.1, 0.3, 0.5, 1.0]

print("="*65)
print("  Experiment 3: Falkner-Skan Family (Shooting Reference)")
print("="*65)

results = {}
for beta in beta_vals:
    ref = falkner_skan_shooting(beta, eta_max=ETA_MAX, n_pts=2000)
    ri  = trapz_bl_integrals(ref['fp'], ref['eta'])
    results[beta] = {'ref': ri, 'ref_fpp0': ref['fpp0'],
                     'eta': ref['eta'], 'fp': ref['fp'], 'fpp': ref['fpp']}
    print(f"  β={beta:+.3f}  f''(0)={ref['fpp0']:.5f}  "
          f"δ*={ri['delta_star']:.5f}  θ={ri['theta']:.5f}  H={ri['H']:.5f}")

# Generate figures
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
fig.subplots_adjust(wspace=0.38)
betas  = list(results.keys())
ds = [results[b]['ref']['delta_star'] for b in betas]
th = [results[b]['ref']['theta']      for b in betas]
H  = [results[b]['ref']['H']          for b in betas]
fp0= [results[b]['ref_fpp0']          for b in betas]

for ax, vals, lbl, title in zip(
        axes[:3],
        [ds, th, H],
        [r'$\delta^*\sqrt{Re_x}$', r'$\theta\sqrt{Re_x}$', r'$H = \delta^*/\theta$'],
        ['Displacement thickness', 'Momentum thickness', 'Shape factor']):
    ax.plot(betas, vals, 'k-o', ms=6, lw=2.0)
    ax.axvline(0, color='gray', ls=':', lw=1.0, alpha=0.7)
    ax.set_xlabel(r'$\beta$ (Hartree parameter)', fontsize=11)
    ax.set_ylabel(lbl, fontsize=11); ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
fig.suptitle(r'Falkner--Skån BL Thickness vs.\ Pressure Gradient $\beta$', fontsize=12)
fig.savefig('results/fig5_falkner_skan_thickness.pdf', bbox_inches='tight')
print("  Saved: results/fig5_falkner_skan_thickness.pdf")

# Velocity profiles
fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.5))
cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(betas)))
for i, b in enumerate(betas):
    r = results[b]
    axes2[0].plot(r['eta'], r['fp'],  lw=1.8, color=cmap[i], label=fr'$\beta={b}$')
    axes2[1].plot(r['eta'], r['fpp'], lw=1.8, color=cmap[i])
axes2[0].set_xlabel(r'$\eta$'); axes2[0].set_ylabel(r"$f'(\eta) = u/U_\infty$")
axes2[0].set_title("Velocity profiles"); axes2[0].legend(fontsize=8, ncol=2)
axes2[1].set_xlabel(r'$\eta$'); axes2[1].set_ylabel(r"$f''(\eta)$")
axes2[1].set_title("Shear stress profiles")
for ax in axes2: ax.grid(alpha=0.3); ax.set_xlim(0, 8)
fig2.savefig('results/fig6_falkner_skan_profiles.pdf', bbox_inches='tight')
print("  Saved: results/fig6_falkner_skan_profiles.pdf")

# LaTeX table
rows = ""
for b in betas:
    r = results[b]
    rows += (f"  ${b:+.3f}$ & ${r['ref_fpp0']:.5f}$ & "
             f"${r['ref']['delta_star']:.5f}$ & ${r['ref']['theta']:.5f}$ & "
             f"${r['ref']['H']:.5f}$ \\\\\n")
tbl = ("\\begin{table}[htbp]\n\\centering\n"
       "\\caption{Falkner--Skån boundary layer parameters (shooting method reference).}\n"
       "\\label{tab:fs}\n"
       "\\begin{tabular}{ccccc}\n\\toprule\n"
       "$\\beta$ & $f''(0)$ & $\\delta^*\\sqrt{Re_x}$ & $\\theta\\sqrt{Re_x}$ & $H$ \\\\\n\\midrule\n"
       + rows + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
with open('results/table3_falkner_skan.tex','w') as fh: fh.write(tbl)
print("  Saved: results/table3_falkner_skan.tex")
print("\nExperiment 3 complete.")

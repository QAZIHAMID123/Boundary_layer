"""
experiment2_spectral_bias.py
══════════════════════════════════════════════════════════════════════════════
EXPERIMENT 2  —  Spectral Bias Analysis (K sweep)
══════════════════════════════════════════════════════════════════════════════

Sweeps over basis size K ∈ {6,10,14,18,22,28} and records:
  - Relative L2 error in f'(η) and f''(η)
  - Displacement thickness error (%)

Key finding: f'' error is consistently 5-20× larger than f' error —
the near-wall shear stress is harder to resolve (spectral bias).

Usage:  python experiment2_spectral_bias.py
"""

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.special import eval_chebyt

sys.path.insert(0, os.path.dirname(__file__))
from utils import (blasius_shooting, trapz_bl_integrals,
                   l2_relative_error, plot_style)
from pinn_poly import PolynomialPINN

os.makedirs('results', exist_ok=True)
plot_style()

ETA_MAX = 12.0

print("="*65)
print("  Experiment 2: Spectral Bias — K sweep")
print("="*65)

ref      = blasius_shooting(ETA_MAX, 2000)
ri       = trapz_bl_integrals(ref['fp'], ref['eta'])
eta_eval = np.linspace(0, ETA_MAX, 600)
fp_ref   = interp1d(ref['eta'], ref['fp'],  kind='cubic')(eta_eval)
fpp_ref  = interp1d(ref['eta'], ref['fpp'], kind='cubic')(eta_eval)

def warm_start(K):
    eta_fit = np.linspace(0.5, ETA_MAX-0.5, 300)
    f_fit   = interp1d(ref['eta'], ref['f'], kind='cubic')(eta_fit)
    xi      = 2*eta_fit/ETA_MAX - 1
    A       = np.column_stack([eval_chebyt(k, xi) for k in range(K+1)])
    c0,_,_,_ = np.linalg.lstsq(A, f_fit/eta_fit**2, rcond=None)
    return c0

K_vals   = [6, 10, 14, 18, 22, 28]
eta_col  = np.linspace(0.3, ETA_MAX-0.3, 120)
err_fp_K, err_fpp_K, err_ds_K = [], [], []

for K in K_vals:
    model   = PolynomialPINN(K=K, eta_max=ETA_MAX, ode='blasius')
    model.c = warm_start(K)
    model.train(eta_col, bc_weight=2.0, maxiter=2000, verbose=False)
    _,fp_p,fpp_p = model.evaluate(eta_eval)
    pi     = trapz_bl_integrals(fp_p, eta_eval)
    ef     = l2_relative_error(fp_p,  fp_ref)
    efpp   = l2_relative_error(fpp_p, fpp_ref)
    eds    = abs(pi['delta_star']-ri['delta_star'])/ri['delta_star']*100
    err_fp_K.append(ef); err_fpp_K.append(efpp); err_ds_K.append(eds)
    print(f"  K={K:2d}  L2(f')={ef:.3e}  L2(f'')={efpp:.3e}  δ* err={eds:.3f}%")

# ── Figures ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1,3,figsize=(13,4.5)); fig.subplots_adjust(wspace=0.38)

axes[0].loglog(K_vals,err_fp_K, 'b-o',ms=6,lw=1.8,label=r"$L^2$ err $f'$")
axes[0].loglog(K_vals,err_fpp_K,'r-s',ms=6,lw=1.8,label=r"$L^2$ err $f''$")
axes[0].set_xlabel('Basis size $K$'); axes[0].set_ylabel('Relative $L^2$ error')
axes[0].set_title('(a) Error vs. basis dimension'); axes[0].legend(fontsize=9)

axes[1].semilogy(K_vals,err_ds_K,'g-^',ms=6,lw=1.8)
axes[1].set_xlabel('$K$'); axes[1].set_ylabel(r'$\delta^*$ error (\%)')
axes[1].set_title(r'(b) Displacement thickness error')

near = eta_eval < 2.5
for K, color, ls in [(6,'#D85A30','--'),(22,'#185FA5','-.'):
    model   = PolynomialPINN(K=K, eta_max=ETA_MAX, ode='blasius')
    model.c = warm_start(K)
    model.train(eta_col, bc_weight=2.0, maxiter=2000, verbose=False)
    _,fp_p,_ = model.evaluate(eta_eval)
    axes[2].plot(eta_eval[near],fp_p[near],color=color,ls=ls,lw=1.8,label=f'$K={K}$')
axes[2].plot(eta_eval[near],fp_ref[near],'k-',lw=2,label='Shooting')
axes[2].set_xlabel(r'$\eta$ (near wall)'); axes[2].set_ylabel(r"$f'(\eta)$")
axes[2].set_title('(c) Near-wall velocity'); axes[2].legend(fontsize=9)

fig.savefig('results/fig4_spectral_bias.pdf'); plt.close()
print("\n  Saved: results/fig4_spectral_bias.pdf")

tex = (r"\begin{table}[ht]\centering" + "\n"
       r"\caption{Spectral bias: $L^2$ error vs.\ basis dimension $K$.}" + "\n"
       r"\begin{tabular}{cccc}\toprule" + "\n"
       r"$K$ & $L^2$ err $f'$ & $L^2$ err $f''$ & $\delta^*$ err (\%) \\" + "\n"
       r"\midrule" + "\n")
for K,ef,efpp,eds in zip(K_vals,err_fp_K,err_fpp_K,err_ds_K):
    tex += f"{K} & {ef:.3e} & {efpp:.3e} & {eds:.3f} \\\\\n"
tex += r"\bottomrule\end{tabular}\end{table}"
with open('results/table2_spectral_bias.tex','w') as f: f.write(tex)
print("  Saved: results/table2_spectral_bias.tex")
print("Experiment 2 complete.")

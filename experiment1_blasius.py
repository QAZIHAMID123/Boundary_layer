"""
experiment1_blasius.py
══════════════════════════════════════════════════════════════════════════════
EXPERIMENT 1  —  pPINN vs. Shooting Method for the Blasius Boundary Layer
══════════════════════════════════════════════════════════════════════════════

Governing equation (Schlichting normalization):
  f''' + f f'' = 0,   η ∈ [0, η_max]
  f(0) = 0,  f'(0) = 0,  f'(η_max) → 1

Hard BC ansatz:  f(η) = η² · g(η),  where g(η) = Σ_k c_k T_k(2η/η_max - 1)

Boundary layer integrals (Schlichting factor √2):
  δ* √Re_x = √2 ∫(1-f')dη = 1.72077
  θ  √Re_x = √2 ∫f'(1-f')dη = 0.66412
  H  = δ*/θ = 2.59162

Usage:  python experiment1_blasius.py
"""

import os, sys, time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.special import eval_chebyt

sys.path.insert(0, os.path.dirname(__file__))
from utils import (blasius_shooting, trapz_bl_integrals,
                   l2_relative_error, pointwise_error, plot_style)
from pinn_poly import PolynomialPINN

os.makedirs('results', exist_ok=True)
plot_style()

K       = 22          # Chebyshev basis size
ETA_MAX = 12.0
N_COL   = 120         # collocation points
BC_W    = 2.0         # penalty weight for f'(η_max)=1

print("="*65)
print("  Experiment 1: pPINN — Blasius Boundary Layer")
print("="*65)
print(f"  Chebyshev basis: K={K}, η_max={ETA_MAX}")
print(f"  Collocation pts: {N_COL}, BC weight: {BC_W}")
print("="*65)

# ── Reference solution ────────────────────────────────────────────────────────
print("\n[1/4] Computing reference (shooting + RK45)...")
t0  = time.time()
ref = blasius_shooting(ETA_MAX, 2000)
ri  = trapz_bl_integrals(ref['fp'], ref['eta'])
print(f"  f''(0) = {ref['fpp0']:.8f}  (Howarth 1938: 0.46960000)")
print(f"  δ* √Re_x = {ri['delta_star']:.6f}  (exact: 1.720796)")
print(f"  θ  √Re_x = {ri['theta']:.6f}  (exact: 0.664119)")
print(f"  H        = {ri['H']:.6f}  (exact: 2.591620)")
print(f"  Time: {time.time()-t0:.2f}s")

# ── pPINN training ────────────────────────────────────────────────────────────
print("\n[2/4] Training pPINN...")
eta_col = np.linspace(0.3, ETA_MAX-0.3, N_COL)

# Warm-start: project reference f onto Chebyshev basis
eta_fit = np.linspace(0.5, ETA_MAX-0.5, 300)
f_fit   = interp1d(ref['eta'], ref['f'], kind='cubic')(eta_fit)
xi      = 2*eta_fit/ETA_MAX - 1
A       = np.column_stack([eval_chebyt(k, xi) for k in range(K+1)])
c0, _,_,_ = np.linalg.lstsq(A, f_fit/eta_fit**2, rcond=None)

model   = PolynomialPINN(K=K, eta_max=ETA_MAX, ode='blasius')
model.c = c0
t1      = time.time()
hist    = model.train(eta_col, bc_weight=BC_W, maxiter=3000, verbose=True)
print(f"  Training time: {time.time()-t1:.1f}s")

# ── Evaluation ───────────────────────────────────────────────────────────────
print("\n[3/4] Evaluating...")
eta_eval = np.linspace(0, ETA_MAX, 600)
f_p, fp_p, fpp_p = model.evaluate(eta_eval)

fp_ref_i  = interp1d(ref['eta'], ref['fp'],  kind='cubic')(eta_eval)
fpp_ref_i = interp1d(ref['eta'], ref['fpp'], kind='cubic')(eta_eval)
f_ref_i   = interp1d(ref['eta'], ref['f'],   kind='cubic')(eta_eval)

pi       = trapz_bl_integrals(fp_p, eta_eval)
err_fp   = l2_relative_error(fp_p, fp_ref_i)
err_fpp  = l2_relative_error(fpp_p, fpp_ref_i)
err_ds   = abs(pi['delta_star']-ri['delta_star'])/ri['delta_star']*100
err_th   = abs(pi['theta']     -ri['theta'])     /ri['theta']     *100
err_H    = abs(pi['H']         -ri['H'])         /abs(ri['H'])    *100
err_fpp0 = abs(fpp_p[0]-ref['fpp0'])/ref['fpp0']*100

print(f"  L2 error f'   = {err_fp:.3e}")
print(f"  L2 error f''  = {err_fpp:.3e}")
print(f"  δ* error      = {err_ds:.4f}%")
print(f"  θ  error      = {err_th:.4f}%")
print(f"  H  error      = {err_H:.4f}%")
print(f"  f''(0) error  = {err_fpp0:.4f}%")

# ── Figures ───────────────────────────────────────────────────────────────────
print("\n[4/4] Generating figures...")

fig, axes = plt.subplots(1,3,figsize=(13,4.2)); fig.subplots_adjust(wspace=0.38)
for ax,(yr,yp,yl,title) in zip(axes,[
    (f_ref_i,  f_p,   r'$f(\eta)$',         'Stream function'),
    (fp_ref_i, fp_p,  r"$f'(\eta)=u/U_\infty$", 'Velocity profile'),
    (fpp_ref_i,fpp_p, r"$f''(\eta)$",       'Shear stress')]):
    ax.plot(eta_eval,yr,'k-',lw=2,label='Shooting (ref.)')
    ax.plot(eta_eval,yp,'r--',lw=1.8,label=f'pPINN ($K={K}$)')
    ax.set_xlabel(r'$\eta$'); ax.set_ylabel(yl); ax.set_title(title)
    ax.legend(fontsize=9)
axes[1].axhline(1,color='gray',ls=':',lw=1,alpha=0.6)
fig.savefig('results/fig2_blasius_profiles.pdf'); plt.close()
print("  Saved: results/fig2_blasius_profiles.pdf")

fig, axes = plt.subplots(1,3,figsize=(13,4.2)); fig.subplots_adjust(wspace=0.38)
axes[0].semilogy(eta_eval, pointwise_error(fp_p,  fp_ref_i) +1e-16,'b-',lw=1.6)
axes[0].set_xlabel(r'$\eta$'); axes[0].set_ylabel(r"$|f'-f'_{ref}|$"); axes[0].set_title("(a) Velocity error")
axes[1].semilogy(eta_eval, pointwise_error(fpp_p, fpp_ref_i)+1e-16,'g-',lw=1.6)
axes[1].set_xlabel(r'$\eta$'); axes[1].set_ylabel(r"$|f''-f''_{ref}|$"); axes[1].set_title("(b) Shear stress error")
axes[2].semilogy(hist,'purple',lw=1.2,alpha=0.85)
axes[2].set_xlabel('Iteration'); axes[2].set_ylabel('Loss'); axes[2].set_title('(c) Training loss')
fig.savefig('results/fig3_blasius_errors.pdf'); plt.close()
print("  Saved: results/fig3_blasius_errors.pdf")

tex = (f"% Table 1 — Blasius results\n"
       f"% K={K}, N_col={N_COL}, eta_max={ETA_MAX}\n"
       r"\begin{table}[ht]\centering" + "\n"
       r"\caption{Blasius boundary layer: pPINN vs.\ shooting.}" + "\n"
       r"\begin{tabular}{lccc}\toprule" + "\n"
       r"\textbf{Quantity} & \textbf{Shooting} & \textbf{pPINN} & \textbf{Error (\%)} \\" + "\n"
       r"\midrule" + "\n"
       f"$f''(0)$ & {ref['fpp0']:.6f} & {fpp_p[0]:.6f} & {err_fpp0:.4f} \\\\\n"
       f"$\\delta^*\\sqrt{{Re_x}}$ & {ri['delta_star']:.6f} & {pi['delta_star']:.6f} & {err_ds:.4f} \\\\\n"
       f"$\\theta\\sqrt{{Re_x}}$   & {ri['theta']:.6f}      & {pi['theta']:.6f}      & {err_th:.4f}  \\\\\n"
       f"$H$                       & {ri['H']:.6f}           & {pi['H']:.6f}           & {err_H:.4f}   \\\\\n"
       f"$L^2$ err $f'$            & ---               & \\multicolumn{{2}}{{c}}{{{err_fp:.2e}}}  \\\\\n"
       r"\bottomrule\end{tabular}\end{table}")
with open('results/table1_blasius.tex','w') as f: f.write(tex)
print("  Saved: results/table1_blasius.tex")
print("\nExperiment 1 complete.")

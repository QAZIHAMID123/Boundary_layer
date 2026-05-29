"""
Polynomial-basis PINN (pPINN) — converges reliably without PyTorch.
f(η) = η² · Σ_k c_k T_k(η/η_max)
Exact BCs: f(0)=0, f'(0)=0; soft BC: f'(η_max)=1.
This is equivalent to a PINN whose 'network' is a shallow Chebyshev basis.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import eval_chebyt

class PolynomialPINN:
    """
    f(η) = η² · g(η),  g(η) = Σ_{k=0}^K c_k T_k(2η/η_max - 1)
    where T_k = Chebyshev polynomial of the first kind.
    """
    def __init__(self, K=20, eta_max=12.0, ode='blasius'):
        self.K, self.eta_max, self.ode = K, eta_max, ode
        self.c = np.zeros(K+1)
        self.c[0] = 0.04  # rough initial guess: g ≈ 0.04 → f' ≈ 0.08η

    def _T(self, eta, deriv=0):
        """Chebyshev basis matrix (N,K+1) for derivative order deriv."""
        xi = 2*eta/self.eta_max - 1   # map to [-1,1]
        N, K = len(eta), self.K
        T = np.zeros((N, K+1))
        for k in range(K+1):
            if deriv == 0:
                T[:,k] = eval_chebyt(k, xi)
            elif deriv == 1:
                # d T_k / deta = d T_k/dxi * dxi/deta = T_k'(xi) * 2/eta_max
                # T_k'(xi) = k U_{k-1}(xi) (U = Chebyshev of 2nd kind)
                from scipy.special import eval_chebyu
                if k==0: T[:,k]=0
                else:    T[:,k]=k*eval_chebyu(k-1,xi)*2/self.eta_max
            elif deriv == 2:
                from scipy.special import eval_chebyu
                # d²T_k/deta² computed via FD for k>1 (simpler)
                h=1e-5
                T[:,k]=(eval_chebyt(k,2*(eta+h)/self.eta_max-1)
                       -2*eval_chebyt(k,xi)
                       +eval_chebyt(k,2*(eta-h)/self.eta_max-1))/h**2
            elif deriv == 3:
                from scipy.special import eval_chebyu
                h=1e-4
                T[:,k]=(eval_chebyt(k,2*(eta+2*h)/self.eta_max-1)
                       -2*eval_chebyt(k,2*(eta+h)/self.eta_max-1)
                       +2*eval_chebyt(k,2*(eta-h)/self.eta_max-1)
                       -eval_chebyt(k,2*(eta-2*h)/self.eta_max-1))/(2*h**3)
        return T

    def _fterms(self, eta, c):
        """f, f', f'', f''' from ansatz f = η²·g(η)."""
        eta = np.asarray(eta, float)
        g   = self._T(eta,0) @ c
        gp  = self._T(eta,1) @ c
        gpp = self._T(eta,2) @ c
        gppp= self._T(eta,3) @ c
        e=eta
        f    = e**2*g
        fp   = 2*e*g   + e**2*gp
        fpp  = 2*g     + 4*e*gp   + e**2*gpp
        fppp = 6*gp    + 6*e*gpp  + e**2*gppp
        return f, fp, fpp, fppp

    def _loss(self, c, eta_col, bc_w, beta=0.0):
        f,fp,fpp,fppp = self._fterms(eta_col, c)
        if self.ode == 'blasius':
            r = fppp + f*fpp
        else:  # Falkner-Skan
            r = fppp + f*fpp + beta*(1-fp**2)
        l_pde = float(np.mean(r**2))
        eM=np.array([self.eta_max*0.97])
        _,fpM,_,_ = self._fterms(eM, c)
        l_bc = float((fpM[0]-1.0)**2)
        return l_pde + bc_w * l_bc

    def train(self, eta_col, bc_weight=5.0, beta=0.0,
              maxiter=2000, verbose=True):
        history = []
        it = [0]
        def cb(c):
            it[0]+=1
            l=self._loss(c,eta_col,bc_weight,beta)
            history.append(l)
            if verbose and it[0]%500==0:
                print(f"  iter {it[0]:5d} | loss {l:.3e}")
        res = minimize(self._loss, self.c,
                       args=(eta_col, bc_weight, beta),
                       method='L-BFGS-B',
                       options={'maxiter':maxiter,'ftol':1e-20,'gtol':1e-12},
                       callback=cb)
        self.c = res.x
        if verbose:
            print(f"  Converged={res.success} | loss={res.fun:.3e}")
        history.append(float(res.fun))
        return history

    def evaluate(self, eta_grid):
        f,fp,fpp,_ = self._fterms(eta_grid, self.c)
        return f, fp, fpp

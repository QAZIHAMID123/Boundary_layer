"""utils.py — PINN boundary layer utilities. Pure NumPy + scipy."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt

def plot_style():
    plt.rcParams.update({
        'font.family':'serif','font.size':11,'axes.labelsize':12,
        'axes.titlesize':12,'legend.fontsize':10,
        'axes.linewidth':0.8,'lines.linewidth':1.8,
        'figure.dpi':150,'savefig.dpi':300,'savefig.bbox':'tight',
        'axes.grid':True,'grid.alpha':0.3,'grid.linewidth':0.5,
    })

# ── ODE reference solutions ───────────────────────────────────────────────────
def _shoot(ode_fn, eta_max, lo, hi, n=60):
    for _ in range(n):
        mid=0.5*(lo+hi)
        s=solve_ivp(ode_fn,[0,eta_max],[0.,0.,mid],
                    method='RK45',max_step=0.02,rtol=1e-10,atol=1e-12)
        if s.y[1,-1]>1.0: hi=mid
        else:              lo=mid
    return mid

def blasius_shooting(eta_max=12.0, n_pts=2000):
    """f'''+ff''=0.  Returns dict(eta,f,fp,fpp,fpp0)."""
    ode=lambda t,y:[y[1],y[2],-y[0]*y[2]]
    fpp0=_shoot(ode,eta_max,0.3,0.9)
    s=solve_ivp(ode,[0,eta_max],[0.,0.,fpp0],method='RK45',
                max_step=eta_max/n_pts,rtol=1e-12,atol=1e-14,dense_output=True)
    eta=np.linspace(0,eta_max,n_pts)
    F=s.sol(eta)
    return dict(eta=eta,f=F[0],fp=F[1],fpp=F[2],fpp0=fpp0)

def falkner_skan_shooting(beta, eta_max=12.0, n_pts=2000):
    """f'''+ff''+beta(1-f'^2)=0."""
    ode=lambda t,y:[y[1],y[2],-y[0]*y[2]-beta*(1-y[1]**2)]
    g0=max(0.1,0.4696*(1+beta))
    fpp0=_shoot(ode,eta_max,max(0,g0-1.2),g0+1.5)
    s=solve_ivp(ode,[0,eta_max],[0.,0.,fpp0],method='RK45',
                max_step=eta_max/n_pts,rtol=1e-11,atol=1e-13,dense_output=True)
    eta=np.linspace(0,eta_max,n_pts)
    F=s.sol(eta)
    return dict(eta=eta,f=F[0],fp=F[1],fpp=F[2],fpp0=fpp0,beta=beta)

def trapz_bl_integrals(fp, eta):
    """delta*, theta, H × sqrt(Re_x). Schlichting: factor sqrt(2)."""
    dstar=np.sqrt(2)*np.trapezoid(1.0-fp,eta)
    theta=np.sqrt(2)*np.trapezoid(fp*(1.0-fp),eta)
    H=dstar/theta if theta>1e-12 else np.nan
    return dict(delta_star=dstar,theta=theta,H=H)

def l2_relative_error(pred,ref):
    d=np.sqrt(np.trapezoid(ref**2))
    return np.sqrt(np.trapezoid((pred-ref)**2))/d if d>1e-15 else np.nan

def pointwise_error(pred,ref): return np.abs(pred-ref)


class NumpyPINN:
    """
    Tanh PINN, pure NumPy. Uses hard BC enforcement via output ansatz:
      f_net(η) = η²·g(η)     →  f(0)=0, f'(0)=0  exactly
    and soft BC for f'(eta_max)=1. Trains with scipy L-BFGS-B.

    Network predicts g(η); output is f(η) = η² · g(η).
    f'(η) = 2η·g + η²·g'
    f''(η)= 2g + 4η·g' + η²·g''
    f'''(η)= 6g' + 6η·g'' + η²·g'''
    """
    def __init__(self, layer_sizes, eta_max=12.0, seed=42):
        rng=np.random.default_rng(seed)
        self.eta_max=eta_max
        self.layers=layer_sizes
        self.W,self.B=[],[]
        for i in range(len(layer_sizes)-1):
            fi,fo=layer_sizes[i],layer_sizes[i+1]
            std=np.sqrt(2.0/(fi+fo))
            self.W.append(rng.normal(0,std,(fo,fi)))
            self.B.append(np.zeros(fo))
        # Initialize last bias so g(η)≈0.05 → f'≈0.1η (reasonable start)
        self.B[-1][:]=0.05

    def _pack(self):
        return np.concatenate([w.ravel() for w in self.W]+[b.ravel() for b in self.B])

    def _unpack(self,p):
        idx=0
        szW=[(s[0]*s[1]) for s in [w.shape for w in self.W]]
        for i,(n,(fo,fi)) in enumerate(zip(szW,[w.shape for w in self.W])):
            self.W[i]=p[idx:idx+n].reshape(fo,fi); idx+=n
        for i,b in enumerate(self.B):
            n=b.size; self.B[i]=p[idx:idx+n]; idx+=n

    def _norm(self,eta): return 2.0*np.asarray(eta)/self.eta_max-1.0

    def _g(self,eta):
        """Network output g(η) — scalar for each eta in array."""
        x=self._norm(eta).reshape(-1,1)
        for i,(W,b) in enumerate(zip(self.W,self.B)):
            x=x@W.T+b
            if i<len(self.W)-1: x=np.tanh(x)
        return x[:,0]   # shape (N,)

    def _g_fd(self,eta,order):
        """d^k g/deta^k via 5-point stencil."""
        h=2e-4
        c={1:np.array([1,-8,0,8,-1])/(12*h),
           2:np.array([-1,16,-30,16,-1])/(12*h**2),
           3:np.array([-1,2,0,-2,1])/(2*h**3)}[order]
        eta=np.asarray(eta,float)
        return sum(c[k]*self._g(eta+(-2+k)*h) for k in range(5))

    # ── f and its derivatives (ansatz f = η² g) ──────────────────────────────
    def _f_terms(self,eta):
        """Returns f,fp,fpp,fppp at eta array."""
        eta=np.asarray(eta,float)
        g   =self._g(eta)
        gp  =self._g_fd(eta,1)
        gpp =self._g_fd(eta,2)
        gppp=self._g_fd(eta,3)
        e=eta
        f   = e**2*g
        fp  = 2*e*g + e**2*gp
        fpp = 2*g + 4*e*gp + e**2*gpp
        fppp= 6*gp + 6*e*gpp + e**2*gppp
        return f,fp,fpp,fppp

    def forward_batch(self,eta):
        f,_,_,_=self._f_terms(np.asarray(eta))
        return f

    def _loss(self,params,eta_col,bc_w):
        self._unpack(params)
        eta_col=np.asarray(eta_col)
        f,fp,fpp,fppp=self._f_terms(eta_col)
        r=fppp+f*fpp                       # Blasius: f'''+ff''
        l_pde=float(np.mean(r**2))

        # Only need soft BC on f'(eta_max)=1 (other BCs exact by ansatz)
        eM=np.array([self.eta_max*0.97])
        _,fpM,_,_=self._f_terms(eM)
        l_bc=float((fpM[0]-1.0)**2)
        return l_pde+bc_w*l_bc

    def train(self,n_steps,eta_col,bc_weight=20.,lr=None,
              log_every=200,verbose=True):
        history=[]
        it=[0]
        def callback(xk):
            it[0]+=1
            loss=self._loss(xk,eta_col,bc_weight)
            history.append(loss)
            if verbose and it[0]%log_every==0:
                print(f"  iter {it[0]:5d} | loss {loss:.4e}")
        p0=self._pack()
        res=minimize(self._loss,p0,args=(eta_col,bc_weight),
                     method='L-BFGS-B',
                     options={'maxfun':n_steps,'maxiter':n_steps,'ftol':1e-15,'gtol':1e-10},
                     callback=callback)
        self._unpack(res.x)
        if verbose:
            print(f"  Converged={res.success} | Final loss: {res.fun:.4e}")
        history.append(float(res.fun))
        return history

    def evaluate(self,eta_grid):
        eta_grid=np.asarray(eta_grid,float)
        f,fp,fpp,_=self._f_terms(eta_grid)
        return f,fp,fpp

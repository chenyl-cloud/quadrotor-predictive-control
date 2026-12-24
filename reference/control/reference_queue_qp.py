"""Independent SLSQP/NNLS reference for offline diagnostics, not an MPC fix."""
import numpy as np
from scipy.optimize import minimize,nnls
from control.condensed_queue_qp import CondensedQueueQP

class ReferenceQueueQP(CondensedQueueQP):
    def solve(self,z0,reference,initial=None):
        data=self.data(z0,reference)
        if data['fixed_violation']>1e-12:
            return {'success':False,'status':'fixed_constraint_infeasible',**data}
        A=self.C@self.D/self.row_scale[:,None];b=data['b']/self.row_scale
        g=self.D.T@data['g']
        x0=np.zeros(len(g)) if initial is None else self.L.T@np.asarray(initial).ravel()
        result=minimize(lambda y:.5*y@y+g@y,x0,jac=lambda y:y+g,
            constraints={'type':'ineq','fun':lambda y:b-A@y,'jac':lambda y:-A},
            method='SLSQP',options={'ftol':1e-12,'maxiter':300})
        y=result.x;active=b-A@y<1e-7
        dual=np.zeros(len(b))
        if np.any(active):dual[active]=nnls(A[active].T,-y-g,maxiter=10000)[0]
        v=self.D@y;lam=dual/self.row_scale;slack=self.C@v-data['b']
        kkt={'primal':float(max(0.,slack.max())),
            'stationarity':float(np.max(np.abs(self.H@v+data['g']+self.C.T@lam))),
            'dual_sign':float(max(0.,-lam.min())),'free_bound_dual':0.,
            'complementarity':float(np.max(np.abs(lam*slack)))}
        return {'success':bool(result.success),'status':str(result.message),'objective':float(.5*v@self.H@v+data['g']@v+data['constant']),
            'x':v,'lam_a':lam,'lam_x':np.zeros(len(v)),'kkt':kkt,
            'solver_y':y,'solver_lambda_a':dual,**data}

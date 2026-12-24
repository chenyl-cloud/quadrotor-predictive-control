"""Algebraically condensed d=1 queue MPC QP, for offline validation.

Same physical state/input boxes, command Q/R convention and horizon as frozen
QueueLinearMPC. No controller integration or fallback policy is included.
"""
import numpy as np
import casadi as cs

class CondensedQueueQP:
    def __init__(self, m, Q, R):
        self.m=m
        self.Q=np.asarray(Q);self.R=np.asarray(R)
        n=m.T*m.nu
        self.F=np.zeros((m.T+1,m.nx,n))
        for i in range(m.T):
            self.F[i+1]=m.A@self.F[i]
            if i:self.F[i+1,:,(i-1)*m.nu:i*m.nu]+=m.B
        self.Fflat=self.F.reshape(-1,n)
        self.W=np.kron(np.eye(m.T+1),self.Q)
        self.H=self.Fflat.T@self.W@self.Fflat+np.kron(np.eye(m.T),self.R)
        self.H=(self.H+self.H.T)/2
        # x0/x1/q0 are checked explicitly. q1..q39 repeat issued u0..u38.
        f=self.F[2:].reshape(-1,n);eye=np.eye(n)
        self.C=np.vstack([-f,f,-eye,eye])
        self.L=np.linalg.cholesky(self.H)
        self.D=np.linalg.solve(self.L.T,np.eye(n))
        transformed=self.C@self.D
        self.row_scale=np.linalg.norm(transformed,axis=1)
        assert np.all(self.row_scale>0)
        self.Hdm=cs.DM.eye(n)
        self.Cdm=cs.sparsify(cs.DM(transformed/self.row_scale[:,None]))
        self.solver=cs.conic('condensed_queue_qp','qrqp',
            {'h':self.Hdm.sparsity(),'a':self.Cdm.sparsity()},
            {'error_on_fail':False,'print_header':False,'print_iter':False,'print_info':False})
    def data(self,z0,reference):
        m=self.m
        c=np.zeros((m.T+1,m.nx));c[0]=z0[:m.nx]
        for i in range(m.T):
            c[i+1]=m.A@c[i]
            if i==0:c[i+1]+=m.B@z0[m.nx:]
        fixed=np.r_[m.xl-c[0],c[0]-m.xu,m.xl-c[1],c[1]-m.xu,
                    m.ul-z0[m.nx:],z0[m.nx:]-m.uu]
        error=(c+m.xe-reference).ravel()
        g=self.Fflat.T@self.W@error
        b=np.r_[np.tile(-m.xl,m.T-1)+c[2:].ravel(),
                np.tile(m.xu,m.T-1)-c[2:].ravel(),
                np.tile(-m.ul,m.T),np.tile(m.uu,m.T)]
        return {'c':c,'g':g,'b':b,'constant':.5*error@self.W@error,
                'fixed_violation':float(max(0.,fixed.max()))}
    def expand(self,z0,v):
        m=self.m;u=np.asarray(v).reshape(m.T,m.nu).T
        x=[z0[:m.nx]]
        for i in range(m.T):
            applied=z0[m.nx:] if i==0 else u[:,i-1]
            x.append(m.A@x[-1]+m.B@applied)
        return np.vstack([np.array(x).T,np.c_[z0[m.nx:],u]]),u
    def solve(self,z0,reference,initial=None):
        data=self.data(z0,reference)
        # Numerical tolerance is for equality roundoff only; original constraints
        # are independently verified on every successful solution.
        if data['fixed_violation']>1e-12:
            return {'success':False,'status':'fixed_constraint_infeasible',**data}
        kwargs={'h':self.Hdm,'g':self.D.T@data['g'],'a':self.Cdm,'lba':-np.inf,
                'uba':data['b']/self.row_scale,'lbx':-np.inf,'ubx':np.inf}
        if initial is not None:kwargs['x0']=self.L.T@np.asarray(initial).ravel()
        sol=self.solver(**kwargs)
        stats=self.solver.stats()
        result={'success':bool(stats.get('success',False)),
                'status':stats.get('return_status','unknown'),**data}
        result['solver_y']=np.array(sol['x']).ravel()
        result['solver_lambda_a']=np.array(sol['lam_a']).ravel()
        result['x']=self.D@result['solver_y']
        result['lam_a']=result['solver_lambda_a']/self.row_scale
        result['lam_x']=np.array(sol['lam_x']).ravel()
        result['iterations']=int(stats.get('iter_count',-1))
        v,lam,lamx=[result[k] for k in ['x','lam_a','lam_x']]
        slack=self.C@v-data['b']
        result['objective']=float(.5*v@self.H@v+data['g']@v+data['constant'])
        result['kkt']={'primal':float(max(0.,slack.max())),
            'stationarity':float(np.max(np.abs(self.H@v+data['g']+self.C.T@lam+lamx))),
            'dual_sign':float(max(0.,-lam.min())),
            'free_bound_dual':float(np.max(np.abs(lamx))),
            'complementarity':float(np.max(np.abs(lam*slack)))}
        return result

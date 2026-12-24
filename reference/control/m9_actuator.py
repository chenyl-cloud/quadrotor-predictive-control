"""M9 isolated RPM dynamics. No upstream modification; diagnostics never enter obs."""
import numpy as np

def advance(rpm, target, dt, tau):
    return np.array(target, dtype=float, copy=True) if tau == 0 else target+(rpm-target)*np.exp(-dt/tau)

def actuator_class(parent, alpha, tau, instances):
    if alpha <= 0 or tau < 0: raise ValueError('invalid actuator parameters')
    class Actuated(parent):
        def __init__(self, *args, **kwargs):
            self.m9_episodes=[]
            super().__init__(*args, **kwargs)
            if self.CTRL_FREQ != 50 or self.PYB_FREQ != 1000 or str(self.PHYSICS.value) != 'pyb':
                raise ValueError('M9 requires plain PYB 50Hz/1000Hz')
            self._reset_motor()
            instances.append(self)
        def _reset_motor(self):
            if getattr(self,'m9_trace',None):self.m9_episodes.append(np.array(self.m9_trace))
            self.m9_rpm=np.full(4,np.sqrt(self.MASS*self.GRAVITY_ACC/(4*self.KF)))
            self.m9_trace=[]
        def reset(self,*args,**kwargs):
            result=super().reset(*args,**kwargs)
            self._reset_motor()
            return result
        def _physics(self,rpm):
            self.m9_rpm=advance(self.m9_rpm,np.asarray(rpm),1/self.PYB_FREQ,tau)
            # alpha changes force/torque efficacy; m9_rpm is BEFORE adapter scaling.
            effective=self.m9_rpm if alpha == 1 else np.sqrt(alpha)*self.m9_rpm
            self.m9_trace.append(np.r_[rpm,self.m9_rpm,effective])
            return super()._physics(effective)
    return Actuated

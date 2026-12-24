"""FIFO action delay before the original environment's conversion/clipping."""
from collections import deque
import numpy as np


class FixedActionDelay:
    def __init__(self, step, dt, delay_steps, initial_action):
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError('delay_steps must be a nonnegative integer')
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive')
        self._step = step
        self.dt = float(dt)
        self.delay_steps = delay_steps
        self.initial_action = np.array(initial_action, dtype=float, copy=True)
        if self.initial_action.ndim != 1 or not np.isfinite(self.initial_action).all():
            raise ValueError('initial_action must be a finite vector')
        self.events = []
        self.resets = []
        self.reset()

    def reset(self):
        self.resets.append({'event_count':len(self.events)})
        self.queue = deque((None,self.initial_action.copy()) for _ in range(self.delay_steps))
        self.k = 0

    def step(self, action):
        issued = np.array(action, dtype=float, copy=True)
        if issued.shape != self.initial_action.shape or not np.isfinite(issued).all():
            raise ValueError('action must match finite initial_action shape')
        self.queue.append((self.k,issued.copy()))
        source_k, applied = self.queue.popleft()
        result = self._step(applied.copy())
        self.events.append({'k':self.k,'source_k':source_k,'delay_steps':self.delay_steps,
                            'issued_time_s':self.k*self.dt,'applied_time_s':self.k*self.dt,
                            'source_issue_time_s':None if source_k is None else source_k*self.dt,
                            'result_time_s':(self.k+1)*self.dt,
                            'issued':issued.tolist(),'applied':applied.tolist()})
        self.k += 1
        return result

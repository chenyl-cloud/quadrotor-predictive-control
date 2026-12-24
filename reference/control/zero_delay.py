"""Zero-delay action boundary. Positive delays are deliberately not implemented yet."""
import numpy as np


class ZeroDelayStep:
    """One issued action is forwarded once in the same control interval."""
    def __init__(self, step, dt):
        self._step = step
        self.dt = float(dt)
        self.events = []
        self.resets = []
        self.k = 0

    def reset(self):
        # Reset bookkeeping only; caller performs exactly one original env.reset.
        self.resets.append({'event_count': len(self.events)})
        self.k = 0

    def step(self, action):
        issued = np.array(action, copy=True)
        applied = issued.copy()
        result = self._step(applied)
        self.events.append({'k': self.k, 'issued_time_s': self.k*self.dt,
                            'applied_time_s': self.k*self.dt,
                            'result_time_s': (self.k+1)*self.dt,
                            'issued': issued.tolist(), 'applied': applied.tolist()})
        self.k += 1
        return result

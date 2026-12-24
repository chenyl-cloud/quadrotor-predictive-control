"""Three bounded hybrid residual models for temporal wind.

Each history row is the public [state_j(17), issued_j(4),
completed_error_(j+1)(12)] transition. No true wind, future measurement,
episode time, seed or identifier is accepted as a feature.
All normalization is supplied by the caller from its permitted train subset.

Forecasting encodes completed history once. Its residual head reads its own
predicted public state, the provided candidate command and relative elapsed
forecast time. Known zero-wind rigid-body/motor physics remains explicit.
"""
from collections.abc import Mapping
import torch
from torch import nn
from uavpc.dynamics import torch_physics

HISTORY_DIM = 33
STATE_DIM = 17
RESIDUAL_DIM = 6
HORIZON_SECONDS = .5


def _batch_compatible_prefix(source, target):
    return len(source) <= len(target) and all(
        a == b or a == 1 for a, b in zip(source, target[:len(source)])
    )


def _expand_prefix(value, batch, trailing=1):
    """Share root-level state/history over extra candidate batch axes."""
    source = value.shape[:-trailing]
    tail = value.shape[-trailing:]
    if _batch_compatible_prefix(source, batch):
        return value.reshape(source+(1,)*(len(batch)-len(source))+tail).expand(batch+tail)
    return value.expand(batch+tail)


def _joint_batch(*shapes):
    batch = shapes[0]
    for source in shapes[1:]:
        if _batch_compatible_prefix(source, batch):
            continue
        if _batch_compatible_prefix(batch, source):
            batch = source
        else:
            batch = torch.broadcast_shapes(batch, source)
    return batch


class HybridModel(nn.Module):
    """Instant MLP, shared-transition/history MLP, or one-layer GRU.

    architecture: "instant", "history_mlp", "gru" ("instant_mlp" is an alias).
    history_steps limits GRU to its latest N completed rows without changing
    parameters. A shorter supplied sequence is also valid. History MLP always
    requires exactly 100 completed rows and never changes its width.
    Defaults follow ordinary nn.Module construction; use .to(device=...,
    dtype=torch.float64) explicitly for the validated scientific path.

    normalization maps history_mean/scale (33), state_mean/scale (17), and
    residual_scale (6). Candidate commands use history_mean/scale[17:21].
    This module never estimates/floors statistics, so the caller must supply
    strictly positive scales with its preregistered physical floor.
    """
    def __init__(self, architecture, normalization=None, history_steps=100):
        super().__init__()
        aliases = {"instant_mlp": "instant", "mlp": "instant"}
        self.architecture = aliases.get(architecture, architecture)
        if self.architecture not in ("instant", "history_mlp", "gru"):
            raise ValueError("architecture must be instant, history_mlp, or gru")
        if not isinstance(history_steps, int) or history_steps < 1:
            raise ValueError("history_steps must be a positive integer")
        if self.architecture == "history_mlp" and history_steps != 100:
            raise ValueError("The frozen history_mlp has exactly 100 rows")
        self.history_steps = history_steps
        if self.architecture == "instant":
            self.latent_dim = 33
        elif self.architecture == "history_mlp":
            self.transition_encoder = nn.Sequential(nn.Linear(33, 16), nn.Tanh())
            self.history_encoder = nn.Sequential(nn.Linear(100*16, 32), nn.Tanh())
            self.latent_dim = 32
        else:
            self.history_encoder = nn.GRU(input_size=33, hidden_size=64,
                                          num_layers=1, batch_first=True)
            self.latent_dim = 64
        self.head = nn.Sequential(
            nn.Linear(self.latent_dim+17+4+1, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 6),
        )
        # All architectures start as the same nominal zero-wind physics.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if normalization is None:
            normalization = {}
        if not isinstance(normalization, Mapping):
            raise TypeError("normalization must be a mapping")
        widths = {"history_mean": 33, "history_scale": 33,
                  "state_mean": 17, "state_scale": 17, "residual_scale": 6}
        for name, width in widths.items():
            default = torch.ones(width) if "scale" in name else torch.zeros(width)
            value = torch.as_tensor(normalization.get(name, default),
                                    dtype=self.head[0].weight.dtype).detach().clone()
            if value.shape != (width,) or not bool(torch.isfinite(value).all()):
                raise ValueError(name+" must be a finite vector of size "+str(width))
            if "scale" in name and not bool((value > 0).all()):
                raise ValueError(name+" must be strictly positive")
            self.register_buffer(name, value)

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def _check(self, value, trailing_width):
        if not isinstance(value, torch.Tensor) or value.shape[-1:] != (trailing_width,):
            raise ValueError("Input must be a tensor with trailing dimension "+str(trailing_width))
        if value.device != self.history_mean.device or value.dtype != self.history_mean.dtype:
            raise ValueError("Inputs must match the model's explicit device and dtype")

    def encode(self, history):
        """Encode completed public transitions; accepts (...,L,33)."""
        self._check(history, 33)
        if history.ndim < 2 or history.shape[-2] < 1:
            raise ValueError("At least one completed history transition is required")
        if self.architecture == "instant":
            # Older transitions have no path to this architecture's output.
            return (history[..., -1, :]-self.history_mean)/self.history_scale
        if self.architecture == "history_mlp":
            if history.shape[-2] != 100:
                raise ValueError("history_mlp needs exactly 100 completed transitions")
            history = (history-self.history_mean)/self.history_scale
            encoded = self.transition_encoder(history)
            return self.history_encoder(encoded.flatten(start_dim=-2))
        history = history[..., -self.history_steps:, :]
        history = (history-self.history_mean)/self.history_scale
        batch = history.shape[:-2]
        sequence = history.reshape(-1, history.shape[-2], 33)
        _, hidden = self.history_encoder(sequence)
        return hidden[-1].reshape(batch+(64,))

    def residual(self, z, state, issued, h_fraction):
        """Predict [a_world(3),alpha_body(3)]; no residual mean is added."""
        self._check(z, self.latent_dim)
        self._check(state, 17)
        self._check(issued, 4)
        batch = _joint_batch(state.shape[:-1], issued.shape[:-1], z.shape[:-1])
        state = _expand_prefix(state, batch)
        issued = _expand_prefix(issued, batch)
        z = _expand_prefix(z, batch)
        fraction = torch.as_tensor(h_fraction, device=state.device, dtype=state.dtype)
        if fraction.ndim == 0:
            fraction = fraction.expand(batch+(1,))
        elif fraction.shape == batch:
            fraction = fraction.unsqueeze(-1)
        else:
            fraction = _expand_prefix(fraction, batch)
        if fraction.shape != batch+(1,):
            raise ValueError("h_fraction must be scalar or broadcast to (...,1)")
        state_features = (state-self.state_mean)/self.state_scale
        command_features = (issued-self.history_mean[17:21])/self.history_scale[17:21]
        head_input = torch.cat((z, state_features, command_features, fraction), dim=-1)
        return self.head(head_input)*self.residual_scale

    def forecast(self, current, commands, history):
        """Predict (...,T,17), sharing root histories over candidate axes.

        Example: current(B,17), commands(B,C,T,4), history(B,L,33).
        The encoder is called once per root history and remains fixed for the
        whole horizon; every subsequent state is the model's own prediction.
        """
        self._check(current, 17)
        self._check(commands, 4)
        self._check(history, 33)
        if commands.ndim < 2 or history.ndim < 2:
            raise ValueError("commands/history require time dimensions")
        z = self.encode(history)
        batch = _joint_batch(commands.shape[:-2], current.shape[:-1], z.shape[:-1])
        state = _expand_prefix(current, batch)
        commands = _expand_prefix(commands, batch, trailing=2)
        z = _expand_prefix(z, batch)
        wind = state.new_zeros(batch+(3,))
        states = []
        for j in range(commands.shape[-2]):
            issued = commands[..., j, :]
            residual = self.residual(z, state, issued, j*torch_physics.DT/HORIZON_SECONDS)
            state = torch_physics.step(state, issued, wind, residual=residual)
            states.append(state)
        if not states:
            return current.new_empty(batch+(0, 17))
        return torch.stack(states, dim=-2)

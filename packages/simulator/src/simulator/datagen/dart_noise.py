"""DART action noise for state-machine data collection.

DART (Laskey et al. 2017, "DART: Noise Injection for Robust Imitation Learning",
arXiv:1703.09327) executes a perturbed version of the expert's action while the
dataset keeps the expert's clean action. The robot drifts slightly off the
expert's own path, and the recorded labels show how the expert brings it back,
so a policy trained on the data learns to recover from its own small errors.

The cup-stacking state machine is closed-loop (every step it recomputes the
joint targets from the current hand pose), so it corrects the perturbation by
itself; this module only produces the noise.

Usage in scripts/datagen/generate.py (enabled with --dart_noise_std > 0):
    noise = DartActionNoise(num_envs, action_dim=8, num_noisy_dims=7, std=0.02, smoothing=0.9, device=...)
    executed = noise.perturb(clean_action)   # clean_action is what gets recorded
    noise.reset()                            # at every episode reset
"""

from __future__ import annotations

import math

import torch


class DartActionNoise:
    """Temporally correlated Gaussian noise on the first `num_noisy_dims` action dimensions.

    noise_t = smoothing * noise_{t-1} + sqrt(1 - smoothing^2) * N(0, std^2)

    The sqrt factor keeps the stationary std equal to `std` for any smoothing.
    smoothing = 0 gives white noise; values near 1 give slow drifts, which push
    the arm further off its path than white noise of the same std.
    The remaining dimensions (here the gripper command) are never perturbed.
    """

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        num_noisy_dims: int,
        std: float,
        smoothing: float,
        device: torch.device | str,
    ) -> None:
        if not 0.0 <= smoothing < 1.0:
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")
        if not 0 < num_noisy_dims <= action_dim:
            raise ValueError(f"num_noisy_dims must be in 1..{action_dim}, got {num_noisy_dims}")
        self.std = std
        self.smoothing = smoothing
        self.num_noisy_dims = num_noisy_dims
        self._innovation_scale = math.sqrt(1.0 - smoothing**2)
        self._noise = torch.zeros(num_envs, num_noisy_dims, device=device)

    def reset(self) -> None:
        """Start the next episode with zero noise."""
        self._noise.zero_()

    def perturb(self, action: torch.Tensor) -> torch.Tensor:
        """Return a perturbed copy of `action` (num_envs, action_dim); `action` itself is not changed."""
        step = torch.randn_like(self._noise) * self.std
        self._noise = self.smoothing * self._noise + self._innovation_scale * step
        perturbed = action.clone()
        perturbed[:, : self.num_noisy_dims] += self._noise
        return perturbed

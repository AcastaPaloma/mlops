"""Online drift detection: Prelude RBF-MMD embedding drift + architecture-native K-bar drift."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch


class OnlineDriftMonitor:
    """Tracks two zero-extra-forward-pass drift signals in production:
      1. Prelude Embedding Drift: unbiased RBF-kernel Maximum Mean Discrepancy (MMD^2)
         comparing recent pooled `prelude_hidden` vectors against a reference baseline buffer.
      2. Loop-Depth Drift (K-bar): sliding-window mean loops executed & mean halt confidence.
    """

    def __init__(
        self,
        window_size: int = 128,
        mmd_threshold: float = 0.035,
        k_delta_threshold: float = 1.5,
    ) -> None:
        self.window_size = window_size
        self.mmd_threshold = mmd_threshold
        self.k_delta_threshold = k_delta_threshold

        self._ref_embs: torch.Tensor | None = None
        self._ref_k_mean: float | None = None
        self._sigma_sq: float = 1.0

        self._cur_embs: deque[torch.Tensor] = deque(maxlen=window_size)
        self._cur_loops: deque[float] = deque(maxlen=window_size)
        self._cur_halts: deque[float] = deque(maxlen=window_size)

        self.last_mmd: float = 0.0
        self.last_mean_k: float = 0.0
        self.last_mean_halt: float = 1.0
        self.alarm_active: bool = False

    def set_reference(self, embeddings: torch.Tensor, baseline_k_mean: float = 4.0) -> None:
        """Set reference baseline embeddings `(N, D)` from clean validation traffic."""
        ref = embeddings.detach().float().cpu()
        if ref.shape[0] > self.window_size:
            idx = torch.linspace(0, ref.shape[0] - 1, self.window_size).long()
            ref = ref[idx]
        # L2-normalize so MMD is scale-invariant across checkpoints
        ref = torch.nn.functional.normalize(ref, dim=-1)
        self._ref_embs = ref
        self._ref_k_mean = float(baseline_k_mean)

        # Median heuristic for RBF kernel bandwidth
        dists = torch.cdist(ref, ref, p=2).pow(2)
        med = float(torch.median(dists).item())
        self._sigma_sq = max(med, 1e-3)

    def _rbf_mmd2(self, x: torch.Tensor, y: torch.Tensor) -> float:
        gamma = 1.0 / (2.0 * self._sigma_sq)
        k_xx = torch.exp(-gamma * torch.cdist(x, x, p=2).pow(2)).mean()
        k_yy = torch.exp(-gamma * torch.cdist(y, y, p=2).pow(2)).mean()
        k_xy = torch.exp(-gamma * torch.cdist(x, y, p=2).pow(2)).mean()
        return max(0.0, float((k_xx + k_yy - 2.0 * k_xy).item()))

    def update(
        self,
        prelude_pooled: torch.Tensor,
        loops_executed: int,
        halt_probs: torch.Tensor,
    ) -> dict[str, float | bool]:
        """Ingest a batch of pooled prelude embeddings `(B, D)` and loop telemetry."""
        embs = torch.nn.functional.normalize(prelude_pooled.detach().float().cpu(), dim=-1)
        halts = halt_probs.detach().float().cpu().tolist()

        for i in range(embs.shape[0]):
            self._cur_embs.append(embs[i])
            self._cur_loops.append(float(loops_executed))
            h_val = float(halts[i]) if isinstance(halts[i], float) else float(halts[i][-1])
            self._cur_halts.append(h_val)

        self.last_mean_k = float(np.mean(self._cur_loops))
        self.last_mean_halt = float(np.mean(self._cur_halts))

        # Auto-bootstrap reference from first clean window if not explicitly set
        if self._ref_embs is None and len(self._cur_embs) >= min(32, self.window_size):
            self.set_reference(torch.stack(list(self._cur_embs), dim=0), self.last_mean_k)

        if self._ref_embs is not None and len(self._cur_embs) >= 16:
            cur_tensor = torch.stack(list(self._cur_embs), dim=0)
            self.last_mmd = self._rbf_mmd2(self._ref_embs, cur_tensor)
            k_shift = (
                self.last_mean_k - self._ref_k_mean if self._ref_k_mean is not None else 0.0
            )
            self.alarm_active = (self.last_mmd >= self.mmd_threshold) or (
                k_shift >= self.k_delta_threshold
            )

        return {
            "mmd": self.last_mmd,
            "mean_k": self.last_mean_k,
            "mean_halt": self.last_mean_halt,
            "alarm": self.alarm_active,
        }

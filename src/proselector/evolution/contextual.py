from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from .constants import OPERATIONS
from .models import EvolutionaryScorer, LogisticCalibration


class ContextResidual(torch.nn.Module):
    """Small residual adapter for frozen per-residue protein representations."""

    def __init__(self, context_dim: int, output_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.context_dim = context_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.encoder = torch.nn.Sequential(
            torch.nn.LayerNorm(context_dim),
            torch.nn.Linear(context_dim, hidden_dim),
            torch.nn.GELU(),
        )
        self.output = torch.nn.Linear(hidden_dim, output_dim)
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or context.shape[1] != self.context_dim:
            raise ValueError(
                f"context must have shape [rows, {self.context_dim}]"
            )
        return self.output(self.encoder(context.float()))


class ContextualEvolutionaryScorer(torch.nn.Module):
    """ProSelector heads plus frozen-context residual corrections.

    The class consumes already-computed residue representations. It never
    owns or updates the protein language model that produced them.
    """

    def __init__(
        self,
        base: EvolutionaryScorer,
        context_dim: int = 1280,
        residual_hidden_dim: int = 32,
    ):
        super().__init__()
        self.base = base
        self.context_dim = context_dim
        self.residual_hidden_dim = residual_hidden_dim
        self.event_residuals = torch.nn.ModuleDict(
            {
                operation: ContextResidual(context_dim, 1, residual_hidden_dim)
                for operation in OPERATIONS
            }
        )
        self.identity_residuals = torch.nn.ModuleDict(
            {
                operation: ContextResidual(context_dim, 20, residual_hidden_dim)
                for operation in OPERATIONS
            }
        )
        self.calibration = {
            operation: LogisticCalibration(1.0, 0.0) for operation in OPERATIONS
        }

    def predict(
        self, operation: str, features: torch.Tensor, context: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if operation not in OPERATIONS:
            raise ValueError(f"Unknown operation: {operation}")
        if len(features) != len(context):
            raise ValueError("feature and context row counts differ")
        base_event = self.base.event_heads[operation](features)
        base_identity = self.base.identity_heads[operation](features)
        event_logits = base_event + self.event_residuals[operation](context).squeeze(-1)
        identity_logits = base_identity + self.identity_residuals[operation](context)
        return {
            "event_logits": event_logits,
            "event_probability": self.calibration[operation].probabilities(event_logits),
            "identity_logits": identity_logits,
            "identity_probability": identity_logits.softmax(dim=-1),
        }

    def trainable_parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        torch.save(
            {
                "format": "evocompass-contextual-v1",
                "base": self.base.checkpoint(),
                "context_dim": self.context_dim,
                "residual_hidden_dim": self.residual_hidden_dim,
                "event_residuals": self.event_residuals.state_dict(),
                "identity_residuals": self.identity_residuals.state_dict(),
                "calibration": {
                    operation: {
                        "coefficient": self.calibration[operation].coefficient,
                        "intercept": self.calibration[operation].intercept,
                    }
                    for operation in OPERATIONS
                },
                "metadata": metadata or {},
            },
            Path(path),
        )

    @classmethod
    def load(
        cls, path: str | Path, map_location: str = "cpu"
    ) -> "ContextualEvolutionaryScorer":
        record = torch.load(Path(path), map_location=map_location, weights_only=True)
        if record.get("format") != "evocompass-contextual-v1":
            raise ValueError("Unsupported contextual checkpoint format")
        base_record = record["base"]
        base = EvolutionaryScorer(base_record["input_dim"], base_record["hidden_dim"])
        for operation in OPERATIONS:
            part = base_record["operations"][operation]
            base.event_heads[operation].load_state_dict(part["event_state_dict"])
            base.identity_heads[operation].load_state_dict(part["identity_state_dict"])
            base.calibration[operation] = LogisticCalibration(**part["calibration"])
        model = cls(base, record["context_dim"], record["residual_hidden_dim"])
        model.event_residuals.load_state_dict(record["event_residuals"])
        model.identity_residuals.load_state_dict(record["identity_residuals"])
        model.calibration = {
            operation: LogisticCalibration(**record["calibration"][operation])
            for operation in OPERATIONS
        }
        return model

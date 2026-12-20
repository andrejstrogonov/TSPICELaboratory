"""CfC trajectory surrogate for TCAD CSV exports.

The model is a compact closed-form continuous-time recurrent network. It consumes
the current operating point and spatially averaged TCAD state and predicts the
next averaged state; it is a warm-start/surrogate, not a replacement for TCAD.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn

TIME_SCALE_S = 1e-9
CURRENT_SCALE_A = 1e-3
CHARGE_SCALE_C = 1e-12


def _read_trajectory(path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    if data.size < 2:
        raise ValueError(f"{path}: минимум две точки нужны для обучения CfC")
    data = np.atleast_1d(data)
    required = (
        "time_s",
        "bias_v",
        "current_a",
        "charge_c",
        "mean_potential_v",
        "mean_n_m3",
        "mean_p_m3",
        "mean_ion_m3",
        "mean_temperature_k",
    )
    if data.dtype.names is None or any(name not in data.dtype.names for name in required):
        raise ValueError(f"{path}: CSV не соответствует схеме TCAD trajectory")

    time_s = np.asarray(data["time_s"], dtype=np.float64)
    if not np.all(np.isfinite(time_s)) or np.any(np.diff(time_s) <= 0):
        raise ValueError(f"{path}: time_s должен быть конечным и строго возрастающим")
    densities = np.column_stack(
        [
            np.log10(np.maximum(data["mean_n_m3"], 1.0)),
            np.log10(np.maximum(data["mean_p_m3"], 1.0)),
            np.log10(np.maximum(data["mean_ion_m3"], 1.0)),
        ]
    )
    state = np.column_stack(
        [
            data["mean_potential_v"],
            densities / 30.0,
            data["mean_temperature_k"] / 300.0,
        ]
    )
    features = np.column_stack(
        [
            data["bias_v"],
            data["current_a"] / CURRENT_SCALE_A,
            data["charge_c"] / CHARGE_SCALE_C,
            state,
        ]
    )
    values = np.column_stack([time_s, features, state])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path}: CSV содержит NaN или бесконечные значения")
    dt = np.diff(time_s) / TIME_SCALE_S
    inputs = torch.as_tensor(features[:-1], dtype=torch.float32)
    targets = torch.as_tensor(state[1:], dtype=torch.float32)
    intervals = torch.as_tensor(dt, dtype=torch.float32)
    return inputs, targets, intervals


class CfCCell(nn.Module):
    """A stable exponential-decay cell with a learned per-unit time constant."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.state_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.log_time_constant = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self, inputs: torch.Tensor, dt: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        candidate = torch.tanh(
            self.input_projection(inputs) + self.state_projection(state)
        )
        time_constant = torch.nn.functional.softplus(self.log_time_constant) + 1e-4
        decay = torch.exp(-dt.clamp_min(0.0).unsqueeze(-1) / time_constant)
        return decay * state + (1.0 - decay) * candidate


class CfCTrajectoryModel(nn.Module):
    def __init__(self, input_size: int = 8, hidden_size: int = 64, output_size: int = 5):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = CfCCell(input_size, hidden_size)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(
        self,
        inputs: torch.Tensor,
        dt: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 2 or dt.ndim != 1 or inputs.shape[0] != dt.shape[0]:
            raise ValueError("Ожидаются inputs [steps, features] и dt [steps]")
        state = (
            inputs.new_zeros(self.hidden_size)
            if initial_state is None
            else initial_state
        )
        predictions = []
        for sample, interval in zip(inputs, dt):
            state = self.cell(sample, interval, state)
            predictions.append(self.readout(state))
        if not predictions:
            return inputs.new_empty((0, self.readout.out_features)), state
        return torch.stack(predictions), state


def train_cfc(
    csv_paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    epochs: int = 500,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
) -> CfCTrajectoryModel:
    """Train on complete CSV trajectories and save a portable state dict."""
    episodes = [_read_trajectory(Path(path)) for path in csv_paths]
    if not episodes:
        raise ValueError("Нужен хотя бы один CSV TCAD-траектории")
    model = CfCTrajectoryModel(hidden_size=hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad()
        losses = []
        for inputs, targets, intervals in episodes:
            predictions, _ = model(inputs, intervals)
            losses.append(torch.mean((predictions - targets) ** 2))
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_size": 8,
            "hidden_size": hidden_size,
            "output_size": 5,
            "time_scale_s": TIME_SCALE_S,
            "feature_scales": {
                "current_a": CURRENT_SCALE_A,
                "charge_c": CHARGE_SCALE_C,
            },
        },
        destination,
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="TCAD trajectory CSV files")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt checkpoint")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--hidden-size", type=int, default=64)
    args = parser.parse_args()
    train_cfc(args.csv, args.output, epochs=args.epochs, hidden_size=args.hidden_size)


if __name__ == "__main__":
    main()

"""Patch dimensions are first estimates. The RLC sweep is an independent teaching model."""

from pathlib import Path
from typing import Literal

import numpy as np
import skrf as rf
from pydantic import BaseModel, ConfigDict, Field


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    frequency_ghz: float = Field(ge=0.5, le=6.0, allow_inf_nan=False)
    antenna: Literal["patch"]
    substrate: Literal["FR4"]


def dimensions_mm(ghz):
    # Classical rectangular patch transmission-line approximation with fringing.
    er, h = 4.4, 1.6  # teaching assumptions, not a manufacturer's data sheet
    half_wave = 299.792458 / (2 * ghz)  # mm
    w = half_wave * np.sqrt(2 / (er + 1))
    eff = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 * h / w)
    fringing = 0.412 * h * (eff + 0.3) * (w / h + 0.264) / ((eff - 0.258) * (w / h + 0.8))
    return float(w), float(half_wave / np.sqrt(eff) - 2 * fringing)


def simulate(setup: Setup, out=None, offset_pct=2.0):
    """Sweep a synthetic series RLC circuit with a known offset, R and Q."""
    f = setup.frequency_ghz
    width, length = dimensions_mm(f)
    freq = np.linspace(0.90, 1.10, 401) * f
    f0 = f * (1 + offset_pct / 100)
    z = 60 * (1 + 1j * 20 * (freq / f0 - f0 / freq))  # R=60 ohm, Q=20
    net = rf.Network(
        frequency=rf.Frequency.from_f(freq, unit="ghz"), z=z[:, None, None], z0=50, name="synthetic"
    )
    s11 = net.s_db[:, 0, 0]
    best, target = int(np.argmin(s11)), int(np.argmin(abs(freq - f)))
    values = {
        "model": "synthetic series RLC, not a field solution",
        "width_mm_estimate": round(width, 2),
        "length_mm_estimate": round(length, 2),
        "target_ghz": f,
        "s11_target_db": round(float(s11[target]), 2),
        "reflected_pct": round(float(100 * abs(net.s[target, 0, 0]) ** 2), 2),
        "best_ghz": round(float(freq[best]), 6),
        "s11_min_db": round(float(s11[best]), 2),
        "target_pass": bool(s11[target] <= -10),
    }
    if out is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        folder = Path(out)
        folder.mkdir(exist_ok=True, parents=True)
        np.savetxt(
            folder / "sweep.csv",
            np.c_[freq, s11],
            delimiter=",",
            header="frequency_GHz,S11_dB",
            comments="",
        )
        net.write_touchstone(str(folder / "synthetic"))
        fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
        ax.plot(freq, s11, lw=2.5, color="#096761", label="Synthetic S11")
        ax.axhline(-10, color="#62738a", ls=":", label="Demo limit")
        for idx, label, color in [(target, "Target", "#c5491a"), (best, "Minimum", "#1a418d")]:
            ax.scatter(freq[idx], s11[idx], color=color, s=48, zorder=5, label=label)
        ax.set(
            xlabel="Frequency (GHz)", ylabel="S11 (dB)", title="Illustrative series RLC response"
        )
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
        fig.savefig(folder / "s11.png", dpi=135)
        plt.close(fig)
    return values


def explain(v):
    status = "passes" if v["target_pass"] else "misses"
    return (
        f"At {v['target_ghz']:g} GHz, S11 is {v['s11_target_db']:.2f} dB. "
        f"The model reflects {v['reflected_pct']:.2f}% of incident power. "
        f"It {status} the -10 dB demo limit at the target. "
        f"The sweep minimum is {v['s11_min_db']:.2f} dB at {v['best_ghz']:g} GHz. "
        "The offset is imposed. This does not predict antenna efficiency."
    )

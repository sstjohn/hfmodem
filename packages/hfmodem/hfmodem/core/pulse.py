# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Root-raised-cosine pulse sampled in symbol periods."""
import numpy as np


def rrc(times: np.ndarray, alpha: float = 0.33) -> np.ndarray:
    t = np.asarray(times, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (np.sin(np.pi * (1 - alpha) * t) +
                 4 * alpha * t * np.cos(np.pi * (1 + alpha) * t)) / (
                     np.pi * t * (1 - 16 * alpha ** 2 * t ** 2))
    value[t == 0] = 1 - alpha + 4 * alpha / np.pi
    edge = np.isclose(np.abs(t), 1 / (4 * alpha))
    value[edge] = alpha / np.sqrt(2) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha)) +
        (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
    return value

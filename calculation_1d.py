"""Small vertical whole-body vibration model with base excitation.

Coordinates are body displacements relative to the seat.  The seat input is
vertical acceleration, and each body mass is connected to the mass below it
(or the seat, for the pelvis) by a spring and damper.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def chain_matrices(masses, stiffnesses, dampings):
    """Assemble M, K, C for a serial chain; each k/c joins mass i to its base."""
    m = np.asarray(masses, dtype=float)
    k = np.asarray(stiffnesses, dtype=float)
    c = np.asarray(dampings, dtype=float)
    n = len(m)
    if n == 0 or len(k) != n or len(c) != n or np.any(m <= 0) or np.any(k <= 0) or np.any(c < 0):
        raise ValueError("Masses and stiffnesses must be positive; damping must be non-negative.")
    M = np.diag(m)
    K = np.zeros((n, n))
    C = np.zeros((n, n))
    for i in range(n):
        K[i, i] += k[i]
        C[i, i] += c[i]
        if i > 0:
            K[i - 1, i - 1] += k[i]
            K[i, i] += k[i]
            K[i - 1, i] -= k[i]
            K[i, i - 1] -= k[i]
            C[i - 1, i - 1] += c[i]
            C[i, i] += c[i]
            C[i - 1, i] -= c[i]
            C[i, i - 1] -= c[i]
    return M, K, C


def simulate(masses, stiffnesses, dampings, time, seat_acceleration):
    """Return relative displacement/velocity/acceleration and absolute acceleration."""
    M, K, C = chain_matrices(masses, stiffnesses, dampings)
    t = np.asarray(time, dtype=float)
    u = np.asarray(seat_acceleration, dtype=float)
    mass_vector = np.asarray(masses, dtype=float)
    n = len(mass_vector)
    if len(t) < 2 or len(t) != len(u) or np.any(np.diff(t) <= 0):
        raise ValueError("Time must be increasing and match the input signal length.")
    # Interpolate the measured/synthesized seat base acceleration at solver steps.
    def rhs(ti, state):
        x, v = state[:n], state[n:]
        base_a = np.interp(ti, t, u)
        a = (-C @ v - K @ x) / mass_vector - base_a
        return np.r_[v, a]

    result = solve_ivp(rhs, (t[0], t[-1]), np.zeros(2 * n), t_eval=t, rtol=1e-6, atol=1e-8)
    relative_x, relative_v = result.y[:n], result.y[n:]
    relative_a = (-C @ relative_v - K @ relative_x) / mass_vector[:, None] - u[None, :]
    absolute_a = relative_a + u[None, :]
    return {"M": M, "K": K, "C": C, "displacement": relative_x,
            "velocity": relative_v, "relative_acceleration": relative_a,
            "absolute_acceleration": absolute_a}


def frequency_response(masses, stiffnesses, dampings, frequencies_hz):
    """Absolute acceleration/base acceleration transmissibility at each mass."""
    M, K, C = chain_matrices(masses, stiffnesses, dampings)
    gamma = np.ones(len(masses))
    values = []
    for hz in frequencies_hz:
        w = 2 * np.pi * hz
        dynamic = K - w * w * M + 1j * w * C
        relative = np.linalg.solve(dynamic, -M @ gamma)
        values.append(np.abs(gamma - w * w * relative))
    return np.asarray(values).T


def natural_frequencies(masses, stiffnesses, dampings):
    """Undamped natural frequencies (Hz), useful as resonance estimates."""
    M, K, _ = chain_matrices(masses, stiffnesses, dampings)
    inv_sqrt = np.diag(1 / np.sqrt(np.diag(M)))
    eig = np.linalg.eigvalsh(inv_sqrt @ K @ inv_sqrt)
    return np.sqrt(np.maximum(eig, 0)) / (2 * np.pi)


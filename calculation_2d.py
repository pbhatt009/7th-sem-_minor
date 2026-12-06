"""Vertical + fore-aft coupled whole-body model with seat and backrest inputs.

The model has two translational DOFs per body segment: fore-aft x and vertical z.
Each axis is a serial spring-damper chain; optional local k/c values couple x and z.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def matrices(masses, kx, cx, kz, cz, kxz=None, cxz=None):
    m = np.asarray(masses, dtype=float)
    kx, cx, kz, cz = [np.asarray(v, dtype=float) for v in (kx, cx, kz, cz)]
    n = len(m)
    kxz = np.zeros(n) if kxz is None else np.asarray(kxz, dtype=float)
    cxz = np.zeros(n) if cxz is None else np.asarray(cxz, dtype=float)
    if n == 0 or any(len(v) != n for v in (kx, cx, kz, cz, kxz, cxz)):
        raise ValueError("Each parameter list must contain one value per mass.")
    if np.any(m <= 0) or np.any(kx <= 0) or np.any(kz <= 0) or np.any(cx < 0) or np.any(cz < 0) or np.any(kxz < 0) or np.any(cxz < 0):
        raise ValueError("Masses/stiffnesses must be positive and dampings/couplings non-negative.")
    size = 2 * n
    M, K, C = np.diag(np.repeat(m, 2)), np.zeros((size, size)), np.zeros((size, size))

    def add_chain(values, matrix, axis):
        for i, value in enumerate(values):
            here = 2 * i + axis
            matrix[here, here] += value
            if i:
                below = 2 * (i - 1) + axis
                matrix[below, below] += value
                matrix[here, here] += value
                matrix[below, here] -= value
                matrix[here, below] -= value

    add_chain(kx, K, 0); add_chain(kz, K, 1)
    add_chain(cx, C, 0); add_chain(cz, C, 1)
    for i in range(n):
        ix, iz = 2 * i, 2 * i + 1
        for matrix, value in ((K, kxz[i]), (C, cxz[i])):
            matrix[ix, ix] += value; matrix[iz, iz] += value
            matrix[ix, iz] -= value; matrix[iz, ix] -= value
    return M, K, C


def _base_vectors(n):
    # Base acceleration in each axis enters all relative body coordinates.
    gamma_x = np.zeros(2 * n); gamma_z = np.zeros(2 * n)
    gamma_x[0::2] = 1; gamma_z[1::2] = 1
    return gamma_x, gamma_z


def simulate(masses, kx, cx, kz, cz, time, backrest_acceleration,
             seat_acceleration, kxz=None, cxz=None):
    """Simulate relative motion and absolute acceleration for both seat inputs."""
    M, K, C = matrices(masses, kx, cx, kz, cz, kxz, cxz)
    t = np.asarray(time, float)
    ux, uz = np.asarray(backrest_acceleration, float), np.asarray(seat_acceleration, float)
    mass_dofs = np.repeat(np.asarray(masses, dtype=float), 2)
    n = len(mass_dofs) // 2
    if len(t) < 2 or len(t) != len(ux) or len(t) != len(uz) or np.any(np.diff(t) <= 0):
        raise ValueError("Time and both input signals must have the same length and increasing time.")
    gx, gz = _base_vectors(n)

    def rhs(ti, state):
        x, v = state[:2*n], state[2*n:]
        base = gx * np.interp(ti, t, ux) + gz * np.interp(ti, t, uz)
        a = (-C @ v - K @ x) / mass_dofs - base
        return np.r_[v, a]

    result = solve_ivp(rhs, (t[0], t[-1]), np.zeros(4*n), t_eval=t, rtol=1e-6, atol=1e-8)
    x, v = result.y[:2*n], result.y[2*n:]
    base_a = gx[:, None] * ux[None, :] + gz[:, None] * uz[None, :]
    relative_a = (-C @ v - K @ x) / mass_dofs[:, None] - base_a
    absolute_a = relative_a + base_a
    return {"M": M, "K": K, "C": C, "displacement": x, "velocity": v,
            "relative_acceleration": relative_a, "absolute_acceleration": absolute_a}


def frequency_response(masses, kx, cx, kz, cz, frequencies_hz, kxz=None, cxz=None):
    """Magnitude FRFs: (frequency, body DOF, input axis), acceleration/acceleration."""
    M, K, C = matrices(masses, kx, cx, kz, cz, kxz, cxz)
    n = len(masses); gx, gz = _base_vectors(n)
    inputs = np.column_stack((gx, gz))
    output = np.zeros((len(frequencies_hz), 2*n, 2))
    for fi, hz in enumerate(frequencies_hz):
        w = 2 * np.pi * hz
        dynamic = K - w*w*M + 1j*w*C
        relative = np.linalg.solve(dynamic, -M @ inputs)
        # Absolute acceleration = relative acceleration + base acceleration.
        absolute = -w*w*relative + inputs
        output[fi] = np.abs(absolute)
    return output


def natural_frequencies(masses, kx, cx, kz, cz, kxz=None, cxz=None):
    M, K, _ = matrices(masses, kx, cx, kz, cz, kxz, cxz)
    inv_sqrt = np.diag(1 / np.sqrt(np.diag(M)))
    eig = np.linalg.eigvalsh(inv_sqrt @ K @ inv_sqrt)
    return np.sqrt(np.maximum(eig, 0)) / (2 * np.pi)


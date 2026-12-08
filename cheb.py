# cheb.py: Defines spectral differentiation matrix
#
# Copyright (C) 2026  Jacob Rains
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the BSD 3-Clause License.
import numpy as np

# They are the same but it's easier to see the difference this way
Matrix = np.ndarray
Vector = np.ndarray

# Creates a Chebyshev differentiation matrix.  Adapted from cheb.m in
# "Spectral Methods in MATLAB" by Prof. Lloyd N. Trefethen
def cheb(
    N: int, # Number of spatial divisions
    interval: tuple[float] = (-1, 1) # Spatial interval
) -> tuple[Matrix, Vector]:
    # Scale factors to handle different intervals from [-1 1]
    A: float = (interval[1] - interval[0]) / 2
    B: float = (interval[1] + interval[0]) / 2
    # Chebyshev nodes
    x: Vector = np.cos(np.linspace(0, np.pi, N + 1))
    # Coefficient vector for computing D
    c: Vector = np.ones(N + 1, dtype=float);
    c[0] = 2; c[-1] = 2
    c *= (-1) ** np.arange(N + 1)
    # Construct D matrix
    X: Matrix = np.ones((N + 1, 1), dtype=float) * x
    dX: Matrix = X.T - X
    D: Matrix = c.reshape(-1, 1) / A / c / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1) / A)
    # Move Chebyshev nodes to desired interval
    x = A * x + B
    return D, x

# allen-cahn.py: Solves time-dependent Allen-Cahn equation using spectral 
# differentiation
#
# Copyright (C) 2026  Jacob Rains
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the BSD 3-Clause License.
import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.ivp import OdeResult
from scipy.interpolate import griddata
from matplotlib import cm, axes
import matplotlib.pyplot as plt
from cheb import cheb, Matrix, Vector

# Problem parameters
eps: float = 0.01 # Diffusion coefficient
N: int = 20 # Discretization points
T: float = 100 # Maximum time
Nt: int = 1000 # Time division
t: Vector = np.linspace(0, T, Nt)

# Get differential operator
D: Matrix; x: Vector
D, x = cheb(N)

# Form second derivative operator
D2: Matrix = D @ D;
D2[[0, N], :] = 0 # Don't touch boundaries

# Compute initial condition
u0: Vector = 0.53 * x + 0.47 * np.sin(-1.5 * np.pi * x)

# Form right hand side
dudt = lambda t, u: eps * D2 @ u + u - u ** 3

# Solve DE
soln: OdeResult = solve_ivp(
    dudt,
    [0, T],
    u0,
    t_eval = t
)

# 2-D version of computational grid
xx: Matrix; tt: Matrix
xx, tt = np.meshgrid(x, t)

# Finer grid for plotting
plot_Nx: int = 1000
xxx: Matrix; ttt: Matrix
xxx, ttt = np.meshgrid(np.linspace(-1, 1, plot_Nx), t)
uuu: Matrix = griddata(
    np.column_stack([xx.flatten(), tt.flatten()]),
    soln.y.T.flatten(),
    (xxx.flatten(), ttt.flatten()),
    method='cubic'
).reshape(plot_Nx, plot_Nx)

# Plot results
ax: axes.Axes = plt.figure().add_subplot(projection='3d')
ax.plot_surface(
    xxx, ttt, uuu,
    cmap=cm.coolwarm,
    linewidth=0,
    antialiased=False
)
ax.view_init(elev=20, azim=-120, roll=None)
ax.set_xlabel("x")
ax.set_ylabel("t")
plt.show()

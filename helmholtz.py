# helmholtz.py: Solves Helmholtz equation using spectral differentiation
#
# Copyright (C) 2026  Jacob Rains
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the BSD 3-Clause License.
import numpy as np
from scipy.interpolate import griddata
from matplotlib import cm, axes
import matplotlib.pyplot as plt
from cheb import cheb, Matrix, Vector

# Problem parameters
N: int = 50 # Discretization points
k: int = 9 # Helmholtz parameter

# Get differential operator
D: Matrix; x: Vector
D, x = cheb(N)
y: Vector = x

# Create computational grid
xx: Matrix; yy: Matrix
xx, yy = np.meshgrid(x[1:-1], y[1:-1])
xx = xx.flatten(); yy = yy.flatten()

# Compute right-hand side
f: Vector = np.exp(-10 * ((yy - 1) ** 2 + (xx - 0.5) ** 2))

# Form second derivative operator
D2: Matrix = D @ D; 
D2 = D2[1:-1, 1:-1] # Crop for zero boundary conditions
I: Matrix = np.eye(N - 1)

# Compute Helmholtz operator
L: Matrix = np.kron(I, D2) + np.kron(D2, I) + (k ** 2) * np.eye((N - 1) ** 2)

# Solve equation
u: Vector = np.linalg.solve(L, f)

# Store solution in larger array to include boundary conditions
uu: Matrix = np.zeros((N + 1, N + 1), dtype=float)
uu[1:-1, 1:-1] = u.reshape(N - 1, N - 1)
xx, yy = np.meshgrid(x, y)

# Interpolate to finer grid for plotting
plot_Nx: int = 1000
xxx: Matrix; yyy: Matrix
xxx, yyy = np.meshgrid(np.linspace(-1, 1, plot_Nx), np.linspace(-1, 1, plot_Nx))
uuu: Matrix = griddata(
    np.column_stack([xx.flatten(), yy.flatten()]),
    uu.flatten(),
    (xxx.flatten(), yyy.flatten()),
    method='cubic'
).reshape(plot_Nx, plot_Nx)

# Plot results
ax: axes.Axes = plt.figure().add_subplot(projection='3d')
ax.plot_surface(
    xxx, yyy, uuu,
    cmap=cm.coolwarm,
    linewidth=0,
    antialiased=False
)
ax.view_init(elev=90, azim=0, roll=None)
ax.set_xlabel("x")
ax.set_ylabel("y")
plt.show()

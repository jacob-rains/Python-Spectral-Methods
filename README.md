# Python-Spectral-Methods
A collection of Python scripts that use Chebyshev spectral methods for solving Partial Differential Equations.

## Equations
Currently, there are scripts that solve the nonlinear, time-dependent Allen-Cahn equation
```math
\frac{\partial u}{\partial t}=\epsilon\frac{\partial^2 u}{\partial x^2} + u - u^3
```
and the linear, non-homogeneous Helmholtz equation
```math
\Delta u + k^2u=f
```
using Chebyshev spectral differentiation.

## Usage
Each script (except cheb.py) can be run with
```
python <script-name>.py
```

## Dependencies
This code depends on the Python libraries:
- numpy
- scipy
- matplotlib

## License
The Python-Spectral-Methods scripts are free software and are licensed under the [BSD 3-Clause License](LICENSE.txt)

## References
- L. N. Trefethen, *Spectral Methods in MATLAB*, Philadelphia, PA: Society for Industrial and Applied Mathematics, 2000

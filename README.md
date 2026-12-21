# Feedback control of a circular cylinder wake

Data and code for *Base-pressure recovery and closed-loop wake retention for a circular cylinder under reduced polynomial feedback*.

Wei Sun, Chakho Lee, Qiaozhen Sun, Haijin Yan, Weiqi Shen, Qiang Liu, Feng Feng and Zhouteng Ye

## Reproduce the figures

From the repository folder, run

~~~sh
conda env create -f environment.yml
conda activate cylinder-wake-feedback
python plot.py
~~~

The ten PDFs in `figures/` use the same filenames as the LaTeX source, from `Fig-1-rom_phase_portraits.pdf` to `Fig-10-perturbed_motion.pdf`. To draw selected figures, run `python plot.py 6 10`. The plots use Times New Roman when installed and STIX otherwise.

For the Galerkin model calculations, run `python model/check.py`.

## Graphical abstract

![Cylinder wakes with and without feedback](plots/graphical-abstract/graphical-abstract.jpg)

Run `python plots/graphical-abstract/render.py` from the repository folder to create `figures/graphical-abstract.jpg` (3600 × 3000 pixels, 300 dpi) and `figures/graphical-abstract.pdf`. The image above uses Times New Roman.

The two snapshots show spanwise vorticity at the same elapsed time (τ = 324.2) in cylinder-centred coordinates. For the fixed cylinder, dashed and solid contours mark negative and positive vorticity at magnitudes 0.6, 1.3 and 2.1. For the 12-term feedback law, blue and red denote negative and positive vorticity. Both fields use units of U∞/D.

## Numerical configuration

The two-dimensional simulations use [Nek5000 20.0-dev](https://github.com/Nek5000/Nek5000/tree/d083ef340f32fd69cc551a07c7fa56a64c743c05) with a moving spectral-element mesh. The table gives the main simulation settings. Length, velocity and time are scaled by the cylinder diameter D, the free-stream speed U∞ and D/U∞, respectively.

| Quantity | Setting |
| --- | --- |
| Reynolds number | 100 |
| Domain | −15 ≤ x/D ≤ 35, −15 ≤ y/D ≤ 15 |
| Boundary conditions | Uniform inflow, natural outflow, periodic lateral boundaries and no slip on the moving cylinder |
| Mesh | 1,472 quadrilateral elements with local arbitrary Lagrangian–Eulerian (ALE) deformation and a fixed outer boundary |
| Polynomial degree | 7 for velocity and 5 for pressure |
| Quadrature | 12 points per direction for overintegration |
| Time integration | First-order backward differentiation and extrapolation (BDF1/EXT1) for the fluid, forward Euler for mesh position |
| Time step | 0.00125 |
| Control onset | Developed fixed-cylinder wake at t ≈ 506, with zero transverse displacement and velocity |

Time τ starts at control onset. The main feedback laws use the same velocity projection at 24,261 nodes and the same motion field calibrated at 0.1 U∞. The resolution comparisons vary the time step or polynomial degree separately.

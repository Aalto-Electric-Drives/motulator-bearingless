# Gradient-Network Magnetic Maps

This document describes the {mod}`motulator_bearingless.gradnet` module, which corresponds to {mod}`motulator.drive.gradnet`. It implements the magnetic maps of {doc}`model` as gradient networks {cite}`Li2026`, {cite}`Cha2025`: as in *motulator*, the machine model uses the energy-based current map and the control system the co-energy-based flux map. The networks are evaluated with NumPy. They are trained on the finite-element data of {doc}`fem`.

## Network

The softmax gradient network of $N$ hidden units is

```{math}
---
label: gradnet
---
    \mathbf{g}(\mathbf{x}) = \mathbf{A}_0\mathbf{x} + \mathbf{b}_0 + \mathbf{A}^\T\mathrm{softmax}\left[\beta(\mathbf{A}\mathbf{x} + \mathbf{b})\right]
```

with the positive semidefinite diagonal matrix $\mathbf{A}_0$. Its Jacobian is symmetric and positive semidefinite, so that it is the gradient of a convex function of the input $\mathbf{x}$. The input and the output are in per-unit quantities.

## Current Map

{class}`motulator_bearingless.gradnet.CurrentMap` gives the currents and the radial force {eq}`energy_map` as functions of the flux linkages and the displacement. {class}`motulator_bearingless.gradnet.CurrentMapWithHarmonics` also has the periodic features $\exp(\jj k\thetaM)$ of the rotor angle as inputs, and the corresponding outputs give the last term of {eq}`torque`. Since the period of the energy is $60^\circ$, see {ref}`machine_symmetries`, $k = 6$ is the fundamental order. Unlike in *motulator*, there can be several orders. The trained network has $k = 6$ and $k = 36$, since the slot harmonics of the 36-slot stator dominate the torque ripple. The orders and the type of the map are saved with the network, see {class}`motulator_bearingless.gradnet.GradNetFunction`.

The local concavity of the energy in the displacement at the checked operating points, see {ref}`energy_coenergy`, motivates a shift: the network approximates the shifted energy $W + k_q|\qM|^2/2$ by a convex function. At a constant rotor angle and with a positive definite incremental inductance matrix, the Schur complement of the Hessian of the shifted energy is $k_q\mathbf{I} - \mathbf{K}$, where the stiffness matrix $\mathbf{K}$ of the pull is the Jacobian matrix of $[f_\mathrm{M,d}, f_\mathrm{M,q}]^\T$ with respect to $[q_\mathrm{M,d}, q_\mathrm{M,q}]^\T$ at constant currents. The shifted energy is thus jointly convex where this matrix is positive semidefinite, i.e., where $k_q$ is at least the largest eigenvalue of $\mathbf{K}$, see the example {doc}`examples/plot_3kw_bsyrm_gradnet_maps`. The chosen $k_q$ covers almost all of the data, see {doc}`fem`. Where it does not, the convex network cannot represent the local curvature of the energy exactly.

## Flux Map

{class}`motulator_bearingless.gradnet.FluxMap` gives the flux linkages, the radial force {eq}`coenergy_map`, and their Jacobian as functions of the currents and the displacement, which is what the controller needs. The network represents a convex co-energy, see {ref}`energy_coenergy`. It is trained without the rotor angle on the same data. It is thus a weighted least-squares fit over the rotor angle, which approximates the average over the angle, the weights depending on the magnitudes of the two-pole output and the force. The linear term of the currents has a lower bound of 2 mH, which represents the leakage inductance remaining in deep saturation and keeps the map invertible also outside the range of the data.

The current maps and the flux map are trained separately, so that the flux map is not the exact inverse of a current map. In the simulations, their mismatch is a model error of the controller, in addition to the omitted spatial harmonics.

## Symmetries

The output of the network is averaged over the symmetry group of the machine, see {ref}`machine_symmetries` and {func}`motulator_bearingless.gradnet.symmetry_group`. Hence, the symmetries hold by construction, regardless of the training data. This averaging generalizes the symmetrization about the d-axis of {cite}`Li2026` to the bearingless machine.

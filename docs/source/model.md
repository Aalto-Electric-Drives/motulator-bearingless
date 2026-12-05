# System Model

This document describes the continuous-time models of the {mod}`motulator_bearingless.model` module. The conventions are those of *motulator*: peak-valued complex space vectors, the superscript s marks the stationary coordinates, and space vectors without a superscript are in rotor coordinates. Uppercase M denotes mechanical quantities.

## Vector-Space Decomposition

The symmetrical six-phase winding consists of the phases $k = 1, \ldots, 6$, whose magnetic axes are at $60^\circ$ intervals. The winding is described by means of the vector-space decomposition {cite}`Ahm2023`

```{math}
---
label: vsd
---
    \mathbf{x}_{\mathrm{s}h}^\mathrm{s} = \frac{1}{3}\sum_{k=1}^{6} x_k \e^{\jj h (k - 1)\pi/3}
```

where the plane $h = 1$ is the two-pole plane and $h = 2$ the four-pole plane. The zero-sequence components are omitted. The first three-phase set consists of the phases 1, 3, 5 and the second set of the phases 2, 4, 6, see {func}`motulator_bearingless.utils.vsd`. The six-phase converter of {class}`motulator_multiphase.model.MultiThreePhaseConverter` feeds the two sets.

## Machine Model

The machine model {class}`motulator_bearingless.model.BearinglessSynchronousMachine` is represented in rotor coordinates, where the space vectors of the planes are $\ish{1} = \e^{-\jj\thetaM}\ish{1}^\mathrm{s}$ and $\ish{2} = \e^{-2\jj\thetaM}\ish{2}^\mathrm{s}$, $\thetaM$ being the mechanical rotor angle. The rotor displacement is $\qM = \e^{-\jj\thetaM}\qM^\mathrm{s}$ and the radial force $\fM = \e^{-\jj\thetaM}\fM^\mathrm{s}$, whose real and imaginary parts in stator coordinates correspond to the i and j axes. The stator voltage equations are

```{math}
---
label: voltage_equations
---
    \frac{\D\psish{1}}{\D t} = \ush{1} - \Rs\ish{1} - \jj\omegaM\psish{1} \qquad
    \frac{\D\psish{2}}{\D t} = \ush{2} - \Rs\ish{2} - 2\jj\omegaM\psish{2}
```

where $\omegaM$ is the mechanical rotor speed.

(magnetic_model)=

### Magnetic Model

The magnetic model gives the currents, the radial force, and the torque as functions of the flux linkages, the displacement, and the rotor angle. It is lossless, i.e., it follows from the magnetic energy $W(\psish{1}, \psish{2}, \qM, \thetaM)$ {cite}`Das2026`.

(energy_coenergy)=

#### Energy and Co-Energy

The currents and the radial force are

```{math}
---
label: energy_map
---
    \ish{h} = \frac{1}{3}\left(\frac{\partial W}{\partial\psi_{\mathrm{s}h\mathrm{d}}} + \jj\frac{\partial W}{\partial\psi_{\mathrm{s}h\mathrm{q}}}\right) \qquad
    \fM = -\left(\frac{\partial W}{\partial q_\mathrm{M,d}} + \jj\frac{\partial W}{\partial q_\mathrm{M,q}}\right)
```

where $h = 1, 2$, $\psish{h} = \psi_{\mathrm{s}h\mathrm{d}} + \jj\psi_{\mathrm{s}h\mathrm{q}}$, $\qM = q_\mathrm{M,d} + \jj q_\mathrm{M,q}$, and $\fM = f_\mathrm{M,d} + \jj f_\mathrm{M,q}$. The electromagnetic torque is

```{math}
---
label: torque
---
    \tauM = 3\,\mathrm{Im}\{\ish{1}\psish{1}^*\} + 6\,\mathrm{Im}\{\ish{2}\psish{2}^*\} + \mathrm{Im}\{\qM\fM^*\} - \frac{\partial W}{\partial\thetaM}
```

where the last term is due to the spatial harmonics. The machine model uses the current map {eq}`energy_map`, which needs no iteration. The control system needs the flux linkages as functions of the currents, which follow from the co-energy

```{math}
---
label: coenergy
---
    W_\mathrm{c} = 3\,\mathrm{Re}\{\ish{1}\psish{1}^*\} + 3\,\mathrm{Re}\{\ish{2}\psish{2}^*\} - W
```

expressed as a function of the currents, the displacement, and the rotor angle. The flux linkages and the radial force are

```{math}
---
label: coenergy_map
---
    \psish{h} = \frac{1}{3}\left(\frac{\partial W_\mathrm{c}}{\partial i_{\mathrm{s}h\mathrm{d}}} + \jj\frac{\partial W_\mathrm{c}}{\partial i_{\mathrm{s}h\mathrm{q}}}\right) \qquad
    \fM = \frac{\partial W_\mathrm{c}}{\partial q_\mathrm{M,d}} + \jj\frac{\partial W_\mathrm{c}}{\partial q_\mathrm{M,q}}
```

where $\ish{h} = i_{\mathrm{s}h\mathrm{d}} + \jj i_{\mathrm{s}h\mathrm{q}}$.

With a positive definite incremental inductance matrix, the energy is convex in the flux linkages. At the operating points checked with the finite-element model, the unbalanced magnetic pull is destabilizing also at constant flux linkages, so that the energy is locally concave in the displacement, while the co-energy is jointly convex in the currents and the displacement, see {doc}`fem`.

#### Linear Magnetic Model

{class}`motulator_bearingless.utils.BearinglessSynchronousMachinePars` holds the constant parameters of the linear model {cite}`Sok2019`, {cite}`Das2026`. In terms of the real vectors $\is = [i_\mathrm{s1d}, i_\mathrm{s1q}, i_\mathrm{s2d}, i_\mathrm{s2q}]^\T$ and $\psis = [\psi_\mathrm{s1d}, \psi_\mathrm{s1q}, \psi_\mathrm{s2d}, \psi_\mathrm{s2q}]^\T$, the flux linkages are $\psis = \Ls(\qM)\is$, where the inductance matrix is

```{math}
---
label: inductance_matrix
---
    \Ls = \begin{bmatrix} L_1\mathbf{I} & \mathbf{L}_{21}^\T \\ \mathbf{L}_{21} & \operatorname{diag}(L_\mathrm{d}, L_\mathrm{q}) \end{bmatrix} \qquad \mathbf{L}_{21} = \begin{bmatrix} m_\mathrm{d} q_\mathrm{M,d} & -m_\mathrm{d} q_\mathrm{M,q} \\ m_\mathrm{q} q_\mathrm{M,q} & m_\mathrm{q} q_\mathrm{M,d} \end{bmatrix}
```

Here $L_1$ is the inductance of the two-pole plane, isotropic for the four-pole rotor, $L_\mathrm{d}$ and $L_\mathrm{q}$ are the inductances of the four-pole plane, and $m_\mathrm{d}$ and $m_\mathrm{q}$ are the radial force constants. The energy is $W = \frac{3}{2}\psis^\T\Ls^{-1}\psis$, and {eq}`energy_map` gives the radial force

```{math}
---
label: force_complex
---
    \fM = 3\mathbf{k}\,\ish{1}^* \qquad \mathbf{k} = m_\mathrm{d}i_\mathrm{s2d} + \jj m_\mathrm{q}i_\mathrm{s2q}
```

The force is bilinear in the currents of the two planes, and it does not depend explicitly on the displacement, since $\Ls$ is linear in $\qM$. Hence, the unbalanced magnetic pull, which is a second-order effect of the displacement on the inductances, is not included.

#### Saturation Models

{class}`motulator_bearingless.utils.SaturatedBearinglessSynchronousMachinePars` holds the current map {eq}`energy_map`, the flux map {eq}`coenergy_map`, or both, without the rotor angle. The maps include magnetic saturation, the cross-saturation, and the unbalanced magnetic pull. {class}`motulator_bearingless.utils.SpatialSaturatedBearinglessSynchronousMachinePars` holds a current map with the rotor angle as an input, which also gives the torque {eq}`torque` including the spatial harmonics. The maps can be gradient networks, see {doc}`gradnet`, or any other function with the same signature.

(machine_symmetries)=

#### Symmetries

The energy and the co-energy of a four-pole rotor in a symmetrical six-phase stator without zero-sequence currents are periodic in the rotor angle with the period of $60^\circ$. With the rotor angle taken modulo $60^\circ$, they are invariant under the group of 16 elements generated by

- reversal of the currents, $(-\ish{1}, -\ish{2}, \qM, \thetaM)$,
- mirroring about the d-axis, $(\ish{1}^*, \ish{2}^*, \qM^*, -\thetaM)$, and
- turning the rotor by $90^\circ$ and the stator by $60^\circ$ in the opposite direction, $(-\jj\ish{1}, -\ish{2}, -\jj\qM, \thetaM + 30^\circ)$.

The flux linkages transform in the same way as the currents. Hence, for example, there is no force at a centric rotor without the two-pole current.

## Radial Dynamics

The rotor is either held at a given radial position by external bearings, see {class}`motulator_bearingless.model.ExternalRotorPosition`, or it levitates, see {class}`motulator_bearingless.model.RadialMechanics`. In the latter case, the rotor is modeled as a point mass $m$ in stator coordinates

```{math}
---
label: radial_dynamics
---
    m\frac{\D\vM^\mathrm{s}}{\D t} = \fM^\mathrm{s} + \mathbf{f}_\mathrm{ext}^\mathrm{s} - c\vM^\mathrm{s} \qquad
    \frac{\D\qM^\mathrm{s}}{\D t} = \vM^\mathrm{s}
```

where $\mathbf{f}_\mathrm{ext}^\mathrm{s}$ is the external force (e.g., gravity) and $c$ is the viscous damping coefficient. The tilting and axial motion are not modeled. The rotational dynamics are modeled by the mechanical system models of *motulator*.

"""
2.6-kW bearingless SyRM, GradNet from FEM data, direct force control
====================================================================

This example simulates direct radial force control of a 2.6-kW six-phase bearingless
synchronous reluctance machine (SyRM) drive, as in [#Das2026]_. The machine model is a
GradNet current map trained on finite-element data, including magnetic saturation, the
rotor displacement, and the spatial harmonics. The control system uses a GradNet flux
map trained on the same data, the spatial harmonics being averaged over the rotor angle.
The rotor speed and the rotor angle are measured, and the rotor is held at a fixed
radial position by external bearings.

"""

# %%
from math import pi

import matplotlib.pyplot as plt
import numpy as np

import motulator_bearingless.gradnet as gn
from motulator_bearingless import control, model, utils

nom = utils.NominalValues(U=220, I=12, f=50, P=2.6e3, tau=14.5)
base = utils.BaseValues.from_nominal(nom, n_p=2)

# %%
# Configure the system model using the GradNet current map with spatial harmonics.

R_s = 0.215  # Stator resistance from [#Das2026]_
path = utils.example_data("bsyrm_fem_curr_map_harm_softmax_d128.npz")
current_map = gn.CurrentMapWithHarmonics(gn.load_gradnet(path))
par = model.SpatialSaturatedBearinglessSynchronousMachinePars(R_s, current_map)

machine = model.BearinglessSynchronousMachine(par)
w_M_rated = 2 * pi * 1700 / 60
k = nom.tau / w_M_rated**2  # Quadratic load torque, rated torque at the rated speed
mechanics = model.MechanicalSystem(J=0.05, B_L=lambda w_M: k * abs(w_M))
converter = model.MultiThreePhaseConverter(u_dc=540)
radial = model.ExternalRotorPosition()
radial.set_external_displacement(30e-6 - 20e-6j)
sensors = model.BearinglessDriveSensors(w_M=model.Sensor(), theta_M=model.Sensor())
mdl = model.BearinglessDrive(machine, mechanics, radial, converter, sensors)

# %%
# Configure the control system using the GradNet flux map without spatial harmonics.

path = utils.example_data("bsyrm_fem_flux_map_softmax_d128.npz")
est_flux_map = gn.FluxMap(gn.load_gradnet(path))
est_par = control.SaturatedBearinglessSynchronousMachinePars(
    R_s, psi_s_fcn=est_flux_map
)

reference_gen = control.ReferenceGenerator(
    utils.fourpole_pars(est_par), i_s_max=2 * 1.5 * base.i, psi_s_min=0.4
)
force_ctrl = control.DirectForceController(est_par, reference_gen)
speed_ctrl = control.SpeedController(J=0.05, alpha_s=2 * pi * 4)
ctrl = control.DirectForceControlSystem(force_ctrl, speed_ctrl)

# %%
# Visualize the control loci of the four-pole plane.

mc = utils.MachineCharacteristics(utils.fourpole_pars(est_par), [1, 1.5], base)
mc.plot_current_loci()
mc.plot_flux_loci()
plt.show()

# %%
# Set the speed and force references. The machine is magnetized during the first 0.2 s,
# after which the rotor is accelerated to the rated speed of 1700 r/min in 0.6 s against
# the quadratic load torque. The radial force references of 100 N and 150 N, as in
# [#Das2026]_, are applied during the acceleration at t = 0.4 s and t = 0.6 s.

ctrl.set_speed_ref(lambda t: min(max(t - 0.2, 0) / 0.6, 1) * w_M_rated)
ctrl.set_force_ref(lambda t: (t > 0.4) * 100 + 1j * (t > 0.6) * 150)

# %%
# Simulate and plot the results.

sim = model.Simulation(mdl, ctrl)
res = sim.simulate(t_stop=1.2)
axes = utils.plot(res, base)
axes[-1].set_ylim(-1.0, 0.95)  # Room for the legend
plt.show()

# %%
# Plot the force steps. The ripple of the actual force and torque is caused by the
# spatial harmonics, which are not included in the control model.

axes = utils.plot(res, base, ["torque", "force", "current"], t_lims=(0.35, 0.95))
axes[0].set_ylim(-0.05, 1.35)
axes[1].set_ylim(-30.0, 320.0)
axes[2].set_ylim(-1.0, 0.95)
plt.show()
mask = res.mdl.t > 1
print(
    "Mean force in the steady state (N):",
    np.round(np.mean(res.mdl.machine.f_M_ab[mask]), 1),
)

# %%
# .. rubric:: References
#
# .. [#Das2026] Das, Martin, Kontodinas, Hinkkanen, "Direct force control of six-phase
#    bearingless synchronous machines," Proc. ICEM, 2026,
#    https://doi.org/10.1109/ICEM68283.2026.11757980

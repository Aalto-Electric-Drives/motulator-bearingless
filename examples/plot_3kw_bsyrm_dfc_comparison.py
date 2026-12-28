"""
2.6-kW bearingless SyRM, comparison of control models in force control
======================================================================

This example compares two parametrizations of the direct force controller [#Das2026]_
of a 2.6-kW six-phase bearingless synchronous reluctance machine (SyRM). The machine
model is a GradNet current map with the spatial harmonics. The controller uses either
constant parameters, computed at the rated peak current, or a GradNet flux map, which
includes saturation and the unbalanced magnetic pull. The rotor runs at the rated speed,
driven externally, and it is held at a fixed radial position. After magnetization, the
radial force references are applied, followed by a torque reference step.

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
# Load the magnetic models and compute the constant parameters from the flux map.

R_s = 0.215  # Stator resistance from [#Das2026]_
path = utils.example_data("bsyrm_fem_curr_map_harm_softmax_d128.npz")
current_map = gn.CurrentMapWithHarmonics(gn.load_gradnet(path))
par = model.SpatialSaturatedBearinglessSynchronousMachinePars(R_s, current_map)

path = utils.example_data("bsyrm_fem_flux_map_softmax_d128.npz")
est_flux_map = gn.FluxMap(gn.load_gradnet(path))
est_par = control.SaturatedBearinglessSynchronousMachinePars(
    R_s, psi_s_fcn=est_flux_map
)
est_par_lin = est_par.linearized(12 + 12j)
print(est_par_lin)

# %%
# Configure the simulation, a static displacement as in [#Das2026]_.

w_M_rated = 2 * pi * 1700 / 60
q_M = 30e-6 - 20e-6j


def simulate(par_c: control.BaseBearinglessMachineControlPars):
    """Simulate the drive with the given control model."""
    machine = model.BearinglessSynchronousMachine(par)
    mechanics = model.ExternalRotorSpeed(w_M_rated)
    radial = model.ExternalRotorPosition()
    radial.set_external_displacement(q_M)
    converter = model.MultiThreePhaseConverter(u_dc=540)
    sensors = model.BearinglessDriveSensors(w_M=model.Sensor(), theta_M=model.Sensor())
    mdl = model.BearinglessDrive(machine, mechanics, radial, converter, sensors)
    reference_gen = control.ReferenceGenerator(
        utils.fourpole_pars(par_c), i_s_max=2 * 1.5 * base.i, psi_s_min=0.4
    )
    force_ctrl = control.DirectForceController(par_c, reference_gen)
    ctrl = control.DirectForceControlSystem(force_ctrl)
    ctrl.set_torque_ref(lambda t: (t > 0.35) * 0.7 * nom.tau)
    ctrl.set_force_ref(lambda t: (t > 0.15) * 100 + 1j * (t > 0.25) * 150)
    return model.Simulation(mdl, ctrl).simulate(t_stop=0.5)


res_lin = simulate(est_par_lin)
res_map = simulate(est_par)
for name, res in (("Constant parameters", res_lin), ("Flux map", res_map)):
    mask = res.mdl.t > 0.42
    print(
        f"{name}: mean force {np.mean(res.mdl.machine.f_M_ab[mask]):.1f} N, "
        f"mean torque {np.mean(res.mdl.machine.tau_M[mask]):.2f} Nm"
    )

# %%
# Plot the results of the constant-parameter controller. Its force estimate omits the
# unbalanced magnetic pull, whose force at this displacement is of the same order as
# the force reference. Since the force is not measured, the error remains in the steady
# state.

axes = utils.plot(res_lin, base, ["torque", "force"])
axes[0].set_ylim(-0.1, 1.5)  # Same scales for both controllers
axes[1].set_ylim(-500.0, 450.0)
plt.show()

# %%
# Plot the results of the flux-map controller. The force estimate includes the pull,
# and the ripple comes from the spatial harmonics of the machine model.

axes = utils.plot(res_map, base, ["torque", "force"])
axes[0].set_ylim(-0.1, 1.5)
axes[1].set_ylim(-500.0, 450.0)
plt.show()

# %%
# .. rubric:: References
#
# .. [#Das2026] Das, Martin, Kontodinas, Hinkkanen, "Direct force control of six-phase
#    bearingless synchronous machines," Proc. ICEM, 2026,
#    https://doi.org/10.1109/ICEM68283.2026.11757980

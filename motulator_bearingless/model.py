"""
Continuous-time models for six-phase bearingless synchronous machine drives.

The symmetrical six-phase winding is described by means of the vector-space
decomposition: the two-pole plane (`h = 1`) and the four-pole plane (`h = 2`) are
represented by peak-valued complex space vectors. The machine model is expressed in
rotor coordinates, where the plane `h` rotates at the electrical angular speed
`h*w_M`. The magnetic model is a gradient of a magnetic energy function, which allows
representing magnetic saturation and rotor eccentricity in a consistent manner
[#Das2026]_. Uppercase `M` denotes mechanical quantities, as in *motulator*. The rotor
displacement `q_M` and the radial force `f_M` are complex numbers, whose real and
imaginary parts correspond to the i and j axes. The mechanical system models and the
simulation class of *motulator* and the converter model of *motulator-multiphase* are
re-exported for convenience.

References
----------
.. [#Das2026] Das, Martin, Kontodinas, Hinkkanen, "Direct force control of six-phase
   bearingless synchronous machines," Proc. ICEM, 2026,
   https://doi.org/10.1109/ICEM68283.2026.11757980

"""

from cmath import exp
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from motulator.common.model import Model, Subsystem
from motulator.common.utils import get_value
from motulator.drive.model import (
    ZOH,
    CarrierComparison,
    DriveSensors,
    ExternalRotorSpeed,
    MechanicalSystem,
    Sensor,
    Simulation,
    TwoMassMechanicalSystem,
)
from motulator_multiphase.model import MultiThreePhaseConverter

from motulator_bearingless.utils import (
    BaseBearinglessMachinePars,
    BearinglessSynchronousMachinePars,
    SaturatedBearinglessSynchronousMachinePars,
    SpatialSaturatedBearinglessSynchronousMachinePars,
    inv_vsd,
    vsd,
)

__all__ = [
    "ZOH",
    "BearinglessDrive",
    "BearinglessDriveSensors",
    "BearinglessSynchronousMachine",
    "BearinglessSynchronousMachinePars",
    "CarrierComparison",
    "ExternalRotorPosition",
    "ExternalRotorSpeed",
    "MechanicalSystem",
    "MultiThreePhaseConverter",
    "RadialMechanics",
    "SaturatedBearinglessSynchronousMachinePars",
    "Sensor",
    "Simulation",
    "SpatialSaturatedBearinglessSynchronousMachinePars",
    "TwoMassMechanicalSystem",
]


# %%
@dataclass
class MachineInputs:
    """Machine inputs."""

    u_c_ab: np.ndarray  # Voltages of the sets, shape (2,)
    w_M: float = 0.0
    q_M_ab: complex = 0j  # Rotor displacement (m) in stator coordinates


@dataclass
class MachineOutputs:
    """Machine outputs."""

    i_c_ab: np.ndarray  # Currents of the sets, shape (2,)
    i_s1_ab: complex = 0j
    i_s2_ab: complex = 0j
    i_s1_dq: complex = 0j
    i_s2_dq: complex = 0j
    f_M_ab: complex = 0j  # Radial force (N) in stator coordinates
    f_M_dq: complex = 0j
    tau_M: float = 0.0


@dataclass
class MachineStates:
    """State variables."""

    psi_s1_dq: complex = 0j
    psi_s2_dq: complex = 0j
    theta_M: float = 0.0  # Mechanical rotor angle (rad)


class BearinglessSynchronousMachine(Subsystem):
    """
    Six-phase bearingless synchronous machine model.

    The model is internally represented in rotor coordinates. The interfaces are in
    stator coordinates: the voltages and currents as the space vectors of the two
    three-phase sets, the displacement and the force as complex numbers. The first set
    consists of the phases 1, 3, 5 and the second set of the phases 2, 4, 6. The
    magnetic model is selected via the parameters: linear magnetics with
    :class:`BearinglessSynchronousMachinePars`, or magnetic saturation with
    :class:`SaturatedBearinglessSynchronousMachinePars` or, including spatial harmonics,
    :class:`SpatialSaturatedBearinglessSynchronousMachinePars`.

    Notes
    -----
    A radial force that is constant in stator coordinates results from the interaction
    of the four-pole field (rotating with the rotor) and a two-pole field having the
    same electrical angular frequency `2*w_M` in stator coordinates. Hence, the
    two-pole quantities rotate at `w_M` in rotor coordinates, while the displacement of
    a rotor held at a fixed position rotates at `-w_M`.

    Parameters
    ----------
    par : BaseBearinglessMachinePars
        Machine parameters.

    """

    # The currents depend directly on the rotor displacement
    feedthrough = frozenset({"q_M_ab"})
    angles = frozenset({"theta_M"})

    def __init__(self, par: BaseBearinglessMachinePars) -> None:
        self.par = par
        self.inp: MachineInputs = MachineInputs(u_c_ab=np.zeros(2, dtype=complex))
        self.state: MachineStates = MachineStates()
        self.out: MachineOutputs = MachineOutputs(i_c_ab=np.zeros(2, dtype=complex))
        self.set_outputs(0.0)

    def set_outputs(self, t: float) -> None:
        """Set output variables."""
        out, state = self.out, self.state
        exp_j_theta_M = exp(1j * state.theta_M)
        q_M_dq = self.inp.q_M_ab * exp_j_theta_M.conjugate()
        out.i_s1_dq, out.i_s2_dq, out.f_M_dq, out.tau_M = self.par.magnetic_map(
            state.psi_s1_dq, state.psi_s2_dq, q_M_dq, exp_j_theta_M
        )
        out.i_s1_ab = out.i_s1_dq * exp_j_theta_M
        out.i_s2_ab = out.i_s2_dq * exp_j_theta_M**2
        out.f_M_ab = out.f_M_dq * exp_j_theta_M
        out.i_c_ab = np.array(inv_vsd(out.i_s1_ab, out.i_s2_ab))

    def rhs(self, t: float) -> list[complex]:
        """Compute state derivatives."""
        state, inp, out, par = self.state, self.inp, self.out, self.par
        u_s1_ab, u_s2_ab = vsd(*inp.u_c_ab)
        u_s1_dq = u_s1_ab * exp(-1j * state.theta_M)
        u_s2_dq = u_s2_ab * exp(-2j * state.theta_M)
        w_M = inp.w_M
        d_psi_s1_dq = u_s1_dq - par.R_s * out.i_s1_dq - 1j * w_M * state.psi_s1_dq
        d_psi_s2_dq = u_s2_dq - par.R_s * out.i_s2_dq - 2j * w_M * state.psi_s2_dq
        d_theta_M = w_M
        return [d_psi_s1_dq, d_psi_s2_dq, d_theta_M]

    def post_process(self, ts: SimpleNamespace) -> None:
        """
        Add the signals of the planes.

        The set quantities have the shape (2, N).

        """
        ts.u_c_ab, ts.i_c_ab = ts.u_c_ab.T, ts.i_c_ab.T
        ts.exp_j_theta_M = np.exp(1j * ts.theta_M)
        ts.psi_s1_ab = ts.exp_j_theta_M * ts.psi_s1_dq
        ts.psi_s2_ab = ts.exp_j_theta_M**2 * ts.psi_s2_dq
        ts.u_s1_ab, ts.u_s2_ab = vsd(*ts.u_c_ab)


# %%
@dataclass
class RadialInputs:
    """Input variables."""

    f_M_ab: complex = 0j  # Electromagnetic radial force (N)
    f_ext_ab: complex | Callable[[float], complex] = 0j  # External force (N)


@dataclass
class RadialOutputs:
    """Output variables for interconnection."""

    q_M_ab: complex  # Rotor displacement (m)


class ExternalRotorPosition(Subsystem):
    """
    Rotor held at an externally given radial position.

    This corresponds to a rotor supported by active magnetic bearings or by mechanical
    bearings, in which case the radial force of the machine has no effect on the
    position. The displacement is constant or a function of time, defaulting to a
    centric rotor.

    """

    def __init__(self) -> None:
        self.inp: RadialInputs = RadialInputs()
        self.out: RadialOutputs = RadialOutputs(q_M_ab=0j)
        self.state = None
        self.q_M_ab: complex | Callable[[float], complex] = 0j

    def set_external_displacement(
        self, q_M_ab: complex | Callable[[float], complex]
    ) -> None:
        """Set the rotor displacement (m), constant or a function of time."""
        self.q_M_ab = q_M_ab

    def set_outputs(self, t: float) -> None:
        """Set output variables."""
        self.out.q_M_ab = complex(get_value(self.q_M_ab, t))


@dataclass
class RadialMechanicsStates:
    """State variables."""

    q_M_ab: complex = 0j
    v_M_ab: complex = 0j


class RadialMechanics(Subsystem):
    """
    Radial rigid-body dynamics of the rotor.

    The rotor is modeled as a point mass, which is acted upon by the electromagnetic
    radial force of the machine, an optional external force (e.g., gravity or
    unbalance), and an optional viscous damping. The tilting and axial motion are not
    modeled.

    Parameters
    ----------
    m : float
        Mass of the rotor (kg).
    c : float, optional
        Viscous damping coefficient (N/(m/s)), defaults to 0.

    """

    def __init__(self, m: float, c: float = 0.0) -> None:
        self.m = m
        self.c = c
        self.inp: RadialInputs = RadialInputs()
        self.state: RadialMechanicsStates = RadialMechanicsStates()
        self.out: RadialOutputs = RadialOutputs(q_M_ab=0j)

    def set_external_force(
        self, f_ext_ab: complex | Callable[[float], complex]
    ) -> None:
        """Set the external radial force (N), constant or a function of time."""
        self.inp.f_ext_ab = f_ext_ab

    def set_outputs(self, t: float) -> None:
        """Set output variables."""
        self.out.q_M_ab = self.state.q_M_ab

    def rhs(self, t: float) -> list[complex]:
        """Compute state derivatives."""
        state, inp = self.state, self.inp
        d_q_M_ab = state.v_M_ab
        f_ext_ab = get_value(inp.f_ext_ab, t)
        d_v_M_ab = (inp.f_M_ab + f_ext_ab - self.c * state.v_M_ab) / self.m
        return [d_q_M_ab, d_v_M_ab]


# %%
@dataclass
class BearinglessDriveSensors(DriveSensors):
    """
    Sensors of a bearingless drive, ideal by default, see `Sensor`.

    Parameters
    ----------
    i_c : Sensor, optional
        Phase-current sensors of the two sets, `[[i_1, i_2], [i_3, i_4], [i_5, i_6]]`.
        Their conversion defaults to `complex2abc`. They cannot have a bandwidth.
    u_dc : Sensor, optional
        DC-bus voltage sensor.
    w_M : Sensor, optional
        Rotor speed sensor (mechanical rad/s), defaults to None, i.e., no sensor.
    theta_M : Sensor, optional
        Rotor position sensor (mechanical rad), defaults to None, i.e., no sensor. The
        sensored control uses the speed and position sensors. The position sensor cannot
        have a bandwidth, since the angle is wrapped.
    q_M : Sensor, optional
        Rotor displacement sensor (m) in stator coordinates.

    """

    q_M: Sensor = field(default_factory=Sensor)


class BearinglessDrive[M: Subsystem](Model[MultiThreePhaseConverter]):
    """
    Continuous-time system model of a six-phase bearingless machine drive.

    Parameters
    ----------
    machine : BearinglessSynchronousMachine
        Machine model.
    mechanics : Subsystem
        Rotational mechanics, e.g., `MechanicalSystem`. It can be any subsystem whose
        input is the electromagnetic torque `tau_M` and whose outputs are the mechanical
        angular speed `w_M` and, with a position sensor, the mechanical angle `theta_M`
        of the rotor.
    radial : ExternalRotorPosition | RadialMechanics
        Radial mechanics.
    converter : MultiThreePhaseConverter
        Converter model with two three-phase sets.
    sensors : BearinglessDriveSensors, optional
        Sensors, see `BearinglessDriveSensors`, defaults to ideal phase-current, DC-bus
        voltage, and displacement sensors. Sensored control also needs the speed and
        position sensors.

    """

    def __init__(
        self,
        machine: BearinglessSynchronousMachine,
        mechanics: M,
        radial: ExternalRotorPosition | RadialMechanics,
        converter: MultiThreePhaseConverter,
        sensors: BearinglessDriveSensors | None = None,
    ) -> None:
        if converter.n_sets != 2:
            raise ValueError("The converter must have two three-phase sets")
        self.machine = machine
        self.mechanics = mechanics
        self.radial = radial
        self.sensors = BearinglessDriveSensors() if sensors is None else sensors
        if self.sensors.i_c.state is not None:
            raise ValueError("The current sensors cannot have a bandwidth")
        subsystems: dict[str, Subsystem] = {
            "converter": converter,
            "radial": radial,
            "machine": machine,
            "mechanics": mechanics,
            "i_c_sensor": self.sensors.i_c,
            "u_dc_sensor": self.sensors.u_dc,
            "q_M_sensor": self.sensors.q_M,
        }
        connections = {
            ("machine", "u_c_ab"): ("converter", "u_c_ab"),
            ("machine", "w_M"): ("mechanics", "w_M"),
            ("machine", "q_M_ab"): ("radial", "q_M_ab"),
            ("converter", "i_c_ab"): ("machine", "i_c_ab"),
            ("mechanics", "tau_M"): ("machine", "tau_M"),
            ("radial", "f_M_ab"): ("machine", "f_M_ab"),
            ("i_c_sensor", "x"): ("machine", "i_c_ab"),
            ("u_dc_sensor", "x"): ("converter", "u_dc"),
            ("q_M_sensor", "x"): ("radial", "q_M_ab"),
        }
        if self.sensors.w_M is not None:
            subsystems["w_M_sensor"] = self.sensors.w_M
            connections[("w_M_sensor", "x")] = ("mechanics", "w_M")
        if self.sensors.theta_M is not None:
            if self.sensors.theta_M.state is not None:
                raise ValueError("The position sensor cannot have a bandwidth")
            subsystems["theta_M_sensor"] = self.sensors.theta_M
            connections[("theta_M_sensor", "x")] = ("mechanics", "theta_M")
        super().__init__(converter, subsystems, connections)

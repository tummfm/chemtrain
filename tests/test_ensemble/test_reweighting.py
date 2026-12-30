"""Tests for trajectory reweighting recovery."""

from collections import namedtuple
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from chemtrain.ensemble import reweighting, sampling
from jax_md_mod import custom_quantity


class SimulationState(namedtuple("SimulationStateBase", "position")):
    """Minimal simulator state with the JAX-MD update interface."""

    def set(self, **kwargs):
        return self._replace(**kwargs)


NeighborList = namedtuple("NeighborList", "max_occupancy reference_position")


class NeighborFunction:
    """Record requests made when a neighbor list is allocated."""

    def __init__(self):
        self.position = None
        self.extra_capacity = None

    def allocate(self, position, extra_capacity, **kwargs):
        del kwargs
        self.position = position
        self.extra_capacity = extra_capacity
        return NeighborList(
            max_occupancy=extra_capacity,
            reference_position=position,
        )


def test_overflow_recovery_uses_neighbor_reference_and_grows_capacity():
    """Overflow recovery allocates from the neighbor-list reference."""
    neighbor_fn = NeighborFunction()
    reference_position = jnp.ones((2, 3))
    overflowing = sampling.SimulatorState(
        sim_state=SimulationState(jnp.full((2, 3), 9.0)),
        nbrs=NeighborList(
            max_occupancy=8,
            reference_position=reference_position,
        ),
    )
    trajectory = sampling.TrajectoryState(
        sim_state=overflowing,
        trajectory=SimulationState(jnp.zeros((2, 3))),
        overflow=True,
    )

    reset = reweighting.reallocate_overflowing_trajectory(
        trajectory,
        neighbor_fn,
        capacity_factor=1.5,
        extra_capacity=2,
    )

    np.testing.assert_allclose(neighbor_fn.position, reference_position)
    assert neighbor_fn.extra_capacity == 6
    np.testing.assert_allclose(
        reset.sim_state.sim_state.position,
        reference_position,
    )


def test_safe_propagate_retries_the_wrapped_propagation():
    """A retry keeps statepoint arguments in the propagation function."""
    neighbor_fn = NeighborFunction()
    reference = sampling.SimulatorState(
        sim_state=SimulationState(jnp.ones((2, 3))),
        nbrs=NeighborList(
            max_occupancy=4,
            reference_position=jnp.ones((2, 3)),
        ),
    )
    trajectory = sampling.TrajectoryState(
        sim_state=reference,
        trajectory=SimulationState(jnp.zeros((2, 3))),
        overflow=False,
    )
    timings = sampling.TimingClass(
        t_equilib_start=jnp.empty(0),
        t_production_start=jnp.empty(0),
        t_production_end=jnp.empty(0),
        timesteps_per_printout=1,
        time_step=1.0,
    )
    _, _, _, safe_propagate = reweighting.init_pot_reweight_propagation_fns(
        lambda params: params,
        lambda energy: (energy, energy),
        neighbor_fn,
        timings,
        {"kT": 1.0},
        safe_propagation=False,
    )
    recompute_calls = []

    def propagate(params, traj_state, *, recompute=False):
        del params
        recompute_calls.append(recompute)
        return traj_state.replace(overflow=not recompute)

    result = safe_propagate(
        propagate,
        multiple_arguments=False,
        max_retry=2,
    )(None, trajectory)

    assert recompute_calls == [False, True]
    assert not result.overflow


def test_reweight_nvt_temperature_gradient():
    """At the reference temperature the response is Var(U) / kT**2."""
    state = SimulationState(jnp.zeros((2, 3)))
    energies = jnp.array([-3., -2., 1.])
    traj = sampling.TrajectoryState(
        sim_state=sampling.SimulatorState(sim_state=state, nbrs=None),
        trajectory=SimulationState(jnp.zeros((3, 2, 3))),
        static_kwargs={"kT": 2.},
        aux={"energy": energies},
    )

    def mean_energy(kbt):
        weights, _ = reweighting.reweight_trajectory(traj, kT=kbt)
        return jnp.dot(weights, energies)

    value, response = jax.jit(jax.value_and_grad(mean_energy))(2.)
    np.testing.assert_allclose(value, energies.mean(), rtol=1e-6)
    np.testing.assert_allclose(response, energies.var() / 4., rtol=1e-6)


@pytest.mark.parametrize("targets", [
    {"kT": 1.1}, {"pressure": 0.4}, {"kT": 1.1, "pressure": 0.4}
])
def test_reweight_npt_uses_snapshot_boxes(targets):
    """Combine per-frame temperatures with constant pressure and changing boxes."""
    NptState = namedtuple("NptState", "position reference_box box_position")
    sides = np.array([1., 1.25, 1.5])
    states = NptState(
        jnp.zeros((3, 2, 3)), jnp.tile(jnp.eye(3), (3, 1, 1)),
        jnp.log(jnp.asarray(sides)),
    )
    last = jax.tree.map(lambda x: x[-1], states)
    kbt = np.array([0.9, 1., 1.1])
    traj = sampling.TrajectoryState(
        sim_state=sampling.SimulatorState(sim_state=last, nbrs=None),
        trajectory=states,
        static_kwargs={"pressure": 0.3},
        dynamic_kwargs={"kT": jnp.asarray(kbt)},
    )

    # For this test the model energy is the square of the box side.
    def energy_template(_):
        def energy(position, box, **kwargs):
            del position, kwargs
            return box[0, 0] ** 2

        return energy

    energy = custom_quantity.energy_wrapper(energy_template)
    pressure = custom_quantity.init_pressure(energy_template, include_kinetic=False)
    quantities = {
        "energy": partial(energy, neighbor=None),
        "pressure": partial(pressure, neighbor=None),
    }
    aux = sampling.quantity_traj(traj, quantities, batch_size=2)
    np.testing.assert_allclose(aux["energy"], sides**2, rtol=1e-6)
    np.testing.assert_allclose(aux["pressure"], -2 / (3 * sides), rtol=1e-6)
    weights, _ = reweighting.reweight_trajectory(traj.replace(aux=aux), **targets)
    reference = (sides**2 + 0.3 * sides**3) / kbt
    target = (sides**2 + targets.get("pressure", 0.3) * sides**3) / targets.get("kT", kbt)
    expected = np.exp(reference - target)
    np.testing.assert_allclose(weights, expected / expected.sum(), rtol=1e-6)

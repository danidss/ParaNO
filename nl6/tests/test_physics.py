import dataclasses
import math

import torch

from nl6.generators import dno, hyp, ks, sqg, stf, vaw
from nl6.spectral import DIMS, Grid, generator, integrate_samples, pad


def draws(count, seed=0, *key):
    return [generator(seed, index, *key) for index in range(count)]


def relative(value, reference):
    return float(torch.linalg.vector_norm(value - reference) / torch.linalg.vector_norm(reference))


def laplacian(grid, field):
    return grid.real(-(grid.k_abs**2) * grid.spectral(field))


def test_dirichlet_neumann_is_abs_d_on_a_flat_surface_kills_constants_and_is_positive(tiny):
    params = tiny["dno"]
    eta, psi = dno.spun_up_surface(draws(2, 0, 0), params)
    grid = Grid(params.resolution)
    surface = dno.Surface(grid, params.hos_order)
    psi_hat = grid.spectral(psi)
    flat = dno.dirichlet_neumann(torch.zeros_like(eta), psi_hat, surface)
    torch.testing.assert_close(flat, grid.real(grid.k_abs * psi_hat), rtol=0, atol=1e-12)
    assert dno.dirichlet_neumann(eta, grid.spectral(torch.ones_like(eta)), surface).abs().max() < 1e-12
    assert ((psi * dno.dirichlet_neumann(eta, psi_hat, surface)).mean(dim=DIMS) > 0).all()


def test_dirichlet_neumann_first_correction_is_its_quadratic_part(tiny):
    params = tiny["dno"]
    eta, psi = dno.spun_up_surface(draws(1, 0, 0), params)
    grid = Grid(32)
    eta, psi = pad(eta, 32), pad(psi, 32)
    errors = [relative(dno.nonlinear_flux(scale * eta, psi, grid, 6), dno.first_correction(scale * eta, psi, grid)) for scale in (1e-2, 5e-3)]
    assert errors[1] < 0.6 * errors[0]


def test_jonswap_sea_has_the_drawn_steepness_and_spreads_about_x(tiny):
    params = tiny["dno"]
    grid = Grid(params.resolution)
    eta_hat, _ = dno.jonswap_sea_state(draws(3), grid, params)
    steepness = params.peak_wavenumber * grid.real(eta_hat).pow(2).mean(dim=DIMS).sqrt()
    assert ((steepness >= params.steepness_min - 1e-12) & (steepness <= params.steepness_max + 1e-12)).all()
    amplitude = dno.jonswap_amplitude(grid, params)
    assert float(amplitude[grid.kx.abs() < 0.5 * grid.ky.abs()].abs().max()) == 0.0


def test_flow_system_reproduces_the_reference_solver(tiny):
    params = tiny["stf"]
    grid = Grid(params.resolution)
    start = stf.initial_flow(draws(2), grid, params)
    _, frames = stf.FlowSystem(params).record(start, params.frames, params.store_resolution)
    torch.testing.assert_close(frames, stf.simulate_flow(start, grid, params), rtol=0, atol=0)


def test_flow_rheologies_agree_where_they_must(tiny):
    params = dataclasses.replace(tiny["stf"], power_index=1.0)
    grid = Grid(params.resolution)
    start = stf.initial_flow(draws(2), grid, params)
    carreau = stf.FlowSystem(params).tendency(start)
    newtonian = stf.FlowSystem(params, rheology="newtonian").tendency(start)
    independent = stf.newtonian_tendency(start, grid, params.viscosity_scale * params.mu_zero)
    assert relative(newtonian, independent) < 1e-12 and relative(carreau, independent) < 1e-12
    unit_index = stf.FlowSystem(params).record(start, 5, params.store_resolution)[1]
    null = stf.FlowSystem(params, rheology="newtonian", viscosity_scale=params.viscosity_scale).record(start, 5, params.store_resolution)[1]
    assert relative(null, unit_index) < 1e-12


def test_wave_system_reproduces_the_reference_solver(tiny):
    params = tiny["vaw"]
    system = vaw.WaveSystem(params)
    generators = draws(2)
    medium = vaw.draw_medium(generators, system.laplacians, params)
    state = vaw.initial_pressure(generators, system.grid, params)
    _, frames = system.with_medium(medium).record(state, params.frames, params.store_resolution)
    torch.testing.assert_close(frames, vaw.simulate_waves(state, system.laplacians, medium, params), rtol=0, atol=0)


def test_shear_thinning_flow_stays_divergence_free(tiny):
    params = dataclasses.replace(tiny["stf"], store_resolution=16)
    grid = Grid(params.resolution)
    final = stf.simulate_flow(stf.initial_flow(draws(2), grid, params), grid, params)[:, -1]
    divergence = grid.gradient(final[:, 0])[0] + grid.gradient(final[:, 1])[1]
    assert divergence.abs().max() < 1e-10 * final.abs().max()


def test_ogden_stress_is_the_energy_derivative_frame_indifferent_and_zero_at_rest(tiny):
    params = tiny["hyp"]
    grid = Grid(params.resolution)
    gradient = hyp.deformation_gradient(hyp.sample_displacement(0, [0, 1], [0, 0], grid, params), grid)
    stretch_1, stretch_2, phi, theta = hyp.principal_stretches(gradient)
    for rebuilt, component in zip(hyp.rotated_diagonal(stretch_1, stretch_2, phi, theta), gradient):
        torch.testing.assert_close(rebuilt, component, rtol=0, atol=1e-13)
    ones, zeros = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    assert torch.stack(hyp.piola_stress((ones, zeros, zeros, ones), params)).abs().max() < 1e-14

    cos, sin = math.cos(0.7), math.sin(0.7)

    def rotate(m):
        return cos * m[0] - sin * m[2], cos * m[1] - sin * m[3], sin * m[0] + cos * m[2], sin * m[1] + cos * m[3]

    stress = torch.stack(hyp.piola_stress(gradient, params))
    assert relative(torch.stack(hyp.piola_stress(rotate(gradient), params)), torch.stack(rotate(stress))) < 1e-12

    step, numerical = 1e-6, []
    for index in range(4):
        forward, backward = list(gradient), list(gradient)
        forward[index], backward[index] = gradient[index] + step, gradient[index] - step
        energies = [hyp.strain_energy(*hyp.principal_stretches(tuple(m))[:2], params) for m in (forward, backward)]
        numerical.append((energies[0] - energies[1]) / (2 * step))
    assert relative(torch.stack(numerical), stress) < 1e-6


def test_hyperelastic_redraws_keep_each_sample_s_stretch_draw(tiny):
    params = tiny["hyp"]
    grid = Grid(params.resolution)
    drawn = hyp.stretch_draws(0, [0, 1], params)
    for attempt in (0, 3):
        deviation, _ = hyp.stretch_measures(hyp.sample_displacement(0, [0, 1], [attempt, attempt], grid, params), grid)
        torch.testing.assert_close(deviation, drawn, rtol=1e-9, atol=0)


def test_viscoacoustic_expansion_converges_and_is_the_wave_equation_without_loss(tiny):
    params = tiny["vaw"]
    grid = Grid(params.resolution)
    laplacians = vaw.FractionalLaplacians(grid, params.mean_order, params.expansion_order)
    medium = vaw.draw_medium(draws(2), laplacians, params)
    pressure, _ = vaw.initial_pressure(draws(2, seed=1), grid, params)
    richer = vaw.FractionalLaplacians(grid, params.mean_order, 8)
    assert relative(laplacians.apply(pressure, medium["excess"], "wave"), richer.apply(pressure, medium["excess"], "wave")) < 1e-6
    lossless = vaw.medium_from_fields(medium["reference_speed"], torch.log(medium["quality"]), laplacians, params, "lossless")
    restoring = lossless["speed_squared"] * lossless["eta"] * laplacians.apply(pressure, lossless["excess"], "wave")
    assert relative(restoring, lossless["reference_speed"] ** 2 * laplacian(grid, pressure)) < 1e-6
    assert (medium["tau"] < 0).all() and (medium["eta"] < 0).all()


def test_sqg_conserves_its_inviscid_invariants_and_closes_its_energy_budget():
    params = sqg.SQGParams(resolution=32, store_resolution=16, init_peak=4.0, init_width=2.0, init_k_max=8.0, dt=0.002)
    inviscid = sqg.SQGSystem(params, viscosity=0.0)
    state = inviscid.initial(draws(2))
    before = inviscid.buoyancy_variance_invariants(state)
    after = inviscid.buoyancy_variance_invariants(inviscid.advance(state, 50))
    for b, a in zip(before, after):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=0)
    viscous = sqg.SQGSystem(params, viscosity=1e-8)
    state = viscous.initial(draws(2))
    energy, dissipation = [viscous.energy(state)], [viscous.dissipation(state)]
    for _ in range(100):
        state = viscous.step(state)
        energy.append(viscous.energy(state))
        dissipation.append(viscous.dissipation(state))
    change = energy[-1] - energy[0]
    residual = (change + integrate_samples(torch.stack(dissipation, dim=1), params.dt)) / change
    assert residual.abs().max() < 1e-3


def test_sqg_velocity_is_divergence_free_with_the_buoyancy_s_variance():
    system = sqg.SQGSystem(sqg.SQGParams(resolution=64))
    theta = system.initial(draws(1))
    u, v = system.velocity(theta)
    grid = system.grid
    divergence = grid.real(grid.ikx * grid.spectral(u) + grid.iky * grid.spectral(v))
    assert float(torch.linalg.vector_norm(divergence) / torch.linalg.vector_norm(u)) < 1e-12
    torch.testing.assert_close((u**2 + v**2).mean(), grid.real(theta).pow(2).mean(), rtol=1e-12, atol=0)


def test_kuramoto_sivashinsky_grows_single_modes_at_the_linear_rate_and_stays_real():
    params = ks.KuramotoSivashinskyParams(resolution=32, store_resolution=16)
    system = ks.KuramotoSivashinskySystem(params, track_imaginary=True)
    x = torch.arange(32, dtype=torch.float64) * params.length / 32
    field = (1e-12 * torch.cos(2 * math.pi / params.length * 3 * x)).view(-1, 1).expand(32, 32).reshape(1, 1, 32, 32)
    start = system.from_fields(field)
    end = system.advance(start, int(round(1.0 / params.dt)))
    k_squared = (2 * math.pi / params.length * 3) ** 2
    rate = math.log(float(end[0, 3, 0].abs() / start[0, 3, 0].abs()))
    assert abs(rate - (k_squared - k_squared**2)) < 1e-6 * abs(k_squared - k_squared**2)
    assert float(system.imaginary.max()) < 1e-12

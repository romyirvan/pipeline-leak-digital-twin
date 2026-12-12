"""
leak_physics.py
================
First-principle models for a natural-gas transmission pipeline:
gas properties, steady-state hydraulics with a leak, choked/sub-sonic
orifice leak rate, transient (friction-dominated) model, physics-based
leak localization and consequence models (jet fire, Gaussian plume, probit).

All units are SI unless stated otherwise (pressures in Pa, flows in kg/s,
lengths in m, temperatures in K).
"""
# %% [cell: imports]
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm

# %% [cell: gas]
R_U = 8.314462618          # universal gas constant [J/(mol K)]
P_ATM = 101_325.0          # ambient pressure [Pa]

GAS = dict(
    name="Natural gas (methane)",
    M=0.01604,             # molar mass [kg/mol]
    gamma=1.31,            # Cp/Cv [-]
    mu=1.10e-5,            # dynamic viscosity [Pa s]
    Tc=190.6,              # critical temperature [K]
    Pc=45.99e5,            # critical pressure [Pa]
    LHV=50.0e6,            # lower heating value [J/kg]
    LFL=0.05,              # lower flammability limit [mol fraction]
)

PIPE = dict(
    L=100_000.0,           # length [m]
    D=0.59,                # internal diameter [m] (24-inch pipe)
    eps=45e-6,             # absolute roughness [m] (commercial steel)
    x_sensors=np.array([0, 20, 40, 60, 80, 100]) * 1e3,   # pressure sensors [m]
)
PIPE["A"] = np.pi * PIPE["D"] ** 2 / 4


def z_factor(p, T, gas=GAS):
    """Compressibility factor, Papay (1968) correlation."""
    pr = np.asarray(p) / gas["Pc"]
    tr = np.asarray(T) / gas["Tc"]
    return 1 - 3.52 * pr * np.exp(-2.260 * tr) + 0.274 * pr ** 2 * np.exp(-1.878 * tr)


def gas_density(p, T, gas=GAS):
    """Real-gas density rho = pM/(ZRT) [kg/m3]."""
    return p * gas["M"] / (z_factor(p, T, gas) * R_U * T)


def friction_factor(Re, eps_D):
    """Darcy friction factor: laminar 64/Re, turbulent Swamee-Jain (explicit Colebrook)."""
    Re = np.maximum(np.asarray(Re, dtype=float), 1.0)
    f_turb = 0.25 / np.log10(eps_D / 3.7 + 5.74 / Re ** 0.9) ** 2
    return np.where(Re < 2300, 64 / Re, f_turb)


def mean_pressure(p1, p2):
    """Mean pressure of a gas pipe segment: 2/3 (p1 + p2 - p1 p2 / (p1 + p2))."""
    return 2 / 3 * (p1 + p2 - p1 * p2 / (p1 + p2))


# %% [cell: hydraulics]
def segment_outlet_pressure(p1, m, length, T, pipe=PIPE, gas=GAS, n_iter=8, f_mult=1.0):
    """
    Isothermal steady flow in a horizontal pipe segment (General Flow Equation):
        p1^2 - p2^2 = f * Z_avg * R * T * G|G| * length / (D * M)
    G = m/A is the mass flux. Z is evaluated at the segment mean pressure
    (fixed-point iteration). f_mult is a friction multiplier that represents
    uncertainty in roughness/fouling (1.0 = nominal model).
    Returns p2 [Pa] (NaN if the flow is infeasible). Works element-wise on arrays.
    """
    p1, m, length, T, f_mult = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (p1, m, length, T, f_mult)))
    G = m / pipe["A"]
    f = f_mult * friction_factor(np.abs(G) * pipe["D"] / gas["mu"], pipe["eps"] / pipe["D"])
    p2 = p1.copy()
    for _ in range(n_iter):
        z = z_factor(mean_pressure(p1, np.maximum(p2, 1e3)), T, gas)
        p2_sq = p1 ** 2 - f * z * R_U * T * G * np.abs(G) * length / (pipe["D"] * gas["M"])
        p2 = np.sqrt(np.where(p2_sq > 0, p2_sq, np.nan))
    return p2


def leak_rate(p_up, d_hole, T, Cd=0.61, gas=GAS, p_amb=P_ATM):
    """
    Gas release through an orifice (hole) [kg/s].
    Choked flow if p_amb/p_up <= (2/(g+1))^(g/(g-1)), otherwise sub-sonic flow.
    """
    p_up, d_hole, T = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (p_up, d_hole, T)))
    g = gas["gamma"]
    A_h = np.pi * d_hole ** 2 / 4
    rho = gas_density(p_up, T, gas)
    r = p_amb / p_up
    r_crit = (2 / (g + 1)) ** (g / (g - 1))
    m_choked = Cd * A_h * np.sqrt(g * rho * p_up * (2 / (g + 1)) ** ((g + 1) / (g - 1)))
    r_sub = np.clip(r, 0, 1)
    m_sub = Cd * A_h * np.sqrt(np.maximum(
        2 * rho * p_up * g / (g - 1) * (r_sub ** (2 / g) - r_sub ** ((g + 1) / g)), 0))
    return np.where(r <= r_crit, m_choked, m_sub)


def solve_pipeline(p_in, m_out, T, x_leak=None, d_hole=None, pipe=PIPE, gas=GAS,
                   x_query=None, n_bisect=60, f_mult=1.0):
    """
    Steady-state pipeline with (optional) leak. Boundary conditions:
    inlet pressure p_in (compressor discharge) and outlet mass flow m_out (demand).

    Unknown leak pressure p_L is found with a vectorised bisection on
        p_L = p2(p_in, m_out + m_leak(p_L), x_leak)
    Returns dict with p_L, m_in, m_leak, p_out and pressures at x_query.
    """
    x_leak = pipe["L"] / 2 if x_leak is None else x_leak
    d_hole = 0.0 if d_hole is None else d_hole
    p_in, m_out, T, x_leak, d_hole, f_mult = (np.array(v, dtype=float) for v in np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (p_in, m_out, T, x_leak, d_hole, f_mult))))
    n = p_in.shape[0]
    x_query = pipe["x_sensors"] if x_query is None else np.asarray(x_query, float)

    # bisection for p_L
    lo, hi = np.full(n, 1e5), p_in.copy()
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        m1 = m_out + leak_rate(mid, d_hole, T, gas=gas)
        resid = segment_outlet_pressure(p_in, m1, x_leak, T, pipe, gas, f_mult=f_mult) - mid
        resid = np.where(np.isnan(resid), -1.0, resid)      # infeasible -> p_L too high
        lo = np.where(resid > 0, mid, lo)
        hi = np.where(resid > 0, hi, mid)
    p_L = 0.5 * (lo + hi)
    m_leak = leak_rate(p_L, d_hole, T, gas=gas)
    m_in = m_out + m_leak

    # pressure profile at query points
    X = x_query[None, :]
    up = X <= x_leak[:, None]
    fm = f_mult[:, None]
    p_up = segment_outlet_pressure(p_in[:, None], m_in[:, None], X, T[:, None], pipe, gas, f_mult=fm)
    p_dn = segment_outlet_pressure(p_L[:, None], m_out[:, None],
                                   np.maximum(X - x_leak[:, None], 0), T[:, None], pipe, gas, f_mult=fm)
    p_x = np.where(up, p_up, p_dn)
    p_out = segment_outlet_pressure(p_L, m_out, pipe["L"] - x_leak, T, pipe, gas, f_mult=f_mult)
    return dict(p_L=p_L, m_in=m_in, m_leak=m_leak, p_out=p_out, p_x=p_x, x=x_query)


def pressure_profile_ode(p_in, m_profile, T, x_end, pipe=PIPE, gas=GAS):
    """
    Reference numerical solution of dp/dx = -f G|G| Z(p) R T / (2 D M p)
    (local Z, local f) with solve_ivp, used to verify the analytical model.
    m_profile(x) returns the local mass flow [kg/s].
    """
    def rhs(x, p):
        G = m_profile(x) / pipe["A"]
        f = friction_factor(abs(G) * pipe["D"] / gas["mu"], pipe["eps"] / pipe["D"])
        return -f * G * abs(G) * z_factor(p, T, gas) * R_U * T / (2 * pipe["D"] * gas["M"] * p)
    return solve_ivp(rhs, (0, x_end), [p_in], max_step=500, rtol=1e-9, atol=1e-3,
                     dense_output=True)



def pseudo_pressure(p, T, gas=GAS, p_max=100e5, n=400):
    """
    Real-gas pseudo-pressure psi(p) = integral_0^p 2p'/Z(p') dp'  [Pa^2].
    For isothermal flow: psi(p1) - psi(p2) = f R T G^2 L / (D M), i.e. psi is
    exactly linear in x (Z variation removed). p: (n, k) array, T: (n,) array.
    """
    p = np.atleast_2d(np.asarray(p, float))
    T = np.broadcast_to(np.asarray(T, float), (p.shape[0],))
    pg = np.linspace(0.0, p_max, n)
    integrand = 2 * pg[None, :] / z_factor(pg[None, :], T[:, None], gas)
    cum = np.concatenate([np.zeros((p.shape[0], 1)),
                          np.cumsum(0.5 * (integrand[:, 1:] + integrand[:, :-1]) * np.diff(pg), axis=1)], axis=1)
    return np.array([np.interp(pi, pg, ci) for pi, ci in zip(p, cum)])


# %% [cell: localization]
def localize_two_gradient(p_in, p_out, m_in, m_out, T, pipe=PIPE, gas=GAS):
    """
    Classic pressure-gradient-intersection method. With p^2 linear in x:
        p_in^2 - s1*x_L = p_out^2 + s2*(L - x_L)
    where s1, s2 are d(p^2)/dx computed from the measured inlet/outlet flows.
    """
    L = pipe["L"]
    s1 = (p_in ** 2 - segment_outlet_pressure(p_in, m_in, L, T, pipe, gas) ** 2) / L
    s2 = (p_in ** 2 - segment_outlet_pressure(p_in, m_out, L, T, pipe, gas) ** 2) / L
    with np.errstate(divide="ignore", invalid="ignore"):
        x_L = (p_in ** 2 - p_out ** 2 - s2 * L) / (s1 - s2)
    return np.clip(x_L, 0, L)


def localize_model_inverse(p_meas, m_in, m_out, T, pipe=PIPE, gas=GAS, n_grid=401):
    """
    Model-based (digital-twin) inverse localization: for every candidate leak
    position on a grid, predict all sensor pressures with the hydraulic model
    (upstream flow = m_in, downstream flow = m_out) and pick the position
    with the minimum sum of squared errors.
    p_meas: (n, n_sensors) measured pressures [Pa].
    """
    xs = pipe["x_sensors"]
    grid = np.linspace(0, pipe["L"], n_grid)
    p0 = p_meas[:, 0]
    n = p_meas.shape[0]
    sse = np.empty((n, n_grid))
    p_up = segment_outlet_pressure(p0[:, None], m_in[:, None], xs[None, :], T[:, None], pipe, gas)
    for k, xl in enumerate(grid):
        pL = segment_outlet_pressure(p0, m_in, xl, T, pipe, gas)
        p_dn = segment_outlet_pressure(pL[:, None], m_out[:, None],
                                       np.maximum(xs[None, :] - xl, 0), T[:, None], pipe, gas)
        pred = np.where(xs[None, :] <= xl, p_up, p_dn)
        sse[:, k] = np.nansum((pred - p_meas) ** 2, axis=1)
    return grid[np.argmin(sse, axis=1)]


def localize_pseudo_pressure(p_meas, m_in, m_out, T, pipe=PIPE, gas=GAS, n_grid=401):
    """
    Friction-invariant localization. In pseudo-pressure space:
        psi_0 - psi_k = c * [m_in^2 * min(x_k, x_L) + m_out^2 * max(x_k - x_L, 0)]
    with c = f R T / (D M A^2) UNKNOWN. For every candidate x_L, c is fitted by
    linear least squares (closed form), so an unknown roughness/fouling does not
    bias the location. Returns the x_L with minimum residual [m].
    """
    xs = pipe["x_sensors"]
    psi = pseudo_pressure(p_meas, T, gas)
    Y = (psi[:, [0]] - psi)[:, 1:]
    best, x_best = np.full(len(Y), np.inf), np.zeros(len(Y))
    for xl in np.linspace(0, pipe["L"], n_grid):
        h = (m_in[:, None] ** 2 * np.minimum(xs, xl)[None, :]
             + m_out[:, None] ** 2 * np.maximum(xs - xl, 0)[None, :])[:, 1:]
        c = (h * Y).sum(axis=1) / (h * h).sum(axis=1)
        sse = ((c[:, None] * h - Y) ** 2).sum(axis=1)
        upd = sse < best
        best[upd], x_best[upd] = sse[upd], xl
    return x_best


def equivalent_hole_diameter(m_leak, p_L, T, Cd=0.61, gas=GAS):
    """Invert the orifice equation: hole diameter that gives m_leak at p_L [m]."""
    unit = leak_rate(p_L, 1.0, T, Cd, gas)          # leak rate for a 1 m hole
    return np.sqrt(np.maximum(m_leak, 0) / unit)


# %% [cell: transient]
def transient_pipeline(t_span_h, p_in_fun, m_out_fun, T, p_init, x_leak=None, d_hole=0.0,
                       t_leak_h=np.inf, n_cells=50, pipe=PIPE, gas=GAS, t_eval_h=None, f_mult=1.0):
    """
    Isothermal, friction-dominated transient gas-pipeline model (method of lines).
    Mass balance per cell:  A dx d(rho_i)/dt = G_{i-1/2} A - G_{i+1/2} A - m_leak,i
    Momentum (inertia neglected): p_i^2 - p_{i+1}^2 = f Z R T G|G| dx / (D M)
    Boundary conditions: p(0,t) = p_in(t), m(L,t) = m_out(t). f_mult = friction multiplier.
    Returns time [h], cell centres [m], pressures [Pa] (n_cells x n_t),
    inlet flow, leak flow and line-pack [kg].
    """
    L, A, D, M = pipe["L"], pipe["A"], pipe["D"], gas["M"]
    dx = L / n_cells
    xc = (np.arange(n_cells) + 0.5) * dx
    i_leak = None if x_leak is None else min(int(x_leak // dx), n_cells - 1)

    def face_flux(pa, pb, dist):
        dp2 = pa ** 2 - pb ** 2
        z = z_factor(0.5 * (pa + pb), T, gas)
        G = np.sign(dp2) * np.sqrt(np.abs(dp2) * D * M / (0.012 * z * R_U * T * dist))
        for _ in range(2):          # update friction factor with local Reynolds number
            f = f_mult * friction_factor(np.abs(G) * D / gas["mu"], pipe["eps"] / D)
            G = np.sign(dp2) * np.sqrt(np.abs(dp2) * D * M / (f * z * R_U * T * dist))
        return G

    def drho_dp(p):
        z = z_factor(p, T, gas)
        h = 1.0
        dz = (z_factor(p + h, T, gas) - z_factor(p - h, T, gas)) / (2 * h)
        return M / (R_U * T) * (z - p * dz) / z ** 2

    def rhs(t_s, p):
        t_h = t_s / 3600
        G = np.empty(n_cells + 1)
        G[0] = face_flux(p_in_fun(t_h), p[0], dx / 2)
        G[1:-1] = face_flux(p[:-1], p[1:], dx)
        G[-1] = m_out_fun(t_h) / A
        src = np.zeros(n_cells)
        if i_leak is not None and t_h >= t_leak_h:
            src[i_leak] = leak_rate(p[i_leak], d_hole, T, gas=gas)
        return (A * (G[:-1] - G[1:]) - src) / (A * dx * drho_dp(p))

    t_eval = None if t_eval_h is None else np.asarray(t_eval_h) * 3600
    sol = solve_ivp(rhs, (t_span_h[0] * 3600, t_span_h[1] * 3600), p_init, method="BDF",
                    t_eval=t_eval, rtol=1e-6, atol=10.0, max_step=600)
    t_h = sol.t / 3600
    P = sol.y
    m_in = np.array([face_flux(p_in_fun(t), P[0, k], dx / 2) * A for k, t in enumerate(t_h)])
    m_leak = np.zeros_like(t_h)
    if i_leak is not None:
        on = t_h >= t_leak_h
        m_leak[on] = leak_rate(P[i_leak, on], d_hole, T, gas=gas)
    linepack = (gas_density(P, T, gas) * A * dx).sum(axis=0)
    return dict(t=t_h, x=xc, P=P, m_in=m_in, m_leak=m_leak, linepack=linepack, success=sol.success)


def sensor_pressures(res, p_in_fun, pipe=PIPE):
    """Interpolate transient cell pressures to the sensor positions -> (n_t, n_sensors) [Pa]."""
    P = res["P"]
    p_end = P[-1] - (P[-2] - P[-1]) / 2                 # extrapolate half a cell to x = L
    x_ext = np.r_[0.0, res["x"], pipe["L"]]
    P_ext = np.vstack([np.array([p_in_fun(t) for t in res["t"]]), P, p_end])
    return np.array([np.interp(pipe["x_sensors"], x_ext, P_ext[:, k]) for k in range(P.shape[1])])


def linepack_from_sensors(p_sensors, T, pipe=PIPE, gas=GAS, n=201):
    """Line-pack estimate [kg] from sensor pressures (p^2 interpolated linearly between sensors)."""
    xf = np.linspace(0, pipe["L"], n)
    p_sensors = np.atleast_2d(p_sensors)
    out = np.empty(p_sensors.shape[0])
    for k, p6 in enumerate(p_sensors):
        p = np.sqrt(np.interp(xf, pipe["x_sensors"], p6 ** 2))
        out[k] = np.trapezoid(gas_density(p, T, gas) * pipe["A"], xf) if hasattr(np, "trapezoid") \
            else np.trapz(gas_density(p, T, gas) * pipe["A"], xf)
    return out


# %% [cell: consequence]
def flame_length_api521(m_dot, gas=GAS):
    """Jet-flame length, API RP 521 correlation L = 0.00326 Q^0.478 (Q in W, L in m)."""
    return 0.00326 * (np.asarray(m_dot) * gas["LHV"]) ** 0.478


def atm_transmissivity(r, T_air=298.15, RH=0.7):
    """Pietersen & Huerta: tau = 2.02 (Pw r)^-0.09, Pw = water partial pressure [Pa]."""
    p_sat = 101325 * np.exp(14.4114 - 5328 / T_air)
    return np.clip(2.02 * (RH * p_sat * np.maximum(r, 1e-3)) ** -0.09, 0, 1)


def jet_fire_radiation(m_dot, R, F_rad=0.2, gas=GAS, T_air=298.15, RH=0.7):
    """
    Point-source radiation model of a jet fire (conservative: receiver at the
    height of the flame centre, R measured from the flame centre):
        q = tau * F_rad * m * LHV / (4 pi R^2)
    Returns incident heat flux [W/m2].
    """
    R = np.maximum(np.asarray(R, float), 0.1)
    return atm_transmissivity(R, T_air, RH) * F_rad * m_dot * gas["LHV"] / (4 * np.pi * R ** 2)


def probit_fatality_thermal(q, t_exp=30.0):
    """Eisenberg (1975) probit: Y = -14.9 + 2.56 ln(t q^(4/3) / 1e4) -> P = Phi(Y - 5)."""
    q = np.maximum(np.asarray(q, float), 1e-9)
    Y = -14.9 + 2.56 * np.log(t_exp * q ** (4 / 3) / 1e4)
    return norm.cdf(Y - 5)


# Briggs (1973) open-country dispersion coefficients, x in m
_BRIGGS_RURAL = {
    "A": (0.22, 0.20, 0.0),    "B": (0.16, 0.12, 0.0),    "C": (0.11, 0.08, 0.0002),
    "D": (0.08, 0.06, 0.0015), "E": (0.06, 0.03, 0.0003), "F": (0.04, 0.016, 0.0003),
}


def briggs_sigmas(x, stability="D"):
    x = np.maximum(np.asarray(x, float), 1e-3)
    ay, az, bz = _BRIGGS_RURAL[stability]
    sy = ay * x / np.sqrt(1 + 0.0001 * x)
    if stability in ("A", "B"):
        sz = az * x
    elif stability in ("C", "D"):
        sz = az * x / np.sqrt(1 + bz * x)
    else:                                  # E, F
        sz = az * x / (1 + bz * x)
    return sy, sz


def gaussian_plume(Q, u, x, y, z=0.0, H=1.0, stability="D"):
    """Continuous point-source Gaussian plume with ground reflection [kg/m3]."""
    sy, sz = briggs_sigmas(x, stability)
    c = Q / (2 * np.pi * u * sy * sz) * np.exp(-y ** 2 / (2 * sy ** 2)) * (
        np.exp(-(z - H) ** 2 / (2 * sz ** 2)) + np.exp(-(z + H) ** 2 / (2 * sz ** 2)))
    return np.where(np.asarray(x) > 0, c, 0.0)


def lfl_mass_concentration(T_air=298.15, gas=GAS):
    """LFL expressed as mass concentration [kg/m3]."""
    return gas["LFL"] * P_ATM * gas["M"] / (R_U * T_air)


def distance_to_threshold(fun, threshold, r_max=5000, n=20000):
    """Largest distance at which fun(r) >= threshold (0 if never reached)."""
    r = np.linspace(0.1, r_max, n)
    above = fun(r) >= threshold
    return r[above].max() if above.any() else 0.0

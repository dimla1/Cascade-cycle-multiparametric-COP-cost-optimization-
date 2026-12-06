"""Steady-state cascade refrigeration model and bounded optimization (SI)."""
from dataclasses import dataclass, replace
from pathlib import Path
import argparse
import csv

from CoolProp.CoolProp import PropsSI
from scipy.optimize import minimize_scalar
import numpy as np
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Config:
    cooling_w: float = 5000.0
    evap_lt_c: float = -40.0
    cond_ht_c: float = 35.0
    cascade_sat_gap_k: float = 10.0  # Original code used +/- 5 K.
    superheat_k: float = 5.0
    subcooling_k: float = 5.0
    eta_lt: float = 1.0
    eta_ht: float = 1.0
    fluid_lt: str = 'R23'
    fluid_ht: str = 'R134a'
    cost_power: float = 2500.0  # Assumed cost units/kW of shaft power.
    cost_hx: float = 150.0      # Assumed cost units/kW**1.2 of HX duty.
    bounds_c: tuple = (-20.0, 0.0)


@dataclass(frozen=True)
class Stage:
    p_evap_pa: float
    p_cond_pa: float
    h: tuple
    t_k: tuple
    s: tuple

    @property
    def q_evap(self):
        return self.h[0] - self.h[3]

    @property
    def work(self):
        return self.h[1] - self.h[0]

    @property
    def q_cond(self):
        return self.h[1] - self.h[2]


def stage(fluid, evap_c, cond_c, sh, sc, eta):
    """Four states: suction, discharge, liquid outlet, valve outlet."""
    if not (0 < eta <= 1 and sh >= 0 and sc >= 0 and evap_c < cond_c):
        raise ValueError('Invalid stage temperatures or compressor efficiency')
    te, tc = evap_c + 273.15, cond_c + 273.15
    pe = PropsSI('P', 'T', te, 'Q', 1, fluid)
    pc = PropsSI('P', 'T', tc, 'Q', 0, fluid)
    h1 = PropsSI('H', 'P', pe, 'T', te + sh, fluid) if sh else PropsSI('H', 'P', pe, 'Q', 1, fluid)
    s1 = PropsSI('S', 'P', pe, 'H', h1, fluid)
    h2s = PropsSI('H', 'P', pc, 'S', s1, fluid)
    h2 = h1 + (h2s - h1) / eta
    h3 = PropsSI('H', 'P', pc, 'T', tc - sc, fluid) if sc else PropsSI('H', 'P', pc, 'Q', 0, fluid)
    h = (h1, h2, h3, h3)
    p = (pe, pc, pc, pe)
    t = tuple(PropsSI('T', 'P', pi, 'H', hi, fluid) for pi, hi in zip(p, h))
    s = tuple(PropsSI('S', 'P', pi, 'H', hi, fluid) for pi, hi in zip(p, h))
    result = Stage(pe, pc, h, t, s)
    if min(result.q_evap, result.work, result.q_cond) <= 0:
        raise ValueError('Non-positive stage duty or compressor work')
    return result


def solve(mid_c, cfg=Config()):
    """Compute both cycles, mass flow rates, duties and illustrative cost."""
    if min(cfg.cooling_w, cfg.cascade_sat_gap_k, cfg.cost_power, cfg.cost_hx) <= 0:
        raise ValueError('Load, temperature gap and cost coefficients must be positive')
    gap = cfg.cascade_sat_gap_k / 2
    lt = stage(cfg.fluid_lt, cfg.evap_lt_c, mid_c + gap, cfg.superheat_k, cfg.subcooling_k, cfg.eta_lt)
    ht = stage(cfg.fluid_ht, mid_c - gap, cfg.cond_ht_c, cfg.superheat_k, cfg.subcooling_k, cfg.eta_ht)
    ml = cfg.cooling_w / lt.q_evap
    qhx = ml * lt.q_cond
    mh = qhx / ht.q_evap
    wl, wh = ml * lt.work, mh * ht.work
    w = wl + wh
    reject = mh * ht.q_cond
    cost = cfg.cost_power * w / 1000 + cfg.cost_hx * (qhx / 1000)**1.2
    cop = cfg.cooling_w / w
    return {'mid_c': mid_c, 'cop': cop, 'cost_index': cost, 'cop_per_cost': cop / cost,
            'power_lt_w': wl, 'power_ht_w': wh, 'power_w': w, 'cascade_w': qhx,
            'reject_w': reject, 'mass_lt_kg_s': ml, 'mass_ht_kg_s': mh,
            'energy_residual_w': reject - cfg.cooling_w - w, 'lt': lt, 'ht': ht}


def hx_profile(result, cfg=Config(), points=101):
    """Counterflow HX temperature profile on a common heat-duty coordinate.

    At zero duty: LT liquid outlet and HT valve outlet. At full duty:
    LT compressor discharge and HT suction. No heat loss or pressure drop.
    """
    lt, ht = result['lt'], result['ht']
    q = np.linspace(0, result['cascade_w'], points)
    # Include phase boundaries explicitly, so a phase-change endpoint is not missed.
    for fluid, pressure, h0, mass in [(cfg.fluid_lt, lt.p_cond_pa, lt.h[2], result['mass_lt_kg_s']),
                                     (cfg.fluid_ht, ht.p_evap_pa, ht.h[3], result['mass_ht_kg_s'])]:
        for quality in (0, 1):
            value = (PropsSI('H', 'P', pressure, 'Q', quality, fluid) - h0) * mass
            if 0 < value < result['cascade_w']:
                q = np.append(q, value)
    q = np.unique(q)
    hot = np.array([PropsSI('T', 'P', lt.p_cond_pa, 'H', lt.h[2] + x/result['mass_lt_kg_s'], cfg.fluid_lt) - 273.15 for x in q])
    cold = np.array([PropsSI('T', 'P', ht.p_evap_pa, 'H', ht.h[3] + x/result['mass_ht_kg_s'], cfg.fluid_ht) - 273.15 for x in q])
    return q/1000, hot, cold


def optimize(cfg=Config(), metric='cop'):
    """Bounded scalar optimization plus explicit endpoint comparison."""
    if metric not in ('cop', 'cop_per_cost'):
        raise ValueError('Unknown objective')
    lo, hi = cfg.bounds_c
    def objective(x):
        return -solve(x, cfg)[metric]
    result = minimize_scalar(objective, bounds=(lo, hi), method='bounded', options={'xatol': 1e-5})
    if not result.success:
        raise RuntimeError(result.message)
    return max((solve(x, cfg) for x in (lo, hi, result.x)), key=lambda r: r[metric])


def state_points(result, cfg=Config()):
    """Return eight numbered states in engineering units; quality only in two-phase states."""
    rows = []
    descriptions = ('Compressor inlet', 'Compressor outlet',
                    'Condenser outlet', 'Expansion valve outlet')
    for key, fluid, start in [('lt', cfg.fluid_lt, 1), ('ht', cfg.fluid_ht, 5)]:
        st = result[key]
        pressures = (st.p_evap_pa, st.p_cond_pa, st.p_cond_pa, st.p_evap_pa)
        for i, (p, h, t, entropy) in enumerate(zip(pressures, st.h, st.t_k, st.s)):
            quality = PropsSI('Q', 'P', p, 'H', h, fluid)
            rows.append({'state': start+i, 'stage': key.upper(), 'fluid': fluid,
                         'location': descriptions[i], 'T_C': t-273.15,
                         'p_bar_abs': p/1e5, 'h_kJ_kg': h/1000,
                         's_kJ_kgK': entropy/1000,
                         'rho_kg_m3': PropsSI('D', 'P', p, 'H', h, fluid),
                         'quality': quality if 0 <= quality <= 1 else None})
    return rows


def print_state_points(rows):
    """Print the same properties exported to CSV; dash denotes undefined quality."""
    print(f'{"State":>5}  {"Fluid":<8}  {"Location":<23} '
          f'{"T [C]":>9} {"p [bar(a)]":>11} {"h [kJ/kg]":>11} '
          f'{"s [kJ/kgK]":>12} {"rho [kg/m3]":>12} {"x [-]":>8}')
    print('-'*112)
    for r in rows:
        x = '-' if r['quality'] is None else f'{r["quality"]:.4f}'
        print(f'{r["state"]:>5}  {r["fluid"]:<8}  {r["location"]:<23} '
              f'{r["T_C"]:9.2f} {r["p_bar_abs"]:11.4f} {r["h_kJ_kg"]:11.3f} '
              f'{r["s_kJ_kgK"]:12.5f} {r["rho_kg_m3"]:12.3f} {x:>8}')


def plot_ph(result, cfg=Config(), title='Maximum COP'):
    """Plot each refrigerant on its own log(p)-h axes with a saturation envelope.

    Ideal compression follows an isentrope. Nonideal compression is shown as
    a dashed schematic connector because an efficiency specifies only endpoints.
    Other paths follow the assumed constant-pressure or constant-enthalpy model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    for ax, key, fluid, eta, start, color in zip(
            axes, ('lt', 'ht'), (cfg.fluid_lt, cfg.fluid_ht),
            (cfg.eta_lt, cfg.eta_ht), (1, 5), ('tab:blue', 'tab:red')):
        st = result[key]
        # Pure-fluid saturation dome, avoiding the exact critical and triple points.
        t_min = PropsSI('Ttriple', fluid) + 0.1
        t_max = PropsSI('Tcrit', fluid) - 0.02
        ts = np.linspace(t_min, t_max, 240)
        ps = np.array([PropsSI('P', 'T', t, 'Q', 0, fluid) for t in ts])/1e5
        hf = np.array([PropsSI('H', 'T', t, 'Q', 0, fluid) for t in ts])/1000
        hg = np.array([PropsSI('H', 'T', t, 'Q', 1, fluid) for t in ts])/1000
        hc = PropsSI('H', 'T', t_max, 'Q', .5, fluid)/1000
        ax.plot(np.r_[hf, hc, hg[::-1]], np.r_[ps, ps[-1], ps[::-1]],
                color='0.5', lw=1.2, label='Saturation envelope')
        h = np.array(st.h)/1000
        p = np.array([st.p_evap_pa, st.p_cond_pa, st.p_cond_pa, st.p_evap_pa])/1e5
        if eta == 1.0:
            pc = np.geomspace(st.p_evap_pa, st.p_cond_pa, 65)
            hcomp = np.array([PropsSI('H', 'P', pi, 'S', st.s[0], fluid) for pi in pc])/1000
            hcomp[0], hcomp[-1] = h[0], h[1]
            ax.plot(hcomp, pc/1e5, color=color, lw=2, label='Cycle')
        else:
            ax.plot(h[:2], p[:2], '--', color=color, lw=2,
                    label='Compression (schematic)')
        ax.plot(h[[1, 2, 3, 0]], p[[1, 2, 3, 0]], color=color, lw=2,
                label='Cycle' if eta != 1.0 else '_nolegend_')
        ax.scatter(h, p, color=color, edgecolors='white', s=45, zorder=4)
        for i, offset in enumerate(((8, -15), (8, 8), (-13, 8), (-13, -15))):
            ax.annotate(str(start+i), (h[i], p[i]), xytext=offset,
                        textcoords='offset points', weight='bold', color=color)
        # Direction arrows at midpoints on constant-pressure/enthalpy paths.
        for i, j in ((1, 2), (2, 3), (3, 0)):
            hp = lambda f: h[i] + f*(h[j]-h[i])
            pp = lambda f: p[i]*(p[j]/p[i])**f
            ax.annotate('', xy=(hp(.57), pp(.57)), xytext=(hp(.43), pp(.43)),
                        arrowprops=dict(arrowstyle='->', color=color, lw=1.8))
        ax.set_yscale('log')
        ax.set_ylim(min(p)*.45, max(max(p)*1.5, ps[-1]*1.12))
        ax.set(xlabel='Specific enthalpy [kJ/kg]', ylabel='Absolute pressure [bar]',
               title=f'{key.upper()} stage — {fluid}')
        ax.grid(True, which='both', alpha=.2)
        ax.legend(loc='best', fontsize=8)
    fig.suptitle(f'{title} | Tmid = {result["mid_c"]:.2f} °C | COP = {result["cop"]:.3f}')
    return fig


def run(cfg, output, show=True):
    output.mkdir(parents=True, exist_ok=True)
    best = optimize(cfg)
    eco = optimize(cfg, 'cop_per_cost')
    fields = ['mid_c', 'cop', 'cost_index', 'cop_per_cost', 'power_lt_w', 'power_ht_w', 'power_w', 'cascade_w', 'reject_w', 'mass_lt_kg_s', 'mass_ht_kg_s', 'energy_residual_w']
    rows = [solve(x, cfg) for x in np.linspace(*cfg.bounds_c, 101)]
    def save_csv(name, entries, keys):
        with (output/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader(); writer.writerows(entries)
    save_csv('intermediate_temperature_sweep.csv', rows, fields)
    save_csv('optima.csv', [dict(best, objective='maximum COP'), dict(eco, objective='maximum COP/cost')], ['objective'] + fields)
    def finish(fig, name):
        fig.tight_layout(); fig.savefig(output/name, dpi=200, bbox_inches='tight')
        if not show: plt.close(fig)
    x = [r['mid_c'] for r in rows]
    for key, ylabel, opt, name in [('cop', 'COP [-]', best, 'cop_vs_intermediate.png'), ('cop_per_cost', 'COP / cost index [1/cost unit]', eco, 'economic_objective.png')]:
        fig, ax = plt.subplots(); ax.plot(x, [r[key] for r in rows]); ax.scatter(opt['mid_c'], opt[key], label='Optimum', zorder=3)
        ax.set(xlabel='Intermediate temperature [°C]', ylabel=ylabel); ax.grid(alpha=.25); ax.legend(); finish(fig, name)
    fig, ax = plt.subplots()
    for key, label in [('power_lt_w','LT compressor'),('power_ht_w','HT compressor'),('power_w','Total')]:
        ax.plot(x, [r[key]/1000 for r in rows], label=label)
    ax.set(xlabel='Intermediate temperature [°C]', ylabel='Shaft power [kW]'); ax.grid(alpha=.25); ax.legend(); finish(fig,'compressor_power.png')
    fig, ax = plt.subplots(); ax.plot(x, [r['cost_index'] for r in rows]); ax.set(xlabel='Intermediate temperature [°C]', ylabel='Illustrative cost [cost units]'); ax.grid(alpha=.25); finish(fig,'cost_index.png')
    sensitivity = []
    for te in np.linspace(-50, -30, 21):
        c = replace(cfg, evap_lt_c=float(te))
        fixed, reopt = solve(best['mid_c'], c), optimize(c)
        sensitivity.append({'evap_lt_c':te, 'cop_fixed':fixed['cop'], 'cop_optimized':reopt['cop'], 'opt_mid_c':reopt['mid_c']})
    save_csv('evaporation_sensitivity.csv', sensitivity, list(sensitivity[0]))
    fig, ax = plt.subplots()
    for key, label in [('cop_fixed','Fixed intermediate temperature'), ('cop_optimized','Reoptimized intermediate temperature')]:
        ax.plot([r['evap_lt_c'] for r in sensitivity], [r[key] for r in sensitivity], label=label)
    ax.set(xlabel='LT evaporating temperature [°C]', ylabel='COP [-]'); ax.grid(alpha=.25); ax.legend(); finish(fig,'evaporation_sensitivity.png')
    q, hot, cold = hx_profile(best, cfg)
    fig, ax = plt.subplots(); ax.plot(q, hot, label='LT refrigerant'); ax.plot(q, cold, label='HT refrigerant'); ax.set(xlabel='Heat transfer coordinate [kW]', ylabel='Temperature [°C]'); ax.grid(alpha=.25); ax.legend(); finish(fig, 'cascade_temperature_profile.png')
    for label, r, suffix in [('Maximum COP', best, 'max_cop'), ('Maximum COP/cost', eco, 'max_cop_per_cost')]:
        states = state_points(r, cfg)
        save_csv(f'state_points_{suffix}.csv', states, list(states[0]))
        finish(plot_ph(r, cfg, label), f'ph_diagram_{suffix}.png')
        print(f'\n=== {label}: thermodynamic state points ===')
        print_state_points(states)
        _, hot, cold = hx_profile(r, cfg)
        pinch = float(np.min(hot-cold))
        print(f'{label}: Tmid={r["mid_c"]:.3f} °C, COP={r["cop"]:.4f}, cost={r["cost_index"]:.2f} cost units, COP/cost={r["cop_per_cost"]:.6g}, W={r["power_w"]/1000:.3f} kW, sampled HX pinch={pinch:.3f} K, energy residual={r["energy_residual_w"]:.3e} W')
        if pinch <= 0: print('WARNING: non-positive sampled HX temperature approach; result is not thermally feasible.')
    if show: plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    display = parser.add_mutually_exclusive_group()
    display.add_argument('--show', dest='show', action='store_true', help='Display all figures (default)')
    display.add_argument('--no-show', dest='show', action='store_false', help='Save figures without opening windows')
    parser.set_defaults(show=True)
    args = parser.parse_args()
    run(Config(), args.output, args.show)

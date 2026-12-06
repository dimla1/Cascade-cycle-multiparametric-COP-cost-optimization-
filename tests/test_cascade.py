import unittest
from dataclasses import replace
import numpy as np
from cascade import Config, solve, optimize, hx_profile, state_points, plot_ph


class CascadeTests(unittest.TestCase):
    def test_energy_balance(self):
        c = Config()
        for t in (-20, -10, 0):
            r = solve(t, c)
            self.assertAlmostEqual(r['energy_residual_w'], 0, places=6)
            self.assertAlmostEqual(r['cascade_w'], c.cooling_w+r['power_lt_w'], places=6)
            self.assertGreater(r['cop'], 0)
            for st in (r['lt'], r['ht']):
                self.assertEqual(st.h[2], st.h[3])
                self.assertGreater(st.p_cond_pa, st.p_evap_pa)
                self.assertAlmostEqual(st.s[0], st.s[1], places=3)

    def test_optimization(self):
        c = Config()
        for metric in ('cop', 'cop_per_cost'):
            r = optimize(c, metric)
            self.assertTrue(c.bounds_c[0] <= r['mid_c'] <= c.bounds_c[1])
            grid = max(solve(t, c)[metric] for t in np.linspace(*c.bounds_c, 31))
            self.assertGreaterEqual(r[metric]+1e-8, grid)

    def test_efficiency(self):
        self.assertLess(solve(-10, replace(Config(), eta_lt=.75, eta_ht=.75))['cop'], solve(-10)['cop'])

    def test_state_points(self):
        r = solve(-10)
        rows = state_points(r)
        self.assertEqual([x['state'] for x in rows], list(range(1, 9)))
        for i in (0, 4):
            self.assertAlmostEqual(rows[i+2]['h_kJ_kg'], rows[i+3]['h_kJ_kg'])
            self.assertGreater(rows[i+1]['p_bar_abs'], rows[i]['p_bar_abs'])
            self.assertTrue(all(x['rho_kg_m3'] > 0 for x in rows[i:i+4]))

    def test_ph_plot(self):
        import matplotlib.pyplot as plt
        fig = plot_ph(solve(-10))
        self.assertEqual(len(fig.axes), 2)
        self.assertTrue(all(ax.get_yscale() == 'log' for ax in fig.axes))
        plt.close(fig)

    def test_hx_profile(self):
        c = Config()
        r = optimize(c)
        q, hot, cold = hx_profile(r, c)
        self.assertAlmostEqual(q[-1]*1000, r['cascade_w'], places=6)
        self.assertGreater(np.min(hot-cold), 0)


if __name__ == '__main__':
    unittest.main()

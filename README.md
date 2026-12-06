# Cascade Refrigeration Cycle Optimization

A Python engineering study of a two-loop vapor-compression cascade refrigeration system (R23/R134a), using CoolProp for thermophysical properties and SciPy for scalar optimization.

## Objectives

- Maximize cooling COP by varying the intermediate temperature.
- Maximize an illustrative COP-to-cost ratio using the original coursework correlation.
- Compare fixed-design and reoptimized COP as evaporating temperature varies.
- Examine energy conservation, compressor power split and counterflow cascade heat exchanger temperature approach.

## Baseline conditions

| Parameter | Value |
|---|---:|
| Cooling load | 5 kW |
| LT evaporating temperature | -40 °C |
| HT condensing temperature | 35 °C |
| LT / HT refrigerants | R23 / R134a |
| Superheat / subcooling per stage | 5 K / 5 K |
| Saturation temperature gap across cascade HX | 10 K |
| Compressor isentropic efficiency | 1.0 (both stages) |
| Intermediate temperature search interval | -20 to 0 °C |

Intermediate temperature is the midpoint between LT condensing and HT evaporating temperatures. The original source adds and subtracts 5 K; hence the saturation gap is 10 K, not 5 K. This saturation gap is not necessarily the actual minimum local temperature approach (pinch).

## Thermodynamic model

Steady state; no pressure drops or external heat loss; isenthalpic expansion; prescribed superheat and subcooling. Compressor efficiency is configurable. All LT superheat is counted in the useful cooling duty and all HT superheat is supplied by the cascade HX.

For each stage, numbered suction (1), discharge (2), liquid outlet (3), valve outlet (4):

- Specific cooling duty: `q_e = h1 - h4`
- Specific compressor work: `w = h2 - h1`
- Condenser duty: `q_c = h2 - h3`
- Cascade balance: `m_HT * q_e_HT = m_LT * q_c_LT`
- System COP: `Q_LT / (W_LT + W_HT)`
- Overall energy balance: `Q_reject = Q_LT + W_LT + W_HT`

The cost proxy preserves the source expression: `C = 2500 * W_total[kW] + 150 * Q_cascade[kW]^1.2`. Coefficients are assumed, not market-calibrated. Currency is unspecified; no claim about equipment prices or life-cycle cost is made. COP/cost is a heuristic objective rather than a standard economic metric.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python cascade.py
python -m unittest discover -s tests -v
```

The script saves CSV files and eight figures under `results/`. Running `python cascade.py` displays all figures automatically and prints the state-point tables in the terminal. Use `python cascade.py --no-show` to save figures without opening windows. Modify `Config` to examine alternative operating conditions.

## Outputs

- Intermediate temperature sweep: COP, cost proxy, compressor power, mass flows and energy balance.
- Separate COP and COP/cost optima.
- Evaporation sensitivity with fixed and reoptimized intermediate temperature.
- Counterflow temperature profile at the maximum-COP optimum; sampled minimum temperature approach printed for both optima.

- `ph_diagram_max_cop.png` and `ph_diagram_max_cop_per_cost.png`: two-panel log(p)-h plots with refrigerant-specific saturation envelopes and numbered state points (LT 1–4, HT 5–8). Nonideal compression paths are schematic.
- `state_points_max_cop.csv` and `state_points_max_cop_per_cost.csv`: temperature, absolute pressure, specific enthalpy, specific entropy, density and vapor quality for all eight states. Quality is blank outside the two-phase region; the same tables appear in the terminal.

## Limitations and verification status

This is an academic thermodynamic model, not an equipment sizing tool. The original 35 °C condensing temperature is retained as a prescribed saturation temperature, not a feasible air-cooled condenser model at 35 °C ambient. Heat transfer area, compressor maps, motor efficiency, auxiliary loads, refrigerant selection constraints and operating costs are not modelled. R23/R134a are retained for the historical case study, not proposed as preferred refrigerants for new installations. The bounded optimizer assumes a suitable objective over the selected interval; the default case tests compare it with a coarse grid. The HX temperature profile is a sampled diagnostic, not an enforced positive-pinch constraint during optimization. The default configuration is the intended runnable case; arbitrary configurations may fail if property states are infeasible.

The Python source has been syntax checked. Numerical runs and unit tests must be executed in an environment with CoolProp installed; they have not been verified in the preparation environment. Generated figures and numerical results should be reviewed before publishing. No license has been assigned; the repository owner should select one before public distribution if desired.

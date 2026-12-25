# 🗂 Dataset

4,000 simulated operating states of the 33-bus, 12.66 kV feeder MATPOWER case33bw in 60 radial topologies. The dataset contains no field measurements.

## Sources

- **Network data:** [case33bw.m](https://github.com/MATPOWER/matpower/blob/master/data/case33bw.m) of MATPOWER. Original publication: Baran and Wu (1989), https://doi.org/10.1109/61.25627. MATPOWER: Zimmerman, Murillo-Sánchez and Thomas (2011), https://doi.org/10.1109/TPWRS.2010.2051168.
- **Operating states:** the load generator in [`notebooks/src/generator.py`](../notebooks/src/generator.py), seed 20260922. The same 33-bus states are part of the dataset of [acg-mac-grid-surrogate](https://github.com/Guldek1987/acg-mac-grid-surrogate), where they serve another task: estimation of voltage and losses. The required control level and the telemetry outages were added in this project.

## Files

| File | Rows | Content |
|---|---:|---|
| `raw/case33bw_bus.csv` | 33 | Nominal active and reactive load of each bus |
| `raw/case33bw_branch.csv` | 37 | 32 closed lines and 5 tie lines: resistance, reactance, status |
| `processed/topologies.csv` | 60 | Base network and 59 variants with the group: `train`, `tuning` or `test` |
| `processed/states.csv` | 4,000 | Topology, time, load scale, source voltage and telemetry quality of each state |
| `processed/telemetry.npz` | 4,000 × 33 | Displayed bus loads without an outage: `p_scada_kw`, `q_scada_kvar` |
| `processed/control_levels.npz` | 4,000 | Written by notebook 01: true bus loads `p_true`, `q_true`; minimum voltages `v_now`, `v_top`; required `level` |
| `processed/training_table.npz` | 6,438 | Written by notebook 02: attributes `x`, required level `y`, displayed loads `p`, `q`, `outage` (h) and `state` |

## Columns of `states.csv`

| Column | Unit | Meaning |
|---|---|---|
| `sample_id` | – | Number of the state |
| `topology_id` | – | Network topology, see `topologies.csv` |
| `hour`, `day`, `weekday` | – | Hour 0–23, day of the year 1–365, day of the week 0–6 (5 and 6 are the weekend) |
| `global_scale` | – | Load scale of the whole feeder, 0.72–1.30 |
| `slack_vm` | p.u. | Source voltage at the substation, 0.975–1.045 |
| `missing_rate` | – | Share of buses without a current reading |
| `mean_age` | min | Mean age of the readings |

## How a state is produced

1. The nominal load of every bus is multiplied by a daily, seasonal and weekend factor, by the scale of the feeder and by a log-normal bus factor (σ = 0.10).
2. The telemetry adds noise that grows with the age of the reading. Buses without a reading are filled with scaled nominal loads.
3. The AC power flow for the true loads gives the lowest bus voltage before regulation (`v_now`) and at the highest admissible OLTC position (`v_top`).
4. The required level is 0 if `v_now` ≥ 0.95 p.u., 1 if only `v_top` ≥ 0.95 p.u., and 2 otherwise. A state without a power-flow solution has the value 0 in `v_now` or `v_top`; at the present OLTC position there are 13 such states, all in the test group.
5. An outage of r hours replaces the displayed loads by those of hour h − r.

## Terms of use

The MATPOWER case files are not covered by the BSD licence of the MATPOWER code. Its authors ask users of the included data files to cite the 2011 MATPOWER paper; the case file itself refers to Baran and Wu (1989). Please cite both when using the network data.

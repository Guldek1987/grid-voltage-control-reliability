# 🖼 Figures

Figures 1–4 are the figures of the article. Figures S1–S10 are additional figures of the notebooks and are not printed in the article. The labels are in Russian, the language of the article. РПН is the on-load tap changer (OLTC), ЛРН the line voltage regulator (LVR), «о. е.» per unit, «ч» hours.

| Figure | Content | Notebook |
|---|---|:---:|
| `1_Structure_of_the_control_system` | Network, SCADA, calculation and choice of the control level; the dashed arrow is the channel that may be interrupted | 01 |
| `2_Data_preparation_training_and_testing` | Steps of the study for 33 training, 18 tuning and 9 test topologies | 02 |
| `3_Quality_of_level_selection_during_outages` | Macro-F1 of the chosen level by outage duration, test topologies | 06 |
| `4_Loss_of_admissible_states` | Admissible states lost relative to the required level, percentage points | 06 |
| `S1_Required_control_level_by_hour_and_voltage` | Levels by hour of day (a) and distribution of the minimum voltage (b) | 01 |
| `S2_Undervoltage_frequency_by_bus` | Share of training states in which a bus is below 0.95 p.u. before regulation | 01 |
| `S3_Error_of_held_loads` | Error of the displayed total load by outage duration | 02 |
| `S4_Risk_of_insufficient_regulation_by_hour` | Share of states with a level below the required one, by hour and outage duration | 02 |
| `S5_Dependence_of_the_required_level_on_attributes` | Ten attributes with the highest mutual information | 02 |
| `S6_Direction_of_level_errors` | Levels below and above the required one without an outage (a) and after 6 h (b) | 03 |
| `S7_Required_and_chosen_levels_at_6_h` | Confusion matrices of the AC power flow (a) and the graph network (b) | 04 |
| `S8_SHAP_contributions_of_attributes` | Mean absolute SHAP values of LightGBM by level | 04 |
| `S9_Voltage_violations_by_bus` | Violations without regulation, with the OLTC, and with the OLTC and regulators | 05 |
| `S10_Correct_levels_by_topology` | Share of correct levels in every test topology | 06 |

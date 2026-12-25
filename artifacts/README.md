# 📊 Result tables

The tables are written by the notebooks. Tables 1–3 correspond to the tables of the article, tables S give further results. Unless stated otherwise, values refer to the nine test topologies and are averaged over outages of 1, 2, 3, 4, 6 and 8 h. Methods: `LinDistFlow` linear calculation, `AC` AC power flow, `AC + profile` AC power flow with the daily profile, `LogReg` logistic regression, `RandomForest`, `LightGBM`, `MLP` multilayer perceptron, `GCN` graph convolutional network.

| File | Content | Notebook |
|---|---|:---:|
| `1_Composition_of_the_groups_and_required_control_level.csv` | Topologies, states, shares of levels 0, 1, 2 and median minimum voltage by group | 01 |
| `2_Final_evaluation_mean_over_outages_of_1-8_hours.csv` | R, macro-F1 with 95 % intervals, wrong levels and switching operations | 06 |
| `3_Planned_paired_comparisons.csv` | Differences of macro-F1 and R with 95 % intervals and Holm-corrected p-values | 06 |
| `S1_Dependence_of_the_required_level_on_attributes.csv` | Spearman correlation, distance correlation and mutual information, training data | 02 |
| `S2_Placement_of_line_regulators.csv` | Added line and admissible states for 0–3 regulators, training states with level 2 | 05 |
| `S3_Selected_configuration.csv` | Regulator lines and parameters of the models | 05 |
| `S4_Quality_of_level_selection_by_outage_duration.csv` | Macro-F1 for every outage duration | 06 |
| `S5_Loss_of_admissible_states_by_outage_duration.csv` | Admissible states lost relative to the required level, percentage points | 06 |
| `S6_Restorable_states_by_topology.csv` | R at the required level for every test topology | 06 |
| `S7_Computing_time.csv` | Training time and decision time per state, Apple M1 Pro processor | 06 |

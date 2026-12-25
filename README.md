<div align="center">

# ⚡ Grid Voltage Control Reliability

**How reliably can a distribution network choose its voltage-control action when telemetry is interrupted for up to 8 hours?**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Jupyter](https://img.shields.io/badge/Jupyter-6%20notebooks-F37626?logo=jupyter&logoColor=white)](notebooks/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Network](https://img.shields.io/badge/Network-MATPOWER%20case33bw-4B8BBE)](https://github.com/MATPOWER/matpower/blob/master/data/case33bw.m)
[![Test](https://img.shields.io/badge/Test-9%20unseen%20topologies-2E8B57)](#-results)

[Dataset](#-dataset) · [Control system](#-control-system) · [Methods](#-methods) · [Results](#-results) · [Notebooks](#-notebooks) · [Quick start](#-quick-start) · [Limitations](#-limitations)

</div>

---

## 📌 About the project

A control system keeps the voltage of a distribution feeder within limits with two devices: the on-load tap changer (OLTC) of the substation transformer and the line voltage regulators (LVR). When the telemetry channel fails, the system still displays the loads of an earlier hour and may choose a wrong action. A level that is too low leaves consumers with low voltage, and a level that is too high adds unnecessary switching. This project measures how the reliability of that choice changes during outages of 1–8 h. Eight known methods, three network calculations and five trained classifiers, are compared on network topologies that were not used in training. The chosen action is then applied to the true loads by AC power flow, which shows how many states actually return to the admissible range.

## 🗂 Dataset

The dataset describes **4,000 simulated operating states** of a 12.66 kV feeder with 33 buses in 60 radial topologies. It contains no field measurements. The data come from two sources.

| | Source | What is taken from it |
|:---:|---|---|
| 🔌 | **Network:** [MATPOWER case33bw](https://github.com/MATPOWER/matpower/blob/master/data/case33bw.m), originally published by [Baran and Wu (1989)](https://doi.org/10.1109/61.25627) and distributed with [MATPOWER (Zimmerman et al., 2011)](https://doi.org/10.1109/TPWRS.2010.2051168) | Nominal bus loads, line resistances and reactances, 32 closed lines and 5 tie lines. The values are unchanged |
| 🧮 | **Operating states:** the load generator in [`generator.py`](notebooks/src/generator.py) with a fixed seed. The same 33-bus states are used in the related repository [acg-mac-grid-surrogate](https://github.com/Guldek1987/acg-mac-grid-surrogate), which estimates voltage and losses | Hour, day, load scale, source voltage, noisy and incomplete telemetry |

**What one state contains**

| Group | Content | Range or share |
|---|---|---|
| 🕸 Topology | Base network or a variant with one tie line closed and one line opened | 60 topologies |
| 🕐 Time | Hour, day of the year, day of the week | 0–23 h, 1–365, 0–6 |
| 📈 Load | True and displayed active and reactive power of 33 buses | median total load 2.7–2.8 MW |
| 🔋 Source | Substation voltage | 0.975–1.045 p.u. |
| 📡 Telemetry | Share of buses without a reading and mean age of the readings | 9.6 % on average, below 1.5 min |
| 🎯 Target | Required control level $u$ calculated from the true loads | $u$ = 0, 1 or 2 |

**Groups.** Whole topologies are assigned to one group, so the test shows how the methods work on configurations they have never seen.

| Group | Topologies | States | u = 0 | u = 1 | u = 2 | Median minimum voltage (p.u.) |
|---|---:|---:|---:|---:|---:|---:|
| 🔵 Training | 33 | 2,146 | 28.9 % | 32.7 % | 38.4 % | 0.926 |
| 🟠 Tuning | 18 | 1,236 | 33.0 % | 41.2 % | 25.8 % | 0.934 |
| 🟢 Test | 9 | 618 | 20.2 % | 33.8 % | 46.0 % | 0.916 |

The files, columns, units and terms of use are described in [`dataset/README.md`](dataset/README.md).

## 🎛 Control system

```mermaid
flowchart LR
    subgraph NET["🔌 Network"]
        RTU["RTU and sensors"]
        SRC["Substation voltage,<br/>switch positions"]
    end
    subgraph SC["🖥 SCADA"]
        LOAD["Displayed P and Q<br/>of hour h − r"]
        STATE["Current source<br/>and topology"]
    end
    subgraph CALC["🧮 Calculation"]
        PF["Network calculation"]
        ML["Trained classifier"]
    end
    subgraph LEVEL["🎯 Control level"]
        U0["u = 0<br/>no action"]
        U1["u = 1<br/>OLTC"]
        U2["u = 2<br/>OLTC and LVR"]
    end
    RTU -. "outage of r hours" .-> LOAD
    SRC --> STATE
    LOAD --> PF & ML
    STATE --> PF & ML
    PF --> U0 & U1 & U2
    ML --> U0 & U1 & U2
    style U0 fill:#9CC5A1,color:#1B2A41
    style U1 fill:#F2C14E,color:#1B2A41
    style U2 fill:#D98C95,color:#1B2A41
```

One of the two calculation blocks chooses the level. The required level follows from the lowest bus voltage at the present OLTC position $s$ and at the highest admissible position $s^{+}$:

```math
u=\begin{cases}
0, & V_{\min}(s)\ge 0.95\\
1, & V_{\min}(s)<0.95\le V_{\min}(s^{+})\\
2, & V_{\min}(s^{+})<0.95
\end{cases}
```

One OLTC position changes the voltage by 0.0125 p.u. and one LVR position by 0.00625 p.u., with a boost of up to 10 %. The three regulators are placed on lines 9–10, 27–28 and 20–21, chosen on the training topologies.

## 🧪 Methods

```mermaid
flowchart LR
    A["4,000 states<br/>60 topologies"] --> B["Required level u<br/>from true loads"]
    B --> C["Outages<br/>r = 0–8 h"]
    C --> D["🔵 33 topologies<br/>training"]
    C --> E["🟠 18 topologies<br/>choice of parameters"]
    C --> F["🟢 9 topologies<br/>final test"]
    D --> G["Fitted methods"]
    E --> G
    G --> F
    F --> H["Macro-F1 of the level<br/>and admissible states R"]
    style D fill:#DCE8F2,color:#1B2A41
    style E fill:#F9E1D8,color:#1B2A41
    style F fill:#DDEBDC,color:#1B2A41
```

| Method | Input | Trained |
|---|---|:---:|
| **Linear calculation** (LinDistFlow) | Displayed loads, source voltage, line parameters | – |
| **AC power flow**, backward/forward sweep | Same | – |
| **AC power flow + daily profile** | Same, loads corrected for the outage | profile only |
| **Logistic regression** | 20 attributes of load, source, topology, time and telemetry | ✔ |
| **Random forest** ([Breiman, 2001](https://doi.org/10.1023/A:1010933404324)) | Same 20 attributes | ✔ |
| **LightGBM** (Ke et al., 2017) | Same 20 attributes | ✔ |
| **Multilayer perceptron** | Same 20 attributes | ✔ |
| **Graph convolutional network** ([Kipf and Welling, 2017](https://doi.org/10.48550/arXiv.1609.02907)) | 9 attributes of every bus and the network graph | ✔ |

The daily profile $g$ is a two-harmonic curve fitted to the training topologies. It moves the held load from hour $h-r$ to the present hour $h$:

```math
\hat P_i(h)=P_i(h-r)\,\frac{g(h)}{g(h-r)}
```

Every trained method has eight configurations, and the best one on the tuning topologies is kept. Logistic regression is fitted once and the other models with five seeds. Two quantities are reported: **macro-F1** of the chosen level, averaged over outages of 1, 2, 3, 4, 6 and 8 h, and **R**, the share of states in which all bus voltages are within 0.95–1.05 p.u. after the action.

## 📊 Results

> **Main finding.** A network calculation is almost exact with fresh data (macro-F1 0.992) and drops to 0.665 after 8 h without telemetry. A correction by the daily load profile keeps it at 0.951 or higher, above every trained model on average.

**Final evaluation on 9 unseen topologies (618 states), mean over outages of 1–8 h**

| Method | Macro-F1 [95 % CI] | R, % [95 % CI] | Level too low, % | Level too high, % | Operations per state |
|---|:---:|:---:|---:|---:|---:|
| No regulation | n/a | 20.2 [9.4, 31.0] | 79.8 | 0.0 | 0.0 |
| Linear calculation | 0.812 [0.759, 0.853] | 80.3 [72.7, 87.2] | 10.3 | 7.9 | 14.0 |
| AC power flow | 0.804 [0.751, 0.844] | 81.6 [73.7, 88.3] | 9.0 | 9.8 | 14.6 |
| 🥇 **AC power flow + daily profile** | **0.956 [0.939, 0.967]** | **88.1 [78.4, 96.6]** | **2.2** | 2.2 | 14.8 |
| Logistic regression | 0.876 [0.824, 0.914] | 83.2 [75.1, 90.4] | 7.1 | 4.9 | 14.4 |
| Random forest | 0.893 [0.846, 0.926] | 84.8 [76.5, 91.9] | 5.5 | 4.8 | 14.7 |
| LightGBM | 0.906 [0.873, 0.934] | 85.6 [77.0, 93.1] | 4.7 | 4.2 | 14.8 |
| Multilayer perceptron | 0.918 [0.890, 0.939] | 86.6 [77.5, 94.5] | 3.7 | 4.2 | 15.0 |
| 🥈 Graph convolutional network | 0.940 [0.922, 0.953] | 86.4 [77.2, 94.6] | 3.9 | **1.9** | 14.6 |
| Always level 2 | n/a | 90.3 [79.8, 100.0] | 0.0 | 54.0 | 23.7 |
| Required level (upper limit) | n/a | 90.3 [79.8, 100.0] | 0.0 | 0.0 | 14.9 |

Bold marks the best value among the eight methods; medals rank macro-F1. Intervals come from a bootstrap over topologies with 5,000 draws. Operations are OLTC and LVR positions.

<table>
<tr>
<td width="50%" valign="top" align="center">
<img src="figures/3_Quality_of_level_selection_during_outages.png" alt="Macro-F1 of the chosen level by outage duration"><br>
<em><b>Figure 3.</b> Macro-F1 of the chosen level by outage duration r (h). The AC power flow (red) loses quality with every hour. The version with the daily profile (dark) and the graph network (blue) stay nearly flat. Bands are 95 % intervals.</em>
</td>
<td width="50%" valign="top" align="center">
<img src="figures/4_Loss_of_admissible_states.png" alt="Loss of admissible states by method and outage duration"><br>
<em><b>Figure 4.</b> Admissible states lost relative to the required level, percentage points, by method and outage duration r (h). Darker cells mean a larger loss.</em>
</td>
</tr>
</table>

<details>
<summary><b>Key to the Russian labels in Figures 3 and 4</b></summary>

| Label | Meaning |
|---|---|
| Длительность перерыва телеметрии r, ч | Duration of the telemetry outage r, h |
| Линейный расчёт | Linear calculation |
| Сетевой расчёт | AC power flow |
| Расчёт + график | AC power flow + daily profile |
| Лог. регрессия | Logistic regression |
| Случайный лес | Random forest |
| Персептрон | Multilayer perceptron |
| Графовая сеть | Graph convolutional network |

The figures are those of the article, which is written in Russian. All other figures are explained in [`figures/README.md`](figures/README.md).

</details>

**Planned paired comparisons**

| Comparison | Δ macro-F1 [95 % CI] | Δ R, p.p. [95 % CI] | Better in | p (Holm) |
|---|:---:|:---:|:---:|:---:|
| Graph network − AC power flow | +0.136 [0.106, 0.175] | +4.8 [2.7, 7.2] | 8 of 9 topologies | 0.023 |
| Graph network − AC power flow + profile | −0.016 [−0.025, −0.010] | −1.7 [−2.8, −0.5] | 1 of 9 topologies | 0.023 |
| AC power flow + profile − AC power flow | +0.152 [0.120, 0.195] | +6.5 [4.1, 8.9] | 8 of 9 topologies | 0.023 |

**What the results mean for operation**

- 📡 **Fresh telemetry:** the AC power flow is sufficient and more accurate than the trained models.
- ⏱ **Interrupted telemetry:** the held loads should be corrected by the daily profile, and the operator should see the duration of the outage.
- 🕸 **No reliable daily profile:** a trained model is useful. The graph network and the perceptron give similar R.
- 🔧 **Equipment limit:** with three regulators no method can exceed R = 90.3 %. Topologies 5, 25 and 52 stay below 80 % even at the required level.

All numerical results are in [`artifacts/`](artifacts/README.md).

## 📓 Notebooks

The notebooks are saved with their outputs and can be read directly on GitHub.

| | Notebook | Content |
|:---:|---|---|
| 1 | [Dataset and required control level](notebooks/01_dataset_and_required_control_level.ipynb) | Control system, operating states, required level, voltage violations |
| 2 | [Telemetry outages and attributes](notebooks/02_telemetry_outages_and_attributes.ipynb) | Error of held loads, risk by hour, 20 attributes, training table |
| 3 | [Network rules and basic models](notebooks/03_network_rules_and_basic_models.ipynb) | Linear and AC calculation, daily profile, logistic regression, random forest |
| 4 | [Modern models and error structure](notebooks/04_modern_models_and_error_structure.ipynb) | LightGBM, perceptron, graph network, SHAP contributions |
| 5 | [Regulator placement and control loop](notebooks/05_regulator_placement_and_control_loop.ipynb) | Placement of three regulators, admissible states, selected configuration |
| 6 | [Final evaluation on unseen topologies](notebooks/06_final_evaluation_on_unseen_topologies.ipynb) | Test results, intervals, paired comparisons, computing time |

## 📁 Repository structure

```text
grid-voltage-control-reliability/
├── dataset/              network data, operating states, telemetry, derived tables
│   ├── raw/              MATPOWER case33bw: buses and lines
│   └── processed/        states, topologies, telemetry, control levels, training table
├── notebooks/            six executed notebooks
│   ├── config/           experiment settings and selected configuration
│   └── src/              network, load generator, control, models, figures
├── artifacts/            result tables (CSV)
├── figures/              4 figures of the article and 10 additional figures (S)
└── requirements.txt      package versions
```

## 🚀 Quick start

Python 3.11 is recommended. All data are included in the repository, and no further downloads are needed after the packages are installed.

```bash
git clone https://github.com/Guldek1987/grid-voltage-control-reliability.git
cd grid-voltage-control-reliability
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks
```

Run the notebooks from 01 to 06 in this order: notebooks 04–06 use the models fitted in notebooks 03 and 04, which are written to `artifacts/generated/` and are not stored in the repository. The full run takes about five minutes on an Apple M1 Pro processor; no graphics card is needed.

> [!NOTE]
> LightGBM needs an OpenMP library: `brew install libomp` on macOS, `apt install libgomp1` on Debian or Ubuntu. The figures use Times New Roman; if it is not installed, a similar serif font is taken automatically.

## ⚠ Limitations

- **Simulated data.** The generator uses a two-harmonic daily curve, and the corrected calculation fits a curve of the same form. Its advantage may be smaller on measured loads.
- **One feeder.** All 60 topologies are variants of one 33-bus network, and nine test topologies give wide intervals. Transfer to other networks is not claimed.
- **Outage model.** The outage affects the loads of all buses at once and its duration is known. Source voltage and switch positions remain available.
- **Physical scope.** Distributed generation, phase unbalance, regulator failures and dynamics are not considered.
- **Reliability measure.** R describes admissible voltage and does not replace SAIDI or SAIFI.
- **Test set.** The nine test topologies were examined once with complete telemetry (r = 0) before the protocol was fixed. The results for 1–8 h, which define the main metric, had not been seen.

## 📚 References

1. Baran, M. E., & Wu, F. F. (1989). Network reconfiguration in distribution systems for loss reduction and load balancing. *IEEE Transactions on Power Delivery*, 4(2), 1401–1407. https://doi.org/10.1109/61.25627
2. Zimmerman, R. D., Murillo-Sánchez, C. E., & Thomas, R. J. (2011). MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education. *IEEE Transactions on Power Systems*, 26(1), 12–19. https://doi.org/10.1109/TPWRS.2010.2051168
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
4. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
5. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR 2017*. https://doi.org/10.48550/arXiv.1609.02907
6. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30. https://doi.org/10.48550/arXiv.1705.07874
7. Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical Society: Series B*, 69(3), 369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x

When using the network data, please cite references 1 and 2.

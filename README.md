# Metal-centered metric magnitude for MOFs

Reproduction files for *Multiscale geometric learning of metal–organic frameworks using metal-centered metric magnitude*.

| Start here | Contents |
|---|---|
| [data/summary.csv](data/summary.csv) | Test scores, matched controls and sensitivity checks for the eight tasks |
| [code/](code/) | Magnitude, CIF processing, model fitting, scoring and tests |
| [data/](data/) | Feature matrices, periodic neighborhoods and eight task files |
| [examples/example.cif](examples/example.cif) | Small synthetic crystal with two equivalent Zn centers |

## Quick start

Clone this repository and run the following commands in the folder containing this README. Use Python 3.10 or newer. Install pymatgen only for CIF input and the CIF test.

```sh
python -m pip install numpy scipy pandas scikit-learn threadpoolctl
python code/rescore.py
python code/magnitude.py --ids CISXEJ_clean NEXXEV_clean --direct --check --out output/sites.npz
```

The first script checks the eight task summaries using the original predictions. Mean diffusion test R² is 0.814698. The second script computes two examples from Cartesian coordinates. It compares the Cholesky and direct solutions and checks the resulting features against the training matrix.

## Run an experiment

Choose individual commands as needed. Each output file or export directory must have a new name.

```sh
# Recompute all 62,288 site curves and verify all 5,595 local feature rows.
python code/magnitude.py --check --out output/all.npz

# Change the inverse length (default 0.25 per angstrom).
python code/magnitude.py --t 1 --out output/t1.npz

# Fit one 10,000-tree model and compare with its archived predictions.
python code/refit.py IN --split 23 --seed 13
python code/refit.py IN --split 23 --seed 13 --erph

# Export individual fits, paired comparisons, restrictions and scale results.
python code/rescore.py --export output/scores

# Use a new, ordered CIF or run the synthetic tests.
python -m pip install pymatgen
python code/magnitude.py --cif examples/example.cif --direct --out output/example.npz
python code/test_magnitude.py
```

### Magnitude

The CIF reader finds periodic neighbors within 10 Å of each metal and retains one representative per distinct labeled environment in each channel. The center appears once in every cloud. The channels use carbon, potential donors and all non-hydrogen atoms, in that order. The metal and channel definitions follow Khaemba et al. (arXiv:2610.17056v1).

The output contains total magnitude M and point count V at 50 closed-ball radii from 0.2 to 10 Å. The quartiles array has shape (MOFs, 3, 2, 50). Its two quantiles are 0.25 and 0.75 across sites, with linear interpolation. The magnitude array contains 300 float32 columns per MOF. The --direct option checks each distinct ball by solving the weighting equations. Use --check only for the archived structures at t = 0.25. New CIFs produce the 300 magnitude columns only.

### Data and results

- **features.npz** contains the shared row order (ids), CIF checksums, PLD, ERPH, local features, split and model seeds, and the seven additional nitrogen scales. Concatenate erph and local to obtain 7,290 training columns. The local block has three channels of 180 columns each, ordered as the two magnitude quartiles and the two mean Betti curves.
- **neighborhoods.npz** stores each distinct Cartesian triple once per MOF. The function archived() in code/magnitude.py restores ordered point clouds using unique_counts, point_index and offsets. The arrays counts, anchors, multiplicities, betti and alpha describe the representatives and their local Betti curves. Recompute M and V with the all.npz command above.
- **tasks/** contains one NPZ per property and gas. H denotes the Henry constant, U uptake, D self-diffusion at 1 bar and I self-diffusion at infinite dilution. The last letter is N for nitrogen or O for oxygen. Use features["ids"][task["rows"]] for the task identifiers. The train, validation and test arrays index the task's labels. Predictions follow split, model seed and held-out row. The nitrogen sweeps store seven extra scales along a leading axis. The primary predictions supply the 0.25 scale.
- **summary.csv** reports native-unit MAE and RMSE. Blank cells indicate unavailable comparisons. ERPH controls use matched splits for HN, HO, IN and IO. In the exported comparisons, differences are the main model minus the reference. For the four diffusion tasks, mean R² is 0.826088 on the intersection of screened sets and 0.799056 after separately excluding refcode prefixes present in training. Both checks rescore existing predictions. Pooled scale selection is exploratory because validation and test membership can overlap across different splits.

## Sources and environment

The [CoRE MOF 2019 ASR structures](https://doi.org/10.1021/acs.jced.9b00835) and [Orhan et al. simulations](https://doi.org/10.1021/acsami.1c18521) provide the structures and labels. The eight [screened task lists](https://github.com/ibarisorhan/MOF-O2N2/tree/db0569ff86ca50f610e3aa0a202f45cf0b6f5187/mofScripts) cover 5,595 distinct MOFs, of which 3,916 occur in all eight lists. The archive supplies representative coordinates and assembled training features. Original CIFs and fitted tree objects are excluded.

Tested with Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, scikit-learn 1.7.2, threadpoolctl 3.5.0 and pymatgen 2026.10.24. Floating-point results may vary across platforms.

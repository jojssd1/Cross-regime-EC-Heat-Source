# Cross-regime EC Heat Source

Ti–6Al–4V bare-plate single tracks: GPU finite-volume heat conduction, two-channel heat-source calibration and prediction across process conditions.

## Entry points

- [Stage 34 report](data-pure/stage34_master_report.md) and [processed targets](stage34_clean73_full_rerun_patch/final_clean_73_targets.csv): 47 training, 12 internal validation and 14 held-out tracks. Historical files under `pure-final` and `pure/data` are separate versions. Do not mix their targets or metrics with Stage 34.
- [Production solver](Solver_runner/Solver/warp_solver.py) and [material manifest](Solver_runner/Solver/data/production_materials.json). The 8000 K limit is a numerical guard. Geometry agreement does not establish temperature accuracy.
- [Calibration and prediction](stage34_clean73_full_rerun_patch/): start here for the clean-data workflow. `data-pure` contains calibration histories, cross-validation, held-out predictions, model snapshots, grid checks, temperature fields, UQ and 16 microscopy files. The images are a subset, not raw coverage of all 73 tracks.
- [Energy ledger](energy_budget_73_final/results/all73_rerun/) uses 59 calibrations and the supplied 14 locked inputs labeled M3. [Evaporation ablation](evap_ablation_5tracks/), [paired perturbations](ridge_followup_train47/), [702-grid scan](ridge_followup_stage2_full702/) and [Jacobian/SVD](local_jacobian_c_local/results/) include failed or out-of-range trials; filter by status. Ridge scans are archived results, not an automated sweep pipeline.

## Running

From the repository root, use Python 3.12 with an NVIDIA CUDA GPU, Warp 1.19.0 and the dependencies in requirements.txt. The original machine used an RTX 3090. Run experiments in a disposable checkout; some scripts write beside their own inputs.

```sh
python -B stage34_clean73_full_rerun_patch/run_all_stage34_clean73.py --help
python -B stage34_clean73_full_rerun_patch/run_all_stage34_clean73.py --out-dir runs/stage34
python -B local_jacobian_c_local/run_local_jacobian_20.py --report-only
```

The last command regenerates tables from logs without a thermal solve. For the optional slice and 3D UQ runners, use the supplied `inputs.zip` files beside each runner. Historical paths in provenance files are relative placeholders. Use the tracked Stage 34 entry point rather than legacy command examples. Only load trusted pickle files.

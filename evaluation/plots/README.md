# Plots

World / planner / experiment all live in ``time_aware_mcts/configs/<GRID_FILE>``.

- **planner**: normal MCTS knobs
- **experiment**: episodes, sweeps, and research toggles (ablation-style flags)

``plot_config.py`` only chooses that JSON, the figure folder, and which scripts to run.

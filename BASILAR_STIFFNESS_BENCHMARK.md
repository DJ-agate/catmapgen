# Basilar branch choice across catheter stiffness settings

Three axial insertion runs on the NVIDIA solver tested proximal bending multipliers of 0.05, 0.10, and 0.20 at fixed wall damping (0.05). Each run used the TopCoW Case 008 basilar inlet, the same start pose, the same 100 mm tapered rod and bending profile shape, 30 mm of base push at 5 mm/s, and 128 projection iterations. These multipliers are solver settings relative to the reference and do not represent calibrated material properties.

| Condition | Bend multiplier | First qualifying left PCA entry (mm of base push) | Peak 3D separation from baseline (mm) | Final 3D separation from baseline (mm) | Invalid frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flexible | 0.05 | 15.08333 | 0.733 | 0.630 | 0 |
| Baseline | 0.10 | 15.08333 | 0 | 0 | 0 |
| Stiff | 0.20 | 15.08333 | 0.734 | 0.610 | 0 |

All three runs finished in the left posterior cerebral artery (PCA). No right PCA entry window met the five-frame criterion. The wall-sign audit found no gap failure, and maximum segment-length errors ranged from 0.0283 to 0.0443 mm. Stiffness altered the full 3D trajectory in this case while branch choice and measured branch-entry push agreed.

This follow-up uses 128 projection iterations for all rows. The original [basilar sensitivity study](scripts/catheter/README_case8_sensitivity.md) used 64 for its primary grid and retested the flexible reference-damping setting separately at 128. The new runs isolate the stiffness setting with a common iteration count.

MSI job 9805407 saved all three trajectories, the input manifest, summary and wall-sign audit in the [results directory](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/stiffness-9805407/results). A matched digital-twin trajectory is pending. For a matched branch-choice study, the basilar case needs the same start, push, and branch labels on both platforms.

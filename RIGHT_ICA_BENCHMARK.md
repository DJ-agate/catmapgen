# Right ICA matched-trajectory benchmark

Ammar independently reran Mahmoud's native and downsampled right ICA reference cases on an NVIDIA A40 at MSI. The standalone Warp 1.11.0 runs used the same Case 8 anatomy, Tenzing 7 geometry, reference material settings and axial feed. The vessel mask sampling was the varied input.

## Reproduction results

| Metric | Result |
| --- | ---: |
| Valid matched samples | 721 |
| Base push | 30 mm |
| Native-mask final axial depth | 23.3031349 mm |
| Stride-2 final axial depth | 23.2708588 mm |
| Axial depth difference | 0.0322761 mm |
| Final 3D tip separation | 1.877271 mm |
| Peak 3D tip separation | 1.998365 mm at 28.9167 mm of base push |
| First sample above 0.1 mm separation | 15.625 mm of base push |

Both runs passed the study's geometric checks through the full commanded insertion. At each matching amount of base advancement, compute the Euclidean distance between the tip positions in the common anatomical RAS frame. The axial depth difference captures only the superior component of the endpoint difference.

The native and stride-2 jobs were 9784887 and 9801662. The right ICA model and sweep protocol are documented in [Mahmoud's ICA study](scripts/catheter/README_ica_study.md). The native trajectory export is in the [MSI run folder](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/native). The [matched samples and figure](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/coarse-9801662) are on MSI and require access to the run directory.

## Proposed matched IWM run

Use the native-resolution right ICA mask, the same catheter geometry and initial pose, and feed the base along +S at 10 mm/s for 30 mm, with centerline guidance off. The reference tip starts approximately 1 mm inferior to the inlet. The inlet position is (14.92153, 157.28791, −240.70001) mm in RAS. Match bending stiffness and wall-contact settings where possible and document model-specific differences.

Export a CSV with `command_mm,R_mm,A_mm,S_mm,valid`. Record each tip position in anatomical RAS millimeters, with base push measured from the common start. Pair valid trajectories by base push and report branch reached, full-path separation, and endpoint separation. A matched IWM trajectory is pending.

## Proposed branch-choice test

Run flexible, baseline and stiff conditions in both simulators at the same inlet and fork. Preserve the catheter geometry and scale the bending-stiffness profile. Use shared physical stiffness targets or a common bend calibration before assuming parameter equivalence. Predefine a branch-entry criterion, label a valid run that ends before the fork separately, and retain failed validation as a separate outcome. The current mask-resolution benchmark measures tip-path sensitivity on the NVIDIA side.

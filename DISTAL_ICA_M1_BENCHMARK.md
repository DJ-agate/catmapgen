# Distal right ICA to M1 stiffness benchmark

This test starts at a virtual inlet in the distal right ICA of TopBrain Case 008. The inlet lies approximately 11.83 mm upstream of the first M1 label along a clearance-weighted path used to select the starting pose. The path does not drive the simulation. The initial shaft is straight along the inlet tangent, with the tip 1 mm behind the plane. The downstream vessel mask was resampled on a 0.35 mm oblique grid, and the inlet-connected volume was used for contact.

## Shared starting setup

- Source mask is `Case_08/simplified_Right_ICA.nii.gz` from Ethan's positioning branch. Use the original labels to score the simulated tip. Right M1 is label 5.
- Inlet in RAS mm is `[0.841796875, 183.001953125, -187.45001220703125]`.
- Feed direction in RAS is `[0.8196403078, 0.2341829451, 0.5228270402]`.
- Starting tip in RAS mm is `[0.0221565672, 182.7677701799, -187.9728392473]`.
- All three runs use the same tapered 300 mm rod, friction setting 0.05, 30 mm of base feed at 10 mm/s, and 64 contact/length projection iterations. Wall contact remains enabled. No centerline guidance was applied inside the vessel.
- M1 entry is the first of five consecutive geometrically valid tip samples inside the M1 label.

## NVIDIA result

| Stiffness multiplier | Base push at M1 entry | Valid through | Peak 3D separation from baseline | Final 3D separation from baseline |
| --- | ---: | ---: | ---: | ---: |
| 0.5× | 11.91667 mm | 30.0 mm | 0.13313 mm | 0.01870 mm |
| 1× | 11.91667 mm | 30.0 mm | Reference | Reference |
| 2× | 11.91667 mm | 30.0 mm | 0.11310 mm | 0.09730 mm |

All three ended inside the M1 label and passed the study's geometric checks through the full push. The preceding 16-iteration runs also entered M1 at 11.91667 mm but passed the checks only through 12.5 mm of base push. The difference between these iteration counts warrants a further convergence check if smaller trajectory differences become important.

This benchmark tests M1 entry from the distal ICA starting pose. The earlier lower-inlet runs remain a separate result for advancement through the longer route. No IWM trajectory is included here.

[MSI job 9816000 outputs, pose JSON, and labeled trajectories](https://ondemand.msi.umn.edu/pun/sys/dashboard/files/fs//users/2/attaa002/catheter-ica-rerun/job-9784887-1GIsAf/distal64-9816000)

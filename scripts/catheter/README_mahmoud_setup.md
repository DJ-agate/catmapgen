# Mahmoud: catheter scene preparation

Scene: isaac_sim/scenes/topcow_anatomy_mahmoud.usd
Branch: mahmoud-edits

## Run

From the repository root:

    bash scripts/catheter/prepare_mahmoud_scene.sh

The wrapper uses the existing MSI container at ~/i4h-v071/isaac-lab_2.3.2.sif.
It does not need a GPU or launch Isaac Sim. It resets the copied scene's catheter
reference and starting pose. Run on mahmoud-edits; other branches are rejected.
The first pre-repair scene is backed up in .git/mahmoud-scene-before-repair.usd.

## Repair and scale

The old catheter reference resolved outside this clone into another user's directory.
The scene now references ../catheter/usd/tenzing7_distal_segment.usd explicitly at
/World/tenzing7_distal_segment. Transforms have an explicit translate/orient/scale order.
Only Mahmoud's scene receives authored overrides, including a cyan display color.

The mesh coordinates span 100 along the shaft and 1.5748 across it. These agree with
the generator and the JSON configuration in millimeters. The asset's 0.01
metersPerUnit metadata differs from those raw coordinates. The meter-based scene
therefore explicitly scales this reference by 0.001; shared asset metadata is unchanged.
The configured dimensions are a simplified proxy and include modeling assumptions.

## Starting pose and validation

The script identifies the inferior flat cap of the BA mesh and uses nearby surface
vertices to estimate an inward axis. The catheter's local +Z end is the distal tip.
The tip is placed 1 mm outside that cap, aligned toward the nearby vessel segment.
This is an inferred visual setup pose, not a validated insertion trajectory.

Checks verify the mesh dimensions, resolved catheter geometry, expected tip position,
unchanged anatomy vertices, and unchanged original scene/catheter asset file hashes.

## Remaining work

The BA mesh is capped, and this scene has no configured contact or catheter mechanics.
Opening the inlet, selecting an appropriate flexible mechanical representation, adding
collision/contact behavior, implementing actuation, and recording trials remain.
The existing PushGraph has animation-curve nodes that reset the pose at scene load.
It is retained but deactivated in this personal scene to preserve the initial pose.
It is not an established navigation controller. Confirm whether the team has mechanics or World Model code elsewhere
before implementing those parts again. No simulated navigation result is claimed.

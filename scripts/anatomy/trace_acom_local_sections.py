import nibabel as nib
import numpy as np
import trimesh
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.measure import marching_cubes

ROOT = Path.home() / "catmapgen"
DATA = Path.home() / "datasets/topcow/case008"

img = nib.load(str(DATA / "topcow_ct_008.nii.gz"))
data = np.asarray(img.dataobj)
mask = data == 10

coords = np.argwhere(mask)
lo = coords.min(axis=0)
hi = coords.max(axis=0) + 1

crop_lo = np.maximum(lo - 1, 0)
crop_hi = np.minimum(hi + 1, data.shape)

slices = tuple(
    slice(crop_lo[i], crop_hi[i]) for i in range(3)
)
volume = mask[slices].astype(np.uint8)

spacing = np.asarray(img.header.get_zooms()[:3])
inverse_affine = np.linalg.inv(img.affine)

meshes = {}

for method in ["lewiner", "lorensen"]:
    v, f, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_vertices = v / spacing + crop_lo
    world_vertices = nib.affines.apply_affine(
        img.affine, voxel_vertices
    )

    meshes[method] = trimesh.Trimesh(
        vertices=world_vertices,
        faces=f,
        process=True
    )

# Three planes around the shared ambiguous face
planes = [144.5, 145.0, 145.5]

normal = inverse_affine[0, :3]
normal /= np.linalg.norm(normal)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for row, method in enumerate(["lewiner", "lorensen"]):

    mesh = meshes[method]

    for col, plane_x in enumerate(planes):

        origin = nib.affines.apply_affine(
            img.affine, [plane_x, 0, 0]
        )

        section = mesh.section(
            plane_origin=origin,
            plane_normal=normal
        )

        ax = axes[row, col]

        print("\n" + "=" * 45)
        print(method.upper(), "| X =", plane_x)

        if section is None:
            print("No intersection")
            ax.set_title(f"{method} | X={plane_x}: no section")
            continue

        planar, transform = section.to_2D()

        local_count = 0

        for i, path in enumerate(planar.discrete):

            points_3d = trimesh.transform_points(
                np.column_stack([
                    path,
                    np.zeros(len(path))
                ]),
                transform
            )

            voxel_points = nib.affines.apply_affine(
                inverse_affine, points_3d
            )

            yz = voxel_points[:, 1:3]

            # Keep paths around the ambiguous Acom region
            if not (
                126.5 <= yz[:, 0].mean() <= 130.5
                and 71.5 <= yz[:, 1].mean() <= 75.5
            ):
                continue

            local_count += 1

            closed = np.allclose(yz[0], yz[-1])
            bounds = np.array([
                yz.min(axis=0),
                yz.max(axis=0)
            ])

            print(
                f"Path {i+1}: closed={closed}, "
                f"points={len(yz)}, "
                f"Y bounds={bounds[:,0]}, "
                f"Z bounds={bounds[:,1]}"
            )

            ax.plot(
                yz[:, 0], yz[:, 1],
                marker="o",
                markersize=3,
                linewidth=2,
                label=f"Path {i+1}"
            )

        print("Local paths:", local_count)

        ax.set_title(f"{method.capitalize()} | X={plane_x}")
        ax.set_xlim(126.5, 130.5)
        ax.set_ylim(71.5, 75.5)
        ax.set_aspect("equal")
        ax.set_xlabel("Y voxel")
        ax.set_ylabel("Z voxel")
        ax.grid(True, alpha=0.3)

        if local_count:
            ax.legend(fontsize=8)

fig.suptitle(
    "Acom local section evolution across X planes",
    fontsize=15
)

plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_local_section_evolution.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=220, bbox_inches="tight")
print("\nSaved:", out)

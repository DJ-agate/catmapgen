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

planes = np.round(np.arange(144.5, 145.51, 0.1), 2)

normal = inverse_affine[0, :3]
normal /= np.linalg.norm(normal)

results = {
    "lewiner": [],
    "lorensen": []
}

fig, axes = plt.subplots(2, len(planes), figsize=(22, 9))

for row, method in enumerate(["lewiner", "lorensen"]):

    mesh = meshes[method]

    print("\n" + "=" * 55)
    print(method.upper())
    print("=" * 55)

    for col, plane_x in enumerate(planes):

        origin = nib.affines.apply_affine(
            img.affine, [plane_x, 0, 0]
        )

        section = mesh.section(
            plane_origin=origin,
            plane_normal=normal
        )

        ax = axes[row, col]

        if section is None:
            results[method].append(0)
            ax.set_title(f"X={plane_x}\nNo section")
            ax.set_xlim(126.5, 130.5)
            ax.set_ylim(71.5, 75.5)
            ax.set_aspect("equal")
            continue

        planar, transform = section.to_2D()

        local_count = 0

        for path in planar.discrete:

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

            # Keep paths around the Acom disagreement region
            if not (
                126.5 <= yz[:, 0].mean() <= 130.5
                and 71.5 <= yz[:, 1].mean() <= 75.5
            ):
                continue

            local_count += 1

            closed = np.allclose(yz[0], yz[-1])

            ax.plot(
                yz[:, 0], yz[:, 1],
                linewidth=1.5,
                marker=".",
                markersize=3
            )

            print(
                f"X={plane_x:.1f} | "
                f"Path {local_count} | "
                f"closed={closed} | "
                f"Y={yz[:,0].min():.2f} to {yz[:,0].max():.2f} | "
                f"Z={yz[:,1].min():.2f} to {yz[:,1].max():.2f}"
            )

        results[method].append(local_count)

        ax.set_title(f"X={plane_x}\n{local_count} paths")
        ax.set_xlim(126.5, 130.5)
        ax.set_ylim(71.5, 75.5)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    axes[row, 0].set_ylabel(method.capitalize())

plt.suptitle("Acom fine cross-section sweep: X=144.5 to 145.5")
plt.tight_layout()

out = ROOT / "diagnostics/junctions/acom_fine_section_sweep.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(out, dpi=200, bbox_inches="tight")

print("\n" + "=" * 55)
print("SUMMARY")
print("=" * 55)

for i, x in enumerate(planes):
    print(
        f"X={x:.1f} | "
        f"Lewiner={results['lewiner'][i]} | "
        f"Lorensen={results['lorensen'][i]}"
    )

print("\nSaved:", out)

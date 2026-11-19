import nibabel as nib
import numpy as np

from pathlib import Path
from collections import defaultdict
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

BOUNDS = {
    "x": (143.5, 146.5),
    "y": (126.5, 130.5),
    "z": (71.5, 75.5)
}

def analyze_patch(vertices, faces):
    # Select triangles using the same centroid criterion
    triangles = vertices[faces]
    centroids = triangles.mean(axis=1)

    keep = (
        (centroids[:, 0] >= BOUNDS["x"][0]) &
        (centroids[:, 0] <= BOUNDS["x"][1]) &
        (centroids[:, 1] >= BOUNDS["y"][0]) &
        (centroids[:, 1] <= BOUNDS["y"][1]) &
        (centroids[:, 2] >= BOUNDS["z"][0]) &
        (centroids[:, 2] <= BOUNDS["z"][1])
    )

    selected = triangles[keep]

    if len(selected) == 0:
        print("No selected triangles")
        return

    # Deduplicate vertices by coordinate
    quantized = np.round(selected.reshape(-1, 3), 8)
    unique_vertices, inverse = np.unique(
        quantized, axis=0, return_inverse=True
    )

    local_faces = inverse.reshape(-1, 3)

    # Count how many triangles use each undirected edge
    edge_faces = defaultdict(list)

    for fi, face in enumerate(local_faces):
        for a, b in [
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0])
        ]:
            edge = tuple(sorted((int(a), int(b))))
            edge_faces[edge].append(fi)

    boundary_edges = [
        e for e, owners in edge_faces.items()
        if len(owners) == 1
    ]

    manifold_edges = [
        e for e, owners in edge_faces.items()
        if len(owners) == 2
    ]

    nonmanifold_edges = [
        e for e, owners in edge_faces.items()
        if len(owners) > 2
    ]

    # Connected triangle components via shared edges
    parent = list(range(len(local_faces)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for owners in edge_faces.values():
        for i in range(1, len(owners)):
            union(owners[0], owners[i])

    components = len({
        find(i) for i in range(len(local_faces))
    })

    V = len(unique_vertices)
    E = len(edge_faces)
    F = len(local_faces)
    chi = V - E + F

    # Check which boundary edges touch the selection-box limits
    boundary_on_box = 0

    for a, b in boundary_edges:
        midpoint = (
            unique_vertices[a] + unique_vertices[b]
        ) / 2

        on_box = any(
            abs(midpoint[i] - BOUNDS[axis][j]) < 1e-6
            for i, axis in enumerate(["x", "y", "z"])
            for j in [0, 1]
        )

        if on_box:
            boundary_on_box += 1

    print("Selected triangles:", F)
    print("Unique vertices:", V)
    print("Unique edges:", E)
    print("Boundary edges:", len(boundary_edges))
    print("Boundary edges touching crop box:", boundary_on_box)
    print("Other boundary edges:", len(boundary_edges) - boundary_on_box)
    print("Non-manifold edges:", len(nonmanifold_edges))
    print("Connected triangle components:", components)
    print("Euler characteristic V-E+F:", chi)

    print("\nEdge incidence:")
    print("  One triangle:", len(boundary_edges))
    print("  Two triangles:", len(manifold_edges))
    print("  More than two:", len(nonmanifold_edges))


for method in ["lewiner", "lorensen"]:

    print("\n" + "=" * 55)
    print("METHOD:", method.upper())
    print("=" * 55)

    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_vertices = vertices / spacing + crop_lo

    analyze_patch(voxel_vertices, faces)

print("\nLocal topology analysis completed.")
print("Original segmentation and production meshes untouched.")

import nibabel as nib
import numpy as np

from pathlib import Path
from collections import defaultdict, deque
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

def on_box_boundary(point, tol=1e-6):
    return any(
        abs(point[i] - BOUNDS[axis][j]) < tol
        for i, axis in enumerate(["x", "y", "z"])
        for j in [0, 1]
    )

def analyze(method):
    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.5,
        spacing=tuple(spacing),
        method=method,
        allow_degenerate=False
    )

    voxel_vertices = vertices / spacing + crop_lo

    triangles = voxel_vertices[faces]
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

    quantized = np.round(selected.reshape(-1, 3), 8)
    unique_vertices, inverse = np.unique(
        quantized, axis=0, return_inverse=True
    )
    local_faces = inverse.reshape(-1, 3)

    edge_owners = defaultdict(list)

    for fi, face in enumerate(local_faces):
        for a, b in [
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0])
        ]:
            edge = tuple(sorted((int(a), int(b))))
            edge_owners[edge].append(fi)

    boundary = [
        edge for edge, owners in edge_owners.items()
        if len(owners) == 1
    ]

    adjacency = defaultdict(set)

    for a, b in boundary:
        adjacency[a].add(b)
        adjacency[b].add(a)

    # Connected components in the boundary-edge graph
    unseen = set(adjacency)
    components = []

    while unseen:
        start = unseen.pop()
        component = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbour in adjacency[current]:
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    component.add(neighbour)
                    queue.append(neighbour)

        components.append(component)

    box_edges = []
    other_edges = []

    for a, b in boundary:
        midpoint = (
            unique_vertices[a] + unique_vertices[b]
        ) / 2

        if on_box_boundary(midpoint):
            box_edges.append((a, b))
        else:
            other_edges.append((a, b))

    print("\n" + "=" * 55)
    print("METHOD:", method.upper())
    print("=" * 55)

    print("Boundary edges:", len(boundary))
    print("Box boundary edges:", len(box_edges))
    print("Other boundary edges:", len(other_edges))
    print("Boundary graph components:", len(components))

    for i, component in enumerate(components, 1):
        degrees = {
            v: len(adjacency[v]) for v in component
        }

        degree_counts = {
            degree: sum(d == degree for d in degrees.values())
            for degree in sorted(set(degrees.values()))
        }

        component_edges = [
            (a, b) for a, b in boundary
            if a in component and b in component
        ]

        box_count = sum(
            edge in box_edges for edge in component_edges
        )

        other_count = len(component_edges) - box_count

        print(f"\nBoundary component {i}:")
        print("  Vertices:", len(component))
        print("  Edges:", len(component_edges))
        print("  Degree counts:", degree_counts)
        print("  Box edges:", box_count)
        print("  Other edges:", other_count)
        print(
            "  All degree 2:",
            all(d == 2 for d in degrees.values())
        )

        if any(d != 2 for d in degrees.values()):
            print("  Exceptional vertices:")
            for vertex, degree in degrees.items():
                if degree != 2:
                    print(
                        "   ",
                        unique_vertices[vertex],
                        "degree =", degree
                    )

    print("\nBoundary graph analysis completed.")


for method in ["lewiner", "lorensen"]:
    analyze(method)

print("\nOriginal segmentation and production meshes untouched.")

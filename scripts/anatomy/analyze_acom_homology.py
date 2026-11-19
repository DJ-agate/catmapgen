import nibabel as nib
import numpy as np
import trimesh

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


def insert_basis(basis, vector):
    """Insert a GF(2) vector into a highest-pivot XOR basis."""
    v = vector

    while v:
        pivot = v.bit_length() - 1

        if pivot in basis:
            v ^= basis[pivot]
        else:
            basis[pivot] = v
            return True

    return False


def reduce_vector(basis, vector):
    """Reduce a vector using an existing GF(2) basis."""
    v = vector

    while v:
        pivot = v.bit_length() - 1

        if pivot not in basis:
            break

        v ^= basis[pivot]

    return v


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

    # Build unique undirected edges.
    edge_set = set()

    for face in local_faces:
        for a, b in [
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0])
        ]:
            edge_set.add(tuple(sorted((int(a), int(b)))))

    edges = sorted(edge_set)
    edge_index = {edge: i for i, edge in enumerate(edges)}

    V = len(unique_vertices)
    E = len(edges)
    F = len(local_faces)

    # Boundary operator 1: edges -> vertices.
    # Each vertex row contains its incident edge columns.
    vertex_rows = [0] * V

    for ei, (a, b) in enumerate(edges):
        vertex_rows[a] |= 1 << ei
        vertex_rows[b] |= 1 << ei

    # Reduced row echelon form over GF(2).
    rows = vertex_rows[:]
    pivot_columns = []
    pivot_row_index = 0

    for col in range(E):
        found = None

        for r in range(pivot_row_index, len(rows)):
            if (rows[r] >> col) & 1:
                found = r
                break

        if found is None:
            continue

        rows[pivot_row_index], rows[found] = (
            rows[found], rows[pivot_row_index]
        )

        pivot = rows[pivot_row_index]

        for r in range(len(rows)):
            if r != pivot_row_index and ((rows[r] >> col) & 1):
                rows[r] ^= pivot

        pivot_columns.append(col)
        pivot_row_index += 1

        if pivot_row_index == len(rows):
            break

    # Build pivot-row mapping only after all row operations.
    pivot_rows = {
        col: rows[i]
        for i, col in enumerate(pivot_columns)
    }

    free_columns = [
        col for col in range(E)
        if col not in pivot_rows
    ]

    # Construct a basis for ker(1).
    cycle_basis = []

    for free_col in free_columns:
        cycle = 1 << free_col

        for pivot_col, row in pivot_rows.items():
            if (row & cycle).bit_count() % 2:
                cycle |= 1 << pivot_col

        cycle_basis.append(cycle)

        invalid_cycles = 0

    for cycle in cycle_basis:
        for vertex_row in vertex_rows:
            if (vertex_row & cycle).bit_count() % 2:
                invalid_cycles += 1
                break

    print("Invalid cycles in cycle basis:", invalid_cycles)

    # Boundary operator 2: each triangle -> its three edges.
    face_boundaries = []

    for face in local_faces:
        a, b, c = map(int, face)

        boundary = 0
        for edge in [
            tuple(sorted((a, b))),
            tuple(sorted((b, c))),
            tuple(sorted((c, a)))
        ]:
            boundary ^= 1 << edge_index[edge]

        face_boundaries.append(boundary)
        # Independent validation of boundary operators over GF(2).

    invalid_faces = 0

    for face in local_faces:
        vertex_boundary = np.zeros(V, dtype=np.uint8)

        a, b, c = map(int, face)

        for u, v in [(a, b), (b, c), (c, a)]:
            vertex_boundary[u] ^= 1
            vertex_boundary[v] ^= 1

        if np.any(vertex_boundary):
            invalid_faces += 1

    print("Faces violating boundary^2 = 0:", invalid_faces)

    matrix = np.zeros((F, E), dtype=np.uint8)

    for fi, boundary in enumerate(face_boundaries):
        for ei in range(E):
            matrix[fi, ei] = (boundary >> ei) & 1

    def gf2_rank(A):
        A = A.copy()
        rows, cols = A.shape
        pivot_row = 0

        for col in range(cols):
            candidates = np.flatnonzero(A[pivot_row:, col])

            if len(candidates) == 0:
                continue

            pivot = pivot_row + candidates[0]
            A[[pivot_row, pivot]] = A[[pivot, pivot_row]]

            for r in range(rows):
                if r != pivot_row and A[r, col]:
                    A[r] ^= A[pivot_row]

            pivot_row += 1

            if pivot_row == rows:
                break

        return pivot_row

    independent_rank = gf2_rank(matrix)

    print("Independent GF(2) boundary rank:", independent_rank)

    # Span of triangle boundaries.
    boundary_basis = {}

    for boundary in face_boundaries:
        insert_basis(boundary_basis, boundary)

    # Quotient ker(1) / im(2).
    homology_basis = boundary_basis.copy()
    representatives = []

    for cycle in cycle_basis:
        if insert_basis(homology_basis, cycle):
            representatives.append(cycle)

    print("\n" + "=" * 60)
    print("METHOD:", method.upper())
    print("=" * 60)

    print("Vertices V:", V)
    print("Edges E:", E)
    print("Faces F:", F)
    print("Euler characteristic:", V - E + F)
    print("Cycle-space dimension:", len(cycle_basis))
    print("Triangle-boundary rank:", len(boundary_basis))
    print("First homology rank (Betti number b1):",
          len(representatives))

    for i, cycle in enumerate(representatives, 1):
        selected_edges = [
            ei for ei in range(E)
            if (cycle >> ei) & 1
        ]

        print(f"\nNontrivial cycle representative {i}")
        print("Number of edges:", len(selected_edges))

        for ei in selected_edges:
            a, b = edges[ei]
            p1 = unique_vertices[a]
            p2 = unique_vertices[b]

            print(
                f"  {p1.tolist()} -> {p2.tolist()}"
            )

    # Export a separate visualization of Lewiner homology cycles.
    if method == "lewiner" and len(representatives) == 2:
        scene = trimesh.Scene()

        patch_mesh = trimesh.Trimesh(
            vertices=unique_vertices,
            faces=local_faces,
            process=False
        )
        patch_mesh.visual.face_colors = [150, 180, 220, 110]
        scene.add_geometry(patch_mesh, geom_name="Acom_Lewiner_Patch")

        cycle_colors = [
            [255, 50, 50, 255],
            [50, 230, 80, 255]
        ]

        for ci, cycle in enumerate(representatives):
            edge_ids = [
                ei for ei in range(E)
                if (cycle >> ei) & 1
            ]

            for ei in edge_ids:
                a, b = edges[ei]
                p1 = unique_vertices[a]
                p2 = unique_vertices[b]

                direction = p2 - p1
                length = np.linalg.norm(direction)

                if length == 0:
                    continue

                transform = trimesh.geometry.align_vectors(
                    [0, 0, 1], direction
                )
                transform[:3, 3] = (p1 + p2) / 2

                cylinder = trimesh.creation.cylinder(
                    radius=0.045,
                    height=length,
                    sections=12,
                    transform=transform
                )
                cylinder.visual.face_colors = cycle_colors[ci]

                scene.add_geometry(
                    cylinder,
                    geom_name=f"Cycle_{ci + 1}_Edge_{ei}"
                )

        output = ROOT / "diagnostics/junctions"
        output.mkdir(parents=True, exist_ok=True)

        output_file = output / "acom_lewiner_homology_cycles.glb"
        scene.export(str(output_file))

        print("\nHomology visualization exported:", output_file)

    return len(representatives)


for method in ["lewiner", "lorensen"]:
    analyze(method)

print("\nHomology analysis completed.")
print("No production meshes or segmentation files modified.")

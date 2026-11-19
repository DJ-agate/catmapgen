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


def connected_components(graph):
    unseen = set(graph)
    components = []

    while unseen:
        start = unseen.pop()
        component = {start}
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbour in graph[current]:
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    component.add(neighbour)
                    queue.append(neighbour)

        components.append(component)

    return components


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
            edge_owners[edge].append((fi, int(a), int(b)))

    boundary_edges = {
        e for e, owners in edge_owners.items()
        if len(owners) == 1
    }

    # Build each vertex's link graph.
    # A triangle (v,a,b) contributes link edge (a,b).
    vertex_links = defaultdict(list)

    for face in local_faces:
        for i in range(3):
            v = int(face[i])
            a = int(face[(i + 1) % 3])
            b = int(face[(i + 2) % 3])
            vertex_links[v].append((a, b))

    bad_links = []

    for v, link_edges in vertex_links.items():
        graph = defaultdict(set)

        for a, b in link_edges:
            graph[a].add(b)
            graph[b].add(a)

        components = connected_components(graph)
        degrees = [len(graph[n]) for n in graph]

        is_boundary_vertex = any(
            v in edge for edge in boundary_edges
        )

        if len(components) != 1:
            bad_links.append((v, "disconnected link"))
            continue

        if is_boundary_vertex:
            valid = (
                len([d for d in degrees if d == 1]) == 2
                and all(d in (1, 2) for d in degrees)
            )
        else:
            valid = all(d == 2 for d in degrees)

        if not valid:
            bad_links.append((v, "invalid link degrees"))

    # Test orientability by propagating face orientation.
    # Adjacent triangles must traverse their shared edge
    # in opposite directions after orientation assignment.
    adjacency = {i: [] for i in range(len(local_faces))}

    for edge, owners in edge_owners.items():
        if len(owners) > 2:
            continue

        if len(owners) == 2:
            f1, a1, b1 = owners[0]
            f2, a2, b2 = owners[1]

            same_direction = (a1 == a2 and b1 == b2)
            relation = -1 if same_direction else 1

            adjacency[f1].append((f2, relation))
            adjacency[f2].append((f1, relation))

    orientation = {}
    contradictions = 0

    for start in range(len(local_faces)):
        if start in orientation:
            continue

        orientation[start] = 1
        queue = deque([start])

        while queue:
            current = queue.popleft()

            for neighbour, relation in adjacency[current]:
                expected = orientation[current] * relation

                if neighbour not in orientation:
                    orientation[neighbour] = expected
                    queue.append(neighbour)
                elif orientation[neighbour] != expected:
                    contradictions += 1

    edge_counts = {
        n: sum(len(owners) == n for owners in edge_owners.values())
        for n in [1, 2, 3]
    }

    # Euler characteristic and boundary-loop topology.
    V = len(unique_vertices)
    E = len(edge_owners)
    F = len(local_faces)
    chi = V - E + F

    boundary_graph = defaultdict(set)
    for a, b in boundary_edges:
        boundary_graph[a].add(b)
        boundary_graph[b].add(a)

    boundary_components = connected_components(boundary_graph)
    boundary_is_one_loop = (
        len(boundary_components) == 1
        and all(len(neighbours) == 2
                for neighbours in boundary_graph.values())
    )

    genus = None
    if boundary_is_one_loop:
        genus_value = (1 - chi) / 2
        if genus_value >= 0 and genus_value.is_integer():
            genus = int(genus_value)

    print("\n" + "=" * 55)
    print("METHOD:", method.upper())
    print("=" * 55)

    print("Vertices:", len(unique_vertices))
    print("Faces:", len(local_faces))
    print("Boundary edges:", edge_counts[1])
    print("Two-face edges:", edge_counts[2])
    print("Non-manifold edges (>2):", edge_counts[3])
    print("Euler characteristic:", chi)
    print("Boundary components:", len(boundary_components))
    print("Boundary is one closed loop:", boundary_is_one_loop)
    print("Local patch genus:", genus)
    face_graph = {i: set() for i in range(len(local_faces))}
    for face_id, neighbours in adjacency.items():
        for neighbour, relation in neighbours:
            face_graph[face_id].add(neighbour)

    print("Connected components of face adjacency:",
          len(connected_components(face_graph)))
    print("Invalid vertex links:", len(bad_links))

    print("Orientability contradictions:", contradictions)
    print("Orientable under edge constraints:", contradictions == 0)

    if bad_links:
        print("\nFirst invalid vertex links:")
        for vertex, reason in bad_links[:10]:
            print(vertex, unique_vertices[vertex], reason)

    print("\nVertex manifold test:",
          len(bad_links) == 0)
    print("Edge manifold test:",
          edge_counts[3] == 0)


for method in ["lewiner", "lorensen"]:
    analyze(method)

print("\nPatch manifold analysis completed.")
print("No production meshes or segmentation files modified.")

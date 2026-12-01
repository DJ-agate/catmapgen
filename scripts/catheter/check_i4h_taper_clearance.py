"""Verify the taper adapter applies distinct wall clearances."""
import numpy as np
import warp as wp

from run_i4h_taper import project_tapered_wall

device = "cuda"
mesh = wp.Mesh(
    points=wp.array([[-.1, -.1, 0.], [.2, -.1, 0.], [0., .2, 0.]], dtype=wp.vec3, device=device),
    indices=wp.array([0, 1, 2], dtype=int, device=device),
)
positions = [[.01, 0., -.0002], [.01, 0., -.0002], [-.01, 0., -.0002], [.01, 0., -.0002]]
current = wp.array(positions, dtype=wp.vec3, device=device)
predicted = wp.array(positions, dtype=wp.vec3, device=device)
masses = wp.array([1., 1., 1., 0.], dtype=float, device=device)
radii = wp.array([.0004, .0008, .0008, .0008], dtype=float, device=device)
correction = wp.zeros(4, dtype=float, device=device)
wp.launch(project_tapered_wall, dim=4, inputs=[current, predicted, masses, radii, correction, mesh.id, .005],
          device=device)
actual = predicted.numpy()[:, 2] * 1000
np.testing.assert_allclose(actual, [-.4, -.8, -.2, -.2], rtol=0, atol=3e-5)
print("Clearance check passed; resulting z offsets (mm):", actual)

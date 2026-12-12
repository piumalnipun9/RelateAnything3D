"""Floor / wall detection on a synthetic room rendered to depth."""
import numpy as np

from ra3d.structure import CEILING, FLOOR, WALL0, Structure, VoxelPoints


def render_room(W=160, H=120, f=80.0):
    """Depth of a camera at (0, 0, 1.2) looking along +x (level) in a room: floor z=0, ceiling z=2.5, wall x=3."""
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)     # cam z -> world +x, cam y -> world -z
    c2w[:3, 3] = [0, 0, 1.2]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1) @ c2w[:3, :3].T
    t = np.full(u.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for tt in [(3.0 - 0) / rays[..., 0], (0 - 1.2) / rays[..., 2], (2.5 - 1.2) / rays[..., 2]]:
            t = np.where((tt > 0) & (tt < t), tt, t)
    depth = (t * (rays @ c2w[:3, :3][:, 2])).astype(np.float32)               # planar z-depth
    return depth, K, c2w


def test_floor_ceiling_wall():
    depth, K, c2w = render_room()
    st = Structure()
    regions = st.frame(depth, K, c2w)
    assert abs(st.floor_z - 0.0) < 0.02 and abs(st.ceil_z - 2.5) < 0.02
    assert FLOOR in regions and CEILING in regions and WALL0 in regions
    assert abs(np.median(st.points[WALL0][:, 0]) - 3.0) < 0.02
    assert [a for a, _ in st.planes] == [2]                       # one plane, normal -x (facing the camera)


def test_voxel_points_dedupe():
    vp = VoxelPoints(cell=0.1)
    vp.add(1, np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [0.5, 0.5, 0.5]]))
    vp.add(1, np.array([[0.03, 0.03, 0.03]]))
    assert len(vp[1]) == 2

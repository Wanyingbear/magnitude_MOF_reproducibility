"""Metal-centered metric magnitude. Coordinates and radii in angstroms, t in inverse angstroms."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

DATA = Path(__file__).resolve().parents[1] / "data"
RADII = np.arange(1, 51) / 5.0
CHANNELS = ("carbon", "donor", "non_hydrogen")
QUANTILES = (0.25, 0.75)


def curve(xyz, t=0.25, radii=RADII):
    """Return total magnitude M and cardinality V on closed balls about the origin.

    The metal is one row at (0,0,0). Input order is arbitrary. Factor only
    the largest requested ball. Equal-distance points enter as a group.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite Cartesian coordinates of shape (n,3).")
    if np.count_nonzero((xyz == 0).all(axis=1)) != 1:
        raise ValueError("Include exactly one metal center at the origin.")
    if not np.isfinite(t) or t <= 0:
        raise ValueError("t must be finite and positive.")
    if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("Supply a nonempty vector of finite nonnegative radii.")
    rho = np.linalg.norm(xyz, axis=1)
    order = np.argsort(rho, kind="stable")
    count = np.searchsorted(rho[order], radii, side="right")
    points = xyz[order[:count.max()]]
    z = cdist(points, points)
    z *= -t
    np.exp(z, out=z)
    # For each prefix, its Cholesky factor is the leading block of L.
    # Therefore M = 1^T Z^-1 1 = ||L^-1 1||^2 is a prefix sum.
    factor = cholesky(z.T, lower=True, overwrite_a=True, check_finite=False)
    y = solve_triangular(factor, np.ones(len(points)), lower=True, check_finite=False)
    return np.cumsum(y*y)[count-1], count


def direct_curve(xyz, t=0.25, radii=RADII):
    """Independent check by solving Zw=1 for each distinct closed ball."""
    rho = np.linalg.norm(xyz, axis=1)
    cache = {}
    result = []
    for r in radii:
        x = xyz[rho <= r]
        n = len(x)
        if n not in cache:
            z = np.exp(-t * cdist(x, x))
            cache[n] = np.linalg.solve(z, np.ones(n)).sum()
        result.append(cache[n])
    return np.array(result)


def compute(groups, t=0.25, verify=False):
    """Process one MOF. Each channel contains one array per distinct environment."""
    counts = np.array([len(g) for g in groups], dtype=int)
    if counts.shape != (3,) or counts.min() < 1:
        raise ValueError("Each MOF must have a representative in each of three channels.")
    curves, sizes, pooled = [], [], []
    for group in groups:
        start = len(curves)
        for x in group:
            m, v = curve(x, t)
            if verify:
                np.testing.assert_allclose(m, direct_curve(x, t), rtol=1e-11, atol=1e-12)
            curves.append(m)
            sizes.append(v)
        pooled.append(np.quantile(curves[start:], QUANTILES, axis=0, method="linear"))
    return counts, np.array(curves), np.array(sizes), np.array(pooled)


def archived(selected=None):
    """Expand exact coordinate references for one MOF at a time."""
    with np.load(DATA / "features.npz") as f:
        ids = f["ids"]
    if selected:
        selected = set(selected)
        missing = selected.difference(ids)
        if missing:
            raise ValueError(f"Unknown framework identifiers: {sorted(missing)}")
    with np.load(DATA / "neighborhoods.npz") as data:
        counts, offsets, anchors = data["counts"], data["offsets"], data["anchors"]
        xyz, point_index = data["xyz"], data["point_index"]
        unique = np.r_[0, data["unique_counts"].astype(np.int64).cumsum()]
    ends = np.r_[0, counts.ravel().astype(np.int64).cumsum()]
    for i, name in enumerate(ids):
        if selected and name not in selected:
            continue
        # Reusing a point across channels leaves the original order and multiplicity intact.
        points = xyz[unique[i]:unique[i+1]]
        groups = []
        for j in range(3*i, 3*i+3):
            groups.append([points[point_index[offsets[h]:offsets[h+1]]]
                           for h in range(ends[j], ends[j+1])])
        yield name, groups, anchors[ends[3*i]:ends[3*i+3]]


def from_cifs(paths):
    from cif_environments import representatives
    for path in paths:
        groups, anchors = representatives(path)
        yield path.stem, groups, anchors


def build(source, t, verify=False):
    names, counts, values, sizes, quartiles, sites = [], [], [], [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for name, groups, anchors in source:
            n, m, v, q = compute(groups, t, verify)
            names.append(name)
            counts.append(n)
            values.append(m)
            sizes.append(v)
            quartiles.append(q)
            sites.append(anchors)
            if len(names) % 500 == 0:
                print("MOFs processed:", len(names), flush=True)
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one MOF and use unique identifiers.")
    q = np.stack(quartiles)
    return dict(ids=np.array(names), counts=np.stack(counts), M=np.concatenate(values),
                V=np.concatenate(sizes).astype(np.int32), anchors=np.concatenate(sites),
                quartiles=q, magnitude=q.reshape(len(names), 300).astype(np.float32),
                channels=np.array(CHANNELS), radii=RADII, probabilities=QUANTILES, t=t)


def check_reference(result):
    """Verify all 540 local features against the matrix used for training."""
    if result["t"] != 0.25:
        raise ValueError("Reference features are available only for t=0.25.")
    with np.load(DATA / "features.npz") as f, np.load(DATA / "neighborhoods.npz") as env:
        lookup = {s: i for i, s in enumerate(f["ids"])}
        unknown = set(result["ids"]).difference(lookup)
        if unknown:
            raise ValueError(f"No reference for {sorted(unknown)}. Omit --check for new CIFs.")
        rows = np.array([lookup[name] for name in result["ids"]])
        counts = env["counts"]
        edges = np.r_[0, counts.sum(axis=1, dtype=np.int64).cumsum()]
        ix = np.concatenate([np.arange(edges[i], edges[i+1]) for i in rows])
        np.testing.assert_array_equal(result["counts"], counts[rows])
        np.testing.assert_array_equal(result["anchors"], env["anchors"][ix])
        np.testing.assert_array_equal(result["V"][:,-1], np.diff(env["offsets"])[ix])
        # The archived Betti curves are sampled on the full 10 angstrom clouds.
        n = result["counts"].ravel()
        starts = np.r_[0, n.cumsum()[:-1]]
        beta = np.add.reduceat(env["betti"][ix], starts, axis=0) / n[:,None,None]
        q = result["magnitude"].reshape(len(rows),3,100)
        local = np.concatenate((q, beta.reshape(len(rows),3,80)), axis=-1)
        np.testing.assert_array_equal(local.reshape(len(rows),540).astype("f"), f["local"][rows])
        print("Verified magnitude values:", q.size, "and Betti means:", beta.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif", type=Path, nargs="+", help="One or more ordered CIFs")
    parser.add_argument("--ids", nargs="+", help="Subset of archived MOF identifiers")
    parser.add_argument("--t", type=float, default=0.25, help="Positive inverse length")
    parser.add_argument("--direct", action="store_true", help="Also check against direct solves")
    parser.add_argument("--check", action="store_true", help="Verify the training features of known MOFs")
    parser.add_argument("--out", type=Path, required=True, help="New output NPZ file")
    args = parser.parse_args()
    if args.ids and args.cif:
        parser.error("Use either --ids or --cif")
    if args.out.suffix.lower() != ".npz" or args.out.exists():
        parser.error("--out must be a new .npz file")
    if args.check and args.t != 0.25:
        parser.error("--check requires t=0.25")
    source = from_cifs(args.cif) if args.cif else archived(args.ids)
    result = build(source, args.t, args.direct)
    if args.check:
        check_reference(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez_compressed(f, **result)
    print(args.out, "MOFs:", len(result["ids"]), "representatives:", len(result["M"]),
          "feature shape:", result["magnitude"].shape)


if __name__ == "__main__":
    main()

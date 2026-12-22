"""Periodic metal-centered neighborhoods for the magnitude descriptor.

Uses the project's element-labeled distance equivalence test and the
metal/channel convention of Khaemba et al. (arXiv:2610.17056v1).
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist, squareform

CUTOFF = 10.0
COORD_TOL = 1e-8
DIST_STEP = 1e-6
METALS = frozenset((
    "Li Na K Rb Cs Fr Be Mg Ca Sr Ba Ra Al Ga In Tl Sn Pb Bi "
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "Hf Ta W Re Os Ir Pt Au Hg Rf Db Sg Bh Hs Mt Ds Rg Cn "
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split())
DONORS = frozenset("N O S Se P F Cl Br I".split())


@dataclass
class Environment:
    # Index zero is the unique anchor. The other sites are partners, even if
    # they happen to be periodic copies of that same metal.
    symbols: tuple[str, ...]
    xyz: np.ndarray

    @property
    def key(self):
        """Necessary invariants only. A bucket match is NOT an equivalence test."""
        radii = np.rint(cdist(self.xyz[:1], self.xyz[1:])[0] / DIST_STEP).astype(np.int32)
        return self.symbols[0], tuple(sorted(zip(self.symbols[1:], radii.tolist())))


def clean_environment(elements, xyz):
    """Deduplicate spatial positions, retaining the anchor at index zero."""
    xyz = np.asarray(xyz, dtype=float)
    if not len(elements) or xyz.shape != (len(elements), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid environment coordinates")
    if not np.all(xyz[0] == 0):
        raise ValueError("First position must be the metal at the origin")
    duplicates = cKDTree(xyz).query_pairs(COORD_TOL)
    if not duplicates:
        return Environment(tuple(elements), xyz)
    omitted = set()
    for i, j in sorted(duplicates):
        if elements[i] != elements[j]:
            raise ValueError("Conflicting species at one coordinate")
        if i not in omitted:
            omitted.add(j)
    keep = [i for i in range(len(xyz)) if i not in omitted]
    return Environment(tuple(elements[i] for i in keep), xyz[keep])


def environments(structure, anchor):
    """Include the central site in every channel and retain distinct periodic images."""
    center = structure[anchor].coords
    keys = set()
    for neighbor in structure.get_sites_in_sphere(center, CUTOFF, include_index=True,
                                                    include_image=True):
        site = int(neighbor.index)
        image = tuple(int(round(v)) for v in neighbor.image)
        if structure[site].specie.symbol != "H":
            keys.add((site, image))
    keys.discard((anchor, (0, 0, 0)))
    ordered = [(anchor, (0, 0, 0)), *sorted(keys)]
    labels = [structure[i].specie.symbol for i, _ in ordered]
    shifts = np.array([image for _, image in ordered], dtype=float)
    xyz = np.array([structure[i].coords for i, _ in ordered]) + shifts @ structure.lattice.matrix
    xyz -= center
    # Use a strict closed ball even if the neighbor finder includes a tolerance.
    inside = np.linalg.norm(xyz, axis=1) <= CUTOFF
    for allowed in ({"C"}, DONORS, None):
        keep = [0] + [j for j in range(1,len(labels)) if inside[j] and
                      (allowed is None or labels[j] in allowed)]
        yield clean_environment([labels[j] for j in keep], xyz[keep])


@dataclass
class LabeledDistances:
    matrix: np.ndarray
    colors: tuple

    @classmethod
    def from_environment(cls, env):
        # 2 * 10 A / 1e-6 A is well within int32.
        d = squareform(np.rint(pdist(env.xyz) / DIST_STEP).astype(np.int32))
        rows = np.sort(d, axis=1)
        colors = tuple((i == 0, atom, int(d[0, i]), row.tobytes())
                       for i, (atom, row) in enumerate(zip(env.symbols, rows)))
        return cls(d, colors)


def equivalent(a: LabeledDistances, b: LabeledDistances):
    """Test the paper's canonical-code equality by an exact bijection search.

    Each point must have the same role, element, radial distance and row
    multiset as its partner. In tied classes test *all* pairwise distances
    under one common permutation, including distances between partners.
    """
    if a.colors == b.colors and np.array_equal(a.matrix, b.matrix):
        return True
    if Counter(a.colors) != Counter(b.colors):
        return False
    bins = defaultdict(list)
    for j, color in enumerate(b.colors):
        bins[color].append(j)
    targets = [bins[color] for color in a.colors]
    order = sorted(range(len(targets)), key=lambda i: len(targets[i]))
    permutation = np.empty(len(order), dtype=int)
    # The proposed ordering normally resolves even large crystals immediately.
    pools = {k: iter(v) for k, v in bins.items()}
    for i in order:
        permutation[i] = next(pools[a.colors[i]])
    if np.array_equal(a.matrix, b.matrix[np.ix_(permutation, permutation)]):
        return True
    # Iterative backtracking avoids a recursion-depth limit for dense cores.
    used = set()
    stack = [iter(targets[order[0]])]
    while stack:
        depth = len(stack) - 1
        i = order[depth]
        for j in stack[-1]:
            if j in used:
                continue
            if all(a.matrix[i, h] == b.matrix[j, permutation[h]] for h in order[:depth]):
                permutation[i] = j
                used.add(j)
                if depth + 1 == len(order):
                    return True
                stack.append(iter(targets[order[depth + 1]]))
                break
        else:
            stack.pop()
            if stack:
                used.remove(permutation[order[depth - 1]])
    return False


class Classes:
    """Representatives for just one MOF and one chemical channel."""
    def __init__(self):
        self.reps = []
        self.members = []
        self.buckets = defaultdict(list)
        self.matrices = {}

    def add(self, env, site):
        candidates = self.buckets[env.key]
        new_matrix = None
        if candidates:
            new_matrix = LabeledDistances.from_environment(env)
            for i in candidates:
                if i not in self.matrices:
                    self.matrices[i] = LabeledDistances.from_environment(self.reps[i])
                if equivalent(new_matrix, self.matrices[i]):
                    self.members[i].append(site)
                    return
        index = len(self.reps)
        if new_matrix is not None:
            self.matrices[index] = new_matrix
        candidates.append(index)
        self.reps.append(env)
        self.members.append([site])


def representatives(path):
    """Read the given cell, retaining the first metal site in each equivalence class."""
    structure = Structure.from_str(Path(path).read_bytes().decode("utf-8-sig"),
                                   fmt="cif", primitive=False)
    if not structure.is_ordered:
        raise ValueError(f"{path} contains partial occupancies. Supply an ordered CIF.")
    groups = [Classes() for _ in range(3)]
    for i, site in enumerate(structure):
        if site.specie.symbol in METALS:
            for group, env in zip(groups, environments(structure, i), strict=True):
                group.add(env, i)
    if not groups[0].reps:
        raise ValueError(f"No supported metal anchor in {path}.")
    sites = np.array([members[0] for g in groups for members in g.members])
    return [[rep.xyz for rep in g.reps] for g in groups], sites

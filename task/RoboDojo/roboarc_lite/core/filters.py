"""Switch released mask pairs without changing the topology of a running PhysX scene."""

from collections import defaultdict

import numpy as np
from pxr import UsdPhysics


def filter_welded_neighbors(author, explicit, blocked):
    """Preserve source weld/parent relations when the SDK has different rigid ownership."""
    m = author.m
    rigid = set(author.rigid)
    by_owner = defaultdict(list)
    for g in author.shapes:
        b = m.geom_bodyid[g]
        owner = int(author.owner[b])
        by_owner[owner].append(g)

    def exclude_between(left, right):
        masks = author.live_masks.ceiling
        for g in left:
            for h in right:
                permitted = masks[g, 0] & masks[h, 1] or masks[h, 0] & masks[g, 1]
                if permitted and tuple(sorted((g, h))) not in explicit:
                    blocked[g].update(author.collider_paths(h))

    if not author.filter_parent:
        return
    for b in rigid:
        parent = int(author.owner[m.body_parentid[b]])
        if not m.body_weldid[b] or not m.body_weldid[parent]:
            continue
        # A single directly connected pair already has SDK parent filtering,
        # except when it was enabled to admit particular explicit contacts.
        if m.body_jntnum[b] == 1 and tuple(sorted((b, parent))) not in author.explicit_owner_pairs:
            continue
        exclude_between(by_owner[b], by_owner[parent])


class LiveMaskFilters:
    def __init__(self, author):
        self.author = author
        m = author.m
        self.ceiling = np.column_stack((m.geom_contype, m.geom_conaffinity))
        mechanism = getattr(getattr(author.env, "source_world", None), "_mechanism", None)
        if hasattr(mechanism, "gate_bits"):
            for name, geom in mechanism.gate.items():
                self.ceiling[geom, 1] |= mechanism.gate_bits[name]
            self.ceiling[mechanism.pivot_contacts] |= np.column_stack(mechanism.pivot_bits)
        if hasattr(mechanism, "bore_bits"):
            self.ceiling[mechanism.bore] |= np.column_stack(mechanism.bore_bits)
            self.ceiling[mechanism.stop] |= mechanism.stop_bits
        self.previous = self.ceiling.copy()
        self.ids = np.array(sorted(author.shapes), dtype=int)
        self.explicit = defaultdict(set)
        for a, b in zip(m.pair_geom1, m.pair_geom2):
            self.explicit[int(a)].add(int(b))
            self.explicit[int(b)].add(int(a))
        self.always_present = np.zeros(m.ngeom, dtype=bool)
        self.always_present[list(self.explicit)] = True
        self.additional_vetoes = defaultdict(set)
        self.initial_pair_targets = {}
        self.owners = author.owner[m.geom_bodyid]
        self.body_geoms = {b: self.ids[self.owners[self.ids] == b] for b in np.unique(self.owners[self.ids])}
        self.ceiling_signatures = {b: np.unique(self.ceiling[g], axis=0) for b, g in self.body_geoms.items()}
        self.dynamic_owners = {b for b in author.rigid if m.body_weldid[b] != 0}
        self.body_vetoes = {}

    def _body_filters(self, masks, present):
        # Assembly cutovers can suppress over a million shape pairs between a
        # handful of welded bodies. Filter the full body when all its live
        # shape combinations are forbidden; retain shape-level exceptions below.
        changed = np.any(masks != self.ceiling, axis=1)
        affected = np.unique(self.owners[self.ids[changed[self.ids]]])
        blocked = defaultdict(set)
        if not len(affected):
            return blocked
        explicit = {
            tuple(sorted((self.owners[a], self.owners[b]))) for a, peers in self.explicit.items() for b in peers
        }
        signatures = {body: np.unique(masks[geoms[present[geoms]]], axis=0) for body, geoms in self.body_geoms.items()}
        for a in affected:
            keys = signatures[a]
            if not len(keys) or a not in self.dynamic_owners:
                continue
            for b, other in signatures.items():
                if a == b or b not in self.dynamic_owners or not len(other) or tuple(sorted((a, b))) in explicit:
                    continue
                if np.any((keys[:, 0, None] & other[:, 1]) | (keys[:, 1, None] & other[:, 0])):
                    continue
                fixed_a, fixed_b = self.ceiling_signatures[a], self.ceiling_signatures[b]
                if np.any((fixed_a[:, 0, None] & fixed_b[:, 1]) | (fixed_a[:, 1, None] & fixed_b[:, 0])):
                    blocked[a].add(b)
                    blocked[b].add(a)
        return blocked

    def _allowed(self, g, masks):
        ct, ca = masks[g]
        geoms = self.ids
        allowed = ((ct & masks[geoms, 1]) | (ca & masks[geoms, 0])) != 0
        if g in self.explicit:
            allowed |= np.isin(geoms, tuple(self.explicit[g]))
        return allowed

    def _vetoes(self, g, masks, present, body_vetoes):
        if not present[g]:
            return np.zeros(len(self.ids), dtype=bool)
        ceiling = self._allowed(g, self.ceiling)
        allowed = self._allowed(g, masks)
        m = self.author.m
        different_body = m.body_weldid[m.geom_bodyid[self.ids]] != m.body_weldid[m.geom_bodyid[g]]
        vetoes = different_body & present[self.ids] & ceiling & ~allowed
        if unavailable := body_vetoes.get(self.owners[g]):
            vetoes &= ~np.isin(self.owners[self.ids], tuple(unavailable))
        return vetoes

    def _pair_targets(self, path, targets):
        prim = self.author.stage.GetPrimAtPath(path)
        rel = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
        if path not in self.initial_pair_targets:
            self.initial_pair_targets[path] = set(map(str, rel.GetTargets()))
        rel.SetTargets(sorted(self.initial_pair_targets[path] | targets))

    def update(self):
        a = self.author
        m = a.m
        masks = np.column_stack((m.geom_contype, m.geom_conaffinity))
        changed = self.ids[np.any(masks[self.ids] != self.previous[self.ids], axis=1)]
        if not changed.size:
            return
        # Reject additions before editing any body, collider or cached pair.
        # A mask made solely of released bits can only remove interactions.
        expanded = self.ids[np.any(masks[self.ids] & ~self.ceiling[self.ids], axis=1)]
        weld = m.body_weldid[m.geom_bodyid]
        for g in expanded:
            outside = self._allowed(g, masks) & ~self._allowed(g, self.ceiling)
            if np.any(outside & (weld[self.ids] != weld[g])):
                raise ValueError(f"Live geometry mask {g} added a pair outside the released collision envelope")
        was_present = np.any(self.previous != 0, axis=1) | self.always_present
        present = np.any(masks != 0, axis=1) | self.always_present
        body_vetoes = self._body_filters(masks, present)
        affected_bodies = {
            b
            for b in self.body_vetoes.keys() | body_vetoes.keys()
            if self.body_vetoes.get(b, set()) != body_vetoes.get(b, set())
        }
        affected_geoms = set(changed)
        for b in affected_bodies:
            self._pair_targets(a.paths[b], {a.paths[z] for z in body_vetoes.get(b, ()) if z > b})
            affected_geoms.update(self.body_geoms[b])
        relations = set()
        for g in affected_geoms:
            if present[g] != was_present[g]:
                for path in a.collider_paths(g):
                    collider = UsdPhysics.CollisionAPI(a.stage.GetPrimAtPath(path))
                    collider.CreateCollisionEnabledAttr(bool(present[g]))
            old = self._vetoes(g, self.previous, was_present, self.body_vetoes)
            new = self._vetoes(g, masks, present, body_vetoes)
            for j in np.flatnonzero(old != new):
                first, second = sorted((g, self.ids[j]))
                if new[j]:
                    self.additional_vetoes[first].add(second)
                else:
                    self.additional_vetoes[first].discard(second)
                relations.add(first)
        for g in relations:
            targets = {p for h in self.additional_vetoes[g] for p in a.collider_paths(h)}
            for path in a.collider_paths(g):
                self._pair_targets(path, targets)
        self.body_vetoes = body_vetoes
        self.previous = masks

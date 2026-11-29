"""Initial role contacts from the live PhysX scene, before the first integration step."""

import mujoco
from omni.physx import get_physx_scene_query_interface
from pxr import PhysicsSchemaTools, Sdf


def source_pair_filter(model, author):
    """Pair eligibility for original-shape queries, including explicit pairs and welded parents."""
    filter_parent = not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    excluded = set(map(int, model.exclude_signature))

    def eligible(g, h):
        if h in author.live_masks.explicit.get(g, ()):
            return True
        a, b = sorted(map(int, model.geom_bodyid[[g, h]]))
        wa, wb = model.body_weldid[[a, b]]
        if wa == wb or (a << 16 | b) in excluded:
            return False
        if filter_parent and wa and wb:
            if wa == model.body_weldid[model.body_parentid[wb]] or wb == model.body_weldid[model.body_parentid[wa]]:
                return False
        return bool((model.geom_contype[g] & model.geom_conaffinity[h]) |
                    (model.geom_contype[h] & model.geom_conaffinity[g]))
    return eligible


def sample_birth(env, collector):
    model, author = env.model, env.author
    query = get_physx_scene_query_interface()
    env.sync_render()
    collector.begin(0)
    summary = collector.summary
    summary.update(source="physx_initial_shape_overlap", expected_substeps=0, sampling_scope="initial_pose")
    role_pairs = set()
    observed = set()
    eligible = source_pair_filter(model, author)

    for path, g in author.shape_ids.items():
        if g not in collector.roles:
            continue

        def overlap(hit):
            h = author.shape_ids.get(hit.collision)
            if h == g:
                observed.add(g)
            elif h is not None:
                r, s = collector.role[[g, h]]
                if r != s and s != collector.other_code and eligible(g, h):
                    role_pairs.add(tuple(sorted((g, h))))
            return True

        query.overlap_shape(*PhysicsSchemaTools.encodeSdfPath(Sdf.Path(path)), overlap, False)
    # Each query also hits its own registered shape. Missing coverage stays visible to the predicate.
    summary["substeps_complete"] = observed.issuperset(collector.roles)
    parts = (None, "gripper", "arm")
    events = (dict(geom_a=g, geom_b=h, separation_m=None, force_n=None) for g, h in sorted(role_pairs))
    sensor = getattr(env.adapter, "role_contact_sensor", None)
    if sensor is not None:
        sensor.capture()
        events = sensor.contacts(events)
        summary["source"] = sensor.birth_source
    for event in events:
        g, h = event["geom_a"], event["geom_b"]
        distance = event["separation_m"]
        summary["events"].append(dict(
            geom_a=g, geom_b=h, role_a=collector.names[collector.role[g]], role_b=collector.names[collector.role[h]],
            robot_part_a=parts[collector.part[g]], robot_part_b=parts[collector.part[h]], touching=True,
            substep=-1, penetration_m=None if distance is None else -distance, force_n=None,
        ))

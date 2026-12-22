"""Compare two complete published scenes. Exclude only job identity and recorded wall time."""

import argparse
from pathlib import Path

from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v3.common import sha
from cspaps.hami_v4.spec import digest, raw, read, write


def canonical(data):
    data.pop("id")
    data["static"].pop("elapsed_s")
    # np.savez ZIP headers can depend on the run environment. Compare actual
    # masks, coordinates and charges in the scene instead of file containers.
    # A frozen list points to its source archive instead. It has no new
    # plan.npz. Keep its full provenance, including the source scene hash.
    if "fixed_from" not in data["static"]:
        data["static"].pop("payload_sha256")
    for branch in data["branches"].values():
        branch.pop("id")
        for d in branch["decisions"]:
            d.pop("elapsed", None)
    return data


def refinement(path, signature):
    """Verify both report files in the result tree that owns this run."""
    folder = path.parent.parent / "refinements" / path.name
    result = read(folder / "result.json")
    seal = result.pop("seal")
    if (
        result["id"] != path.name
        or result["scene_sha"] != signature
        or digest(result) != seal
        or sha(folder / "samples.csv") != result["samples_sha"]
    ):
        raise ValueError(f"{path.name} 复核签名或采样表不一致")
    keys = ("guard", "inventory", "origin_step", "steps", "records", "stats")
    return seal, {k: result[k] for k in keys}


def verify(paths, *, refinements=False):
    base, replay = (load_scene(p, p.name) for p in paths)
    shared = {
        "reference": paths[0].name,
        "replay": paths[1].name,
        "reference_sha": base.signature,
        "replay_sha": replay.signature,
        "scenario": base.data["scenario"]["id"],
        "plan": base.data["static"]["plan_id"],
        "note": base.data["notice"],
    }
    if refinements:
        lhs, rhs = [refinement(path, scene.signature) for path, scene in zip(paths, (base, replay), strict=True)]
        if lhs[1] != rhs[1]:
            raise AssertionError(["refinements/" + key for key in lhs[1] if lhs[1][key] != rhs[1][key]])
        shared["refinement"] = dict(
            reference_seal=lhs[0],
            replay_seal=rhs[0],
            records=len(lhs[1]["records"]),
            stats=lhs[1]["stats"],
            digest=digest(lhs[1]),
        )
    a, b = map(canonical, (base.data, replay.data))
    checks = {k: a[k] == b[k] for k in a}
    if not all(checks.values()) or set(a) != set(b):
        differences = [k for k, v in checks.items() if not v]
        for k, r in a["branches"].items():
            for n in r:
                other = b["branches"][k][n]
                if r[n] != other:
                    differences.append(f"{k}/{n}")
                    if n == "decisions":
                        for j, d in enumerate(r[n]):
                            if d != other[j]:
                                differences.extend(k for k in d if d[k] != other[j][k])
                                break
        raise AssertionError(differences)
    return dict(
        shared,
        mirrors=len(a["kks"]),
        controls=len(a["controls"]),
        compared=sorted(a),
        canonical_sha256=digest(a),
        tracks={
            k: dict(
                frames=len(v["frames"]),
                publications=len(v["decisions"]),
                commands=v["commands"],
                summary=v["summary"],
            )
            for k, v in a["branches"].items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--refinements", action="store_true", help="同时核对两套固定指令复核签名、逐样本记录和汇总")
    args = parser.parse_args()
    res = verify((args.reference, args.replay), refinements=args.refinements)
    if args.out:
        write(args.out, res)
    print(raw({k: v for k, v in res.items() if k not in ("compared", "tracks")}))


if __name__ == "__main__":
    main()

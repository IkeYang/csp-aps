"""Re-evaluate the same wide cloud with different authorization to defocus."""

from cspaps.hami_v3.common import csv_out
from cspaps.hami_v4.archive import new_id, run
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, case, write
from cspaps.hami_v4.verify import direct


def scope_study():
    limit()
    where = OUT / "scope" / new_id("SCOPE")
    where.mkdir(exist_ok=False, parents=True)
    print(where, flush=True)
    rows = []
    checks = []
    failures = {}
    for tail in (360, 900):
        for dispatch in ("E1", "near", "all"):
            ensure_capacity(where)
            label = f"scope-{dispatch}-{tail}"
            spec = dict(case("E-space"), dispatch=dispatch, tail=tail)
            key = new_id()
            try:
                meta = run(spec, name=label, identifier=key)
            except (TimeoutError, MemoryError, ValueError) as exc:
                failures[label] = dict(id=key, reason=str(exc))
                write(where / "failures.json", failures)
                continue
            for mode, s in meta["summary"].items():
                rows.append(
                    dict(
                        case=label,
                        id=meta["id"],
                        dispatch=dispatch,
                        tail=tail,
                        mode=mode,
                        **{
                            k: s[k]
                            for k in (
                                "min_left",
                                "peak_a",
                                "peak_b",
                                "temperature_s",
                                "optical_s",
                                "first",
                                "first_constraint",
                                "total_actions",
                                "min_online",
                                "truncated",
                                "energy",
                                "passed",
                                "reasons",
                            )
                        },
                    )
                )
            print(rows[-1], flush=True)
            csv_out(where / "results.csv", rows)
            write(where / "index.json", {r["case"]: r["id"] for r in rows})
            checks.extend(direct(OUT / "runs" / key, [0, 112, 180, 300, tail]))
            csv_out(where / "direct.csv", checks)
    if failures:
        raise RuntimeError(f"未能完成 {len(failures)} 个权限试验，详见 {where}")


if __name__ == "__main__":
    scope_study()

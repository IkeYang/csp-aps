"""Local concurrency ceilings for the solver, encoder and offline render workers."""

import os
import shutil
from pathlib import Path


def memory_budget():
    """Use the minimum of host, cgroup throttle and cgroup hard limit, in GiB."""
    total = available = None
    info = Path("/proc/meminfo")
    if info.exists():
        values = {
            a: int(b.split()[0]) / 2**20
            for a, b in (line.split(":", 1) for line in info.read_text().splitlines())
            if a in ("MemAvailable", "MemTotal")
        }
        total = values.get("MemTotal")
        available = values.get("MemAvailable")
    control = Path("/proc/self/cgroup")
    if control.exists():
        for row in control.read_text().splitlines():
            if not row.startswith("0::"):
                continue
            root = Path("/sys/fs/cgroup")
            folder = root / row[3:].lstrip("/")
            while folder == root or root in folder.parents:
                for name in ("memory.high", "memory.max"):
                    try:
                        maximum = int((folder / name).read_text()) / 2**30
                        used = int((folder / "memory.current").read_text()) / 2**30
                    except (OSError, ValueError):
                        continue
                    available = min(maximum - used, available if available is not None else maximum)
                    total = min(maximum, total if total is not None else maximum)
                folder = folder.parent
    return total, available


def available_gib():
    return memory_budget()[1]


def reserve_gib(total):
    return min(24.0, total * 0.25) if total is not None else 24.0


def ensure_capacity(root, gib=1.0):
    total, available = memory_budget()
    if available is not None:
        if available < reserve_gib(total) + gib:
            raise MemoryError("可用内存低于预留值，任务暂停，未分配大数组")
    # Preflight a fresh output directory before the first archive exists.
    # Inspect its containing filesystem without creating or moving user data.
    target = Path(root).resolve()
    while not target.exists() and target != target.parent:
        target = target.parent
    if shutil.disk_usage(target).free < gib * 2**30:
        raise OSError("输出目录空间不足")


def pools(cpus):
    """Partition a common affinity mask, retaining at least 40% for other apps on this host."""
    n = max(1, min(8, len(cpus) // 3))
    return cpus[:n], cpus[n : n + max(1, min(6, len(cpus) // 4))] or cpus[:1]


def load_slots():
    """Count one load slot per worker after keeping at least four logical CPUs free."""
    n = os.cpu_count() or 1
    try:
        return max(1, n - int(os.getloadavg()[0] + 0.999) - max(4, n // 4))
    except (OSError, AttributeError):
        return max(1, n // 3)


def render_capacity(video, total, available):
    """At most 8 GPU workers sharing at most 6 CPU slots, with 4 GiB RAM per worker."""
    requested = int(os.environ.get("HAMI_V4_RENDER_WORKERS", "8"))
    # When the machine cannot report its memory, do not fan out blindly.
    ram = 1 if available is None else int((available - reserve_gib(total)) // 4)
    if ram < 1:
        raise MemoryError("保留系统内存后不足 4 GiB，请稍后续渲")
    return min(8, max(1, requested), max(1, 3 * len(video) // 2), load_slots(), ram)


def limit(kind="compute", worker=0):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        # Every launched solver shares the same first third. Render workers
        # share a separate quarter. Other processes never lose their affinity.
        if "HAMI_V4_CPUS" not in os.environ:
            os.environ["HAMI_V4_CPUS"] = ",".join(map(str, cpus))
        else:
            cpus = [int(i) for i in os.environ["HAMI_V4_CPUS"].split(",")]
        solver, video = pools(cpus)
        chosen = solver if kind == "compute" else video
        if kind == "render":
            chosen = [video[worker % len(video)], video[(worker + 1) % len(video)]]
        os.sched_setaffinity(0, set(chosen))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    if kind != "compute":
        try:
            os.nice(8)
        except (AttributeError, OSError):
            pass


def workers():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(6, n, load_slots(), int(os.environ.get("HAMI_V4_WORKERS", "5"))))

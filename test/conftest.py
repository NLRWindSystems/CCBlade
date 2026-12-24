import os
import platform
import sys
from collections import Counter
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# `make` puts the extension next to the sources: test those if built for this Python.  Otherwise test the installed
# package, which the sources would hide when pytest runs from the root of the repository.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != ROOT]
if any((ROOT / "ccblade" / f"_core{s}").exists() for s in EXTENSION_SUFFIXES):
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def pytest_report_header():
    import ccblade
    return f"ccblade: {Path(ccblade.__file__).parent}"


def pytest_terminal_summary(terminalreporter):
    """On GitHub, show the outcome, skips and failures on the summary page of the run."""
    if "GITHUB_ACTIONS" not in os.environ:
        return
    stats = terminalreporter.stats
    counts = ", ".join(f"{len(stats[k])} {k}" for k in ("passed", "failed", "error", "skipped") if k in stats)
    why = Counter(r.longrepr[2] if isinstance(r.longrepr, tuple) else str(r.longrepr) for r in stats.get("skipped", []))
    lines = [f"Python {platform.python_version()}, {platform.system()} {platform.machine()}: {counts}"] + [f"{n} x {reason}" for reason, n in why.items()]
    terminalreporter.write_line("\n::notice title=Tests::" + "%0A".join(x.replace("\n", " ") for x in lines))
    for r in (stats.get("failed", []) + stats.get("error", []))[:8]:
        text = str(r.longrepr)[-1500:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        terminalreporter.write_line(f"::error title={r.nodeid.replace('::', ' ')}::{text}")

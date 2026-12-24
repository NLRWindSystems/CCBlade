"""The examples of the documentation run."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import ccblade

FOLDER = Path(__file__).resolve().parents[1] / "docs" / "examples"


@pytest.mark.parametrize("name", ["example", "gradients", "precurve", "propeller", "twist_design"])
def test_example(name, tmp_path):
    for module, users in (("matplotlib", ["example"]), ("openmdao", ["twist_design"])):
        if name in users:
            pytest.importorskip(module)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONPATH": str(Path(ccblade.__file__).resolve().parents[1])}
    run = subprocess.run([sys.executable, str(FOLDER / (name + ".py"))], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]

import os
import subprocess
import sys

from ember_sim.studio import threads


def test_jobs_do_not_inherit_the_limit(monkeypatch):
    monkeypatch.setattr(threads, "_ours", set())
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    threads.use_one_core()
    assert (os.environ["OMP_NUM_THREADS"], os.environ["OPENBLAS_NUM_THREADS"]) == ("1", "3")
    env = threads.environment_for_jobs()
    assert "OMP_NUM_THREADS" not in env and env["OPENBLAS_NUM_THREADS"] == "3" and env["PATH"] == os.environ["PATH"]


def test_the_limit_comes_before_the_libraries_that_read_it():
    program = "import sys; from ember_sim.studio.threads import use_one_core; use_one_core(); assert not {'numpy', 'torch'} & set(sys.modules)"
    env = {k: v for k, v in os.environ.items() if not k.endswith("NUM_THREADS")} | {"PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", program + "; import torch; assert torch.get_num_threads() == 1"], env=env, check=True, timeout=120)

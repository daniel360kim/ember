"""Jobs for the server tests: real processes, no physics.

Run as a script this stands in for ``python -m ember_sim.jobs``. The name of a run selects
what its job does.
"""

import os
import signal
import subprocess
import sys
import time

if text := os.environ.get("TOY_GREETING"):
    print(text, flush=True)
    if text == "stay out":
        raise SystemExit(3)

from ember_sim import jobs


def run_job(run):
    return globals()[run.info["name"]](run)


def succeed(run):
    print("hello from the job")
    for i in range(3):
        run.log(iteration=i, loss=1.0 / (i + 1))
    run.message("three iterations")
    run.progress(1.0, "finished")
    return {"apogee": 123.0}


def look_around(run):
    """What a job can tell about the process it runs in."""
    subprocess.run(["echo", "from a child"], check=True)
    print("to stderr", file=sys.stderr)
    return {"cwd": os.getcwd(), "input": sys.stdin.read(), "session": os.getsid(0) == os.getpid(), "env": dict(os.environ), "path": sys.path}


def fail(run):
    raise RuntimeError("the motor did not light")


def crash(run):
    print("last words")
    os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))


def wait(run):
    """Works until asked to stop."""
    while not run.should_stop():
        run.progress(0.5, "working")
        time.sleep(0.02)
    return {"finished": "cleanly"}


def ignore_stop(run):
    """Never looks at the stop request, and has a child process of its own."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    run.update(child=child.pid)
    child.wait()


def forever(run):
    run.progress(0.1, "not listening")
    while True:
        time.sleep(0.02)


def register():
    """Replace the real jobs in this process."""
    for kind, (schema, _) in jobs.JOBS.items():
        jobs.JOBS[kind] = schema, "toy_jobs:run_job"


if __name__ == "__main__":
    register()
    raise SystemExit(jobs.main())

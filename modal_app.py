"""Modal launcher. Every function has a hard timeout so a stuck job can't eat credits.

modal run modal_app.py::prep
modal run modal_app.py::smoke --arm e0
modal run --detach modal_app.py::launch --arms e0,e0_mp2s,...   (one H100 container per arm, in parallel)
"""
import subprocess, time
import modal

vol = modal.Volume.from_name("spinor-loop", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.9.1", "numpy", "pyarrow")
         .env({"HF_HOME": "/vol/hf"}))
for f in ("model.py", "mp2s.py", "train.py", "prep.py"):
    image = image.add_local_file(f, f"/code/{f}")
app = modal.App("spinor-loop", image=image)


def _run(cmd):
    p = subprocess.Popen(cmd, cwd="/code")
    while p.poll() is None:
        time.sleep(60)
        vol.commit()
    vol.commit()
    assert p.returncode == 0, p.returncode


@app.function(volumes={"/vol": vol}, cpu=4, memory=8192, timeout=3600)
def prep_remote():
    _run(["python", "-u", "/code/prep.py", "/vol/data"])


@app.function(volumes={"/vol": vol}, gpu="h100", cpu=4, memory=32768, timeout=1200)
def smoke_remote(arm, steps):
    _run(["python", "-u", "/code/train.py", "--arm", arm, "--out", f"/vol/smoke/{arm}", "--steps", str(steps), "--quick_eval"])


@app.function(volumes={"/vol": vol}, gpu="h100", cpu=4, memory=32768, timeout=int(3.0 * 3600))
def train_remote(arm):
    _run(["python", "-u", "/code/train.py", "--arm", arm, "--out", f"/vol/runs/{arm}"])


@app.local_entrypoint()
def prep():
    prep_remote.remote()


@app.local_entrypoint()
def smoke(arm: str = "e0", steps: int = 200):
    smoke_remote.remote(arm, steps)


@app.local_entrypoint()
def launch(arms: str):
    for a in arms.split(","):
        print(a, train_remote.spawn(a).object_id)

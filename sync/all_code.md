# SYNC TAG 20261229T125143.328698Z-0af5d3b85525
# Core code v1

<!-- BEGIN FILE {"path": "scripts/cache_sequences.py", "bytes": 719, "sha256": "0e960cff36d45d3d8739dcdceed746d1eeb12e4f07a05f34083f45b5aae2d40f"} -->
```python
"""Encode the same demonstration windows once for all Phase 2 methods."""

import argparse

from phyttt.latent_cache import DATASETS, prepare


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--task", choices=DATASETS, required=True)
    p.add_argument("--count", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if "/" in a.run_id or a.run_id in ("", ".", "..") or a.count < 1 or a.seed < 0 or a.workers < 0:
        p.error("invalid cache configuration")
    prepare(a.task, a.run_id, a.count, a.seed, a.workers)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/env.sh", "bytes": 1123, "sha256": "145f415b2bb1f37f4aeaccc0f99b3eba02dac3c84c751cbba953df0380b5a16f"} -->
```bash
#!/usr/bin/env bash
# Source this file from Bash. Keep the caller's shell options unchanged.
PROJECT_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
export PROJECT_ROOT
export STABLEWM_HOME="${STABLEWM_HOME:-$PROJECT_ROOT/storage}"
export HF_HOME="${HF_HOME:-$STABLEWM_HOME/hf_cache}"

if [[ ${1:-} == lewam ]]; then
    if [[ ! -x "$PROJECT_ROOT/envs/lewam/bin/python" ]]; then
        echo "Missing LeWAM environment under $PROJECT_ROOT/envs/lewam" >&2
        return 1
    fi
    export PATH="$PROJECT_ROOT/envs/lewam/bin:$PATH"
    export PYTHONPATH="$PROJECT_ROOT/src:$PROJECT_ROOT/reference/code/LeWAM:$PROJECT_ROOT/reference/code/LeWAM/third_party/dexmimicgen"
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    export XDG_CACHE_HOME="$PROJECT_ROOT/runs/.cache"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
    export PYGLFW_LIBRARY="$PROJECT_ROOT/envs/lewam/lib/python3.11/site-packages/glfw/x11/libglfw.so"
    export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$PROJECT_ROOT/scripts/nvidia_egl.json}"
fi

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/eval_phyttt.py", "bytes": 761, "sha256": "fc318a6cca823fb20619e997ed98015f6650459f4bb4b4ffeb4f897b1ed2c6f0"} -->
```python
"""Run one reactive method across matched hidden shifts after source scripts/env.sh lewam."""

import argparse

from phyttt.eval_phyttt import DATASETS, METHODS, SHIFTS, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DATASETS, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--shifts", default=",".join(SHIFTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    evaluate(args.task, args.method, args.run_id, args.shifts.split(","), args.seed, args.episodes)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/eval_shift_suite.sh", "bytes": 1688, "sha256": "3ebe37f0eb1d45ce2bd285c8bb9bc5fac7420a0a83fa72628475db8f38fd7088"} -->
```bash
#!/usr/bin/env bash
# Sequential reproduction. Run on one otherwise idle GPU for comparable timing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh lewam
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

seed=${SEED:-42}
run_id=$(date -u +%Y%m%dT%H%M%SZ)-frozen-shift
timing_id=$run_id-single
mkdir -p "runs/$run_id" "runs/$timing_id"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

function evaluate_condition {
    local name=$1 task=$2 mode=$3 shift_name=$4 episodes=$5
    shift 5
    local log="runs/$name/$task-$mode-$shift_name.log"
    echo "$log"
    timeout -k 15s 1760s python -u scripts/eval_shifted_lewam.py \
        --config-name "$task" --run-id "$name" "$@" seed="$seed" \
        eval.mode="$mode" eval.num_eval="$episodes" shift.type="$shift_name" > "$log" 2>&1
    grep 'probe=' "$log"
}

for task in pusht scene; do
    for mode in lewam_policy lewam_plan; do
        for kind in none R60 G0.5+OE; do
            evaluate_condition "$run_id" "$task" "$mode" "$kind" 50
            evaluate_condition "$timing_id" "$task" "$mode" "$kind" 1
        done
        evaluate_condition "$run_id" "$task" "$mode" R-60 50 --probe
    done
    for kind in WR±60 O0.3 mass3 mass5 friction0.2; do
        evaluate_condition "$run_id" "$task" lewam_policy "$kind" 50
    done
done
for kind in none R60 G0.5+OE mass3 mass5 friction0.2; do
    evaluate_condition "$run_id" toolhang lewam_policy "$kind" 25
done
evaluate_condition "$run_id" toolhang lewam_policy R-60 25 --probe
python scripts/report_shifted_lewam.py "$STABLEWM_HOME/eval/$run_id" --timing "$STABLEWM_HOME/eval/$timing_id"

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/eval_shifted_lewam.py", "bytes": 1203, "sha256": "aa469ea3ca0972085f14822cb3409996f0f8e5b0324ddbcf44af8d1fd1cdaa75"} -->
```python
"""Run after 'source scripts/env.sh lewam'. See README for full protocols."""

import argparse
from datetime import datetime, timezone

from phyttt.shift_eval import POLICIES, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", choices=POLICIES, required=True)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-shifts"))
    parser.add_argument("--probe", action="store_true", help="first block only, no success-rate estimate")
    parser.add_argument("overrides", nargs="*", help="shift.type=R60 or upstream Hydra overrides")
    args = parser.parse_args()
    if "/" in args.run_id or args.run_id in ("", ".", ".."):
        parser.error("run-id must be a single directory name")
    shifts = [s for s in args.overrides if s.startswith("shift.type=")]
    if len(shifts) > 1:
        parser.error("pass shift.type once, optionally with comma-separated names")
    kinds = shifts[0].split("=", 1)[1].split(",") if shifts else ["none"]
    evaluate(args.config_name, [s for s in args.overrides if s not in shifts], kinds, args.run_id, args.probe)


if __name__ == "__main__":
    main()

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/nvidia_egl.json", "bytes": 86, "sha256": "b007d23230b6289d28445a0047301101c21ba735b58ad8b2409504639b3fd535"} -->
```json
{
  "file_format_version": "1.0.0",
  "ICD": {"library_path": "libEGL_nvidia.so.0"}
}

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/report_phyttt.py", "bytes": 4349, "sha256": "ed489d541ebd6e0a742bcd56eab3afecbd4e52ed8b29c3c27e1bfecc7e720ada"} -->
```python
"""Print paired success rates from eval_phyttt.py without importing the simulator."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


METHODS = ("frozen", "dr", "linear", "mlp")
SHIFTS = ("none", "R60", "R±60", "WR±60", "O0.3", "G0.5+OE")


def task_rows(home: Path, run_id: str, task: str) -> list[str]:
    root = home / "eval" / run_id / task
    paired, draws, scores, adapters = {}, {}, {}, {}
    for path in sorted(root.glob("*/*/metrics.json")):
        d = json.loads(path.read_text())
        method, kind = d["method"], d["kind"]
        if method not in METHODS or kind not in SHIFTS or d["probe"] or d["task"] != task:
            raise ValueError(f"Unexpected evaluation at {path}")
        if method != "frozen" and adapters.setdefault(method, d["adapter_sha256"]) != d["adapter_sha256"]:
            raise ValueError(f"Mixed adapter checkpoints for {method} at {path}")
        if not paired:
            paired = d
        for field in ("episodes", "starts", "seed", "flow_seed", "reset_seeds", "checkpoint"):
            if d[field] != paired[field]:
                raise ValueError(f"Unpaired {field} at {path}")
        if not np.allclose(d["initial_state"], paired["initial_state"], atol=1e-6, rtol=1e-5):
            raise ValueError(f"Simulator starts differ at {path}")

        # Push-T has no worn servos. Both names denote the same intervention.
        if task == "pusht" and kind == "WR±60":
            kind = "R±60"
        n = len(d["episodes"])
        if len(d["success"]) != n or len(d["shift_draws"]) != (0 if kind == "none" else n):
            raise ValueError(f"Incomplete episodes at {path}")
        if draws.setdefault(kind, d["shift_draws"]) != d["shift_draws"]:
            raise ValueError(f"Different actuator draws at {path}")
        if scores.setdefault((kind, method), d["success"]) != d["success"]:
            raise ValueError(f"Conflicting duplicate evaluation at {path}")

    schedules = set()
    for method, adapter in adapters.items():
        manifest = home / "checkpoints" / run_id / task / f"{method}.json"
        training = json.loads(manifest.read_text())
        if not training["schedule_sha256"] or training["adapter_sha256"] != adapter:
            raise ValueError(f"Invalid training manifest at {manifest}")
        schedules.add(training["schedule_sha256"])
    if len(schedules) > 1:
        raise ValueError(f"{task} methods used different training schedules")

    rows = []
    for kind in SHIFTS:
        if kind not in draws:
            continue
        subsets = {kind: np.ones(len(paired["episodes"]), dtype=bool)}
        if kind in ("R±60", "WR±60"):
            subsets[f"{kind} (∣θ∣ > 45°)"] = np.array([abs(d["angle_deg"]) > 45 for d in draws[kind]])
        for name, mask in subsets.items():
            n = int(mask.sum())
            counts = {m: int(np.sum(np.asarray(v)[mask])) for (k, m), v in scores.items() if k == kind}
            cells = [task, str(paired["seed"]), name]
            for m in METHODS:
                if not n or m not in counts:
                    cells.append("—")
                    continue
                delta = ""
                if m != "dr" and "dr" in counts:
                    delta = f", {100 * (counts[m] - counts['dr']) / n:+.1f} pp"
                cells.append(f"{counts[m]}/{n} ({100 * counts[m] / n:.1f}%{delta})")
            rows.append("| " + " | ".join(cells) + " |")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", choices=("pusht", "scene"))
    args = parser.parse_args()
    if not args.run_id or args.run_id in (".", "..") or "/" in args.run_id:
        parser.error("Expected a single run directory name")
    tasks = [args.task] if args.task else ["pusht", "scene"]
    results = [row for t in tasks for row in task_rows(Path(os.environ["STABLEWM_HOME"]), args.run_id, t)]
    if not results:
        parser.error("No completed evaluations")
    print("括号内为成功率及相对同组 DR 的百分点差。大角度子集取自对应整组。\n")
    print("| 任务 | seed | 偏移 | Frozen | DR | TTT-Linear | TTT-MLP |")
    print("|---|---:|---|---:|---:|---:|---:|")
    print(*results, sep="\n")

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/report_shifted_lewam.py", "bytes": 464, "sha256": "b45dbf837629ba77b69d60fa419252206636eff67f20de4c6628bf630bd8ce9f"} -->
```python
"""Aggregate an evaluation directory, optionally including separate single-env timings."""

import argparse
from pathlib import Path

from phyttt.shift_report import write_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    write_report(args.root, args.timing)
    print(args.root / "summary.md")

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/run_phyttt.sh", "bytes": 1397, "sha256": "fcff310f734526569ccf8006baaf005eca3b520c9cc8eefe4b4ad10eca00aac5"} -->
```bash
#!/usr/bin/env bash
# One A100. Reproduce the matched seed-42 comparison sequentially.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env.sh lewam
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_id=$(date -u +%Y%m%dT%H%M%SZ)-phase2
log_dir="runs/$run_id"
mkdir "$log_dir"
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
echo "$run_id"

function run_lewam_stage {
    local log="$log_dir/$1.log"
    shift
    timeout -k 10s 1750s python -u "$@" --run-id "$run_id" 2>&1 | tee "$log"
}

for task in pusht scene; do
    run_lewam_stage "cache-$task" scripts/cache_sequences.py --task "$task" --seed 42 --count 8192
    shifts='none,R60,R±60,O0.3,G0.5+OE'
    if [[ $task == scene ]]; then
        shifts='none,R60,R±60,WR±60,O0.3,G0.5+OE'
    fi
    for method in frozen dr linear mlp; do
        if [[ $method != frozen ]]; then
            run_lewam_stage "train-$task-$method" scripts/train_phyttt.py --task "$task" --method "$method" \
                --steps 3072 --batch 128 --seed 42 --dim 128 --lr 0.001 --eta-max 1
        fi
        run_lewam_stage "eval-$task-$method" scripts/eval_phyttt.py --task "$task" --method "$method" \
            --seed 42 --episodes 50 --shifts "$shifts"
    done
done
python scripts/report_phyttt.py --run-id "$run_id" | tee "$STABLEWM_HOME/eval/$run_id/summary.md"

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "scripts/train_phyttt.py", "bytes": 556, "sha256": "7bcbd82a89c6399c9f9d33561ac2893ee2b1318e3e262fc82807a2d1951817e1"} -->
```python
"""Train one adapter on a cache produced by cache_sequences.py."""

import argparse
from dataclasses import MISSING, fields

from phyttt.train import TrainConfig, train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in fields(TrainConfig):
        options = {"required": True} if field.default is MISSING else {"default": field.default}
        parser.add_argument("--" + field.name.replace("_", "-"), type=field.type, **options)
    train(TrainConfig(**vars(parser.parse_args())))

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/contact.py", "bytes": 4165, "sha256": "58d2e2da91f344b72a93427b3f3accacf82602d984acfc57229457e0969607d1"} -->
```python
"""Tier B shifts for the Pymunk and MuJoCo simulators used by LeWAM."""

import warnings

import gymnasium as gym
import mujoco
import numpy as np


_FACTORS = {"mass3": 3, "mass5": 5, "friction0.2": 0.2, "friction0.3": 0.3, "damping3": 3}
CONTACT_SHIFTS = tuple(_FACTORS)


class ContactShift(gym.Wrapper):
    """Scale nominal parameters, even when a dataset restore replaces the simulator."""

    def __init__(self, env: gym.Env, task: str, kind: str):
        super().__init__(env)
        if task not in ("pusht", "scene", "toolhang") or kind not in CONTACT_SHIFTS:
            raise ValueError(f"Unknown contact shift: {task} {kind}")
        if task == "pusht" and kind == "damping3":
            raise ValueError("Push-T has no arm joints")
        self.task, self.kind = task, kind
        self.factor = _FACTORS[kind]
        self._physics = None

    def reset(self, **kwargs):
        # Reset routines may settle objects before replacing the model.
        if self._physics is not None:
            self._apply(1.0)
        initial = self.env.reset(**kwargs)
        self._apply(self.factor)
        return initial

    def step(self, action):
        # SWM calls unwrapped.set_state *after* reset. RoboMimic reloads XML
        # there, replacing both MjModel and MjData with nominal instances.
        if self.task == "toolhang" and self.unwrapped.env.env.sim.model._model is not self._physics:
            self._apply(self.factor)
        return self.env.step(action)

    def _apply(self, factor: float) -> None:
        base = self.unwrapped
        if self.task == "pusht":
            if self._physics is not base.space:
                self._physics = base.space
                self._pusht_nominal = (base.block.mass, base.block.moment, base.space.damping)
            mass, inertia, damping = self._pusht_nominal
            if self.kind.startswith("mass"):
                base.block.mass = mass * factor
                base.block.moment = inertia * factor
            else:
                # PushT-v1 uses zero shape friction and no explicit tabletop.
                # Pymunk damping is velocity *retention per second* (default
                # here 0). Scale the velocity lost per physics tick instead.
                retention = 1 - factor * (1 - damping ** base.dt)
                base.space.damping = retention ** (1 / base.dt)
            return

        if self.task == "scene":
            model, data = base._model, base._data
        else:
            sim = base.env.env.sim
            model, data = sim.model._model, sim.data._data
        if self._physics is not model:
            self._physics = model
            self._nominal = {}

        def scale(field, index):
            values = getattr(model, field)
            if field not in self._nominal:
                self._nominal[field] = values[index].copy()
            values[index] = self._nominal[field] * factor

        if self.kind.startswith("mass"):
            # The wrench's root is massless; mass lives on welded child bodies.
            names = ("object_0",) if self.task == "scene" else ("frame_root", "tool_root")
            bodies = np.isin(model.body_rootid, [model.body(n).id for n in names])
            scale("body_mass", bodies)
            scale("body_inertia", bodies)
            # mj_setConst resets qpos. Rebuild derived inertia on scratch data.
            mujoco.mj_setConst(model, mujoco.MjData(model))
        elif self.kind.startswith("friction"):
            # MuJoCo mixes by priority or maximum; scale both colliding sides,
            # including support surfaces and pads. Keep spin/roll unchanged.
            contacts = (model.geom_contype | model.geom_conaffinity) != 0
            scale("geom_friction", (contacts, 0))
        else:
            joints = (base._arm_joint_ids if self.task == "scene"
                      else base.env.env.robots[0]._ref_joint_indexes)
            scale("dof_damping", model.jnt_dofadr[joints])
            if not self._nominal["dof_damping"].any():
                warnings.warn(f"{self.task} has zero passive arm damping; damping3 is a null control")
        mujoco.mj_forward(model, data)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/eval_phyttt.py", "bytes": 7174, "sha256": "14c78bca02b0b259b4987c949971bdbbb529cd1605865e52f41fa95f4780e68d"} -->
```python
"""Paired reactive rollouts on the official Push-T and Scene goal-reaching protocol."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from lewam.eval.build import build_policy
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam
from omegaconf import OmegaConf

from phyttt.latent_cache import DATASETS, checkpoint_hash
from phyttt.shift_eval import ROOT, configure, provenance, register_env, state_vector
from phyttt.shift_wrappers import ActuatorShift, shift_factory

METHODS = ("frozen", "dr", "linear", "mlp")
SHIFTS = ("none", "R60", "R±60", "WR±60", "O0.3", "G0.5+OE")


class PairedWorld(swm.World):
    """Retain the EGL contexts, reset all physical and policy state per condition."""

    def reset(self, seed=None, options=None):
        super().reset(seed=self.seed if seed is None else seed, options=options)

    def replace_shift(self, task: str, kind: str, seed: int) -> None:
        wrap = shift_factory(task, kind, seed)
        for i, env in enumerate(self.envs.envs):
            if isinstance(env, ActuatorShift):
                env._restore()  # undo servo wear before resetting the nominal simulator
                env = env.env
            self.envs.envs[i] = wrap(env)

    def _run(self, *, max_steps, mode, on_step):
        # SWM has now restored the demonstration state and set the goal.
        self.initial_state = [state_vector(e.unwrapped, self.task) for e in self.envs.envs]
        self.draws = [dict(angle_deg=e.angle_deg, offset=e.offset.tolist())
                      for e in self.envs.envs if isinstance(e, ActuatorShift)]
        super()._run(max_steps=max_steps, mode=mode, on_step=on_step)


def _verify_pairs(root: Path, stats: dict) -> None:
    for path in root.glob("*/*/metrics.json"):
        other = json.loads(path.read_text())
        for field in ("episodes", "starts", "seed", "flow_seed", "reset_seeds", "checkpoint"):
            if stats[field] != other[field]:
                raise ValueError(f"Mismatched {field} vs {path}")
        if not np.allclose(stats["initial_state"], other["initial_state"], atol=1e-6, rtol=1e-5):
            raise ValueError(f"Simulator starts differ from {path}")
        if stats["kind"] == other["kind"] and stats["shift_draws"] != other["shift_draws"]:
            raise ValueError(f"Actuator draws differ from {path}")


def _policy(cfg, model, model_cfg, method):
    e = cfg.eval
    transforms = {key: img_transform(e.img_size) for key in ("pixels", "goal")}
    if method == "frozen":
        return build_policy(e, model, model_cfg, cfg.seed, transforms)

    from phyttt.policy import PhyTTTPolicy

    fs = model_cfg["fs"]
    return PhyTTTPolicy(model=model, cfg=model_cfg, frameskip=fs, action_dim=model_cfg["action_raw_dim"],
                        h0=e.goal_offset_steps / fs, transform=transforms, flow_seed=cfg.seed,
                        num_exec_actions=e.exec_actions)


@torch.no_grad()
def evaluate(task: str, method: str, run_id: str, shifts: list[str], seed: int, episodes: int) -> None:
    if task not in DATASETS or method not in METHODS or episodes < 1 or seed < 0:
        raise ValueError("Invalid evaluation task, method, episode count or seed")
    if not run_id or "/" in run_id or run_id in (".", ".."):
        raise ValueError("run_id must be a single directory name")
    if not shifts or not set(shifts) <= set(SHIFTS) or len(set(shifts)) != len(shifts):
        raise ValueError(f"Invalid or duplicate shifts: {shifts}")
    if not torch.cuda.is_available():
        raise RuntimeError("PhyTTT evaluation requires CUDA")
    root = Path(os.environ["STABLEWM_HOME"]) / "eval" / run_id / task
    for kind in shifts:
        path = root / method / kind / "metrics.json"
        if path.exists():
            raise FileExistsError(path)

    cfg = configure(task, [f"seed={seed}", f"eval.num_eval={episodes}"])
    e = cfg.eval
    cfg.world.max_episode_steps = 2 * e.eval_budget
    register_env(cfg.world.env_name)
    dataset = get_dataset(e.dataset_name, list(cfg.dataset.keys_to_cache), cfg.cache_dir)
    ids, starts, offsets = sample_eval_episodes(dataset, episodes, seed, e.goal_offset_steps)
    model, model_cfg = load_lewam(cfg.policy, which=cfg.seq_which)
    model = model.cuda().eval().requires_grad_(False)
    source = provenance()
    files = ["scripts/eval_phyttt.py", "src/phyttt/eval_phyttt.py", "src/phyttt/latent_cache.py"]
    adapter_hash = None
    if method != "frozen":
        from phyttt.model import adapter_path, check_holdout, load_adapter

        check_holdout(task, method, run_id, ids)
        adapter_hash = hashlib.sha256(adapter_path(task, method, run_id).read_bytes()).hexdigest()
        model = load_adapter(task, method, run_id, model, model_cfg).eval().requires_grad_(False)
        files += [f"src/phyttt/{name}.py" for name in ("model", "policy", "fast_weights")]
    source["sha256"].update({f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    common = dict(task=task, mode=e.mode, method=method, seed=seed, run_id=run_id, probe=False,
                  episodes=ids, starts=starts, offsets=offsets, source=source, checkpoint=checkpoint_hash(task),
                  adapter_sha256=adapter_hash, config=OmegaConf.to_container(cfg, resolve=True))

    world = PairedWorld(**cfg.world, image_shape=(224, 224),
                        extra_wrappers=[shift_factory(task, shifts[0], seed)])
    world.task, world.seed = task, seed
    try:
        for i, kind in enumerate(shifts):
            if i:
                world.replace_shift(task, kind, seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            policy = _policy(cfg, model, model_cfg, method)
            world.set_policy(policy)
            print(f"Starting {task} {method} {kind}", flush=True)
            start = time.perf_counter()
            result = world.evaluate(dataset=dataset, start_steps=starts, episodes_idx=ids,
                                    goal_offset=e.goal_offset_steps, eval_budget=e.eval_budget,
                                    callables=OmegaConf.to_container(e.callables, resolve=True), video=None)
            stats = dict(**common, kind=kind, wall_s=time.perf_counter() - start,
                         flow_seed=policy._flow_generator(policy.device).initial_seed(),
                         reset_seeds=world.envs.seeds.tolist(), initial_state=world.initial_state,
                         shift_draws=world.draws, success=result["episode_successes"].tolist())
            _verify_pairs(root, stats)
            path = root / method / kind / "metrics.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False)
            with path.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
            print(f"{kind} successes={sum(stats['success'])}/{episodes} in {stats['wall_s']:.1f}s", flush=True)
    finally:
        world.close()

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/fast_weights.py", "bytes": 5810, "sha256": "fd5bf91107558653aa064650ceb9363313360dfa5bc5e7d1e3170b476efd4a86"} -->
```python
"""Episode-local coupled fast weights for the frozen LeWAM velocity field."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

State = tuple[Tensor, ...]  # One [batch, dim, dim] tensor per fast matrix.


def _project(inputs: int, hidden: int, outputs: int, *, bias: bool = True) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden, bias=bias), nn.SiLU(),
                         nn.Linear(hidden, outputs, bias=bias))


def _mv(weight: Tensor, x: Tensor) -> Tensor:
    return torch.bmm(weight, x.unsqueeze(-1)).squeeze(-1)


class CoupledFastWeights(nn.Module):
    """Map causal dynamics errors to additive corrections of a full action chunk.

    State is explicit so separate rollouts cannot share updates. Reset each
    episode with initial_state and detach the tuple only at TBPTT boundaries.
    The static DR control spends the write/prior budget on a wider query MLP.
    """

    def __init__(
        self, z_dim: int, action_dim: int, kind: str = "linear", dim: int = 128,
        eta_max: float = 1.0, *, fs: int = 5, num_actions: int = 10,
    ):
        super().__init__()
        if kind not in {"linear", "mlp", "dr"}:
            raise ValueError(f"Unknown fast weight kind {kind!r}")
        if min(z_dim, action_dim, fs, num_actions) < 1 or dim < 2 or fs > num_actions:
            raise ValueError("Require positive dimensions, dim >= 2 and fs <= num_actions")
        if not 0 < eta_max < math.inf:
            raise ValueError("eta_max must be finite and positive")
        self.z_dim, self.action_dim, self.kind = z_dim, action_dim, kind
        self.dim, self.eta_max, self.fs, self.num_actions = dim, eta_max, fs, num_actions
        width, output = 5 * dim // 2, num_actions * action_dim
        self.prior = nn.ParameterList()
        if kind != "dr":
            self.key = _project(z_dim + fs * action_dim, width, dim)
            self.value = _project(z_dim, width, dim, bias=False)
            self.rate = _project(dim + z_dim, dim // 2, 1)
            nn.init.constant_(self.rate[-1].bias, -2.0)
            if kind == "mlp":
                self.prior.append(nn.init.xavier_uniform_(nn.Parameter(torch.empty(dim, dim))))
            self.prior.append(nn.Parameter(torch.randn(dim, dim) * (0.01 / math.sqrt(dim))))
        self.query = _project(z_dim + output + 1, 8 * dim if kind == "dr" else width, dim)
        self.readout = nn.Sequential(nn.Linear(dim, 2 * dim, bias=False), nn.LayerNorm(2 * dim),
                                     nn.SiLU(), nn.Linear(2 * dim, output, bias=False))
        nn.init.normal_(self.readout[-1].weight, std=1e-2)
        self.gate = nn.Parameter(torch.full((num_actions, action_dim), 0.05))

    def initial_state(self, batch: int) -> State:
        """Replicate the learned prior without aliasing slots or losing its gradient."""
        return tuple(w.expand(batch, -1, -1).clone() for w in self.prior)

    def _memory(self, state: State, x: Tensor) -> Tensor:
        if self.kind == "dr":
            return x
        if self.kind == "mlp":
            # Keep the residual feature on the scale of the unit-norm key.
            hidden = F.silu(F.layer_norm(_mv(state[0], x), (self.dim,)))
            x = (x + hidden / math.sqrt(self.dim)) / math.sqrt(2)
        return _mv(state[-1], x)

    def write(
        self, state: State, z_prev: Tensor, actions: Tensor, residual: Tensor, *, create_graph: bool,
    ) -> State:
        """Update each slot on its own half-squared error using issued z-scored actions."""
        if len(state) != len(self.prior):
            raise ValueError("State does not match the configured memory")
        if self.kind == "dr":
            return ()
        if actions.shape != (len(z_prev), self.fs, self.action_dim) or residual.shape != z_prev.shape:
            raise ValueError("Expected one executed command block and latent residual per slot")
        if create_graph and not torch.is_grad_enabled():
            raise RuntimeError("Meta-training writes require gradient tracking")
        with torch.set_grad_enabled(create_graph):
            key = F.normalize(self.key(torch.cat((z_prev, actions.flatten(1)), -1)), dim=-1)
            value = self.value(residual)
            eta = self.eta_max * self.rate(torch.cat((key, residual), -1)).sigmoid()
            if self.kind == "linear":
                innovation = value - _mv(state[0], key)
                return (state[0] + (eta * innovation).unsqueeze(-1) * key.unsqueeze(1),)

            # Only the temporary fast matrices need local gradients at inference.
            # A sum, not a batch average, keeps the step independent of slot count.
            with torch.inference_mode(False), torch.enable_grad():
                if not create_graph:
                    key, value = key.clone(), value.clone()
                weights = tuple(w if w.requires_grad and create_graph else
                                w.detach().clone().requires_grad_() for w in state)
                loss = 0.5 * (self._memory(weights, key) - value).square().sum()
                grads = torch.autograd.grad(loss, weights, create_graph=create_graph)
            return tuple(w - eta.unsqueeze(-1) * grad for w, grad in zip(state, grads, strict=True))

    def forward(self, state: State, z_current: Tensor, noisy: Tensor, tau: Tensor) -> Tensor:
        """Return only Δv, queried at this ODE step without previous commands."""
        if len(state) != len(self.prior) or noisy.shape != (len(z_current), self.num_actions, self.action_dim):
            raise ValueError("Unexpected fast state or noisy action chunk")
        query = self.query(torch.cat((z_current, noisy.flatten(1), tau[:, None]), -1))
        return self.gate * self.readout(self._memory(state, query)).reshape_as(noisy)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/latent_cache.py", "bytes": 3036, "sha256": "657ce451caf9954f7b725596e1ae89278b48387c75c7f7eeaae8be8b01aa6c92"} -->
```python
"""Cache six frozen boundary embeddings per disjoint 25-step demonstration."""

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from lewam.eval.loaders import load_lewam
from lewam.train.datasets import read_episode_meta
from torch.utils.data import DataLoader

from phyttt.seq_dataset import SequenceDataset, STEPS

DATASETS = {"pusht": "pusht.h5", "scene": "scene_expert.h5"}
EVAL_SEEDS = (42, 0, 1)


def checkpoint_hash(task: str) -> str:
    root = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / f"lewam-{task}"
    h = hashlib.sha256()
    for name in ("lewam_config.json", "lewam_best.pt"):
        h.update((root / name).read_bytes())
    return h.hexdigest()


def held_out(path: Path) -> set[int]:
    """Mirror sample_eval_episodes' sorted valid-row draw with the final row omitted."""
    _, lengths = read_episode_meta(str(path))
    ends = np.maximum(lengths - STEPS, 0).cumsum()
    excluded = set()
    for seed in EVAL_SEEDS:
        rows = np.random.default_rng(seed).choice(int(ends[-1]) - 1, size=50, replace=False)
        excluded.update(ends.searchsorted(rows, side="right").tolist())
    return excluded


def cache_path(task: str, run_id: str) -> Path:
    return Path(os.environ["STABLEWM_HOME"]) / "decomp" / run_id / f"{task}.pt"


@torch.no_grad()
def prepare(task: str, run_id: str, count: int, seed: int, workers: int) -> None:
    dest = cache_path(task, run_id)
    if dest.exists():
        raise FileExistsError(dest)
    path = Path(os.environ["STABLEWM_HOME"]) / "datasets" / DATASETS[task]
    excluded = held_out(path)
    ds = SequenceDataset(path, count, seed, excluded)
    loader = DataLoader(ds, batch_size=64, num_workers=workers, pin_memory=True)
    # Start workers before initializing CUDA. No simulator or HDF5 handles shared.
    batches = iter(loader)
    model, cfg = load_lewam(f"lewam-{task}")
    model = model.cuda().eval().requires_grad_(False)
    mean, std = [torch.tensor(cfg[key], device="cuda").view(1, 3, 1, 1)
                 for key in ("input_norm_mean", "input_norm_std")]
    zs = []
    for i, batch in enumerate(batches):
        x = batch["pixels"].flatten(0, 1).cuda(non_blocking=True).float().div_(255)
        z = model.encode((x - mean) / std).view(-1, 6, model.z_dim)
        zs.append(z.cpu())
        if i % 32 == 0:
            print(f"{task}: {i+1}/{len(loader)} batches", flush=True)
    z = torch.cat(zs)
    if not torch.isfinite(z).all() or z.shape != (count, 6, 192):
        raise RuntimeError("Invalid frozen encoder output")
    payload = dict(z=z, actions=ds.actions, episodes=torch.from_numpy(ds.episodes),
                   starts=torch.from_numpy(ds.starts), excluded=sorted(excluded),
                   task=task, dataset=DATASETS[task], seed=seed, checkpoint=checkpoint_hash(task))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        torch.save(payload, f)
    print(dest, z.shape, len(set(ds.episodes)), "unique training episodes,", len(excluded), "reserved")

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/model.py", "bytes": 8146, "sha256": "7571f7c5167c49cd6f68af72d2df89509daf6cdd067f4b87754b4860723bbe88"} -->
```python
"""Frozen LeWAM coordinates with an explicit episode-local flow adapter."""

import hashlib
import json
import os
from pathlib import Path

import torch
from lewam.models.lewam import LeWAM
from torch import Tensor, nn

from phyttt.fast_weights import CoupledFastWeights, State
from phyttt.latent_cache import checkpoint_hash
from phyttt.seq_dataset import BLOCKS, FRAMESKIP


class PhyTTTLeWAM(nn.Module):
    """Use the same read during conditional flow matching and every Euler step."""

    def __init__(self, base: LeWAM, cfg: dict, kind: str, dim: int = 128, eta_max: float = 1.0):
        super().__init__()
        if base.action_head != "flow" or base.state_head != "mse" or base.num_states_pred != 1:
            raise ValueError("Expected LeWAM flow actions and one deterministic world prediction")
        self.base = base.requires_grad_(False).eval()
        self.z_dim = base.z_dim
        self.h_max = cfg["H_max"]
        self.adapter = CoupledFastWeights(base.z_dim, base.action_raw_dim, kind, dim, eta_max,
                                          fs=base.fs, num_actions=base.num_actions_pred)
        self.adapter.to(next(base.parameters()).device)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()  # In particular, never update encoder BN statistics.
        return self

    @torch.no_grad()
    def encode(self, pixels: Tensor) -> Tensor:
        return self.base.encode(pixels)

    @torch.no_grad()
    def predict_states(self, z_history: Tensor, history_pad: Tensor, actions: Tensor) -> Tensor:
        return self.base.predict_states(z_history, history_pad, actions)

    @torch.no_grad()
    def _velocity(self, history, pad, noisy, tau, goal, horizon):
        base = self.base
        clean = noisy.new_zeros(len(noisy), base.n_clean_actions, base.action_raw_dim)
        slots = history.new_zeros(len(noisy), base.n_state_tokens, self.z_dim)
        return base.forward_mot(history, pad, clean, noisy, slots, tau, torch.ones_like(tau),
                                goal, horizon)[0]

    @torch.no_grad()
    def predict_actions(self, z_history: Tensor, history_pad: Tensor, z_goal: Tensor | None = None,
                        h_norm: Tensor | None = None, action_noise: Tensor | None = None,
                        generator: torch.Generator | None = None, *, state: State) -> Tensor:
        batch = len(z_history)
        current = z_history.reshape(batch, self.base.num_views, -1, self.z_dim)[:, :, -1].mean(1)
        actions = action_noise
        if actions is None:
            actions = self.base.sample_action_noise(batch, z_history.device, generator)
        n = self.base.n_flow_steps
        for i in range(n):
            tau = actions.new_full((batch,), i / n)
            velocity = self._velocity(z_history, history_pad, actions, tau, z_goal, h_norm)
            actions = actions + (velocity + self.adapter(state, current, actions, tau)) / n
        return actions

    @torch.no_grad()
    def _writes(self, z, history, pad, labels):
        """Pack four causal transitions plus the first blind counterfactual in one call."""
        blind = labels["blind"]
        issued = labels["commands"][:, :-1].clone()
        issued[:, 0] = torch.where(blind[:, None, None], labels["nominal"][:, 0], issued[:, 0])
        usable = labels["mask"][:, :-1].all(-1)
        usable[:, 0] = torch.where(blind, labels["synthetic_mask"][:, 0].all(-1), usable[:, 0])

        def append_first(x):
            return torch.cat((x[:, :-1], x[:, :1]), 1).flatten(0, 1)

        actions = torch.cat((issued, labels["synthetic"][:, :1]), 1)
        predictions = self.predict_states(append_first(history), append_first(pad),
                                          actions.flatten(0, 1))[:, 0].view(len(z), BLOCKS, -1)
        # No observation of T(u0) exists in a demonstration. Estimate the blind
        # response with the same frozen predictor used for the nominal command.
        observed = z[:, 1:-1].clone()
        observed[:, 0] = torch.where(blind[:, None], predictions[:, -1], observed[:, 0])
        return issued, observed - predictions[:, :-1], usable

    def loss(self, z: Tensor, labels: dict[str, Tensor], generator: torch.Generator) -> Tensor:
        """One five-block TBPTT window. Neither future residuals nor shift labels enter queries."""
        base = self.base
        if (z.shape[1:] != (BLOCKS + 1, self.z_dim) or base.num_views != 1
                or base.fs != FRAMESKIP or base.history_len != 2 or not base.use_horizon
                or base.num_actions_pred != 2 * FRAMESKIP):
            raise ValueError("Training requires single-view 5x5 windows and the sampled-goal checkpoints")
        z = z.detach()
        batch, device = len(z), z.device
        previous = torch.cat((torch.zeros_like(z[:, :1]), z[:, :-2]), 1)
        history = torch.stack((previous, z[:, :-1]), 2)
        pad = torch.zeros((batch, BLOCKS, 2), dtype=torch.bool, device=device)
        pad[:, 0, 0] = True
        horizon = torch.arange(BLOCKS, 0, -1, device=device).expand(batch, -1) / self.h_max
        goal = z[:, -1:].expand(-1, BLOCKS, -1)

        # LeWAM emits ten commands and executes five. Mask the absent lookahead
        # after the final block; no action can be pulled from a different demo.
        def chunk(x):
            return torch.cat((x, torch.cat((x[:, 1:], torch.zeros_like(x[:, :1])), 1)), 2)

        target = chunk(labels["commands"])
        valid = chunk(labels["mask"])
        # The full noisy chunk enters the query, including masked positions.
        target = target.masked_fill(~valid[..., None], 0)
        tau = torch.rand((batch, BLOCKS), generator=generator, device=device) ** (1 / base.flow_alpha_act)
        noise = torch.randn(target.shape, device=device, generator=generator)
        noisy = torch.lerp(noise, target, tau[:, :, None, None])
        velocity = self._velocity(*(x.flatten(0, 1) for x in (history, pad, noisy, tau, goal, horizon)))
        state = self.adapter.initial_state(batch)
        if state:
            issued, residual, usable = self._writes(z, history, pad, labels)
        corrections = []
        for i in range(BLOCKS):
            corrections.append(self.adapter(state, z[:, i], noisy[:, i], tau[:, i]))
            if state and i + 1 < BLOCKS:
                updated = self.adapter.write(state, z[:, i], issued[:, i], residual[:, i], create_graph=True)
                state = tuple(torch.where(usable[:, i, None, None], new, old)
                              for old, new in zip(state, updated, strict=True))
        error = velocity.view_as(target) + torch.stack(corrections, 1) - (target - noise)
        per_block = (error.square().mean(-1) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        return (0.1 * per_block[:, 0] + per_block[:, 1:].sum(1)).mean() / (BLOCKS - 1 + 0.1)


def adapter_path(task: str, method: str, run_id: str) -> Path:
    return Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / run_id / task / f"{method}.pt"


def check_holdout(task: str, method: str, run_id: str, episodes: list[int]) -> None:
    manifest = json.loads(adapter_path(task, method, run_id).with_suffix(".json").read_text())
    if not set(episodes).issubset(manifest["excluded"]):
        raise ValueError("Evaluation includes episodes outside the reserved holdout")


def load_adapter(task: str, method: str, run_id: str, base: LeWAM, model_cfg: dict) -> PhyTTTLeWAM:
    path = adapter_path(task, method, run_id)
    manifest = json.loads(path.with_suffix(".json").read_text())
    cfg = manifest["config"]
    if ((cfg["task"], cfg["method"], cfg["run_id"]) != (task, method, run_id)
            or manifest["checkpoint"] != checkpoint_hash(task) or model_cfg != manifest["base_config"]
            or manifest["adapter_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Checkpoint mismatch for {path}")
    model = PhyTTTLeWAM(base, model_cfg, method, cfg["dim"], cfg["eta_max"])
    model.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/policy.py", "bytes": 4419, "sha256": "a10b85ceb69f4d5d59ca1fab2dc621dd03be58453bfd4abe125e4e9c19699197"} -->
```python
"""Online PhyTTT updates on LeWAM's native per-environment action queues."""

import numpy as np
import torch
from lewam.eval.policy import LeWAMPolicy


class PhyTTTPolicy(LeWAMPolicy):
    """Write once at each replan using the preceding completed command block."""

    @torch.no_grad()
    def set_env(self, env) -> None:
        super().set_env(env)
        if not self.num_exec_actions == self.frameskip == self.model.adapter.fs:
            raise ValueError("PhyTTT needs exactly one world-model step per executed action block")
        n = len(self._action_buffer)
        self._state = self.model.adapter.initial_state(n)
        if self._state:  # The DR control has no memory and never queries dynamics.
            views = (len(self.view_keys),) if len(self.view_keys) > 1 else ()
            self._prev = torch.zeros(n, *views, self.history_len, self.model.z_dim, device=self.device)
            self._prev_pad = torch.ones(n, self.history_len, dtype=torch.bool, device=self.device)
            self._issued = np.full((n, self.frameskip, self.action_dim), np.nan, np.float32)

    @torch.no_grad()
    def _flush_env(self, i: int) -> None:
        super()._flush_env(i)
        if self._state:
            for weight, prior in zip(self._state, self.model.adapter.initial_state(1), strict=True):
                weight[i] = prior[0]
            self._prev[i].zero_()
            self._prev_pad[i].fill_(True)
            self._issued[i].fill(np.nan)

    def get_action(self, info_dict: dict, **kwargs) -> np.ndarray:
        action = super().get_action(info_dict, **kwargs)
        if self._state:
            # Copy the actual denormalized queue output before a simulator can
            # transform it. The unexecuted tail of a proposal is never recorded.
            raw = action.reshape(-1, self.action_dim)
            alive = np.flatnonzero(self._step > 0)
            if info_dict.get("terminated") is not None:
                dead = np.asarray(info_dict["terminated"], dtype=bool).reshape(-1)
                alive = alive[~dead[alive]]
            self._issued[alive, (self._step[alive] - 1) % self.frameskip] = raw[alive]
        return action

    def _propose(self, info_dict: dict, replan: list[int], history: torch.Tensor,
                 history_pad: torch.Tensor) -> torch.Tensor:
        slots = torch.as_tensor(replan, device=self.device)
        if self._state:
            # In a mixed batch some slots just reset, others have a complete
            # block. Only the latter have a causal observation to write.
            rows = np.flatnonzero(self._step[replan] > 0)
            if len(rows):
                ids = np.asarray(replan)[rows]
                raw = self._issued[ids]
                if not np.isfinite(raw).all():
                    raise ValueError("Missing or nonfinite command in a completed PhyTTT block")
                actions = (torch.as_tensor(raw, device=self.device) - self._action_mean) / self._action_std
                rows = torch.as_tensor(rows, device=self.device)
                idx = slots[rows]
                prev = self._prev[idx]
                predicted = self.model.predict_states(prev, self._prev_pad[idx], actions)
                observed = history[rows, ..., -1, :].reshape(len(ids), len(self.view_keys), -1)
                if predicted.shape != observed.shape:
                    raise ValueError("Expected exactly one predicted latent per camera")
                residual = (observed - predicted).mean(dim=1)
                z_prev = prev[..., -1, :].reshape_as(observed).mean(dim=1)
                updated = self.model.adapter.write(tuple(w[idx] for w in self._state),
                                                   z_prev, actions, residual, create_graph=False)
                for weight, value in zip(self._state, updated, strict=True):
                    weight[idx] = value
            self._issued[replan] = np.nan
            self._prev[slots] = history
            self._prev_pad[slots] = history_pad

        goal = {}
        if self.goal_type != "none":
            goal = dict(z_goal=self._goal_latents(info_dict, replan), h_norm=self._h_norm(replan))
        actions = self.model.predict_actions(history, history_pad, state=tuple(w[slots] for w in self._state),
                                             generator=self._flow_generator(self.device), **goal)
        return actions[:, :self.num_exec_actions]

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/residuals.py", "bytes": 4051, "sha256": "fea91d409183ce8f14c43574d8ef0af07bab7ad00e07e294517e34933b472007"} -->
```python
"""Frozen LeWAM world residuals for a single dataset rollout in SWM wait mode."""

import numpy as np
import torch
from lewam.eval.policy import LeWAMPolicy, history_steps


class ResidualTracker:
    """Follow one episode per slot, with a synced start and no automatic resets.

    Call command immediately after policy.get_action, then observe with the
    *post-step* infos and terminated | truncated flags, including the last step.
    """

    def __init__(self, policy: LeWAMPolicy):
        model = policy.model
        if (model.training or model.state_head != "mse" or model.num_views != 1
                or model.z_dim != 192 or model.num_states_pred != 1):
            raise ValueError("Expected a frozen single-view, one-state, 192-D MSE checkpoint")
        execution = getattr(policy, "exec_actions_per_plan", policy.num_exec_actions)
        if not policy.frameskip == model.n_clean_actions == execution == 5:
            raise ValueError("Expected five executed actions per world prediction")
        self.policy = policy
        self.step = 0
        self.alive = np.ones(policy.env.num_envs, dtype=bool)
        self._commands = np.empty((len(self.alive), policy.frameskip, policy.action_dim), np.float32)
        self._rows = []

    def command(self, actions: np.ndarray) -> None:
        """Copy the issued control before the hidden actuator map alters physics."""
        p = self.policy
        offset = self.step % p.frameskip
        if not np.all(p._step[self.alive] == self.step + 1):
            raise RuntimeError("Policy and residual tracker lost episode alignment")
        if offset == 0:
            # Policy evicts old latents during execution. Preserve just the
            # references needed for this replan (stride 1 for ToolHang, 5 for GR).
            steps = history_steps(self.step, p.history_len, p.history_stride)
            self._history = {
                i: [p._latents[i][s][0] for s in steps if s >= 0]
                for i in np.flatnonzero(self.alive)
            }
        self._commands[:, offset] = actions

    def observe(self, infos: dict, done: np.ndarray) -> None:
        """Score terminal frames on a block boundary, discard incomplete blocks."""
        self.step += 1
        if self.step % self.policy.frameskip == 0 and self.alive.any():
            self._record(infos, np.flatnonzero(self.alive))
        self.alive &= ~np.asarray(done, dtype=bool).reshape(self.alive.shape)

    @torch.no_grad()
    def _record(self, infos: dict, ids: np.ndarray) -> None:
        p = self.policy
        z = torch.stack([torch.stack(self._history[i]) for i in ids])
        history = z.new_zeros(len(ids), p.history_len, p.model.z_dim)
        pad = torch.ones(history.shape[:2], dtype=torch.bool, device=p.device)
        history[:, -z.size(1):] = z
        pad[:, -z.size(1):] = False
        raw = self._commands[ids]
        actions = (torch.as_tensor(raw, device=p.device) - p._action_mean) / p._action_std
        predicted = p.model.predict_states(history, pad, actions)[:, 0]
        pixels = p._prepare_info({"pixels": infos["pixels"][ids]})["pixels"]
        actual = p.model.encode(pixels[:, -1].to(p.device).float())
        residual = (actual - predicted).cpu().numpy()
        if not np.isfinite(residual).all():
            raise FloatingPointError(f"Nonfinite residuals at step {self.step}")
        self._rows.append(dict(env=ids, block=np.full(len(ids), self.step // p.frameskip - 1),
                               residual=residual, commands=raw, start_z=z[:, -1].cpu().numpy()))

    def arrays(self) -> dict[str, np.ndarray]:
        """Return rows keyed by (env, block), both zero-based, only for complete blocks."""
        if not self._rows:
            return dict(env=np.empty(0, np.int64), block=np.empty(0, np.int64),
                        residual=np.empty((0, 192), np.float32), commands=self._commands[:0],
                        start_z=np.empty((0, 192), np.float32))
        return {k: np.concatenate([row[k] for row in self._rows]) for k in self._rows[0]}

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/seq_dataset.py", "bytes": 6004, "sha256": "059c46a237dbf7dc0bb29c444615d3c220a96a896f488e9c635eab83c977462b"} -->
```python
"""Disjoint five-block LeWAM demonstrations and online Tier A supervision."""

import math
from pathlib import Path

import h5py
import numpy as np
import torch
from lewam.train.datasets import H5Frames, read_episode_meta
from torch.utils.data import Dataset


BLOCKS = 5
FRAMESKIP = 5
STEPS = BLOCKS * FRAMESKIP
BOUNDARIES = np.arange(0, STEPS + 1, FRAMESKIP)


def _windows(lengths: np.ndarray, exclude: set[int], count: int, seed: int):
    """Draw one window per demo before reusing demos. Never share boundary frames."""
    rng = np.random.default_rng(seed)
    capacity = lengths // (STEPS + 1)
    capacity[np.isin(np.arange(len(lengths)), list(exclude))] = 0
    if count < 1 or count > capacity.sum():
        raise ValueError(f"Requested {count} windows, available disjoint windows: {capacity.sum()}")

    counts = np.zeros_like(lengths)
    remaining = count
    while remaining:
        eligible = np.flatnonzero(counts < capacity)
        chosen = rng.choice(eligible, min(len(eligible), remaining), replace=False)
        counts[chosen] += 1
        remaining -= len(chosen)
    episodes = np.repeat(np.arange(len(lengths)), counts)
    starts = rng.integers(0, lengths[episodes] - STEPS)
    for episode in np.flatnonzero(counts > 1):
        # Sample distinct slots after removing the 25 mandatory intervening rows.
        n = counts[episode]
        slots = rng.choice(lengths[episode] - STEPS * n, n, replace=False)
        first = episodes.searchsorted(episode)
        starts[first:first + n] = np.sort(slots) + STEPS * np.arange(n)
    return episodes, starts


class SequenceDataset(Dataset):
    """Raw actions at t..t+24 and uint8 images at t, t+5, ..., t+25.

    Episode IDs match the official evaluator. Starts are episode-relative.
    Samples are sorted by file position for pre-encoding, shuffle after caching.
    """

    def __init__(self, path: Path, count: int, seed: int, exclude: set[int]):
        offsets, lengths = read_episode_meta(str(path))
        self.frames = H5Frames(str(path), "pixels")
        if self.frames.shape[1:] != (3, 224, 224):
            raise ValueError(f"Expected 224x224 RGB frames, got {self.frames.shape}")
        if not np.array_equal(offsets + lengths, np.r_[offsets[1:], len(self.frames)]):
            raise ValueError(f"Inconsistent episode boundaries in {path}")
        self.episodes, self.starts = _windows(lengths, exclude, count, seed)
        self._rows = offsets[self.episodes] + self.starts
        indices = self._rows[:, None] + np.arange(STEPS)
        with h5py.File(path, "r") as f:
            column = "episode_idx" if "episode_idx" in f else "ep_idx"
            ids = f[column][:].reshape(-1)
            if not np.all(ids[self._rows[:, None] + np.arange(STEPS + 1)] == self.episodes[:, None]):
                raise ValueError(f"Episode IDs disagree with ep_offset in {path}")
            self.actions = torch.from_numpy(f["action"][:][indices]).float()
        if not torch.isfinite(self.actions).all():
            raise ValueError(f"Nonfinite demonstration action in {path}")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict:
        # H5Frames uses a per-process chunk cache. A strided HDF5 hyperslab
        # is much slower than six contiguous reads from these 100-frame chunks.
        return dict(pixels=self.frames[self._rows[idx] + BOUNDARIES], actions=self.actions[idx],
                    episode=int(self.episodes[idx]), start=int(self.starts[idx]))


def relabel(actions: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
            generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Sample one hidden transform per window in raw control coordinates.

    Gain acts on all translation channels. Rotation and bias act only on xy.

    commands = T^{-1}(u) supervises the adapted policy. synthetic = T(u) is for
    estimating the response to an uncompensated first command. Each mask is
    computed before saturation. Only complete valid blocks can drive a write.
    No shift parameters are exposed as model inputs.
    """
    if actions.ndim != 3 or actions.shape[1] != STEPS or actions.shape[2] < 2:
        raise ValueError(f"Expected [B,{STEPS},A] raw actions, got {actions.shape}")
    batch, _, width = actions.shape
    if mean.shape != (width,) or std.shape != (width,):
        raise ValueError("Checkpoint action statistics must have shape [A]")
    draws = torch.rand((batch, 6), dtype=actions.dtype, device=actions.device, generator=generator)
    p, angle, gain, radius, azimuth, first = draws.unbind(dim=1)
    identity = p < 0.15
    theta = ((angle - 0.5) * (math.pi / 2)).masked_fill(identity, 0)
    g = (0.65 + 0.7 * gain).masked_fill(identity, 1)[:, None, None]
    phi = 2 * math.pi * azimuth
    direction = torch.stack((phi.cos(), phi.sin()), dim=1)
    bias = (0.2 * radius.masked_fill(identity, 0)[:, None] * direction)[:, None, :]
    c, s = theta.cos()[:, None], theta.sin()[:, None]
    translation = actions[..., :3]
    xy = translation[..., :2]
    x, y = (xy - bias).unbind(-1)
    inverse = torch.stack((c * x + s * y, -s * x + c * y), dim=-1) / g
    x, y = xy.unbind(-1)
    forward = g * torch.stack((c * x - s * y, s * x + c * y), dim=-1) + bias
    if width >= 3:
        inverse = torch.cat((inverse, translation[..., 2:] / g), dim=-1)
        forward = torch.cat((forward, translation[..., 2:] * g), dim=-1)

    def normalize(raw):
        return ((raw - mean) / std).reshape(batch, BLOCKS, FRAMESKIP, width)

    def clipped(mapped):
        return normalize(torch.cat((mapped.clamp(-1, 1), actions[..., 3:]), dim=-1))

    def feasible(mapped):
        return (mapped.abs() <= 1).all(-1).reshape(batch, BLOCKS, FRAMESKIP)

    return dict(commands=clipped(inverse), nominal=normalize(actions), synthetic=clipped(forward),
                mask=feasible(inverse), synthetic_mask=feasible(translation) & feasible(forward),
                blind=first < 0.5, identity=identity)

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/shift_eval.py", "bytes": 8364, "sha256": "b2a765f93540afad08ff909a64614490d298961ff81522bfac0debac5d5f512b"} -->
```python
"""Frozen LeWAM under hidden shifts. Use SWM's official wait-mode dataset rollout."""

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm
import torch
from lewam.eval.build import build_policy
from lewam.eval.episodes import get_dataset, img_transform, sample_eval_episodes
from lewam.eval.loaders import load_lewam
from omegaconf import DictConfig, OmegaConf
from scripts.eval_lewam import GOAL_METHODS, BudgetTruncate, register_env, set_episode_budgets

from phyttt.contact import CONTACT_SHIFTS
from phyttt.residuals import ResidualTracker
from phyttt.shift_wrappers import ACTUATOR_SHIFTS, ActuatorShift, shift_factory

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "reference/code/LeWAM"
POLICIES = {"pusht": "lewam-pusht", "scene": "lewam-scene",
            "puzzle": "lewam-puzzle", "toolhang": "lewam-toolhang-tc"}


def configure(task: str, overrides: list[str]) -> DictConfig:
    """Compose the upstream task protocol with an explicit number of Adam updates."""
    defaults = [f"policy={POLICIES[task]}", "eval.grad_steps=5", "eval.grad_tr=0.01"]
    if task == "toolhang":
        defaults += ["eval.full_traj=true", "eval.task_only=true"]
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(UPSTREAM / "configs/eval")):
        cfg = hydra.compose(config_name=task, overrides=defaults + overrides)
    e = cfg.eval
    if cfg.policy != POLICIES[task] or e.mode not in ("lewam_policy", "lewam_plan"):
        raise ValueError("Use the matching official checkpoint and a policy or gradient planner")
    if e.plan_mode != "grad" or (e.mode == "lewam_plan" and (task == "toolhang" or e.grad_steps <= 0)):
        raise ValueError("Gradient planning requires a goal-conditioned task and positive grad_steps")
    if not e.task_only == e.full_traj == (task == "toolhang"):
        raise ValueError("Use task-only full trajectories for ToolHang and goal reaching otherwise")
    if not 0 < e.num_eval == cfg.world.num_envs or e.exec_actions not in (0, 5):
        raise ValueError("Require one environment per episode and five commands per block")
    return cfg


def state_vector(base, task: str) -> list[float]:
    """Record the restored simulator start for pairing checks, never for model inputs."""
    if task == "pusht":
        return np.r_[base._get_obs(), base.block.velocity, base.block.angular_velocity].tolist()
    if task in ("scene", "puzzle"):
        return np.r_[base._data.qpos, base._data.qvel, base._cur_button_states].tolist()
    return base.env.get_state()["states"].tolist()


class MeasuredWorld(swm.World):
    """Keep timing boundaries outside both the simulator and the auxiliary world pass."""

    def reset(self, seed=None, options=None):
        super().reset(seed=self.eval_seed if seed is None else seed, options=options)

    def _get_actions(self):
        torch.cuda.synchronize()
        start = time.perf_counter()
        commands = super()._get_actions()
        torch.cuda.synchronize()
        self.latency.append(1000 * (time.perf_counter() - start))
        self.tracker.command(commands)
        return commands

    def _run(self, *, max_steps, mode, on_step):
        if mode != "wait":
            raise ValueError("One dataset episode per slot is required")
        self.initial_state = [state_vector(e.unwrapped, self.task) for e in self.envs.envs]
        self.latency = []
        self.tracker = ResidualTracker(self.policy)

        def observe(world):
            on_step(world)
            self.tracker.observe(self.infos, self.terminateds | self.truncateds)
            if len(self.latency) % 100 == 0:
                print(f"step {len(self.latency)}/{max_steps}, alive={self.tracker.alive.sum()}", flush=True)

        super()._run(max_steps=max_steps, mode=mode, on_step=observe)


def provenance() -> dict:
    def rev(root):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

    sources = [Path(__file__), ROOT / "scripts/eval_shifted_lewam.py"]
    sources += [Path(__file__).with_name(f"{name}.py") for name in ("contact", "shift_wrappers", "residuals")]
    return dict(commit=rev(ROOT), upstream=rev(UPSTREAM), gpu=torch.cuda.get_device_name(),
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})


def evaluate(task: str, overrides: list[str], kinds: list[str], run_id: str, probe: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Shift evaluation requires CUDA")
    cfg = configure(task, overrides)
    e = cfg.eval
    if not set(kinds) <= {"none", *ACTUATOR_SHIFTS, *CONTACT_SHIFTS} or len(set(kinds)) != len(kinds):
        raise ValueError(f"Invalid/duplicate shift types: {kinds}")
    if task == "pusht" and "damping3" in kinds:
        raise ValueError("Push-T has no arm joints")
    if task == "puzzle" and set(kinds).intersection(CONTACT_SHIFTS):
        raise ValueError("Puzzle supports only actuator shifts and the nominal condition")
    register_env(cfg.world.env_name)
    root = Path(os.environ["STABLEWM_HOME"]) / "eval" / run_id / task / e.mode
    dataset = get_dataset(e.dataset_name, list(cfg.dataset.keys_to_cache), cfg.cache_dir)
    episodes, starts, offsets = sample_eval_episodes(
        dataset, e.num_eval, cfg.seed, e.goal_offset_steps, full_traj=e.full_traj,
        random_start=e.random_start, min_episode_len=e.min_episode_len)
    calls = OmegaConf.to_container(e.callables, resolve=True)
    if e.task_only:
        calls = [c for c in calls if c["method"] not in GOAL_METHODS]
        e.eval_budget = 2 * int(max(offsets))
    cfg.world.max_episode_steps = 2 * e.eval_budget
    world_cfg = OmegaConf.to_container(cfg.world, resolve=True)
    if "env_meta" in world_cfg:
        world_cfg["env_meta"] = str(UPSTREAM / world_cfg["env_meta"])
    model, model_cfg = load_lewam(cfg.policy, which=cfg.seq_which)
    model = model.cuda().eval().requires_grad_(False)
    source = provenance()
    for kind in kinds:
        dest = root / kind
        dest.mkdir(parents=True, exist_ok=False)
        print(f"Starting {dest}", flush=True)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        transforms = {key: img_transform(e.img_size) for key in ("pixels", "goal")}
        policy = build_policy(e, model, model_cfg, cfg.seed, transforms, offsets)
        wrappers = [shift_factory(task, kind, cfg.seed)]
        if e.full_traj:
            wrappers.append(BudgetTruncate)
        world = MeasuredWorld(**world_cfg, image_shape=(224, 224), extra_wrappers=wrappers)
        world.task, world.eval_seed = task, cfg.seed
        try:
            if e.full_traj:
                set_episode_budgets(world, offsets)
            world.set_policy(policy)
            start = time.perf_counter()
            result = world.evaluate(
                dataset=dataset, start_steps=starts, episodes_idx=episodes, callables=calls, video=None,
                goal_offset=np.asarray(offsets) if e.full_traj else e.goal_offset_steps,
                eval_budget=5 if probe else e.eval_budget)
            wall = time.perf_counter() - start
            rows = world.tracker.arrays()
            np.savez(dest / "residuals.npz", **rows)
            actuators = [slot.env if e.full_traj else slot for slot in world.envs.envs]
            stats = dict(task=task, mode=e.mode, seed=cfg.seed, kind=kind, probe=probe,
                         config=OmegaConf.to_container(cfg, resolve=True), source=source,
                         episodes=episodes, starts=starts, offsets=offsets, initial_state=world.initial_state,
                         shift_draws=[dict(angle_deg=a.angle_deg, offset=a.offset.tolist())
                                      for a in actuators if isinstance(a, ActuatorShift)],
                         success=result["episode_successes"].tolist(), latency_ms=world.latency, wall_s=wall)
            (dest / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
            print(f"{kind} probe={probe} successes={sum(stats['success'])}/{e.num_eval}, "
                  f"{len(rows['env'])} blocks in {wall:.2f}s", flush=True)
        finally:
            world.close()

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/shift_report.py", "bytes": 9960, "sha256": "80cd054fe9218e8d830334ecdb3ccdffc1918730107f82b0acf4d72a622c457f"} -->
```python
"""Summarize frozen LeWAM runs without counting diagnostic replays as episodes."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _mean(values) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _read(root: Path, timing: bool = False) -> dict:
    runs = {}
    for path in sorted(root.glob("*/*/*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        key = (d["task"], d["mode"], d["kind"])
        if key in runs or (timing and len(d["episodes"]) != 1):
            raise ValueError(f"Duplicate run or non-single timing batch at {path}")
        d["step_ms"] = _mean(d["latency_ms"][5:])
        if not timing:
            with np.load(path.with_name("residuals.npz")) as data:
                residual = data["residual"].astype(np.float64)
                if residual.shape != (len(data["env"]), 192) or not np.isfinite(residual).all():
                    raise ValueError(f"Invalid residuals at {path}")
                d["blocks"] = len(residual)
                d["norm"] = _mean(np.linalg.norm(residual, axis=1))
                slots = data["block"] == 0
                d["first"] = {
                    int(i): (d["initial_state"][i], z, a, r)
                    for i, z, a, r in zip(data["env"][slots], data["start_z"][slots],
                                         data["commands"][slots], residual[slots], strict=True)
                }
        runs[key] = d
    return runs


def _matched(runs: list[dict]):
    """Match only complete first blocks with equal inputs, before closed-loop drift."""
    total = max(len(d["episodes"]) for d in runs)
    skipped = defaultdict(list)
    matched = {}
    for i in range(total):
        if not all(i in d["first"] for d in runs):
            skipped["incomplete"].append(i)
            continue
        if len({(d["seed"], d["episodes"][i], d["starts"][i]) for d in runs}) != 1:
            skipped["episode_or_start"].append(i)
            continue
        rows = [d["first"][i] for d in runs]
        for k, field in enumerate(("initial_state", "start_z", "commands")):
            if not all(np.allclose(rows[0][k], r[k], rtol=1e-5, atol=1e-6) for r in rows[1:]):
                skipped[field].append(i)
                break
        else:
            matched[i] = [row[-1] for row in rows]
    return total, matched, skipped


def _paired(plus: dict, minus: dict, nominal: dict | None = None, *, norm_delta=False) -> dict:
    """Use the episode as bootstrap unit, including any repeated starts in its cluster."""
    runs = [plus, minus] if nominal is None else [plus, minus, nominal]
    total, matched, skipped = _matched(runs)
    values, episodes = [], []
    for i, residuals in matched.items():
        x, y = residuals[:2]
        if nominal is not None:
            x, y = x - residuals[2], y - residuals[2]
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if norm_delta:
            values.append(float(nx - ny))
        elif nx * ny <= 1e-12:
            skipped["undefined_cosine"].append(i)
            continue
        else:
            values.append(float(np.clip(x @ y / (nx * ny), -1, 1)))
        episodes.append(plus["episodes"][i])
    ids, index = np.unique(episodes, return_inverse=True)
    ci = None
    if len(ids) >= 2:
        draws = np.random.default_rng(plus["seed"]).integers(len(ids), size=(5000, len(ids)))
        means = np.bincount(index, weights=values)[draws].sum(1) / np.bincount(index)[draws].sum(1)
        ci = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(total=total, matched=len(values), mean=_mean(values), ci95=ci, skipped=dict(skipped))


def _markdown(report: dict) -> str:
    def fmt(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}"

    def interval(pair):
        ci = pair["ci95"]
        return f"[{fmt(ci[0], 3)}, {fmt(ci[1], 3)}]" if ci else "—"

    steps = sorted({r["grad_steps"] for r in report["rows"] if r["grad_steps"]})
    lines = [
        "# Frozen LeWAM 物理偏移评测",
        "",
        *([f"梯度规划每次重规划执行 {', '.join(map(str, steps))} 次 Adam 更新。", ""] if steps else []),
        "仅列已完成的评测。掉点为同任务、模式、种子与起点下无偏移成功率减当前成功率。"
        "耗时为 CUDA 同步的 get_action 墙钟均值，剔除首 5 步。整批耗时未除以环境数，"
        "受并发负载影响。单环境另测，每项 1 回合，不计入成功率。空白项表示未单测或预热后无有效步。",
        "",
        "平均范数按完整 5 步动作块统计，倍率为相对无偏移的平均残差范数。"
        "轨迹长度和访问状态可能随偏移变化，倍率为描述性对比。",
        "",
        "|任务|模式|seed|偏移|成功|SR %|掉点 pp|整批 ms/步|单环境 ms/步|块数|平均范数|倍率|",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["rows"]:
        lines.append(
            f"|{r['task']}|{r['mode']}|{r['seed']}|{r['kind']}|{r['successes']}/{r['n']}|"
            f"{fmt(r['sr_pct'], 1)}|{fmt(r['drop_pp'], 1)}|{fmt(r['batch_ms'])}|"
            f"{fmt(r['single_ms'])}|{r['blocks']}|{fmt(r['norm'], 4)}|{fmt(r['norm_ratio'], 3)}|"
        )
    lines += [
        "", "## 匹配首块的残差模长变化", "",
        "每对先算偏移减标称的模长差，再取均值。仅纳入两边均完成前 5 步且起始状态、"
        "编码与命令匹配的样本。95% 区间按数据集轨迹聚类自助采样 5000 次，未做多重比较校正。",
        "", "|任务|模式|偏移|配对|模长差|95% 区间|", "|---|---|---|---:|---:|---:|",
    ]
    for r in report["rows"]:
        if pair := r["first_norm_delta"]:
            lines.append(f"|{r['task']}|{r['mode']}|{r['kind']}|{pair['matched']}/{pair['total']}|"
                         f"{fmt(pair['mean'], 3)}|{interval(pair)}|")
    if not report["direction"]:
        return "\n".join(lines) + "\n"
    lines += [
        "", "## ±60° 首块方向诊断", "",
        "限相同起点、物理状态、初始编码和命令的完整首块。原始列为两组残差的平均余弦，"
        "去基线列先分别减去同起点无偏移残差。两列各自配对，排除原因与槽位见 summary.json。"
        "单次余弦比较不能单独证实方向符号可解码。",
        "",
        "|任务|模式|seed|原始配对|原始余弦 [95% 区间]|去基线配对|去基线余弦 [95% 区间]|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["direction"]:
        line = f"|{r['task']}|{r['mode']}|{r['seed']}|"
        for key in ("raw", "centered"):
            pair = r[key]
            if pair:
                line += f"{pair['matched']}/{pair['total']}|{fmt(pair['mean'], 4)} {interval(pair)}|"
            else:
                line += "—|—|"
        lines.append(line)
    return "\n".join(lines) + "\n"


def write_report(root: Path, timing: Path | None = None) -> dict:
    """Write summary.json and summary.md for the available task/mode/shift runs."""
    runs = _read(root)
    if not runs:
        raise FileNotFoundError(f"No completed evaluations at {root}")
    single = _read(timing, timing=True) if timing is not None else {}
    if timing is not None and not single:
        raise FileNotFoundError(f"No completed single-environment timings at {timing}")
    report = dict(rows=[], direction=[], timing_root=timing.name if timing is not None else None)
    for key, d in sorted(runs.items(), key=lambda pair: (*pair[0][:2], pair[0][2] != "none", pair[0][2])):
        task, mode, kind = key
        common = dict(task=task, mode=mode, seed=d["seed"])
        base = runs.get((task, mode, "none"))
        if kind == "R60" and (minus := runs.get((task, mode, "R-60"))):
            report["direction"].append(dict(**common, raw=_paired(d, minus),
                                            centered=_paired(d, minus, base) if base else None))
        if d["probe"]:
            continue
        if base and base["probe"]:
            base = None
        if base and any(d[k] != base[k] for k in ("seed", "episodes", "starts", "config")):
            raise ValueError(f"Unmatched baseline for {key}")
        timing_run = single.get(key)
        if timing_run and (timing_run["seed"] != d["seed"] or timing_run["probe"] or
                           any(v != timing_run["config"]["eval"][k] for k, v in d["config"]["eval"].items()
                               if k not in ("num_eval", "eval_budget"))):
            raise ValueError(f"Unmatched timing settings for {key}")
        if key in single and (single[key]["seed"] != d["seed"] or single[key]["probe"]):
            raise ValueError(f"Unmatched single-environment timing for {key}")
        sr = 100 * float(np.mean(d["success"]))
        drop = 100 * float(np.mean(base["success"])) - sr if base else None
        ratio = d["norm"] / base["norm"] if base and base["norm"] and d["norm"] is not None else None
        report["rows"].append(dict(
            **common, kind=kind, successes=sum(d["success"]), n=len(d["success"]),
            sr_pct=sr, drop_pp=drop, batch_ms=d["step_ms"], single_ms=single.get(key, {}).get("step_ms"),
            single_steps=max(0, len(timing_run["latency_ms"]) - 5) if timing_run else 0,
            grad_steps=d["config"]["eval"]["grad_steps"] if mode == "lewam_plan" else None,
            first_norm_delta=_paired(d, base, norm_delta=True) if base and kind != "none" else None,
            blocks=d["blocks"], norm=d["norm"], norm_ratio=ratio, wall_s=d["wall_s"],
        ))
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    (root / "summary.json").write_text(text + "\n", encoding="utf-8")
    (root / "summary.md").write_text(_markdown(report), encoding="utf-8")
    return report

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/shift_wrappers.py", "bytes": 5895, "sha256": "f66fccf73bd16f6c2aedfbc407d6ddb21071feba8891f6e41701f8eb8d94be7a"} -->
```python
"""Physical shifts for the outermost slot in swm.World(extra_wrappers=...)."""

from itertools import count

import gymnasium as gym
import mujoco
import numpy as np

from phyttt.contact import ContactShift


ACTUATOR_SHIFTS = ("R60", "R-60", "R±60", "WR±60", "O0.3", "G0.5+OE")


class ActuatorShift(gym.Wrapper):
    """Perturb and clip translations in normalized command units.

    OGBScene/Puzzle use xyz/yaw/grip, ToolHang uses xyz/rotation-vector/grip.
    Following sft-JEPA Appendix A.1, rotation and offset affect xy, while
    G0.5 scales all translations, including z. O0.3 adds 0.3 per horizontal axis.
    WR±60 adds UR5e wear on Scene/Puzzle. On other tasks it is plain R±60.
    PushT-v1 converts relative commands to agent.position + 100 * command.
    For absolute targets the origin must track the agent at *each* step.

    Give each vectorized slot its own shift seed. Its stream advances on every
    reset, independently of the simulator seeds replayed from the dataset.
    """

    def __init__(self, env: gym.Env, task: str, kind: str, seed: int):
        super().__init__(env)
        dims = {"pusht": 2, "scene": 5, "puzzle": 5, "toolhang": 7}
        space = self.action_space
        if task not in dims or space.shape != (dims[task],):
            raise ValueError(f"Unsupported task/action space: {task} {space}")
        if kind not in ACTUATOR_SHIFTS:
            raise ValueError(f"Unknown actuator shift: {kind}")
        self.kind = kind
        self._rng = np.random.default_rng(seed)
        self._wear = kind == "WR±60" and task in ("scene", "puzzle")
        self._nominal = None
        self._space = space
        self._absolute = task == "pusht" and not getattr(
            env.unwrapped, "relative", np.any(space.low < 0)
        )
        self._bounds = (space.low[:2], space.high[:2])
        if self._absolute and np.any(space.low < 0):
            # SWM advertises Box(-1, 1) even with relative=False.
            self._bounds = (0, env.unwrapped.window_size)

    def _apply_wear(self) -> None:
        base = self.unwrapped
        m, a = base._model, base._arm_actuator_ids
        dofs = m.jnt_dofadr[base._arm_joint_ids]
        kp = m.actuator_gainprm[a, 0]
        bias = m.actuator_biasprm[a, 1]
        if (kp.shape != (6,) or not np.array_equal(kp, -bias)
                or not np.array_equal(m.actuator_trnid[a, 0], base._arm_joint_ids)):
            raise ValueError("WR±60 requires the six OGBench UR5e position servos")
        friction = m.dof_frictionloss[dofs]
        self._nominal = m, a, dofs, kp, bias, friction
        # Position servo torque is kp*(ctrl-q) - kv*qvel. Passive joint
        # stiffness is zero here. Both kp terms change, while kv stays fixed.
        m.actuator_gainprm[a, 0] = kp * 0.5
        m.actuator_biasprm[a, 1] = bias * 0.5
        m.dof_frictionloss[dofs] = friction + [40, 40, 40, 40, 40, 7.5]  # N m
        mujoco.mj_forward(m, base._data)

    def _restore(self) -> None:
        if self._nominal is not None:
            m, a, dofs, kp, bias, friction = self._nominal
            m.actuator_gainprm[a, 0] = kp
            m.actuator_biasprm[a, 1] = bias
            m.dof_frictionloss[dofs] = friction
            self._nominal = None

    def close(self):
        self._restore()
        return self.env.close()

    def reset(self, *, seed=None, options=None):
        # Reset can settle the arm or recompile the model. Keep that phase nominal.
        self._restore()
        initial = self.env.reset(seed=seed, options=options)
        if self._wear:
            self._apply_wear()
        self.angle_deg = {"R60": 60, "R-60": -60}.get(self.kind, 0)
        if self.kind in ("R±60", "WR±60"):
            self.angle_deg = self._rng.uniform(-60, 60)
        theta = np.deg2rad(self.angle_deg)
        c, s = np.cos(theta), np.sin(theta)
        self._matrix = np.array([[c, -s], [s, c]])
        self.offset = np.zeros(2)
        if self.kind == "O0.3":
            self.offset[:] = 0.3
        elif self.kind == "G0.5+OE":
            self._matrix *= 0.5
            phi = self._rng.uniform(0, 2 * np.pi)
            self.offset = self._rng.uniform(0, 0.4) * np.array([np.cos(phi), np.sin(phi)])
        return initial

    def action(self, command: np.ndarray) -> np.ndarray:
        """Return the simulator input without mutating the policy's action block."""
        out = np.array(command, copy=True)
        if out.shape != self._space.shape:
            raise ValueError(f"Expected {self._space.shape} command, got {out.shape}")
        if not np.issubdtype(out.dtype, np.floating):
            out = out.astype(self._space.dtype)
        origin = np.asarray(self.unwrapped.agent.position) if self._absolute else 0.0
        scale = self.unwrapped.action_scale if self._absolute else 1.0
        xy = origin + self._matrix @ (out[:2] - origin) + scale * self.offset
        out[:2] = np.clip(xy, *self._bounds)
        if self.kind == "G0.5+OE" and out.size > 2:
            out[2] = np.clip(0.5 * out[2], self._space.low[2], self._space.high[2])
        return out

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(self.action(action))
        # SWM's inner MegaWrapper records its input. The agent must only see its
        # own issued command, never the hidden actuator response.
        if "action" in info:
            info["action"] = action
        return obs, reward, terminated, truncated, info


def shift_factory(task: str, kind: str, seed: int):
    """Build a fresh factory per SWM World, with a reproducible RNG per slot."""
    slots = count(seed)

    def wrap(env: gym.Env) -> gym.Env:
        if kind == "none":
            return env
        if kind in ACTUATOR_SHIFTS:
            return ActuatorShift(env, task, kind, next(slots))
        return ContactShift(env, task, kind)

    return wrap

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/toy_orthogonal_transfer.py", "bytes": 15291, "sha256": "953bc2a982894bd84f7c40b4cce28e6dbd93cbcb7b8203ab44792be0e3383ae6"} -->
```python
"""Fig. 3a: one blind transition, then frozen counterfactual flow samples.

Two equiprobable strides (0.7, 1.3) keep *both* modes on the commanded ray.
By default each family has its own prior. Only the simulator, offline expert and
scorer know B. Displacement goals remove absolute post-probe position leakage.
The original flow uses a command-aligned frame and both memories use the
response norm. --joint-mlp removes both choices and learns one model on
unlabelled gain/rotation episodes. Its 192 features are learned projections of
toy residuals, with no images or LeWAM weights.

Run: envs/lewam/bin/python src/phyttt/toy_orthogonal_transfer.py [--joint-mlp]
"""
import argparse
import copy
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FAMILIES = ("shared", "rotation", "axis", "random")
L, SIGMA, STRIDES = 4, 0.15, (0.7, 1.3)


def shifts(family: str, n: int, test: float | None = None) -> Tensor:
    if family == "joint":
        return torch.where(torch.rand(n, 1, 1) < 0.5, shifts("shared", n), shifts("rotation", n))
    if family == "random":
        return torch.eye(2) + SIGMA * torch.randn(n, 2, 2)
    if family == "axis":
        return torch.diag_embed(0.6 + 0.8 * torch.rand(n, 2))
    u = 2 * torch.rand(n) - 1
    if family == "shared":
        gain = 1 + 0.4 * u if test is None else torch.full_like(u, test)
        return gain[:, None, None] * torch.eye(2)
    t = (45 * u if test is None else torch.full_like(u, test)).deg2rad()
    return torch.stack((t.cos(), -t.sin(), t.sin(), t.cos()), -1).view(n, 2, 2)


def mv(matrix: Tensor, x: Tensor) -> Tensor:
    return (matrix @ x.unsqueeze(-1)).squeeze(-1)


def norm(x: Tensor) -> Tensor:
    return x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def mlp(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, 96), nn.SiLU(), nn.Linear(96, 96),
                         nn.SiLU(), nn.Linear(96, outputs))


class CartesianFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(5, 2)

    def forward(self, x, t, goal):
        return self.net(torch.cat((x, t, goal), -1))


def velocity(net: nn.Module, x: Tensor, t: Tensor, goal: Tensor) -> Tensor:
    if isinstance(net, CartesianFlow):
        return net(x, t, goal)
    # Evaluate the conditional MLP in the current command frame at every ODE step.
    e = goal / norm(goal)
    j = torch.stack((-e[..., 1], e[..., 0]), -1)
    frame = torch.stack((e, j), -1)
    local = mv(frame.transpose(-1, -2), x)
    return mv(frame, net(torch.cat((local, t, norm(goal)), -1)))


def examples(n: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    d = F.normalize(torch.randn(n, 2))
    stride = torch.where(torch.rand(n, 1) < 0.5, *STRIDES)
    return d, stride, torch.randn_like(d), torch.rand_like(stride)


def update(opt, loss: Tensor) -> None:
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def nominal(steps: int, batch: int, noise: float, joint_mlp: bool = False):
    flow = CartesianFlow() if joint_mlp else mlp(4, 2)
    world = mlp(2, 2)
    opt = torch.optim.Adam(list(flow.parameters()) + list(world.parameters()), lr=0.002)
    for _ in range(steps):
        d, speed, eps, t = examples(batch)
        # Vary nominal goal length independently of any actuator. f_z(z,a)=z+world(a).
        goal = d * (0.3 + 3 * torch.rand_like(t))
        a = speed * goal
        pred = velocity(flow, eps.lerp(a, t), t, goal)
        loss = F.mse_loss(pred, a - eps) + F.mse_loss(world(a), a + noise * torch.randn_like(a))
        update(opt, loss)
    return flow.requires_grad_(False), world.requires_grad_(False)


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    def condition(self, op, d, x, t):
        # Linear fast read on a noisy-action/time query inside every flow step.
        q = d + self.query(torch.cat((d, x, t), -1))
        return d + mv(op, q)


class Coupled(Adapter):
    memory_shape = (4, 2)

    def __init__(self):
        super().__init__()
        self.key = nn.Linear(2, 2, bias=False)
        nn.init.eye_(self.key.weight)
        self.rate = nn.Linear(2, 1)
        self.value = nn.Linear(2, 2, bias=False)
        self.mix = nn.Linear(4, 4, bias=False)
        self.gate = nn.Parameter(torch.full((2,), 0.05))

    def write(self, w: Tensor, a: Tensor, residual: Tensor) -> Tensor:
        k = F.normalize(self.key(a))
        # Normalize the innovation by the observed response scale. The bottom
        # rows track excitation mass so repeat observations do not double count.
        v = self.value(residual / norm(a + residual))
        delta = torch.cat((v, k), -1) - mv(w, k)
        return w + self.rate(k).sigmoid().unsqueeze(-1) * delta.unsqueeze(-1) * k.unsqueeze(-2)

    def read(self, w: Tensor) -> Tensor:
        mass = w[:, 2:].diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-6)
        op = self.mix(w[:, :2].flatten(1) / mass[:, None]).view(-1, 2, 2)
        return self.gate.tanh()[:, None] * op


class Recurrent(Adapter):
    def __init__(self, joint_mlp: bool = False):
        super().__init__()
        self.project = nn.Linear(2, 192, bias=False) if joint_mlp else None
        self.cell = nn.GRUCell(2 + (192 if joint_mlp else 2), 32)
        self.out = nn.Linear(32, 4, bias=False)

    def write(self, h: Tensor, a: Tensor, residual: Tensor) -> Tensor:
        if self.project is not None:
            return self.cell(torch.cat((a, self.project(residual)), -1), h)
        return self.cell(torch.cat((a / norm(a), residual / norm(a + residual)), -1), h)

    def read(self, h: Tensor) -> Tensor:
        return self.out(h).view(-1, 2, 2)


class ProjectedCoupled(Adapter):
    """Generic key/value delta rule. A single write has rank at most one."""

    memory_shape = (8, 8)

    def __init__(self):
        super().__init__()
        self.key = nn.Linear(2, 8, bias=False)
        self.value = nn.Sequential(nn.Linear(2, 192, bias=False), nn.Linear(192, 8, bias=False))
        self.rate = nn.Linear(2, 1)
        self.mix = nn.Sequential(nn.Linear(64, 64, bias=False), nn.SiLU(), nn.Linear(64, 4, bias=False))

    def write(self, w: Tensor, a: Tensor, residual: Tensor) -> Tensor:
        # Bound key entries for stable repeated updates without response norms.
        k = self.key(a).tanh() * 0.35
        delta = self.value(residual) - mv(w, k)
        return w + (self.rate(a).sigmoid() * delta).unsqueeze(-1) * k.unsqueeze(-2)

    def read(self, w: Tensor) -> Tensor:
        return self.mix(w.flatten(1)).view(-1, 2, 2)


def meta(family, flow, world, args):
    n = args.batch
    ttt = ProjectedCoupled() if args.joint_mlp else Coupled()
    gru = Recurrent(args.joint_mlp)
    dr = copy.deepcopy(flow).requires_grad_(True)
    opt = torch.optim.Adam([{"params": ttt.parameters(), "lr": 0.002 if args.joint_mlp else 0.008},
                            {"params": gru.parameters(), "lr": 0.003},
                            {"params": dr.parameters(), "lr": 0.0005}])
    for _ in range(args.meta):
        b = shifts(family, n)
        d, speed, eps, t = (x.view(L, n, -1) for x in examples(n * L))
        # Tier A inverse relabels are offline supervision only.
        expert = torch.linalg.solve(b[None], (speed * d).unsqueeze(-1)).squeeze(-1)
        executed = expert.clone()
        executed[0] = torch.where(torch.rand(n, 1) < 0.5, d[0], expert[0])
        dz = mv(b[None], executed) + args.noise * torch.randn_like(executed)
        z = torch.cat((torch.zeros_like(dz[:1]), dz.cumsum(0)))
        r = z[1:] - (z[:-1] + world(executed))
        w, h = torch.zeros(n, *ttt.memory_shape), torch.zeros(n, 32)
        operators = []
        for i in range(L):
            # Predict before observing transition i. Reset at each TBPTT boundary.
            operators.append(torch.stack((ttt.read(w), gru.read(h))))
            w = ttt.write(w, executed[i], r[i])
            h = gru.write(h, executed[i], r[i])
        ops = torch.stack(operators, 1)
        x = eps.lerp(expert, t)
        goals = torch.stack([m.condition(op, d, x, t) for m, op in zip((ttt, gru), ops)])
        pred = velocity(flow, x.expand_as(goals), t.expand(2, -1, -1, -1), goals)
        # Conditional mean auxiliary target is the same sampled expert, never B.
        err = (pred - (expert - eps)).square() + (d + mv(ops, d) - expert).square()
        dr_err = (velocity(dr, x, t, d) - (expert - eps)).square()
        per_step = err.mean((0, 2, 3)) + dr_err.mean((1, 2))
        update(opt, (0.1 * per_step[0] + per_step[1:].sum()) / L)
    if not torch.isfinite(per_step).all():
        raise FloatingPointError(f"Nonfinite meta loss in {family}")
    return ttt, gru, dr


def sample(flow, cmd, eps, steps, adapter=None, op=None):
    x = eps
    d = cmd.unsqueeze(-2).expand_as(x)
    for i in range(steps):
        t = torch.full_like(x[..., :1], i / steps)
        goal = d if adapter is None else adapter.condition(op[:, None, None], d, x, t)
        x = x + velocity(flow, x, t, goal) / steps
    return x


def score(b, d, a, base):
    # Equal-mass optimal matching to two collinear atoms under squared cost.
    ray = torch.linalg.solve(b, d.T).transpose(1, 2).unsqueeze(-2)
    along = (a * ray).sum(-1, keepdim=True) / norm(ray).square()
    ranks = along.argsort(-2).argsort(-2)
    target = ray * torch.where(ranks < a.size(-2) // 2, *STRIDES)
    angle = torch.atan2(a[..., 0] * target[..., 1] - a[..., 1] * target[..., 0],
                        (a * target).sum(-1)).abs().rad2deg()
    metrics = [angle, (norm(a) / norm(target) - 1).abs() * 100,
               mv(b[:, None, None], a - target).norm(dim=-1), (a - base).norm(dim=-1),
               (along < 1).float()]
    return {k: v.reshape(len(b), 4, -1).mean((0, 2)).tolist() for k, v in zip(
        ("angle_deg", "length_pct", "control_l2", "change_l2", "short_fraction"), metrics)}


@torch.no_grad()
def probe(family, test, flow, world, models, args):
    n = args.episodes
    b = shifts(family, n, test)
    d = torch.cat((torch.eye(2), -torch.eye(2)))
    a = d[0].expand(n, 2)
    xi = args.noise * torch.randn_like(a)
    r = mv(b, a) + xi - world(a)
    ttt, gru, dr = models
    w = ttt.write(torch.zeros(n, *ttt.memory_shape), a, r)
    h = gru.write(torch.zeros(n, 32), a, r)
    # GD on B only: B1 = I + r a^T. Invert the estimate for a command.
    delta = r.unsqueeze(2) * a.unsqueeze(1)
    gd = torch.linalg.solve(torch.eye(2) + delta, d.T).transpose(1, 2)
    assert torch.equal(gd[:, 1::2], d[1::2].expand(n, 2, 2))
    eps = torch.randn(n, 4, args.samples, 2)
    base = sample(flow, d, eps, args.ode)
    result = {"No-Adapt": score(b, d, base, base)}
    methods = [("DR-Policy", dr, d, None, None), ("Post-hoc Linear GD", flow, gd, None, None),
               ("Residual-GRU", flow, d, gru, gru.read(h)),
               ("Coupled TTT-Linear", flow, d, ttt, ttt.read(w))]
    if test is None:  # shuffling within a fixed OOD parameter only permutes measurement noise
        methods.append(("TTT-shuffled", flow, d, ttt, ttt.read(w.roll(1, 0))))
    for name, net, cmd, adapter, op in methods:
        generated = sample(net, cmd, eps, args.ode, adapter, op)
        if name == "Post-hoc Linear GD":
            assert torch.equal(generated[:, 1::2], base[:, 1::2])
        result[name] = score(b, d, generated, base)
    if family in ("axis", "random"):
        twin = shifts(family, n)
        twin[:, :, 0] = b[:, :, 0]
        assert torch.equal(mv(twin, a) + xi - world(a), r)
        # Half the squared twin difference estimates the conditional variance trace.
        result["posterior_trace_y"] = {
            "empirical": (b[:, :, 1] - twin[:, :, 1]).square().sum(1).mean().item() / 2,
            "theory": 0.8**2 / 12 if family == "axis" else 2 * SIGMA**2}
    else:
        # Analytic diagnostic only: [e_x, J e_x] has singular values 1, 1.
        obs = a + r
        predicted_y = (torch.stack((-obs[:, 1], obs[:, 0]), 1) if family == "rotation"
                       else obs[:, :1] * d[1])
        result["identified_y_mse"] = (predicted_y - b[:, :, 1]).square().sum(1).mean().item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-mlp", action="store_true",
                        help="One Cartesian model trained on a 50:50 gain/rotation episode mixture.")
    for key, default in dict(seed=42, nominal=4500, meta=3500, batch=512, noise=0.005,
                             episodes=512, samples=64, ode=32).items():
        parser.add_argument("--" + key, type=type(default), default=default)
    args = parser.parse_args()
    if min(args.nominal, args.meta, args.batch, args.ode) < 1 or args.episodes < 2:
        parser.error("positive counts and at least two episodes required")
    if args.samples < 2 or args.samples % 2 or not math.isfinite(args.noise) or args.noise < 0:
        parser.error("positive even samples and finite nonnegative noise required")
    torch.set_default_device("cuda")
    torch.manual_seed(args.seed)
    root = Path(__file__).resolve().parents[2]
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-toy-transfer")
    out = Path(os.getenv("STABLEWM_HOME", root / "storage")) / "eval" / run
    out.mkdir(parents=True)
    print(out, flush=True)
    report = dict(config=vars(args), directions=["+x", "+y", "-x", "-y"], sigma=SIGMA,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), results={})
    flow, world = nominal(args.nominal, args.batch, args.noise, args.joint_mlp)
    for i, family in enumerate(FAMILIES[:2] if args.joint_mlp else FAMILIES):
        if not i or not args.joint_mlp:
            torch.manual_seed(args.seed + 100 + i)
            models = meta("joint" if args.joint_mlp else family, flow, world, args)
        if not i:
            report["parameters"] = {
                key: {name: p.numel() for name, p in m.named_parameters()}
                for key, m in zip(("flow", "world", "TTT", "GRU", "DR"), (flow, world, *models))}
        tests = {"shared": (0.35, 1.8), "rotation": (-75, -60, 60, 75)}.get(family, (None,))
        for j, test in enumerate(tests):
            torch.manual_seed(args.seed + 10000 + i * 10 + j)
            result = probe(family, test, flow, world, models, args)
            label = f"{family} {test}" if test is not None else family
            report["results"][label] = result
            print(label, "  +y angle (deg) / length (%) / displacement L2")
            for method, row in result.items():
                if isinstance(row, dict) and "angle_deg" in row:
                    print(f"  {method:20} {row['angle_deg'][1]:7.2f} {row['length_pct'][1]:7.2f}"
                          f" {row['control_l2'][1]:8.4f}", flush=True)
                else:
                    print(" ", method, row)
            (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

```
<!-- END FILE -->

<!-- BEGIN FILE {"path": "src/phyttt/train.py", "bytes": 7205, "sha256": "0850ad7eb4217a9bbb39db2f41c78dd70945bd3495f4d54ffa37119196ec7757"} -->
```python
"""Train one fixed-budget adapter on cached, episode-disjoint LeWAM demonstrations."""

import hashlib
import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from lewam.eval.loaders import load_lewam

from phyttt.latent_cache import DATASETS, cache_path, checkpoint_hash
from phyttt.model import PhyTTTLeWAM, adapter_path
from phyttt.seq_dataset import relabel

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TrainConfig:
    task: str
    method: str
    run_id: str
    steps: int = 3072
    batch: int = 128
    seed: int = 42
    dim: int = 128
    eta_max: float = 1.0
    lr: float = 0.001

    def __post_init__(self):
        if self.task not in DATASETS or self.method not in ("dr", "linear", "mlp"):
            raise ValueError("Unsupported task or adapter")
        if "/" in self.run_id or self.run_id in ("", ".", ".."):
            raise ValueError("Expected a single run directory name")
        if min(self.steps, self.batch) < 1 or not 0 <= self.seed < 2**63 or self.dim not in (128, 192):
            raise ValueError("Invalid step count, batch size, seed or adapter width")
        if not all(0 < x < math.inf for x in (self.eta_max, self.lr)):
            raise ValueError("Invalid step size")


def _schedule(cfg: TrainConfig, size: int) -> torch.Tensor:
    """Shuffle without replacement each epoch independently of method initialization."""
    if cfg.batch > size:
        raise ValueError("Batch exceeds the number of cached sequences")
    generator = torch.Generator().manual_seed(cfg.seed + 1)
    n = cfg.steps * cfg.batch
    epochs = [torch.randperm(size, generator=generator) for _ in range(math.ceil(n / size))]
    return torch.cat(epochs)[:n].view(cfg.steps, cfg.batch)


def _source() -> dict:
    def rev(root):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

    files = ["scripts/train_phyttt.py", "scripts/cache_sequences.py"]
    files += [f"src/phyttt/{name}.py" for name in ("train", "model", "latent_cache", "seq_dataset", "fast_weights")]
    return dict(commit=rev(ROOT), upstream=rev(ROOT / "reference/code/LeWAM"),
                sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)


def train(cfg: TrainConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    output = adapter_path(cfg.task, cfg.method, cfg.run_id)
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(output)
    path = cache_path(cfg.task, cfg.run_id)
    data = torch.load(path, weights_only=True, map_location="cpu")
    if (data["task"] != cfg.task or data["checkpoint"] != checkpoint_hash(cfg.task)
            or set(data["episodes"].tolist()).intersection(data["excluded"])):
        raise ValueError(f"Invalid source or holdout leakage in {path}")
    schedule = _schedule(cfg, len(data["episodes"]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(digest.encode())
    fingerprint.update(schedule.numpy().tobytes())
    batches = schedule.cuda()
    z, actions = data["z"].cuda(), data["actions"].cuda()
    torch.manual_seed(cfg.seed)
    base, model_cfg = load_lewam(f"lewam-{cfg.task}")
    model = PhyTTTLeWAM(base.cuda(), model_cfg, cfg.method, cfg.dim, cfg.eta_max).train()
    stats = [torch.tensor(model_cfg[k], device="cuda") for k in ("action_mean", "action_std")]
    if not (stats[1] > 0).all():
        raise ValueError("Invalid checkpoint action standard deviations")
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params or not all(name.startswith("adapter.") for name in params):
        raise RuntimeError("Invalid trainable parameter set")
    optimizer = torch.optim.AdamW(params.values(), lr=cfg.lr, weight_decay=0.01)
    warmup = max(1, cfg.steps // 20)
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed + 2)
    manifest = dict(config=asdict(cfg), base_config=model_cfg, source=_source(), checkpoint=data["checkpoint"],
                    cache_sha256=digest, cache_seed=data["seed"], excluded=data["excluded"],
                    sequences=len(z), dataset=data["dataset"], trainable_names=list(params),
                    trainable_count=sum(p.numel() for p in params.values()),
                    optimizer="AdamW", betas=[0.9, 0.999], eps=1e-8, weight_decay=0.01, clip=1.0,
                    scheduler="linear warmup + cosine to 10%", warmup=warmup,
                    relabel=dict(identity=0.15, degrees=[-45, 45], gain=[0.65, 1.35], radius=[0, 0.2],
                                 blind=0.5, first_loss_weight=0.1))
    print(cfg, manifest["trainable_count"], "trainable parameters", flush=True)
    start = time.perf_counter()
    totals = torch.zeros(6, device="cuda", dtype=torch.float64)
    trace = []
    for i, indices in enumerate(batches, 1):
        progress = max(0, i - warmup) / max(1, cfg.steps - warmup)
        lr = cfg.lr * min(1, i / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = lr
        labels = relabel(actions[indices], *stats, generator)
        # Verify the actual relabels, including the blind coin, across all methods.
        for key in ("commands", "blind", "identity"):
            fingerprint.update(labels[key].cpu().numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(z[indices], labels, generator)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        valid = labels["mask"].all(-1)
        blind = labels["blind"]
        write0 = torch.where(blind, labels["synthetic_mask"][:, 0].all(-1), valid[:, 0])
        totals += torch.stack([loss.detach(), labels["identity"].float().mean(), blind.float().mean(),
                               valid.float().mean(), write0.float().mean(), norm])
        if i == 1 or i % 256 == 0 or i == cfg.steps:
            keys = ("loss", "identity", "blind", "valid_block", "valid_write0", "grad_norm")
            row = dict(zip(keys, (totals / i).tolist(), strict=True))
            trace.append(dict(step=i, lr=lr, elapsed_s=time.perf_counter() - start, **row))
            print(json.dumps(trace[-1], allow_nan=False), flush=True)
    fingerprint.update(generator.get_state().numpy().tobytes())
    if not all(p.isfinite().all() for p in params.values()):
        raise FloatingPointError("Nonfinite adapter parameters")
    with output.open("xb") as f:
        torch.save(model.adapter.state_dict(), f)
    manifest.update(schedule_sha256=fingerprint.hexdigest(), cumulative=trace,
                    adapter_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    with output.with_suffix(".json").open("x") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    print(output, manifest["schedule_sha256"], flush=True)

```
<!-- END FILE -->

<!-- END SNAPSHOT 23 -->

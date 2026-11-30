# FSAE Autonomous Car Sim

A Python simulation environment for prototyping autonomous-vehicle control algorithms for an FSAE (Formula SAE) car, built on a fork of the [F1TENTH Gym](https://github.com/Anna-Kopec/f1tenth_gym).

## Why F1TENTH?

F1TENTH is a lightweight simulator that handles the vehicle physics, so you can focus on implementing the control algorithms themselves.

- **Python only.** No heavy rendering engines (Unreal, Unity) are required, unlike many other simulators.
- **Easy to set up.** A Python 3.10 environment and a single `pip install` are enough to get running.
- **Well suited to prototyping.** Fast iteration on planning and control before moving to higher-fidelity tools.

## Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 | **Do not use 3.11 or newer** (including the 3.12/3.13 that many systems ship with): the simulator needs `gym<0.24` and `numpy<2`, which do not support them. Download 3.10 from <https://www.python.org/downloads/> (on Windows, tick "Add python.exe to PATH" or keep the `py` launcher option on). |
| `git` | To clone the repository. |

Nothing else needs installing: the virtual environment is made with Python's built-in `venv` module.

## Quick Start

Commands below are the same on every system except where a table shows one column per system. Use PowerShell or cmd on Windows, and Terminal on macOS and Linux.

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/uconnformulasae/autonomous-sim-prototype
cd autonomous-sim-prototype
```

The race tracks live in a git submodule (`genetic_sim/maps/f1tenth_racetracks`). A plain `git clone` leaves that folder empty, so use `--recurse-submodules` as above. If you already cloned without it, run this from inside the repository:

```bash
git submodule update --init --recursive
```

### 2. Create the virtual environment

It must be made with Python 3.10.

| Windows | macOS / Linux |
|---|---|
| `py -3.10 -m venv gym_env` | `python3.10 -m venv gym_env` |

If `py` or `python3.10` is not found, Python 3.10 is not installed (or not on your `PATH`); see Prerequisites. If a `gym_env` folder already exists (for example one made on another operating system), choose another name such as `gym_env_win`, or delete the old folder, and use that name in the next step.

### 3. Activate the environment and install the simulator

| Windows (PowerShell) | Windows (cmd) | macOS / Linux |
|---|---|---|
| `gym_env\Scripts\Activate.ps1` | `gym_env\Scripts\activate.bat` | `source gym_env/bin/activate` |

Check that it is Python 3.10 (`python --version`), then, from the repository root, on every system:

```bash
python -m pip install --upgrade pip
pip install -e .
```

Use `deactivate` to exit the environment.

### 4. Run the simulation

Run from the repository root with the environment active.

| macOS | Windows |
|---|---|
| `python genetic_sim/testing_env.py` | `python genetic_sim\testing_env.py` |

This races 10 random cars on one track in a render window. Add `--headless` for no window. Training is covered in the next section.

### 5. Train a controller

The controller is a small neural net whose weights are evolved: each generation races a population of cars, the best car is kept, and mutated copies of it become the next generation. All commands below are run from the repository root with the environment active. Forward slashes work in every shell, including Windows PowerShell and cmd; use `python3` instead of `python` if that is how Python 3.10 is named on your system.

Tracks are split three ways, and the test and validation tracks are never trained on:

| Set | Used for |
|---|---|
| Training tracks | Evolving the weights (every track not listed as test or validation, unless `tracks` is set) |
| Test tracks (`test_tracks`) | The best car races them after every cycle; scores are logged only |
| Validation tracks (`val_tracks`) | Only `--grid` races them, to rank settings |

**Step 1: choose settings.** Edit `genetic_sim/config.py`. Each key is commented there (population size `n`, `sigma`, `mutation_rate`, `gens_per_group`, `cycles`, `max_time`, the track lists, and so on). `get_grid()` in the same file lists the values the grid search tries.

**Step 2 (optional): grid search for good settings.** Trains once per combination in `get_grid()`, scores each result on the validation tracks, and saves the best one:

```
python genetic_sim/run.py --grid
```

Output goes to `genetic_sim/runs/gridsearch_<timestamp>/`: `grid_search.log`, `best_config.json` (the winning settings) and `best.npz` (its weights). Copy the winning values into `get_config()` for step 3.

**Step 3: train.**

```
python genetic_sim/run.py
```

Output goes to `genetic_sim/runs/genetic_<timestamp>/`, rewritten every generation, so stopping with Ctrl+C keeps everything up to the last finished generation:

| File | Contents |
|---|---|
| `config.json` | The settings the run used |
| `history.csv`, `generations.csv` | Best and mean score per generation; every car's score |
| `test.csv` | Test-track results after each cycle |
| `best.npz` | Best car of the latest generation |
| `best_cycleN.npz` | Best car at the end of cycle N |
| `population.npz` | The whole latest population |

When training ends, the final best car drives `show_track` in a render window. Set `show_track` to `'none'` in the config to skip that.

**Step 4: continue from saved weights.** `--resume` starts a new run from existing weights, with the exact settings of the run they came from (read from the `config.json` or `best_config.json` beside the file, ignoring `config.py`):

```
python genetic_sim/run.py --resume genetic_sim/runs/genetic_<timestamp>/best.npz
```

A single-car file (`best.npz`, `best_cycleN.npz`) becomes generation 0 as that car plus mutants of it. A file holding exactly `n` cars (`population.npz`) is used as generation 0 unchanged. A new `genetic_<timestamp>` folder is created and the old one is untouched. To resume with different settings instead, set `load` in `config.py` to the weights path and run `python genetic_sim/run.py`. `--resume` cannot be combined with `--grid`.

**Step 5: replay weights with visuals and scores.** `replay.py` drives a saved car on each track in the render window, then prints a score table and saves it as a csv next to the weights:

```
python genetic_sim/replay.py genetic_sim/runs/genetic_<timestamp>/best.npz
```

| Option | Effect |
|---|---|
| (none) | Races the test tracks from the run's `config.json` (or `config.py` if there is none; grid-search folders have `best_config.json`, so they use `config.py`) |
| `--val` | Also race the validation tracks |
| `--tracks Monza Spa` | Race exactly these tracks |
| `--all` | Race every track |
| `--car N` | Pick row N of a multi-car file (default: the best car) |
| `--max-time 90` | Sim seconds per track (default: the run's `max_time`, else 60) |
| `--hold 2` | Seconds each finished race stays on screen |
| `--headless` | No window, scores only (much faster) |
| `--no-save` | Do not write the results csv |

Closing the window ends the visuals; the remaining tracks are still scored without it. To watch a saved car on one track in the original multi-car viewer instead, use `python genetic_sim/testing_env.py --load <weights.npz> --map Monza`.

A typical workflow is: grid search, copy the best settings into `config.py`, train, replay `best.npz` with `--val` to check it generalises, then `--resume` to train further.

### 6. Master a single track

`train_map.py` is the specialist counterpart to `run.py`: it races one track over and over, as many generations as fast as it can, to make the car as fast as possible on that track alone. Settings live in `get_single_map_config()` in `config.py`.

```
python genetic_sim/train_map.py                                          # config map, until Ctrl+C
python genetic_sim/train_map.py --map Monza --minutes 30                 # or --gens 500
python genetic_sim/train_map.py --load genetic_sim/runs/genetic_<timestamp>/best.npz   # specialise a generalist
python genetic_sim/train_map.py --resume genetic_sim/runs/single_Budapest_<timestamp>  # continue exactly
```

Each generation keeps the best `elites` cars unchanged (they are not raced again: the sim is deterministic, so their scores are already known) and races `n - elites` children bred from them. Each child gets its own noise size around an adaptive `sigma`, which grows after a new best and shrinks otherwise to fine-tune, and resets after `stagnation_reset` generations without progress.

Each generation's line shows the **speed factor**: simulated driving time (every car's race time, summed) divided by wall time, e.g. `x2,400 realtime` means 2,400 seconds of driving were simulated per real second. The running average and total hours driven are shown next to it, and logged in `history.csv` and `summary.json`. `run.py` prints the same factor.

**Fast sim.** Training races (`train_map.py` and `run.py`) run in `fast_sim.py`, which steps every car in one compiled loop instead of the gym's per-car Python loop, typically 3–10x faster. It calls the gym's own compiled physics and LiDAR functions and reproduces the gym env bit for bit. Two safeguards keep it trustworthy:

- `python genetic_sim/fast_sim.py --verify` runs the gym env and the fast sim side by side. It compares every observation field (scans, poses, speeds, yaw rates, collisions, lap counts, lap times) and the done flag at every step. The cars include scripted ones that complete several laps, cars that crash, and random nets, and whole `race()` results are compared too. On success it records a fingerprint of the gym code in `genetic_sim/fast_sim_verified.json` (keep that file in git).
- Before training, both scripts check that fingerprint, then run a quick side-by-side check on the training track on your machine (a few seconds). If the gym code has changed or anything differs, training uses the gym env and prints why. The first line of output says which sim is in use (`Sim: fast ...` or `Sim: GYM ENV ...`), and `summary.json` records it.

After editing anything in `gym/f110_gym` or the env setup in `testing_env.py`, run `--verify` again; until then training uses the slower gym env. Rendering always uses the gym env.

Everything is saved after every generation in `genetic_sim/runs/single_<map>_<timestamp>/`, so Ctrl+C loses at most the generation in progress:

| File | Contents |
|---|---|
| `checkpoint.npz` | Full training state (elites, scores, sigma, generation, RNG). `--resume` continues bit-for-bit as if never stopped |
| `best.npz` | Best car ever, in the usual weights format (works with `replay.py`, `testing_env.py --load`, `load`) |
| `best_stats.json` | Its score, crash, laps, lap times, distance, speeds and the generation it appeared in |
| `best_run.npz` | Replayable clip of its run: pose, speed and commands at every step |
| `best_run.png` / `best_run.gif` | Picture / animation of that run, trail coloured by speed (GIF written when training stops) |
| `history.csv` | One row per generation: best, means, crash rate, sigma, races per second |
| `improvements.csv`, `improvements/` | Every new best ever, with its weights |
| `summary.json` | Totals for the run, written when training stops |

Watch a clip with `clip.py` (no physics needed, it replays the recorded poses):

```
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz             # sim window
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz --speed 3
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz --gif out.gif
python genetic_sim/clip.py genetic_sim/runs/genetic_<timestamp>/best.npz --track Budapest          # record from any weights
```

## Documentation

### Read Write-ups
Formal written documentation for this project can be found in docs/writeups. 
- [Autonomous Car Guidelines](<docs/writeups/Autonomous Car Guidelines.pdf>): UConn FSAE's autonomous vehicle initiative overview
- [CSE 4820 Project Proposal](docs/writeups/CSE_4820_Course_Project_Proposal.pdf): Our team's project proposal (this is also doubling as a class project)
- [CSE 4820 Project Progress Report](docs/writeups/CSE_4820_Course_Project_Progress_report.pdf): Our team's project progress report

### Viewing Doxygen Code Documentation

Open `docs/doxygen/html/index.html` in a browser.

| macOS | Windows (PowerShell) |
|---|---|
| `open docs/doxygen/html/index.html` | `start docs\doxygen\html\index.html` |

You can also double-click `index.html` in Finder or File Explorer. If search or navigation breaks when opened as a local file, serve the folder and visit `http://localhost:8000`:

| macOS | Windows (PowerShell) |
|---|---|
| `python3 -m http.server 8000 --directory docs/doxygen/html` | `python -m http.server 8000 --directory docs\doxygen\html` |

## Troubleshooting

| Issue | Fix |
|---|---|
| `command not found` / "not recognized" (e.g., `git`, `py`, `python3.10`) | Install the missing prerequisite and make sure it is on your `PATH`. `py` only exists on Windows when Python came from python.org. |
| PowerShell: "running scripts is disabled" when activating | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again (or use `activate.bat` in cmd). |
| `Numba needs NumPy 2.3 or less`, or pip fails building `numpy`/`pyglet`/`gym` | The environment is on a Python that is too new. Check `python --version`; recreate it with Python 3.10. |
| `No module named 'gym'` / `f110_gym` | The environment is not active, or `pip install -e .` was not run from the repository root. |
| Folder `gym_env` already exists and has `bin/` instead of `Scripts/` | It was made on Linux/macOS (or WSL). It cannot run on Windows; use another folder name. |
| macOS (Big Sur+) with rendering on: `ImportError: Can't find framework /System/Library/Frameworks/OpenGL.framework` | Run `pip install pyglet==1.5.20`. |
| `f110-gym requires pyglet<1.5, but you have pyglet 1.5.20` | Safe to ignore; the environment should still work. |
| Linux / WSL: GLU or OpenGL library not found (e.g. `ImportError: Library "GLU" not found`) | These are system libraries, not Python packages, so `pip` cannot install them. Run `sudo apt update && sudo apt install -y libglu1-mesa libgl1 libgl1-mesa-dri freeglut3-dev mesa-utils`, then retry. If rendering still fails, try `export LIBGL_ALWAYS_SOFTWARE=1`, and on WSL run `wsl --update` so the display (WSLg) works. |
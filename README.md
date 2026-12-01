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
git clone [https://github.com/uconnformulasae/autonomous-sim-prototype](https://github.com/uconnformulasae/autonomous-sim-prototype)
cd autonomous-sim-prototype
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
| `history.csv`, `generations.csv` | Best and mean fitness per generation, the best car's lap time per track; every car's fitness |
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

### How a race is scored

Every race, in every script, is **one standing-start lap**. All cars start at rest on the start line. Each one drives until it **completes the lap** or **crashes**, and the race ends when every car has stopped or `max_time` runs out. Training doesn't drive past the line, so no time goes to a second lap.

Cars are ranked by one simple rule:

1. **While no car completes the lap**, the car that got **furthest along the track** is the best. Crashing or running out of time makes no difference; only progress counts.
2. **As soon as any car completes the lap**, finishing takes precedence: every finisher beats every non-finisher.
3. **Among finishers**, the **fastest lap** is the best.

The best car of each generation is the parent of the next one.

"Furthest along the track" is measured along the track's centerline, not by distance driven, so weaving doesn't count and driving backwards counts against it. The same measure guards the finish line. The gym counts a lap whenever a car re-enters the narrow start zone, so a car could otherwise U-turn and come straight back for a fake lap. A lap only counts if the car has made at least half a lap of forward progress when it gets there.

The rule is folded into one number per race, its **fitness**, which appears in the logs:

| Result | Fitness |
|---|---|
| Didn't finish | Fraction of the lap driven, from 0 to 1 (e.g. `0.62` = got 62% of the way round) |
| Finished | 1 + the fraction of the race time left when it crossed the line, so above 1, and higher for a faster lap |

Sorting by fitness is exactly the rule above. `run.py` races several tracks per generation and averages a car's fitness over them. Results show each race as `lap 36.53s`, or as how far the car got and how it ended (`62% crash`, `80% time`). The scoring lives in `genetic_sim/scoring.py`.

### 6. Master a single track

`train_map.py` is the specialist counterpart to `run.py`: it races one track over and over, as many generations as fast as it can, to make the car as fast as possible on that track alone. Settings live in `get_single_map_config()` in `config.py`.

```
python genetic_sim/train_map.py                                          # config map, until Ctrl+C
python genetic_sim/train_map.py --map Monza --minutes 30                 # or --gens 500
python genetic_sim/train_map.py --load genetic_sim/runs/genetic_<timestamp>/best.npz   # specialise a generalist
python genetic_sim/train_map.py --resume genetic_sim/runs/single_Budapest_<timestamp>  # continue exactly
```

Each generation keeps only the **single best car** so far, unchanged (it isn't raced again: the sim is deterministic, so its fitness is already known). The other `n - 1` cars are all slightly altered copies of it: its weights plus random noise. If one of them beats the best, it becomes the new best that the next generation is built from. Each child gets its own noise size around an adaptive `sigma`, which grows after a new best and shrinks otherwise to fine-tune, and resets after `stagnation_reset` generations without progress.

Each generation's line shows the **speed factor**: simulated driving time (every car's race time, summed) divided by wall time, e.g. `x2,400 realtime` means 2,400 seconds of driving were simulated per real second. The running average and total hours driven are shown next to it, and logged in `history.csv` and `summary.json`. `run.py` prints the same factor.

**Fast sim.** Training races (`train_map.py` and `run.py`) run in `fast_sim.py`, which steps every car in one compiled loop instead of the gym's per-car Python loop, typically 3–10x faster. It calls the gym's own compiled physics and LiDAR functions and reproduces the gym env bit for bit. Two safeguards keep it trustworthy:

- `python genetic_sim/fast_sim.py --verify` runs the gym env and the fast sim side by side. It compares every observation field (scans, poses, speeds, yaw rates, collisions, lap counts, lap times) and the done flag at every step. The cars include scripted ones that complete several laps, cars that crash, and random nets, and whole `race()` results are compared too. On success it records a fingerprint of the gym code in `genetic_sim/fast_sim_verified.json` (keep that file in git).
- Before training, both scripts check that fingerprint, then run a quick side-by-side check on the training track on your machine (a few seconds). If the gym code has changed or anything differs, training uses the gym env and prints why. The first line of output says which sim is in use (`Sim: fast ...` or `Sim: GYM ENV ...`), and `summary.json` records it.

After editing anything in `gym/f110_gym` or the env setup in `testing_env.py`, run `--verify` again; until then training uses the slower gym env. Rendering always uses the gym env.

Everything is saved after every generation in `genetic_sim/runs/single_<map>_<timestamp>/`, so Ctrl+C loses at most the generation in progress:

| File | Contents |
|---|---|
| `checkpoint.npz` | Full training state (best car, its fitness, sigma, generation, RNG). `--resume` continues bit-for-bit as if never stopped |
| `best.npz` | Best car ever, in the usual weights format (works with `replay.py`, `testing_env.py --load`, `load`) |
| `best_stats.json` | Its fitness, lap time or how far it got, distance, speeds and the generation it appeared in |
| `best_run.npz` | Replayable clip of its run: pose, speed and commands at every step |
| `best_run.png` / `best_run.gif` | Picture / animation of that run, trail coloured by speed (GIF written when training stops) |
| `history.csv` | One row per generation: best, means, crash rate, sigma, races per second |
| `improvements.csv`, `improvements/` | Every new best ever, with its weights |
| `summary.json` | Totals for the run, written when training stops |
| `plots/progress.png` | The progress graph (below), drawn when training stops |

**Progress graph.** When training stops, including with Ctrl+C, `plots/progress.png` shows the best car of each generation. The x-axis is the generation, and there are two lines:

- **Blue** (left axis): the % of the lap the best car completed, for the generations before any car finishes. It climbs to 100% at the generation of the first lap and stops there.
- **Orange** (right axis): the best lap time from that generation on, stepping down as faster cars appear.

The lines never share a generation, which matches what the console shows. A dashed line marks the first lap, and the first and best laps are labelled. If the first lap happens in generation 0, only the lap-time line is drawn; if no car has lapped yet, only the completion line is drawn. The graph needs matplotlib (`pip install matplotlib`). Without it, training is unaffected and the console says how to make the graph later. Remake it for any single-track run, finished or still running:

```
python genetic_sim/plot_run.py genetic_sim/runs/single_Budapest_<timestamp>
```

**Specialist lap times and the general model.** When `train_map.py` finishes, its best car runs a standard **time trial**: one **standing-start lap**, alone, from rest on the start pose. The timer starts at the launch and stops when the car crosses the line again (or the car crashes, or runs out of time: one lap at 4 m/s). Every lap time in the project is measured this way. If that lap beats the track's current reference, the car becomes the track's **specialist**, saved in `genetic_sim/runs/specialists/` (`specialists.json` plus the weights). A slower run never replaces a faster reference. By default specialist races last long enough for one lap at 5 m/s (`max_time: 'auto'`), so the car learns the whole lap it is timed on.

When `run.py` finishes, its final best car runs the same time trial on every track that has a specialist. The specialist is re-run too, so both times come from identical conditions. The gaps are printed and saved as `lap_comparison.csv` in the run folder:

```
Lap times, general model vs track specialists (one standing-start lap each)
  track          set        general  specialist     delta  off pace
  IMS            test        55.20s      36.40s   +18.80s    +51.6%
  general model lapped 1/1 tracks, on average +18.80s (+51.6%) off the specialists
```

A track the general model doesn't lap shows `no lap (crashed at 12 m)`. Compare any saved weights, or list the reference times:

```
python genetic_sim/benchmark.py genetic_sim/runs/genetic_<timestamp>/best.npz
python genetic_sim/benchmark.py --list
```

Watch a clip with `clip.py` (no physics needed, it replays the recorded poses):

```
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz             # sim window
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz --speed 3
python genetic_sim/clip.py genetic_sim/runs/single_Budapest_<timestamp>/best_run.npz --gif out.gif
python genetic_sim/clip.py genetic_sim/runs/genetic_<timestamp>/best.npz --track Budapest          # record from any weights
```

**Head-to-head.** Give `clip.py` several weights files with `--track` and they race each other at once, on top of each other (ghost cars, so they can't collide). `--names` labels them; each car keeps its own colour (orange, light blue, pink, green, in order), with a line in that colour under the title showing its progress, speed and lap time, and at the end who won and by how much. The nets need the same layer sizes.

```
python genetic_sim/clip.py genetic_sim/runs/general_20261130_215836/best.npz genetic_sim/runs/single_BrandsHatch_20261130_194653/best.npz --track BrandsHatch --names John baseline --wait
```

Add `--solo` to race them one at a time instead, in the order given: each car runs alone in its own colour, and with `--wait` the next one waits on its grid. Between races, SPACE brings up the next grid and SPACE again starts it.

```
python genetic_sim/clip.py genetic_sim/runs/general_20261130_215836/improvements/gen_00196.npz genetic_sim/runs/single_BrandsHatch_20261130_194653/best.npz --track BrandsHatch --names John "super john" --solo --wait
```

**Demo races.** `demo.py` replays many cars of one generation racing together in the sim window, which shows how a run improved. By default it plays two races of your latest `train_map.py` run, one after the other: the 20 best cars of generation 0 (random nets that scatter and crash) and the 20 best of generation 50 (a pack of close copies of the best car going round).

Pick the generations with `--gens`, or set your usual choice in `get_demo_config()` in `config.py` (`gens`, `cars`, `pick`, `speed`, `wait`, and `run`). A generation can be a number, a name, or a range:

```
python genetic_sim/demo.py --list                            # the run's key generations, to choose from
python genetic_sim/demo.py --gens 0 50 200                   # these generations, in this order
python genetic_sim/demo.py --gens 0 first-lap best last      # by name
python genetic_sim/demo.py --gens 0:last:50                  # 0, 50, 100, ... and the last (both ends included)
python genetic_sim/demo.py single_BrandsHatch_<timestamp>    # another run: its name in runs/, or a path
python genetic_sim/demo.py --cars 30 --pick sample           # 30 cars of each, as created, not the best
```

`first-lap` is the first generation in which a car finished the lap, `best` is the generation that produced the run's best car, and `last` is the last one. `--list` prints every generation that produced a new best car, with its lap time (or how far round it got), how many cars of that generation finished or crashed, and which generations the names stand for.

Each race waits on its starting grid until you press SPACE, so you can start a screen recorder (OBS, say) first; `--no-wait` starts straight away. The camera follows the cars still racing. Scroll or drag to take it over, and press C to give it back. Racing cars are purple and the leader is orange; a car that finishes the lap turns green, and a crashed car turns grey where it hit. The top of the window shows the generation, the race clock, how many cars are racing, finished and crashed, and at the end the result.

The races are saved as clips in the run's `demo/` folder (`gen000.npz`, `gen050.npz`, ...), with a csv per race listing each car's rank in its generation, fitness, outcome and lap time. Choosing a generation whose clip is already saved (same number of cars and pick) replays it straight away instead of racing it again, so trying different sets only races the new generations; `--fresh` races them all again. `--speed 2` doubles the playback speed, and `--no-play` saves the clips without opening the window. `clip.py` also replays saved clips, several at once: `python genetic_sim/clip.py <run>/demo/gen000.npz <run>/demo/gen050.npz --wait`.

The cars are the exact cars from training; nothing is retrained. Training uses the same amount of randomness every generation whatever the results, so `demo.py` rebuilds any generation from the run's `config.json`, `history.csv` and `improvements/` folder. It then races the whole generation and checks it against that generation's row in `history.csv`; the console says whether it matches exactly. Most of a generation is bad copies of the best car, so 20 random cars (`--pick sample`) mostly crash early, even late in a run.

### Everything is saved in the run folder

You never need to keep the terminal open or scroll back. Every script writes what it prints
(settings, each generation, test results, the lap-time comparison, the final summary, warnings,
and the error if it crashes) to a text file in the folder it creates, flushed line by line so
it is complete even after Ctrl+C:

| script | saved to |
|---|---|
| `run.py` | `runs/genetic_<timestamp>/console.txt`, plus `lap_comparison.txt/.csv` |
| `run.py --grid` | `runs/gridsearch_<timestamp>/console.txt` |
| `train_map.py` | `runs/single_<map>_<timestamp>/console.txt` (a resumed run appends under a new header), plus `plots/progress.png` |
| `testing_env.py` | `runs/<map>_<timestamp>/console.txt` |
| `replay.py` | `replay_<name>_<timestamp>.txt` beside the weights (with the `.csv`) |
| `benchmark.py` | `lap_comparison_<timestamp>.txt/.csv` and `..._console.txt` beside the weights |
| `fast_sim.py --verify` | `runs/verify_<timestamp>/console.txt` |
| `demo.py` | `runs/single_<map>_<timestamp>/demo/console.txt`, plus the race clips and their csvs |
| `clip.py --gif out.gif` | `out.txt` beside the gif |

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
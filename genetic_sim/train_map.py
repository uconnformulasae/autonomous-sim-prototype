"""
@file train_map.py
@brief Single-track evolution: run generation after generation on ONE map to master it.

run.py trains a generalist that has to drive every track. This pipeline does
the opposite: it races one track over and over, as many generations as fast as
it can, to make the car as good as possible on that track alone. Start it from
random nets, or from a generalist trained by run.py (config: load) and let it
specialise.

The algorithm, each generation:

    best        the single best car ever seen, kept unchanged. It is NOT raced
                again: the sim is deterministic, so its fitness is known.
    children    n - 1 new cars, every one a slightly altered copy of the best:
                its weights plus Gaussian noise. Each child draws its own noise
                size, sigma * exp(sigma_spread * N(0, 1)), so every generation
                tries both fine and bold changes around the best.
    selection   if a child beats the best, it becomes the new best (a tie keeps
                the old one). The best car can never get worse.
    sigma       grows (sigma_grow) after a generation that beats the best ever,
                shrinks (sigma_decay) after one that does not, so it zooms in to
                fine-tune; after stagnation_reset generations without a new best
                it jumps back to the starting sigma to escape a dead end.

Cars are ranked by scoring.py's rule: a completed lap beats no lap, the
fastest lap wins among finishers, and the furthest along the track wins while
no car finishes. Every race is one standing-start lap.

Outputs, in runs/single_<map>_<timestamp>/ (saved every generation, so Ctrl+C
or a crash loses at most the generation in progress):
    config.json        settings used (also lets replay.py find the track)
    checkpoint.npz     full training state: the best car, its fitness and result,
                       sigma, generation, RNG state. --resume continues from it exactly.
    best.npz           best car ever, weights.npz format (replay.py, testing_env.py --load,
                       or `load` in config / run.py --resume to train further)
    best_stats.json    that car's stats: fitness, lap time or progress, distance, speeds, generation
    best_run.npz       replayable clip of its run (see clip.py): pose, speed and
                       commands at every step, plus the weights
    best_run.png       picture of that run, trail coloured by speed
    best_run.gif       animation of that run (written when training stops)
    history.csv        one row per generation: best, means, crash rate, sigma, speed
    improvements.csv   one row per new best ever
    improvements/      weights of every new best ever (gen_XXXXX.npz)
    summary.json       totals for the whole run, written when training stops
    plots/progress.png the best car by generation: % of the lap completed until the first
                       lap, then lap time (needs matplotlib; remake it with plot_run.py)

    python train_map.py                                  # settings from config.get_single_map_config()
    python train_map.py --map Monza --minutes 30
    python train_map.py --load runs/genetic_<run>/best.npz   # specialise a generalist
    python train_map.py --resume runs/single_Budapest_<ts>   # continue a run exactly where it stopped
    python train_map.py --resume runs/single_Budapest_<ts> --gens 200

    python clip.py runs/single_Budapest_<ts>/best_run.npz            # watch the best run
    python clip.py runs/single_Budapest_<ts>/best_run.npz --gif x.gif
"""

import argparse
import csv
import json
import os
import time
import warnings

# One BLAS thread per process (see run.py). Set before numpy loads; workers inherit it.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np

from clip import record_run, render_gif, save_clip, play
from scoring import describe
from benchmark import (format_trial, TRAIN_LAP_SPEED, lap_time_at, time_trial, track_length,
                       update_specialist)
from config import get_single_map_config
from fast_sim import check_before_training
from nn_controller import HERE, SPEED_MAX, NNController, load_tracks
from parallel import Racer
from runlog import attach, capture
from testing_env import TIMESTEP, load_population, make_population, write_population

HISTORY_HEADER = ['gen', 'best_ever', 'gen_best', 'pop_mean', 'pop_median', 'crash_rate', 'lap_rate',
                  'sigma', 'best_lap_s', 'best_progress_pct', 'best_distance_m', 'best_sim_time_s', 'best_crashed',
                  'best_median_speed_mps', 'races', 'wall_s', 'races_per_s', 'sim_s', 'speed_factor',
                  'total_drive_h', 'avg_speed_factor', 'improved']
IMPROVE_HEADER = ['gen', 'fitness', 'lap_time_s', 'progress_pct', 'distance_m', 'sim_time_s', 'crashed', 'median_speed_mps',
                  'sigma', 'elapsed_s']


def fail(msg):
    """@brief Exit with a config error message."""
    raise SystemExit(f'config error: {msg}')


# ----------------------------------------------------------------------------- the algorithm

class State:
    """@brief Everything needed to continue training exactly: saved as checkpoint.npz."""

    def __init__(self, best, fitness, result, sigma, rng, hidden):
        self.best = best              # (P,) best car ever (None before generation 0)
        self.fitness = fitness        # its fitness (scoring.py)
        self.result = result          # its race result dict
        self.sigma = sigma
        self.rng = rng
        self.hidden = tuple(int(h) for h in hidden)
        self.gen = 0                  # generations finished
        self.stagnant = 0             # generations since the last new best
        self.best_gen = 0             # generation the current best was found in
        self.races = 0                # car-races run so far
        self.wall = 0.0               # training seconds so far (over all sessions)
        self.sim_seconds = 0.0        # simulated driving seconds so far, summed over every car raced

    def save(self, path):
        """@brief Write the state atomically."""
        net = NNController(hidden=self.hidden).net
        layer_sizes = [net.weights[0].shape[0]] + [W.shape[1] for W in net.weights]
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, best=self.best, fitness=self.fitness, result=json.dumps(self.result),
                 sigma=self.sigma, rng=json.dumps(self.rng.bit_generator.state), layer_sizes=layer_sizes,
                 gen=self.gen, stagnant=self.stagnant, best_gen=self.best_gen, races=self.races,
                 wall=self.wall, sim_seconds=self.sim_seconds)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        """@brief Read a state written by save()."""
        d = np.load(path)
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(str(d['rng']))
        if 'best' in d.files:
            best, fitness, result = d['best'], float(d['fitness']), json.loads(str(d['result']))
        else:  # checkpoint from the earlier several-elites version: keep its best
            best, fitness, result = d['elites'][0], float(d['fitness'][0]), json.loads(str(d['results']))[0]
        s = cls(best, fitness, result, float(d['sigma']), rng, d['layer_sizes'][1:-1])
        s.gen, s.stagnant, s.best_gen = int(d['gen']), int(d['stagnant']), int(d['best_gen'])
        s.races, s.wall = int(d['races']), float(d['wall'])
        s.sim_seconds = float(d['sim_seconds']) if 'sim_seconds' in d.files else 0.0
        return s


def make_children(best, m, sigma, args, rng):
    """@brief m slightly altered copies of the best car.

    @param best  (P,) the best car's weights.
    @param m     Number of children.
    @param sigma Current noise std.
    @param args  Settings.
    @param rng   numpy Generator.
    @return ndarray (m, P).
    """
    scales = sigma * np.exp(args.sigma_spread * rng.standard_normal(m))
    noise = rng.standard_normal((m, best.size)) * scales[:, None]
    if args.mutation_rate < 1.0:
        noise *= rng.random((m, best.size)) < args.mutation_rate
    return best[None, :] + noise


def select(state, pop, fit, results):
    """@brief Make the best newly raced car the best ever if it beats the current one.

    A tie keeps the current best (and among the new cars, the first one).

    @return bool Whether the best ever improved.
    """
    i = int(np.argmax(fit))
    if state.best is not None and fit[i] <= state.fitness:
        return False
    state.best, state.fitness, state.result = pop[i].copy(), float(fit[i]), results[i]
    return True


def initial_population(args, rng):
    """@brief Generation 0: random nets, or the cars of a saved file plus mutants of them.

    @return tuple (population (n, P), hidden layer sizes).
    """
    if args.load:
        saved, _ = load_population(args.load)
        seeds = np.stack([c.net.get_params() for c in saved])[:args.n]
        hidden = tuple(W.shape[1] for W in saved[0].net.weights[:-1])
        extra = args.n - len(seeds)
        if extra > 0:
            mutants = seeds[rng.integers(len(seeds), size=extra)]
            mutants = mutants + rng.normal(0.0, args.sigma, size=mutants.shape)
            seeds = np.concatenate([seeds, mutants])
        return seeds, hidden
    controllers, _ = make_population(args.n, args.seed)
    hidden = tuple(W.shape[1] for W in controllers[0].net.weights[:-1])
    return np.stack([c.net.get_params() for c in controllers]), hidden


# ----------------------------------------------------------------------------- run folder

def new_run_dir(track):
    """@brief Create runs/single_<track>_<timestamp>/ (with a suffix if it already exists)."""
    base = os.path.join(HERE, 'runs', f'single_{track.replace(" ", "")}_{time.strftime("%Y%m%d_%H%M%S")}')
    run_dir, suffix = base, 0
    while True:
        try:
            os.makedirs(run_dir)
            os.makedirs(os.path.join(run_dir, 'improvements'))
            return run_dir
        except FileExistsError:
            suffix += 1
            run_dir = f'{base}_{suffix}'


def append_csv(path, header, row):
    """@brief Append a row, writing the header first if the file is new."""
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def write_json(path, obj):
    """@brief Write JSON atomically."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, path)


def save_best(run_dir, state, args, elapsed):
    """@brief Write best.npz, best_stats.json and the improvement records for a new best ever."""
    best = state.best
    write_population(os.path.join(run_dir, 'best.npz'), best[None, :], state.hidden)
    write_population(os.path.join(run_dir, 'improvements', f'gen_{state.gen:05d}.npz'), best[None, :],
                     state.hidden)
    r = state.result
    stats_path = os.path.join(run_dir, 'best_stats.json')
    write_json(stats_path, {'track': args.map, 'generation': state.gen, **r,
                            'clip': 'not recorded yet (recorded every clip_every generations and at the end)'})
    append_csv(os.path.join(run_dir, 'improvements.csv'), IMPROVE_HEADER,
               [state.gen, round(state.fitness, 6), r['lap_time_s'], r['progress_pct'], r['distance_m'], r['sim_time_s'],
                int(r['crashed']), r['median_speed_mps'], round(state.sigma, 5), round(elapsed, 1)])


class ClipRecorder:
    """@brief Records the best car's run as a clip (trajectory, PNG, and GIF on demand)."""

    def __init__(self, run_dir, args, all_tracks):
        self.run_dir, self.args, self.all_tracks = run_dir, args, all_tracks
        self.env = None
        self.fast = False           # record with the same sim training uses (set in main)
        self.sim = 'gym env'
        self.recorded_gen = None   # generation of the best car last recorded
        self.last_gen = -10 ** 9   # generation a clip was last recorded at

    def due(self, state):
        """@brief Whether a new best is waiting and clip_every generations have passed."""
        return state.best_gen != self.recorded_gen and state.gen - self.last_gen >= self.args.clip_every

    def record(self, state, gif=False):
        """@brief Re-drive the best car alone, save best_run.npz/.png (and .gif), update best_stats.json.

        @return dict The run's stats from the recording.
        """
        args = self.args
        clip, result, self.env = record_run(state.best, state.hidden, args.map, self.all_tracks,
                                            int(args.max_time / TIMESTEP), self.env, fast=self.fast)
        expected = state.fitness
        if abs(result['fitness'] - expected) > 1e-6:
            print(f'WARNING: the recorded run got fitness {result["fitness"]} but training saw {expected}; '
                  f'the sim is not deterministic on this machine, so the clip may differ slightly.')
        title = f'gen {state.best_gen}  {describe(result)}'
        save_clip(os.path.join(self.run_dir, 'best_run.npz'), clip)
        render_gif(clip, os.path.join(self.run_dir, 'best_run.gif') if gif else None,
                   fps=args.clip_fps, speed=args.clip_speed, width=args.clip_width,
                   png_path=os.path.join(self.run_dir, 'best_run.png'), title=title)
        write_json(os.path.join(self.run_dir, 'best_stats.json'),
                   {'track': args.map, 'generation': state.best_gen, **result,
                    'clip': 'best_run.npz' + (', best_run.gif' if gif else '') + ', best_run.png'})
        self.recorded_gen, self.last_gen = state.best_gen, state.gen
        return result


# ----------------------------------------------------------------------------- training loop

def log_generation(run_dir, state, pop_fit, pop_res, improved, races, wall, sim_s):
    """@brief Print the generation's line and append it to history.csv.

    The speed factor is simulated driving time over wall time: every car's race
    time (up to its crash or max_time) summed, divided by the generation's wall
    time. x1000 means 1000 seconds of driving were simulated per real second.
    """
    b = state.result
    crash_rate = float(np.mean([r['crashed'] for r in pop_res]))
    lap_rate = float(np.mean([r['laps'] for r in pop_res]))
    gen_best = float(pop_fit.max())
    print(f'gen {state.gen:5d}  best {describe(b):>13s}{"*" if improved else " "} (gen {state.best_gen})  '
          f'fitness {state.fitness:.4f}  this gen {gen_best:.4f}  lapped {lap_rate:4.0%}  crash {crash_rate:4.0%}  '
          f'sigma {state.sigma:.4f}  |  {wall:5.1f}s  x{sim_s / wall:,.0f} realtime '
          f'(avg x{state.sim_seconds / state.wall:,.0f}, {state.sim_seconds / 3600:,.1f} h driven)', flush=True)
    append_csv(os.path.join(run_dir, 'history.csv'), HISTORY_HEADER, [
        state.gen, round(state.fitness, 6), round(gen_best, 6), round(float(pop_fit.mean()), 6),
        round(float(np.median(pop_fit)), 6), round(crash_rate, 4), round(lap_rate, 4), round(state.sigma, 6),
        b['lap_time_s'], b['progress_pct'], b['distance_m'], b['sim_time_s'], int(b['crashed']), b['median_speed_mps'], races, round(wall, 3),
        round(races / wall, 1), round(sim_s, 2), round(sim_s / wall, 1), round(state.sim_seconds / 3600, 4),
        round(state.sim_seconds / state.wall, 1), int(improved)])


def adapt_sigma(state, improved, args):
    """@brief Grow sigma after a new best, shrink it otherwise; reset it after long stagnation."""
    if improved:
        state.stagnant = 0
        state.sigma *= args.sigma_grow
    else:
        state.stagnant += 1
        state.sigma *= args.sigma_decay
        if args.stagnation_reset and state.stagnant % args.stagnation_reset == 0:
            state.sigma = args.sigma
            print(f'      no new best for {state.stagnant} generations: sigma reset to {args.sigma}')
    state.sigma = float(np.clip(state.sigma, args.sigma_min, args.sigma_max))


def train(racer, args, run_dir, state, all_tracks, recorder):
    """@brief Evolve until max_gens / max_minutes / Ctrl+C. Saves after every generation.

    @param state None to start from generation 0, or a State to continue.
    @return State The latest state (None if generation 0 never finished).
    """
    map_path, start_pose = all_tracks[args.map]
    max_steps = int(args.max_time / TIMESTEP)
    session_start = time.time()
    gens_done = 0
    while True:
        if args.max_gens is not None and gens_done >= args.max_gens:
            print(f'Reached {args.max_gens} generations.')
            return state
        if args.max_minutes is not None and time.time() - session_start >= args.max_minutes * 60:
            print(f'Reached {args.max_minutes} minutes.')
            return state

        start = time.time()
        if state is None:  # generation 0
            rng = np.random.default_rng(args.seed)
            pop, hidden = initial_population(args, rng)
            state = State(None, None, None, args.sigma, rng, hidden)
            gen_label = 0
        else:
            pop = make_children(state.best, args.n - 1, state.sigma, args, state.rng)
            gen_label = state.gen + 1

        # The cache key never changes, so each worker builds its env for this track once.
        per_track = racer.race(('single', args.map), [args.map], all_tracks, pop, state.hidden, max_steps)
        pop_res = per_track[args.map]
        pop_fit = np.array([r['fitness'] for r in pop_res], dtype=np.float64)

        improved = select(state, pop, pop_fit, pop_res)
        state.gen = gen_label
        if improved:
            state.best_gen = state.gen
        if state.gen > 0:  # generation 0 has nothing to compare against
            adapt_sigma(state, improved, args)
        wall = time.time() - start
        sim_s = float(sum(r['sim_time_s'] for r in pop_res))  # driving time simulated this generation
        state.races += len(pop)
        state.sim_seconds += sim_s
        state.wall += wall
        gens_done += 1

        # Weights and state first: a logging failure must never cost the trained car.
        state.save(os.path.join(run_dir, 'checkpoint.npz'))
        if improved:
            save_best(run_dir, state, args, state.wall)
        log_generation(run_dir, state, pop_fit, pop_res, improved, len(pop), wall, sim_s)
        if recorder.due(state):
            r = recorder.record(state)
            print(f'      clip saved: best car of gen {state.best_gen}, {describe(r)}')


def finish(run_dir, args, state, recorder):
    """@brief Record the final best run (clip + GIF) and write summary.json."""
    if state is None:
        print('Stopped before generation 0 finished; nothing to save.')
        return
    print('\nRecording the best run' + (' and rendering best_run.gif (Ctrl+C to skip the GIF)...'
                                        if args.gif else '...'))
    result = None
    try:
        result = recorder.record(state, gif=args.gif)
    except KeyboardInterrupt:
        print('GIF skipped. Make it later with: python clip.py '
              f'{os.path.join(run_dir, "best_run.npz")} --gif {os.path.join(run_dir, "best_run.gif")}')
        result = recorder.record(state, gif=False) if recorder.recorded_gen != state.best_gen else None
    trial = time_trial(state.best, state.hidden, args.map, recorder.all_tracks, recorder.fast)
    became, ref = update_specialist(args.map, state.best, state.hidden, trial,
                                    {'run_dir': run_dir, 'generation': state.best_gen,
                                     'fitness': state.fitness})
    summary = {'track': args.map, 'generations': state.gen + 1, 'car_races': state.races,
               'training_wall_s': round(state.wall, 1),
               'races_per_s': round(state.races / max(state.wall, 1e-9), 1),
               'simulated_drive_hours': round(state.sim_seconds / 3600, 3),
               'avg_speed_factor': round(state.sim_seconds / max(state.wall, 1e-9), 1),
               'best_generation': state.best_gen, 'best_fitness': state.fitness,
               'final_sigma': state.sigma, 'sim': recorder.sim,
               'best_result': result or state.result, 'time_trial': trial,
               'specialist_reference': 'this run' if became else ref.get('run_dir')}
    write_json(os.path.join(run_dir, 'summary.json'), summary)
    b = summary['best_result']
    print(f'\n{state.gen + 1} generations, {state.races} races in {state.wall / 60:.1f} min '
          f'({summary["races_per_s"]} races/s).\n{summary["simulated_drive_hours"]:,.1f} hours of driving simulated, '
          f'x{summary["avg_speed_factor"]:,.0f} realtime on average.\nBest car (gen {state.best_gen}): '
          f'{describe(b)}, fitness {state.fitness:.4f}, {b["distance_m"]:.1f} m driven\nSaved in {run_dir}')
    print(f'Time trial (one standing-start lap): {format_trial(trial)}')
    if became:
        print(f'New {args.map} specialist reference (runs/specialists), used by run.py lap comparisons.')
    else:
        print(f'Kept the existing {args.map} specialist (lap {format_trial(ref)}, {ref.get("run_dir")}): '
              'it is faster.')
    save_progress_graph(run_dir)


def save_progress_graph(run_dir):
    """@brief Draw plots/progress.png from history.csv. A missing matplotlib or a plotting
    error is reported and skipped: the run's data is already saved either way."""
    try:
        from plot_run import make_plots
        out = make_plots(run_dir)
        if out:
            print(f'Progress graph: {os.path.join(out, "progress.png")}')
    except ImportError:
        print('Progress graph skipped: matplotlib is not installed (pip install matplotlib). '
              f'Make it later with: python plot_run.py {run_dir}')
    except Exception as e:  # noqa: BLE001, a plot must never cost the run its summary
        print(f'Progress graph failed ({type(e).__name__}: {e}). Try: python plot_run.py {run_dir}')


# ----------------------------------------------------------------------------- entry point

def check_config(args, all_tracks):
    """@brief Validate the settings."""
    if args.map not in all_tracks:
        fail(f'unknown map {args.map!r}; choose from: {", ".join(all_tracks)}')
    if args.n < 2:
        fail('n must be at least 2 (the best car plus at least one altered copy)')
    if args.load and not os.path.exists(args.load):
        fail(f'load file not found: {args.load}')
    if not isinstance(args.max_time, (int, float)) or args.max_time <= 0:
        fail("max_time must be a number of seconds or 'auto'")
    if not 0 < args.sigma_min <= args.sigma <= args.sigma_max:
        fail('need 0 < sigma_min <= sigma <= sigma_max')


def main():
    """@brief Start a new single-map run, or resume one."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--map', help='track to master (overrides config)')
    parser.add_argument('--load', metavar='WEIGHTS', help='start from saved weights (overrides config)')
    parser.add_argument('--resume', metavar='RUN_DIR', help='continue a run folder from its checkpoint.npz')
    parser.add_argument('--gens', type=int, help='stop after this many generations (this session)')
    parser.add_argument('--minutes', type=float, help='stop after this many minutes (this session)')
    parser.add_argument('--workers', type=int, help='worker processes (0: 75%% of CPU threads)')
    parser.add_argument('--no-gif', action='store_true', help='skip rendering best_run.gif at the end')
    parser.add_argument('--show', action='store_true', help='play the best run in the sim window at the end')
    cli = parser.parse_args()
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')
    capture()  # everything printed also goes to console.txt in the run folder

    state = None
    if cli.resume:
        run_dir = os.path.abspath(cli.resume.rstrip('/\\'))
        if run_dir.endswith('.npz'):
            run_dir = os.path.dirname(run_dir)
        ckpt = os.path.join(run_dir, 'checkpoint.npz')
        if not os.path.exists(ckpt):
            fail(f'no checkpoint.npz in {run_dir}')
        with open(os.path.join(run_dir, 'config.json')) as f:
            cfg = json.load(f)
        if cli.map or cli.load:
            fail('--resume continues the same track and population; --map / --load start a new run')
        state = State.load(ckpt)
        print(f'Resuming {run_dir} after generation {state.gen} (best {state.fitness:.1f}, '
              f'sigma {state.sigma:.4f})')
    else:
        cfg = get_single_map_config()
        if cli.map:
            cfg['map'] = cli.map
        if cli.load:
            cfg['load'] = os.path.abspath(cli.load)
        run_dir = None
    # Stop limits apply to this session: a resumed run ignores the old ones unless given again.
    if cli.resume:
        cfg['max_gens'] = cfg['max_minutes'] = None
    if cli.gens is not None:
        cfg['max_gens'] = cli.gens
    if cli.minutes is not None:
        cfg['max_minutes'] = cli.minutes
    if cli.workers is not None:
        cfg['workers'] = cli.workers
    if cli.no_gif:
        cfg['gif'] = False
    if cli.show:
        cfg['show'] = True
    args = argparse.Namespace(**{**get_single_map_config(), **cfg})

    all_tracks = load_tracks()
    if args.max_time == 'auto':
        args.max_time = lap_time_at(args.map, all_tracks, TRAIN_LAP_SPEED)
    check_config(args, all_tracks)
    one_lap = track_length(args.map, all_tracks) / SPEED_MAX
    if args.max_time < one_lap:
        print(f'NOTE: {args.max_time:g}s races are too short to finish a lap of {args.map} even at full '
              f'speed (needs {one_lap:.0f}s), so this run will produce no lap times.')
    if run_dir is None:
        run_dir = new_run_dir(args.map)
        write_json(os.path.join(run_dir, 'config.json'), {**vars(args), 'track': args.map,
                                                          'test_tracks': [args.map]})
    attach(run_dir)
    recorder = ClipRecorder(run_dir, args, all_tracks)
    if state is not None:
        recorder.recorded_gen = state.best_gen if os.path.exists(os.path.join(run_dir, 'best_run.npz')) else None

    print(f'Run: {run_dir}\nTrack {args.map}: {args.n} cars per generation (the best car kept, '
          f'{args.n - 1} altered copies of it), {args.max_time:g}s races, ranked by lap time, '
          'or by progress along the track while no car finishes\n'
          'Stops at: ' + ' or '.join(([f'{args.max_gens} generations'] if args.max_gens else []) +
                                     ([f'{args.max_minutes:g} minutes'] if args.max_minutes else []) +
                                     ['Ctrl+C']))
    try:
        fast = check_before_training([args.map], all_tracks)
        recorder.fast, recorder.sim = fast, 'fast sim (verified)' if fast else 'gym env'
        with Racer(args.workers, args.n, fast=fast) as racer:
            print(f'{racer.describe(args.n - 1, 1)}\n')
            state = train(racer, args, run_dir, state, all_tracks, recorder)
    except KeyboardInterrupt:
        # train() keeps `state` only in its own frame; the checkpoint on disk is the truth.
        print('\nStopped. Everything up to the last finished generation is saved.')
        ckpt = os.path.join(run_dir, 'checkpoint.npz')
        state = State.load(ckpt) if os.path.exists(ckpt) else None
    finish(run_dir, args, state, recorder)
    if args.show and state is not None:
        from clip import load_clip
        play(load_clip(os.path.join(run_dir, 'best_run.npz')))


if __name__ == '__main__':
    main()

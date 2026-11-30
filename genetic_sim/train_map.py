"""
@file train_map.py
@brief Single-track evolution: run generation after generation on ONE map to master it.

run.py trains a generalist that has to drive every track. This pipeline does
the opposite: it races one track over and over, as many generations as fast as
it can, to make the car as good as possible on that track alone. Start it from
random nets, or from a generalist trained by run.py (config: load) and let it
specialise.

The algorithm, each generation:

    elites      the best `elites` cars ever seen, kept unchanged. They are NOT
                raced again: the sim is deterministic, so their scores are known.
    children    n - elites new cars. Each picks an elite parent (better elites
                more often), optionally mixes in a second elite's weights
                (crossover_rate), then adds Gaussian noise. Each child draws its
                own noise size, sigma * exp(sigma_spread * N(0, 1)), so every
                generation tries both fine and bold changes.
    selection   elites + children are ranked by score_metric; the top `elites`
                become the next elites. The best car can never get worse.
    sigma       grows (sigma_grow) after a generation that beats the best ever,
                shrinks (sigma_decay) after one that does not, so it zooms in to
                fine-tune; after stagnation_reset generations without a new best
                it jumps back to the starting sigma to escape a dead end.

Cars are ranked by the raw score on the track (not combine_scores(), whose
floor would make every early crash tie).

Outputs, in runs/single_<map>_<timestamp>/ (saved every generation, so Ctrl+C
or a crash loses at most the generation in progress):
    config.json        settings used (also lets replay.py find the track)
    checkpoint.npz     full training state: elites and their scores and results,
                       sigma, generation, RNG state. --resume continues from it exactly.
    best.npz           best car ever, weights.npz format (replay.py, testing_env.py --load,
                       or `load` in config / run.py --resume to train further)
    best_stats.json    that car's stats: score, laps, lap times, distance, speeds, generation
    best_run.npz       replayable clip of its run (see clip.py): pose, speed and
                       commands at every step, plus the weights
    best_run.png       picture of that run, trail coloured by speed
    best_run.gif       animation of that run (written when training stops)
    history.csv        one row per generation: best, means, crash rate, sigma, speed
    improvements.csv   one row per new best ever
    improvements/      weights of every new best ever (gen_XXXXX.npz)
    summary.json       totals for the whole run, written when training stops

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
from config import get_single_map_config
from fast_sim import check_before_training
from nn_controller import HERE, NNController, load_tracks
from parallel import Racer
from testing_env import TIMESTEP, load_population, make_population, write_population

HISTORY_HEADER = ['gen', 'best_ever', 'gen_best', 'elite_mean', 'pop_mean', 'pop_median', 'crash_rate',
                  'sigma', 'best_laps', 'best_distance_m', 'best_sim_time_s', 'best_crashed',
                  'best_median_speed_mps', 'races', 'wall_s', 'races_per_s', 'sim_s', 'speed_factor',
                  'total_drive_h', 'avg_speed_factor', 'improved']
IMPROVE_HEADER = ['gen', 'fitness', 'laps', 'distance_m', 'sim_time_s', 'crashed', 'median_speed_mps',
                  'sigma', 'elapsed_s']


def fail(msg):
    """@brief Exit with a config error message."""
    raise SystemExit(f'config error: {msg}')


# ----------------------------------------------------------------------------- the algorithm

class State:
    """@brief Everything needed to continue training exactly: saved as checkpoint.npz."""

    def __init__(self, elites, fitness, results, sigma, rng, hidden):
        self.elites = elites          # (k, P) best cars ever, best first
        self.fitness = fitness        # (k,) their scores
        self.results = results        # their race result dicts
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
        np.savez(tmp, elites=self.elites, fitness=self.fitness, results=json.dumps(self.results),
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
        s = cls(d['elites'], d['fitness'], json.loads(str(d['results'])), float(d['sigma']), rng,
                d['layer_sizes'][1:-1])
        s.gen, s.stagnant, s.best_gen = int(d['gen']), int(d['stagnant']), int(d['best_gen'])
        s.races, s.wall = int(d['races']), float(d['wall'])
        s.sim_seconds = float(d['sim_seconds']) if 'sim_seconds' in d.files else 0.0
        return s


def make_children(elites, m, sigma, args, rng):
    """@brief m new cars bred from the elites.

    @param elites (k, P) parents, best first.
    @param m      Number of children.
    @param sigma  Current noise std.
    @param args   Settings.
    @param rng    numpy Generator.
    @return ndarray (m, P).
    """
    k, P = elites.shape
    w = np.log(k + 0.5) - np.log(np.arange(1, k + 1))  # rank weights: the best elite is picked most
    w /= w.sum()
    children = elites[rng.choice(k, size=m, p=w)].copy()
    if args.crossover_rate > 0 and k > 1:
        cross = np.flatnonzero(rng.random(m) < args.crossover_rate)
        if len(cross):
            mates = elites[rng.choice(k, size=len(cross), p=w)]
            take = rng.random((len(cross), P)) < 0.5
            children[cross] = np.where(take, mates, children[cross])
    scales = sigma * np.exp(args.sigma_spread * rng.standard_normal(m))
    noise = rng.standard_normal((m, P)) * scales[:, None]
    if args.mutation_rate < 1.0:
        noise *= rng.random((m, P)) < args.mutation_rate
    children += noise
    return children


def select(state, pop, fit, results, k):
    """@brief Keep the best k of the current elites and the newly raced cars.

    Ties go to the older car (elites first), so an unchanged best stays put.

    @return bool Whether the best ever improved.
    """
    all_params = np.concatenate([state.elites, pop]) if len(state.elites) else pop
    all_fit = np.concatenate([state.fitness, fit]) if len(state.fitness) else fit
    all_res = list(state.results) + list(results)
    order = np.argsort(-all_fit, kind='stable')[:k]
    improved = len(state.fitness) == 0 or all_fit[order[0]] > state.fitness[0]
    state.elites, state.fitness = all_params[order], all_fit[order]
    state.results = [all_res[i] for i in order]
    return bool(improved)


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
    best = state.elites[0]
    write_population(os.path.join(run_dir, 'best.npz'), best[None, :], state.hidden)
    write_population(os.path.join(run_dir, 'improvements', f'gen_{state.gen:05d}.npz'), best[None, :],
                     state.hidden)
    r = state.results[0]
    stats_path = os.path.join(run_dir, 'best_stats.json')
    write_json(stats_path, {'track': args.map, 'generation': state.gen, 'fitness': float(state.fitness[0]),
                            'score_metric': args.score_metric, **r,
                            'clip': 'not recorded yet (recorded every clip_every generations and at the end)'})
    append_csv(os.path.join(run_dir, 'improvements.csv'), IMPROVE_HEADER,
               [state.gen, round(float(state.fitness[0]), 3), r['laps'], r['distance_m'], r['sim_time_s'],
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
        clip, result, self.env = record_run(state.elites[0], state.hidden, args.map, self.all_tracks,
                                            int(args.max_time / TIMESTEP), self.env, fast=self.fast)
        expected = float(state.fitness[0])
        if abs(result[args.score_metric] - expected) > 1e-6 * max(1.0, abs(expected)):
            print(f'WARNING: the recorded run scored {result[args.score_metric]} but training saw {expected}; '
                  f'the sim is not deterministic on this machine, so the clip may differ slightly.')
        title = f'gen {state.best_gen}  {args.score_metric} {expected:.1f}'
        save_clip(os.path.join(self.run_dir, 'best_run.npz'), clip)
        render_gif(clip, os.path.join(self.run_dir, 'best_run.gif') if gif else None,
                   fps=args.clip_fps, speed=args.clip_speed, width=args.clip_width,
                   png_path=os.path.join(self.run_dir, 'best_run.png'), title=title)
        write_json(os.path.join(self.run_dir, 'best_stats.json'),
                   {'track': args.map, 'generation': state.best_gen, 'fitness': expected,
                    'score_metric': args.score_metric, **result,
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
    b = state.results[0]
    crash_rate = float(np.mean([r['crashed'] for r in pop_res]))
    gen_best = float(pop_fit.max())
    print(f'gen {state.gen:5d}  best {state.fitness[0]:9.1f}{"*" if improved else " "} (gen {state.best_gen})  '
          f'this gen {gen_best:9.1f}  mean {pop_fit.mean():9.1f}  crash {crash_rate:4.0%}  '
          f'sigma {state.sigma:.4f}  | best: {"crash" if b["crashed"] else "ok   "} laps {b["laps"]} '
          f'{b["distance_m"]:7.1f}m  {wall:5.1f}s  x{sim_s / wall:,.0f} realtime '
          f'(avg x{state.sim_seconds / state.wall:,.0f}, {state.sim_seconds / 3600:,.1f} h driven)', flush=True)
    append_csv(os.path.join(run_dir, 'history.csv'), HISTORY_HEADER, [
        state.gen, round(float(state.fitness[0]), 3), round(gen_best, 3),
        round(float(state.fitness.mean()), 3), round(float(pop_fit.mean()), 3),
        round(float(np.median(pop_fit)), 3), round(crash_rate, 4), round(state.sigma, 6), b['laps'],
        b['distance_m'], b['sim_time_s'], int(b['crashed']), b['median_speed_mps'], races, round(wall, 3),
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
            state = State(np.empty((0, pop.shape[1])), np.empty(0), [], args.sigma, rng, hidden)
            gen_label = 0
        else:
            pop = make_children(state.elites, args.n - len(state.elites), state.sigma, args, state.rng)
            gen_label = state.gen + 1

        # The cache key never changes, so each worker builds its env for this track once.
        per_track = racer.race(('single', args.map), [args.map], all_tracks, pop, state.hidden, max_steps)
        pop_res = per_track[args.map]
        pop_fit = np.array([r[args.score_metric] for r in pop_res], dtype=np.float64)

        improved = select(state, pop, pop_fit, pop_res, args.elites)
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
            laps = ', '.join(f'{t:.2f}s' for t in r['lap_times_s']) or 'none'
            print(f'      clip saved: best car of gen {state.best_gen}, laps done in {laps}')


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
    summary = {'track': args.map, 'generations': state.gen + 1, 'car_races': state.races,
               'training_wall_s': round(state.wall, 1),
               'races_per_s': round(state.races / max(state.wall, 1e-9), 1),
               'simulated_drive_hours': round(state.sim_seconds / 3600, 3),
               'avg_speed_factor': round(state.sim_seconds / max(state.wall, 1e-9), 1),
               'best_generation': state.best_gen, 'best_fitness': float(state.fitness[0]),
               'score_metric': args.score_metric, 'final_sigma': state.sigma, 'sim': recorder.sim,
               'best_result': result or state.results[0]}
    write_json(os.path.join(run_dir, 'summary.json'), summary)
    b = summary['best_result']
    print(f'\n{state.gen + 1} generations, {state.races} races in {state.wall / 60:.1f} min '
          f'({summary["races_per_s"]} races/s).\n{summary["simulated_drive_hours"]:,.1f} hours of driving simulated, '
          f'x{summary["avg_speed_factor"]:,.0f} realtime on average.\nBest car (gen {state.best_gen}): {args.score_metric} '
          f'{state.fitness[0]:.1f}, {"crashed" if b["crashed"] else "no crash"}, laps {b["laps"]}, '
          f'{b["distance_m"]:.1f} m' + (f', lap times {b.get("lap_times_s")}' if b.get('lap_times_s') else '')
          + f'\nSaved in {run_dir}')


# ----------------------------------------------------------------------------- entry point

def check_config(args, all_tracks):
    """@brief Validate the settings."""
    if args.map not in all_tracks:
        fail(f'unknown map {args.map!r}; choose from: {", ".join(all_tracks)}')
    if not 1 <= args.elites < args.n:
        fail('elites must be at least 1 and less than n')
    if args.score_metric not in ('score', 'race_score'):
        fail("score_metric must be 'score' or 'race_score'")
    if args.load and not os.path.exists(args.load):
        fail(f'load file not found: {args.load}')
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
        print(f'Resuming {run_dir} after generation {state.gen} (best {state.fitness[0]:.1f}, '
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
    check_config(args, all_tracks)
    if run_dir is None:
        run_dir = new_run_dir(args.map)
        write_json(os.path.join(run_dir, 'config.json'), {**vars(args), 'track': args.map,
                                                          'test_tracks': [args.map]})
    recorder = ClipRecorder(run_dir, args, all_tracks)
    if state is not None:
        recorder.recorded_gen = state.best_gen if os.path.exists(os.path.join(run_dir, 'best_run.npz')) else None

    print(f'Run: {run_dir}\nTrack {args.map}: {args.n} cars per generation ({args.elites} elites kept, '
          f'{args.n - args.elites} new), {args.max_time:g}s races, ranked by {args.score_metric}\n'
          'Stops at: ' + ' or '.join(([f'{args.max_gens} generations'] if args.max_gens else []) +
                                     ([f'{args.max_minutes:g} minutes'] if args.max_minutes else []) +
                                     ['Ctrl+C']))
    try:
        fast = check_before_training([args.map], all_tracks)
        recorder.fast, recorder.sim = fast, 'fast sim (verified)' if fast else 'gym env'
        with Racer(args.workers, args.n, fast=fast) as racer:
            print(f'{racer.describe(args.n - args.elites, 1)}\n')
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

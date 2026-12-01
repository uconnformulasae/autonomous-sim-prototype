"""
@file demo.py
@brief Demo of a single-track run: many cars of one generation, replayed together
in the f110 sim window.

For each requested generation of a train_map.py run, this rebuilds that
generation's exact cars, races the whole generation, records the chosen cars
(by default the 20 best) racing together, saves that as a race clip, and then
plays the clips one after another in the sim window. Generation 0 shows random
nets scattering and crashing; a later generation shows a pack of close copies
of the best car going round. Each race starts when you press SPACE, so it is
easy to screen record (OBS or similar).

No retraining is needed. Training draws its random numbers in the same amounts
every generation, whatever the race results, so a generation can be rebuilt
from files the run already saved:
    generation 0   initial_population() with the run's seed, as train_map.py does
    generation g   the best car going into g (improvements/gen_XXXXX.npz) plus n - 1
                   children from make_children(), with sigma replayed from
                   history.csv and the random generator advanced exactly as in training
The rebuilt generation is raced and checked against its row in history.csv
(best and mean fitness, crash and lap rates); the console says whether it matches.

Choosing generations (--gens, or 'gens' in config.get_demo_config()): numbers, names and
ranges, in the order to play them:
    0 50 200        those generations
    first-lap       the first generation in which a car finished the lap
    best            the generation that produced the run's best car
    last            the run's last generation
    0:last:50       a range START:END:STEP, both ends included; START:END is every generation
--list shows a run's key generations (every new best car, the first lap, the last).

Outputs, in <run>/demo/:
    gen000.npz, gen050.npz       race clips. A clip made before for the same generation, number
                                 of cars and pick is replayed without racing again (--fresh to
                                 race it anyway); clip.py also replays them.
    gen000_cars.csv, ...         the cars in each: rank in the generation, fitness, outcome,
                                 progress, lap time
    console.txt                  everything printed

    python demo.py                                      # the latest run, settings from config.py
    python demo.py --list                               # its key generations, to choose from
    python demo.py --gens 0 first-lap best last         # any generations of it
    python demo.py --gens 0:last:50                     # every 50th, and the last
    python demo.py single_BrandsHatch_<ts> --gens 0 50  # another run (name in runs/, or a path)
    python demo.py --cars 30 --pick sample              # the first 30 cars of each instead
    python demo.py --no-play                            # just save the race clips
    python clip.py runs/single_BrandsHatch_<ts>/demo/gen000.npz runs/single_BrandsHatch_<ts>/demo/gen050.npz --wait

Each race waits on its starting grid until you press SPACE (--no-wait: start at once). In
the window the camera keeps every car still racing in view; scroll or drag to take it over,
press C to give it back. Close the window to stop.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import types
import warnings

import numpy as np

from clip import as_race, load_clip, play, record_race, save_clip, summary
from config import get_demo_config, get_single_map_config
from fast_sim import check_before_training
from nn_controller import HERE, load_tracks
from parallel import Racer
from runlog import attach, capture
from testing_env import TIMESTEP, load_population
from train_map import adapt_sigma, initial_population, make_children


def fail(msg):
    """@brief Print an error and exit."""
    raise SystemExit(f'error: {msg}')


# ----------------------------------------------------------------------------- rebuilding a generation

def load_run(run_dir):
    """@brief Read a train_map.py run folder.

    @return tuple (settings namespace, history rows as dicts).
    """
    try:
        with open(os.path.join(run_dir, 'config.json')) as f:
            cfg = json.load(f)
        with open(os.path.join(run_dir, 'history.csv'), newline='') as f:
            history = list(csv.DictReader(f))
    except OSError as e:
        fail(f'{run_dir} is not a train_map.py run folder ({e})')
    if 'elites' in cfg or not history or 'best_lap_s' not in history[0]:
        fail(f'{run_dir} was made by an older train_map.py (several elites or the old scoring), '
             'whose generations cannot be rebuilt. Use a run made since.')
    args = argparse.Namespace(**{**get_single_map_config(), **cfg})
    return args, history


def rebuild_generation(run_dir, args, history, gen):
    """@brief The exact cars of one generation, in the order training raced them.

    @param run_dir Run folder (for improvements/).
    @param args    Run settings (config.json).
    @param history Rows of history.csv.
    @param gen     Generation number.
    @return tuple (params (cars, P), hidden layer sizes, index of the best car going into
            the generation or None for generation 0).
    """
    if not 0 <= gen < len(history):
        fail(f'generation {gen} is not in this run (it has generations 0 to {len(history) - 1})')
    rng = np.random.default_rng(args.seed)
    pop, hidden = initial_population(args, rng)
    if gen == 0:
        return pop, hidden, None

    # sigma and the best car going into `gen`, replaying the trainer's own updates.
    state = types.SimpleNamespace(sigma=args.sigma, stagnant=0)
    parent_gen = 0
    for g in range(1, gen):
        improved = history[g]['improved'] == '1'
        with contextlib.redirect_stdout(io.StringIO()):   # adapt_sigma reports sigma resets
            adapt_sigma(state, improved, args)
        if abs(state.sigma - float(history[g]['sigma'])) > 1e-6:
            fail(f'replaying sigma disagrees with history.csv at generation {g}; '
                 'the run\'s settings or train_map.py changed since it was made')
        if improved:
            parent_gen = g
        # Each generation drew the same random numbers whatever its results: draw them again.
        make_children(pop[0], args.n - 1, 1.0, args, rng)
    path = os.path.join(run_dir, 'improvements', f'gen_{parent_gen:05d}.npz')
    if not os.path.exists(path):
        fail(f'missing {path} (the best car going into generation {gen})')
    parent = load_population(path)[0][0].net.get_params()
    children = make_children(parent, args.n - 1, state.sigma, args, rng)
    return np.vstack([parent[None, :], children]), hidden, 0


def check_against_history(results, row, has_parent):
    """@brief Compare a raced generation with its history.csv row.

    Training doesn't race the best car going into a generation again, so the row's
    statistics are over the other cars only.

    @return tuple (ok, one-line description).
    """
    raced = results[1:] if has_parent else results
    fit = np.array([r['fitness'] for r in raced])
    got = {'best fitness': round(float(fit.max()), 6), 'mean fitness': round(float(fit.mean()), 6),
           'crash rate': round(float(np.mean([r['crashed'] for r in raced])), 4),
           'lap rate': round(float(np.mean([r['laps'] for r in raced])), 4)}
    want = {'best fitness': float(row['gen_best']), 'mean fitness': float(row['pop_mean']),
            'crash rate': float(row['crash_rate']), 'lap rate': float(row['lap_rate'])}
    bad = [k for k in got if abs(got[k] - want[k]) > 1e-9]
    if not bad:
        return True, 'matches history.csv exactly (best and mean fitness, crash and lap rates)'
    return False, ('DIFFERS from history.csv (' + ', '.join(f'{k} {got[k]} vs {want[k]}' for k in bad)
                   + '): the sim or the run\'s files changed since training, so these are not '
                   'exactly the cars trained')


def choose(results, k, pick):
    """@brief Indices of the cars to show.

    @param pick 'best': the k highest fitness (ties keep the training order);
                'sample': the first k cars as created, a fair sample (generation 0 nets are
                independent; later, the best car going in plus its first children).
    """
    if pick == 'sample':
        return np.arange(k)
    return np.argsort(-np.array([r['fitness'] for r in results]), kind='stable')[:k]


# ----------------------------------------------------------------------------- choosing generations

NAMES = ('first-lap', 'best', 'last')


def key_generations(history):
    """@brief The named generations of a run.

    @return dict {'first-lap': first generation whose best car finished the lap (None if
            none did), 'best': generation that produced the run's best car, 'last': last one}.
    """
    lapped = [g for g, r in enumerate(history) if r['best_lap_s']]
    improved = [g for g, r in enumerate(history) if r['improved'] == '1']
    return {'first-lap': lapped[0] if lapped else None, 'best': improved[-1] if improved else 0,
            'last': len(history) - 1}


def generation_names(history):
    """@brief {generation: its names}, e.g. {20: 'first-lap', 304: 'best, last'}."""
    names = {}
    for name, g in key_generations(history).items():
        if g is not None:
            names[g] = f'{names[g]}, {name}' if g in names else name
    return names


def parse_gens(tokens, history):
    """@brief Generation numbers from --gens words, in the order given, without repeats.

    @param tokens  Words (or numbers, from config.py): a generation number, a name from NAMES,
                   or a range START:END[:STEP] whose ends are numbers or names, both included.
                   Commas also separate words.
    @param history Rows of history.csv.
    @return list of generation numbers.
    """
    named, last = key_generations(history), len(history) - 1

    def one(word):
        word = word.strip().lower()
        if word in named:
            if named[word] is None:
                fail(f'no car finished the lap in this run, so it has no {word} generation')
            return named[word]
        if not word.isdigit():
            fail(f'{word!r} is not a generation: use a number, {", ".join(NAMES)}, or a range like 0:last:50')
        if int(word) > last:
            fail(f'generation {word} is not in this run (it has generations 0 to {last})')
        return int(word)

    if isinstance(tokens, (str, int)):
        tokens = [tokens]
    gens = []
    for word in ' '.join(map(str, tokens)).replace(',', ' ').split():
        ends = word.split(':')
        if len(ends) == 1:
            new = [one(word)]
        elif len(ends) <= 3:
            start, end = one(ends[0]), one(ends[1])
            step = ends[2] if len(ends) == 3 else '1'
            if not step.isdigit() or int(step) < 1:
                fail(f'{word!r}: the step after the second colon must be a whole number from 1 up')
            new = list(range(start, end + 1, int(step))) if start <= end else \
                list(range(start, end - 1, -int(step)))
            if new[-1] != end:
                new.append(end)
        else:
            fail(f'{word!r}: a range is START:END or START:END:STEP')
        gens += [g for g in new if g not in gens]
    if not gens:
        fail('no generations chosen')
    return gens


def find_run(run):
    """@brief The run folder: a path, a folder name in runs/, or None for the run trained most recently.

    @return tuple (absolute path, True if it was picked as the latest).
    """
    runs = os.path.join(HERE, 'runs')
    if run is None:
        found = []
        for name in os.listdir(runs) if os.path.isdir(runs) else []:
            path = os.path.join(runs, name, 'history.csv')
            if name.startswith('single_') and os.path.exists(path):
                with open(path) as f:
                    if 'best_lap_s' in f.readline():  # made by a train_map.py whose runs can be rebuilt
                        found.append((os.path.getmtime(path), os.path.join(runs, name)))
        if not found:
            fail('no train_map.py run found in runs/: train one first (python train_map.py)')
        return max(found)[1], True
    for path in (run, os.path.join(runs, run)):
        if os.path.isdir(path):
            return os.path.abspath(path.rstrip('/\\')), False
    fail(f'no run folder {run!r} (give a path, or a folder name in {runs})')


def list_generations(run_dir, args, history):
    """@brief Print a run's key generations, to choose from."""
    named, label = key_generations(history), generation_names(history)
    rows = sorted({g for g, r in enumerate(history) if r['improved'] == '1'} | set(label))
    print(f'{os.path.basename(run_dir)}: {args.map}, generations 0 to {len(history) - 1}, {args.n} cars each\n')
    print('Every generation that produced a new best car, and the last:')
    print(f'  {"gen":>5}   {"best car so far":<18} {"lapped":>7} {"crashed":>8}')
    for g in rows:
        r = history[g]
        best = (f'lap {float(r["best_lap_s"]):.2f} s' if r['best_lap_s'] else
                f'{float(r["best_progress_pct"]):.1f}% of the lap')
        print(f'  {g:>5}   {best:<18} {100 * float(r["lap_rate"]):>6.1f}% {100 * float(r["crash_rate"]):>7.1f}%'
              f'   {label.get(g, "")}'.rstrip())
    print('  (lapped / crashed: the share of the generation\'s cars that finished the lap / crashed)')
    demo = os.path.join(run_dir, 'demo')
    clips = sorted(f for f in os.listdir(demo) if f.endswith('.npz')) if os.path.isdir(demo) else []
    if clips:
        print(f'\nSaved race clips in demo/: {", ".join(clips)}')
    print('\nNames: ' + ', '.join(f'{name} = {g}' for name, g in named.items() if g is not None))
    print('For example:\n'
          f'  python demo.py {os.path.basename(run_dir)} --gens 0 {"first-lap " if named["first-lap"] else ""}best last\n'
          f'  python demo.py {os.path.basename(run_dir)} --gens 0:last:50')


def saved_clip(path, gen, cars, pick):
    """@brief True if path holds a clip demo.py made for this generation, number of cars and pick."""
    try:
        clip = load_clip(path)
    except (OSError, KeyError, ValueError):
        return False
    return clip.get('gen') == gen and clip.get('pick') == pick and clip['x'].shape[1] == cars


# ----------------------------------------------------------------------------- racing a generation

def write_cars_csv(path, shown, results, rank):
    """@brief The cars in a race clip, with their rank in the whole generation."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['car_in_video', 'index_in_generation', 'rank_in_generation', 'fitness', 'outcome',
                    'progress_pct', 'lap_time_s', 'distance_m'])
        for v, k in enumerate(shown):
            r = results[k]
            w.writerow([v, int(k), int(rank[k]), r['fitness'], r['outcome'], r['progress_pct'],
                        r['lap_time_s'] if r['lap_time_s'] is not None else '', r['distance_m']])


def race_generation(racer, run, gen, k, pick, path, fast):
    """@brief Rebuild one generation, race it, and save the chosen cars racing together as a clip.

    @param racer Racer pool.
    @param run   Namespace: dir, args, history, all_tracks, max_steps.
    @param gen   Generation number.
    @param k     Cars in the clip.
    @param pick  'best' or 'sample' (see choose()).
    @param path  Clip path (.npz); the cars csv goes beside it.
    @param fast  Race in the fast sim.
    """
    args = run.args
    pop, hidden, parent = rebuild_generation(run.dir, args, run.history, gen)
    results = racer.race(('demo', args.map), [args.map], run.all_tracks, pop, hidden, run.max_steps)[args.map]
    ok, msg = check_against_history(results, run.history[gen], parent is not None)
    print(f'  rebuilt {len(pop)} cars; raced again, the generation {msg}')
    fit = np.array([r['fitness'] for r in results])
    rank = np.empty(len(fit), int)
    rank[np.argsort(-fit, kind='stable')] = np.arange(1, len(fit) + 1)
    shown = choose(results, k, pick)

    who = f'the {k} best of its {len(pop)} cars' if pick == 'best' else f'the first {k} of its {len(pop)} cars'
    race, race_results, _ = record_race(pop[shown], hidden, args.map, run.all_tracks, run.max_steps, fast=fast,
                                        title=f'{args.map}  -  generation {gen}  -  {who}')
    if [r['fitness'] for r in race_results] != [results[i]['fitness'] for i in shown]:
        print('  WARNING: racing the shown cars together gave different results from the '
              'whole generation; the clip shows the recorded race')
    print(f'  shown: {summary(as_race(race))}')
    write_cars_csv(path[:-4] + '_cars.csv', shown, results, rank)
    save_clip(path, {**race, 'gen': gen, 'pick': pick})
    print(f'  race clip: {path}')


# ----------------------------------------------------------------------------- entry point

def main():
    """@brief Replay the chosen generations of a run, racing and recording any not saved yet."""
    cfg = get_demo_config()
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__[__doc__.index('Choosing generations'):__doc__.index('Outputs')])
    parser.add_argument('run', nargs='?', help='train_map.py run folder, or its name in runs/ '
                                               '(default: config, else the run trained most recently)')
    parser.add_argument('--gens', nargs='+', metavar='GEN',
                        help=f'generations: numbers, {", ".join(NAMES)}, ranges like 0:last:50 '
                             f'(default: config, now {" ".join(map(str, cfg["gens"]))})')
    parser.add_argument('--list', action='store_true', help="show the run's key generations and stop")
    parser.add_argument('--cars', type=int, help=f'cars per race (default: config, now {cfg["cars"]})')
    parser.add_argument('--pick', choices=('best', 'sample'),
                        help="best: the generation's best cars; sample: its first cars as created "
                             f"(default: config, now {cfg['pick']})")
    parser.add_argument('--speed', type=float, help=f'playback speed (default: config, now {cfg["speed"]:g})')
    wait = parser.add_mutually_exclusive_group()
    wait.add_argument('--wait', dest='wait', action='store_const', const=True,
                      help='each race waits on its grid for SPACE')
    wait.add_argument('--no-wait', dest='wait', action='store_const', const=False, help='start each race at once')
    parser.add_argument('--fresh', action='store_true', help='race every generation again, even if saved')
    parser.add_argument('--no-play', action='store_true', help='only save the race clips')
    parser.add_argument('--workers', type=int, default=0, help='worker processes (0: 75%% of CPU threads)')
    cli = parser.parse_args()
    opt = {key: getattr(cli, key) if getattr(cli, key) is not None else cfg[key]
           for key in ('run', 'gens', 'cars', 'pick', 'speed', 'wait')}
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')

    run_dir, latest = find_run(opt['run'])
    args, history = load_run(run_dir)
    if cli.list:
        list_generations(run_dir, args, history)
        return
    gens = parse_gens(opt['gens'], history)
    capture()
    out_dir = os.path.join(run_dir, 'demo')
    os.makedirs(out_dir, exist_ok=True)
    attach(out_dir)

    all_tracks = load_tracks()
    if args.map not in all_tracks:
        fail(f'track {args.map!r} not found in maps/')
    run = types.SimpleNamespace(dir=run_dir, args=args, history=history, all_tracks=all_tracks,
                                max_steps=int(args.max_time / TIMESTEP))
    k, pick = min(opt['cars'], args.n), opt['pick']
    label = generation_names(history)
    print(f'Run: {run_dir}' + (' (the latest; name another run to pick it)' if latest else ''))
    print(f'Track {args.map}, {args.n} cars per generation, {args.max_time:g}s races. Generations '
          + ', '.join(f'{g} ({label[g]})' if g in label else str(g) for g in gens) + ': '
          + (f'the {k} best cars of each' if pick == 'best' else f'the first {k} cars of each'))

    paths = [os.path.join(out_dir, f'gen{g:03d}' + ('' if pick == 'best' else '_sample') + '.npz') for g in gens]
    todo = [(g, p) for g, p in zip(gens, paths) if cli.fresh or not saved_clip(p, g, k, pick)]
    for g, p in zip(gens, paths):
        if (g, p) not in todo:
            print(f'Generation {g}: replaying its saved clip {os.path.basename(p)} (--fresh races it again)')
    if todo:
        fast = check_before_training([args.map], all_tracks)
        with Racer(cli.workers, args.n, fast=fast) as racer:
            for g, p in todo:
                print(f'\nGeneration {g}')
                race_generation(racer, run, g, k, pick, p, fast)

    again = os.path.basename(run_dir) if os.path.dirname(run_dir) == os.path.join(HERE, 'runs') else run_dir
    again += ' --gens ' + ' '.join(map(str, gens)) + (f' --cars {k}' if k != cfg['cars'] else '') \
        + (f' --pick {pick}' if pick != cfg['pick'] else '')
    print(f'\nSaved in {out_dir}\nPlay them again any time, without racing: python demo.py {again}')
    if not cli.no_play:
        print('\nPlaying in the sim window' + (': press SPACE to start each race' if opt['wait'] else '') + '.')
        play([load_clip(p) for p in paths], speed=opt['speed'], wait=opt['wait'])


if __name__ == '__main__':
    main()

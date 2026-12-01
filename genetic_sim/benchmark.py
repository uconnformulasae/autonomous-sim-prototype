"""
@file benchmark.py
@brief Lap-time trials, the specialist registry, and general-vs-specialist lap comparisons.

A specialist is a car trained by train_map.py to master one track. Its lap
time there is the "perfect-ish" reference: when train_map.py finishes, its best
car runs a time trial and, if it beats the track's current reference, it
becomes the new one:

    runs/specialists/specialists.json   one entry per track: best lap, all lap times,
                                        run folder, generation, date
    runs/specialists/<track>.npz        that car's weights (survives deleting its run folder)

The general model from run.py is then compared against those references when
its training ends (and on demand, see below):

    track          set                       general  specialist     delta  off pace
    Budapest       train                       58.31s      52.10s    +6.21s    +11.9%
    YasMarina      test     no lap (crashed at 140 m)      49.80s         -         -

Every lap time in this project is a STANDING-START lap: one car alone, at rest
on the track's start pose, drives a single lap. The timer starts at the launch
and stops when the car re-enters the start zone (F110Env's lap counting). The
trial ends there, or when the car crashes, or after the time limit (one lap at
TRIAL_MIN_SPEED). Both cars run this same trial, and the sim is deterministic,
so the same car always gets the same time.

    python benchmark.py runs/genetic_<ts>/best.npz      # compare any weights with the specialists
    python benchmark.py --list                          # show the specialist reference times
"""

import argparse
import csv
import glob
import json
import os
import time
import warnings

import numpy as np

from nn_controller import HERE, load_tracks
from runlog import attach, capture
from testing_env import TIMESTEP, best_from_saved, write_population

TRIAL_MIN_SPEED = 4.0     # m/s; the time trial's limit allows one lap at this average speed
TRAIN_LAP_SPEED = 5.0     # m/s; train_map's 'auto' race length allows one lap at this average speed
FALLBACK_LENGTH = 500.0   # m, assumed track length when a track has no centerline file
SPECIALIST_DIR = os.path.join(HERE, 'runs', 'specialists')
REGISTRY = os.path.join(SPECIALIST_DIR, 'specialists.json')


def track_length(track, all_tracks):
    """@brief Centerline length of a track (m), or FALLBACK_LENGTH if it has no centerline file."""
    map_path = all_tracks[track][0]
    files = glob.glob(os.path.join(os.path.dirname(map_path), '*_centerline.csv'))
    if not files:
        return FALLBACK_LENGTH
    pts = np.loadtxt(files[0], delimiter=',')[:, :2]
    return float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).sum())


def lap_time_at(track, all_tracks, speed):
    """@brief Seconds needed for one lap at an average `speed`, rounded up to whole seconds."""
    return float(np.ceil(track_length(track, all_tracks) / speed))


def time_trial(params, hidden, track, all_tracks, fast=False):
    """@brief Run the standard time trial (one standing-start lap) for one car on one track.

    @return dict: track, lap_time_s (None if the lap was not completed), crashed,
            distance_m, sim_time_s, time_limit_s.
    """
    from clip import record_run
    limit = lap_time_at(track, all_tracks, TRIAL_MIN_SPEED)
    _, r, _ = record_run(params, hidden, track, all_tracks, int(limit / TIMESTEP), fast=fast)
    return {'track': track, 'lap_time_s': r['lap_time_s'],
            'crashed': r['crashed'], 'distance_m': r['distance_m'],
            'sim_time_s': r['sim_time_s'], 'time_limit_s': limit}


# ----------------------------------------------------------------------------- registry

def load_registry():
    """@brief The specialist references: {track: entry}.

    Entries saved by older versions (which drove 2 laps) are converted: their
    lap 1 was the same standing-start lap, so it becomes lap_time_s.
    """
    try:
        with open(REGISTRY) as f:
            reg = json.load(f)
    except (OSError, ValueError):
        return {}
    for e in reg.values():
        if 'lap_time_s' not in e:
            laps = e.get('lap_times_s') or []
            e['lap_time_s'] = laps[0] if laps else None
        for old in ('lap_times_s', 'laps', 'best_lap_s', 'flying_lap_s', 'standing_lap_s'):
            e.pop(old, None)
    return reg


def _rank(t):
    """@brief Sort key for trial results, higher is better: a completed lap (faster first),
    then no lap (farther first)."""
    if t.get('lap_time_s') is not None:
        return (1, -t['lap_time_s'])
    return (0, t.get('distance_m', 0.0))


def _better(new, old):
    """@brief Whether trial result `new` beats reference `old` (see _rank)."""
    return old is None or _rank(new) > _rank(old)


def update_specialist(track, params, hidden, trial, source):
    """@brief Make this car the track's reference if its time trial beats the current one.

    @param trial  Result of time_trial().
    @param source dict saved with the entry (run folder, generation, ...).
    @return tuple (became_reference, current reference entry).
    """
    reg = load_registry()
    old = reg.get(track)
    if not _better(trial, old):
        return False, old
    os.makedirs(SPECIALIST_DIR, exist_ok=True)
    name = track.replace(' ', '')
    write_population(os.path.join(SPECIALIST_DIR, f'{name}.npz'), np.asarray(params)[None, :], hidden)
    reg[track] = {**trial, 'weights': f'{name}.npz', **source, 'date': time.strftime('%Y-%m-%d %H:%M:%S')}
    tmp = REGISTRY + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(reg, f, indent=2)
    os.replace(tmp, REGISTRY)
    return True, reg[track]


# ----------------------------------------------------------------------------- comparison

def format_trial(t):
    """@brief The lap time, or why there is none."""
    if t['lap_time_s'] is not None:
        return f'{t["lap_time_s"]:.2f}s'
    why = f'crashed at {t["distance_m"]:.0f} m' if t['crashed'] else f'{t["distance_m"]:.0f} m in {t["sim_time_s"]:.0f}s'
    return f'no lap ({why})'


def compare_with_specialists(params, hidden, all_tracks, out_dir=None, fast=False, sets=None, label='general',
                             name='lap_comparison'):
    """@brief Time-trial a car on every track that has a specialist and report the lap-time gaps.

    The specialist is re-run too (same trial, deterministic), so both numbers come
    from identical conditions on this machine and code.

    @param sets    Optional {set name: tracks} (e.g. train/test/val) for the set column.
    @param out_dir Folder to write <name>.txt (the table as printed) and <name>.csv into
                   (None: print only).
    @param name    File name stem.
    @return list of row dicts.
    """
    lines = []
    print()

    def out(line=''):
        print(line)
        lines.append(line)

    reg = load_registry()
    set_of = {t: s for s, ts in (sets or {}).items() for t in ts}
    rows = []
    out(f'Lap times, {label} model vs track specialists (one standing-start lap each)')
    out(f'{time.strftime("%Y-%m-%d %H:%M:%S")}, {"fast sim" if fast else "gym env"}, specialists from {REGISTRY}')
    if not reg:
        out('No specialist lap times yet: train some with train_map.py to compare against.')
    else:
        out(f'  {"track":14s} {"set":5s} {"general":>28s} {"specialist":>11s} {"delta":>9s} {"off pace":>9s}')
    for track in [t for t in all_tracks if t in reg]:
        g = time_trial(params, hidden, track, all_tracks, fast)
        sp_params, sp_hidden = best_from_saved(os.path.join(SPECIALIST_DIR, reg[track]['weights']))
        s = time_trial(sp_params, sp_hidden, track, all_tracks, fast)
        delta = pct = None
        if g['lap_time_s'] is not None and s['lap_time_s'] is not None:
            delta = g['lap_time_s'] - s['lap_time_s']
            pct = 100.0 * delta / s['lap_time_s']
        rows.append({'track': track, 'set': set_of.get(track, ''), 'general_lap_s': g['lap_time_s'],
                     'specialist_lap_s': s['lap_time_s'],
                     'delta_s': None if delta is None else round(delta, 3),
                     'off_pace_pct': None if pct is None else round(pct, 2),
                     'general_crashed': g['crashed'], 'general_distance_m': g['distance_m'],
                     'specialist_run': reg[track].get('run_dir', '')})
        out(f'  {track:14s} {set_of.get(track, ""):5s} {format_trial(g):>28s} {format_trial(s):>11s} '
            + (f'{delta:+8.2f}s {pct:+8.1f}%' if delta is not None else f'{"-":>9s} {"-":>9s}'))
    lapped = [r for r in rows if r['off_pace_pct'] is not None]
    if lapped:
        out(f'  {label} model lapped {len(lapped)}/{len(rows)} tracks, on average '
            f'{np.mean([r["delta_s"] for r in lapped]):+.2f}s ({np.mean([r["off_pace_pct"] for r in lapped]):+.1f}%) '
            f'off the specialists')
    elif rows:
        out(f'  {label} model completed no lap on any specialist track')
    missing = [t for t in all_tracks if t not in reg]
    if missing and reg:
        out(f'  no specialist yet for: {", ".join(missing)}')
    if out_dir:
        txt = os.path.join(out_dir, name + '.txt')
        with open(txt, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
        saved = [txt]
        if rows:
            path = os.path.join(out_dir, name + '.csv')
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            saved.append(path)
        print(f'  saved {" and ".join(saved)}')
    return rows


def main():
    """@brief Compare saved weights with the specialists, or list the specialist times."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('weights', nargs='?', help='weights .npz to compare (e.g. a run.py best.npz)')
    parser.add_argument('--list', action='store_true', help='list the specialist reference times')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')
    if args.weights and not args.list:
        capture()  # the session log goes next to the weights, with the comparison files
    if args.list or not args.weights:
        reg = load_registry()
        if not reg:
            print('No specialists yet.')
        for t, e in reg.items():
            print(f'{t:14s} lap {format_trial(e):>12s}  '
                  f'gen {e.get("generation")}  {e.get("run_dir", "")}  ({e.get("date", "")})')
        return
    all_tracks = load_tracks()
    from fast_sim import check_before_training
    reg = load_registry()
    fast = check_before_training([t for t in all_tracks if t in reg][:1] or list(all_tracks)[:1], all_tracks)
    params, hidden = best_from_saved(args.weights)
    folder = os.path.dirname(os.path.abspath(args.weights))
    sets = {}
    cfg_path = os.path.join(folder, 'config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        held = (cfg.get('test_tracks') or []) + (cfg.get('val_tracks') or [])
        sets = {'train': cfg.get('tracks') or [t for t in all_tracks if t not in held],
                'test': cfg.get('test_tracks') or [], 'val': cfg.get('val_tracks') or []}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    compare_with_specialists(params, hidden, all_tracks, folder, fast, sets,
                             label=os.path.basename(args.weights), name=f'lap_comparison_{stamp}')
    attach(folder, f'lap_comparison_{stamp}_console.txt')


if __name__ == '__main__':
    main()

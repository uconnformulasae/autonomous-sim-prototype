"""
@file plot_run.py
@brief Plot how a training run improved: scores and crash rates per generation, track and cycle.

Single-track runs (train_map.py, runs/single_<map>_<timestamp>/) get one figure,
made automatically when the run ends:

    progress.png  the best car by generation, on two y-axes that never overlap:
                  until the first lap, how much of the lap it completed (%); from
                  the generation of the first lap on, its lap time (s)

Multi-track runs: reads the csv files run.py writes into runs/<run>/ (history.csv,
generations.csv, test.csv, config.json, run_info.json) and saves PNGs to runs/<run>/plots/:

    scores.png    one subplot per track: the best car's score at the last generation on that
                  track in each cycle, plotted against cycle number
    crashes.png   the same layout for the best car's crashes: crashed or not (1 / 0) on that
                  track at the last generation on it in each cycle
    overview.png  whole run: the best car's average score and crash rate over all
                  tracks, per cycle
    test.png     the held-out test tracks after every cycle: score and crashed or not

    python plot_run.py                      newest run in runs/ (either kind)
    python plot_run.py runs/<run>           a given run (works on a run that is still going)
    python plot_run.py runs/<run> --show    also open the PNGs in your image viewer

Needs matplotlib (pip install matplotlib).
"""

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Chart colours (a validated colour-blind-safe pair; text stays in the ink colours).
PROGRESS_COLOUR = '#257de0'   # blue: completion of the lap before the first finish
LAP_COLOUR = '#f47230'        # orange: lap time from the first finish on
INK, INK_2 = '#191919', '#666666'   # primary text, secondary text (ticks, axis titles)
AXIS, GRID = '#c2c2c2', '#e7e7e7'


def newest_run():
    """@brief The most recently modified run folder in runs/ that has a history.csv.

    @return str Path of the run folder.
    """
    runs = os.path.join(HERE, 'runs')
    found = [os.path.join(runs, d) for d in os.listdir(runs)
             if os.path.exists(os.path.join(runs, d, 'history.csv'))]
    if not found:
        raise SystemExit(f'no run with a history.csv in {runs}')
    return max(found, key=lambda d: os.path.getmtime(os.path.join(d, 'history.csv')))


def read_csv(path):
    """@brief Read a csv into a list of dicts ([] if the file is missing).

    @param path File path.
    @return list One dict per row.
    """
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_run(run_dir):
    """@brief Load a run's logs into arrays.

    @param run_dir Run folder.
    @return dict track_order, gens_per_cycle, cycles, history rows, generations rows, test rows.
    """
    with open(os.path.join(run_dir, 'run_info.json')) as f:
        info = json.load(f)
    with open(os.path.join(run_dir, 'config.json')) as f:
        cfg = json.load(f)
    return {
        'tracks': info['track_order'],
        'gens_per_cycle': info['total_generations'] // cfg['cycles'],
        'cycles': cfg['cycles'],
        'history': read_csv(os.path.join(run_dir, 'history.csv')),
        'generations': read_csv(os.path.join(run_dir, 'generations.csv')),
        'test': read_csv(os.path.join(run_dir, 'test.csv')),
    }


def per_track_series(run):
    """@brief The best car's score and crash flag on each track in each generation.

    @param run Result of load_run().
    @return tuple (gens, score, crashed): arrays (G, T), NaN where a track was not raced that generation.
    """
    index = {t: i for i, t in enumerate(run['tracks'])}
    rows = run['history']
    score = np.full((len(rows), len(index)), np.nan)
    crashed = np.full_like(score, np.nan)
    for g, row in enumerate(rows):
        names = row['tracks'].split('|')
        scores = [float(s) for s in row['best_track_scores'].split('|')]
        crashes = [float(c) for c in row['best_crashes'].split('|')]
        for name, s, c in zip(names, scores, crashes):
            score[g, index[name]] = s
            crashed[g, index[name]] = c
    return np.array([int(r['gen']) for r in rows]), score, crashed


def population_crash_rate(run):
    """@brief Fraction of cars that crashed, per generation and per (track, generation).

    @param run Result of load_run().
    @return tuple (gens, overall (G,), per_track (G, T)); per_track is NaN where a track was not raced.
    """
    index = {t: i for i, t in enumerate(run['tracks'])}
    rows = run['generations']
    if not rows:
        return np.array([]), np.array([]), np.empty((0, len(index)))
    n_tracks = sum(1 for k in rows[0] if k.startswith('track'))
    gen_ids = sorted({int(r['gen']) for r in rows})
    pos = {g: i for i, g in enumerate(gen_ids)}
    hits = np.zeros((len(gen_ids), len(index)))
    count = np.zeros_like(hits)
    for r in rows:
        for k in range(n_tracks):
            t, g = index[r[f'track{k}']], pos[int(r['gen'])]
            hits[g, t] += float(r[f'crashed{k}'])
            count[g, t] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        per_track = np.where(count > 0, hits / count, np.nan)
    overall = hits.sum(axis=1) / count.sum(axis=1)
    return np.array(gen_ids), overall, per_track


def cycle_lines(ax, gens_per_cycle, last_gen):
    """@brief Draw a dashed vertical line at the start of each cycle after the first.

    @param ax           Axes.
    @param gens_per_cycle Generations per cycle.
    @param last_gen     Last generation plotted.
    """
    for x in range(gens_per_cycle, int(last_gen) + 1, gens_per_cycle):
        ax.axvline(x - 0.5, color='grey', ls='--', lw=0.8)


def per_cycle_lines(values, gens, gpc, cycles):
    """@brief Split a (G, T) array into one short series per (track, cycle).

    Each series holds the values from the generations that raced the track in that
    cycle, in order, so x = 1 is the first generation on the track in that cycle.

    @param values         (G, T) array, NaN where a track was not raced.
    @param gens           Generation number of each row.
    @param gpc            Generations in one cycle.
    @param cycles         Number of cycles.
    @return dict {(track index, cycle index): list of values}.
    """
    out = {}
    for row, g in enumerate(gens):
        c = int(g) // gpc
        if c >= cycles:
            continue
        for t in np.flatnonzero(~np.isnan(values[row])):
            out.setdefault((int(t), c), []).append(values[row, t])
    return out


def end_of_cycle(lines, t, cycles):
    """@brief A track's value at the last generation it was raced in each cycle.

    @param lines  Result of per_cycle_lines().
    @param t      Track index.
    @param cycles Number of cycles.
    @return tuple (x, y): 1-based cycle numbers and values, only for cycles the track was raced in.
    """
    x = [c + 1 for c in range(cycles) if (t, c) in lines]
    y = [lines[(t, c - 1)][-1] for c in x]
    return np.array(x), np.array(y)


def track_grid(run, title, ylabel, draw, ylim=None):
    """@brief One subplot per track, x = cycle.

    @param run    Result of load_run().
    @param title  Figure title.
    @param ylabel y-axis label.
    @param draw   Function draw(ax, t) that plots one track.
    @param ylim   Optional y limits.
    @return Figure.
    """
    import matplotlib.pyplot as plt
    tracks, cycles = run['tracks'], run['cycles']
    ncols = 4
    nrows = -(-len(tracks) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 2.9 * nrows), squeeze=False)
    for t, name in enumerate(tracks):
        ax = axes[t // ncols][t % ncols]
        draw(ax, t)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel('cycle', fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xticks(range(1, cycles + 1))
        ax.set_xlim(0.7, cycles + 0.3)
        if ylim:
            ax.set_ylim(*ylim)
    for k in range(len(tracks), nrows * ncols):
        axes[k // ncols][k % ncols].axis('off')
    fig.suptitle(title, x=0.01, ha='left', fontsize=13)
    return fig


def plot_scores(run, out):
    """@brief Per-track score by cycle: the best car's score at the last generation on the track in each cycle.

    @param run Result of load_run().
    @param out Output png path.
    """
    gens, score, _ = per_track_series(run)
    cycles = run['cycles']
    lines = per_cycle_lines(score, gens, run['gens_per_cycle'], cycles)

    def draw(ax, t):
        x, y = end_of_cycle(lines, t, cycles)
        ax.plot(x, y, 'o-', color='tab:blue', lw=1.8)

    fig = track_grid(run, "Best car's score on each track, at the last generation on it in each cycle",
                     'score', draw)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130)


def plot_crashes(run, out):
    """@brief Per-track crashes of the best car by cycle, at the last generation on the track in each cycle.

    Each point is 1 (crashed) or 0 (did not crash); the line shows how that changes cycle to cycle.

    @param run Result of load_run().
    @param out Output png path.
    """
    gens, _, best_crash = per_track_series(run)
    cycles = run['cycles']
    lines = per_cycle_lines(best_crash, gens, run['gens_per_cycle'], cycles)

    def draw(ax, t):
        x, y = end_of_cycle(lines, t, cycles)
        ax.plot(x, y, '-', color='grey', lw=1.2)
        ax.scatter(x, y, c=np.where(y == 1, 'tab:red', 'tab:green'), s=45, zorder=3)
        ax.set_yticks([0, 1], ['finished', 'crashed'], fontsize=7)

    fig = track_grid(run, 'Best car: crashed or not on each track, at the last generation on it in each cycle',
                     '', draw, (-0.15, 1.15))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130)


def plot_overview(run, out):
    """@brief Whole-run view by cycle: the best car's average score and crash rate over all the training tracks.

    Each cycle's value for a track is the one at the last generation on that track in the cycle.

    @param run Result of load_run().
    @param out Output png path.
    """
    import matplotlib.pyplot as plt
    gens, score, best_crash = per_track_series(run)
    cycles = run['cycles']
    s_lines = per_cycle_lines(score, gens, run['gens_per_cycle'], cycles)
    c_lines = per_cycle_lines(best_crash, gens, run['gens_per_cycle'], cycles)
    n_tracks = len(run['tracks'])

    def mean_by_cycle(lines):
        xs, ys = [], []
        for c in range(cycles):
            vals = [lines[(t, c)][-1] for t in range(n_tracks) if (t, c) in lines]
            if vals:
                xs.append(c + 1)
                ys.append(np.mean(vals))
        return np.array(xs), np.array(ys)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, lines, title, ylabel, colour, fmt in (
            (axes[0], s_lines, 'Average score of the best car over all tracks', 'average score',
             'tab:blue', '{:.0f}'),
            (axes[1], c_lines, 'Average crash rate of the best car over all tracks',
             'tracks the best car crashed on (%)', 'tab:red', '{:.0f}%')):
        x, y = mean_by_cycle(lines)
        if ax is axes[1]:
            y = 100 * y
        ax.plot(x, y, 'o-', color=colour, lw=2)
        for xi, yi in zip(x, y):
            ax.annotate(fmt.format(yi), (xi, yi), textcoords='offset points', xytext=(0, 8),
                        ha='center', fontsize=9)
        ax.set(title=title, xlabel='cycle', ylabel=ylabel, xticks=range(1, cycles + 1))
        ax.margins(y=0.15)
    axes[1].set_ylim(-3, max(60, axes[1].get_ylim()[1]))
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def plot_test(run, out):
    """@brief Held-out test tracks after every cycle: score, and which races ended in a crash.

    @param run Result of load_run().
    @param out Output png path, not written if there is no test.csv yet.
    @return bool True if a figure was written.
    """
    import matplotlib.pyplot as plt
    rows = run['test']
    if not rows:
        return False
    names = sorted({r['track'] for r in rows})
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, name in enumerate(names):
        mine = [r for r in rows if r['track'] == name]
        x = [int(r['cycle']) for r in mine]
        ax.plot(x, [float(r['score']) for r in mine], '-', color=f'C{i}', label=name)
        for r in mine:
            crashed = r['crashed'] == '1'
            ax.plot(int(r['cycle']), float(r['score']), 'x' if crashed else 'o', color=f'C{i}', ms=8)
    ax.set(title='Held-out test tracks after each cycle (x = crashed, o = finished without crashing)',
           xlabel='cycle', ylabel='score')
    ax.set_xticks(sorted({int(r['cycle']) for r in rows}))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    return True


def is_single_map(run_dir):
    """@brief Whether a run folder was made by train_map.py (one track) rather than run.py."""
    return not os.path.exists(os.path.join(run_dir, 'run_info.json')) and \
        os.path.exists(os.path.join(run_dir, 'checkpoint.npz'))


def load_single_map(run_dir):
    """@brief A train_map.py run's best car by generation, from its history.csv.

    The history logs the best car so far (as the console does), so both series
    only ever improve: completion rises, lap time falls.

    @param run_dir Run folder.
    @return dict track, gens (G,), progress_pct (G,), lap_s (G,; NaN before the first lap).
    """
    rows = read_csv(os.path.join(run_dir, 'history.csv'))
    if rows and 'best_lap_s' not in rows[0]:
        raise SystemExit(f'{run_dir} was made by an older version (no lap times in its history.csv)')
    with open(os.path.join(run_dir, 'config.json')) as f:
        track = json.load(f).get('map', os.path.basename(run_dir))
    return {
        'track': track,
        'gens': np.array([int(r['gen']) for r in rows]),
        'progress_pct': np.array([float(r['best_progress_pct']) for r in rows]),
        'lap_s': np.array([float(r['best_lap_s']) if r['best_lap_s'] else np.nan for r in rows]),
    }


def plot_progress(run, out):
    """@brief The best car by generation: completion % until the first lap, then lap time.

    Two y-axes, but the series never share a generation's x position except the
    one where the first lap happens: completion climbs to 100 % there and stops,
    and the lap time starts. Both are steps, since the best car only changes when
    a better one appears.

    @param run Result of load_single_map().
    @param out Output png path.
    """
    import matplotlib.pyplot as plt
    gens, prog, lap = run['gens'], run['progress_pct'], run['lap_s']
    lapped = np.flatnonzero(~np.isnan(lap))
    first = int(lapped[0]) if len(lapped) else None   # row of the first lap

    fig, ax_p = plt.subplots(figsize=(10, 5.4))
    ax_p.set_facecolor('white')
    axes = []                                          # (axis, label) of each series drawn

    def style(ax, side):
        for name, spine in ax.spines.items():
            spine.set_visible(name in ('bottom', side))
            spine.set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=9, length=3)

    span = max(gens[-1] - gens[0], 1)
    x_end = gens[-1] + max(1, 0.01 * span)             # right edge; the last value is held to it

    def side(x):  # put a label right of its point in the left part of the chart, else left of it
        return 'left' if x < gens[0] + 0.7 * span else 'right'

    def label(ax, x, y, text, colour, dy=10, ha='left'):
        ax.plot([x], [y], 'o', ms=8, color=colour, mec='white', mew=2, zorder=4, clip_on=False)
        ax.annotate(text, (x, y), textcoords='offset points', xytext=(8 if ha == 'left' else -8, dy),
                    ha=ha, va='bottom' if dy > 0 else 'top', fontsize=9, color=INK)

    if first != 0:                                     # a completion phase exists
        end = len(gens) if first is None else first
        x = np.append(gens[:end], gens[first] if first is not None else x_end)
        y = np.append(prog[:end], 100.0 if first is not None else prog[-1])
        ax_p.plot(x, y, drawstyle='steps-post', lw=2, color=PROGRESS_COLOUR, label='lap completed (%)')
        ax_p.set_ylim(0, 108)
        ax_p.set_yticks(range(0, 101, 20))
        ax_p.set_ylabel('lap completed by the best car (%)', color=INK_2, fontsize=10)
        style(ax_p, 'left')
        k = end - 1                                    # the best completion before any lap
        if first is None or gens[first] - gens[0] >= 0.08 * span:  # else too cramped: the subtitle has it
            label(ax_p, x[k], y[k], f'{y[k]:.0f}%' + (' (no lap yet)' if first is None else ''),
                  PROGRESS_COLOUR, dy=-10, ha='right' if first is not None and k > 0 else side(x[k]))
        axes.append(ax_p)

    if first is not None:                              # a lap-time phase exists
        ax_l = ax_p.twinx() if first != 0 else ax_p
        x, y = gens[first:], lap[first:]
        ax_l.plot(np.append(x, x_end), np.append(y, y[-1]), drawstyle='steps-post', lw=2, color=LAP_COLOUR, label='best lap time (s)')
        lo, hi = np.nanmin(y), np.nanmax(y)
        pad = max(0.05 * (hi - lo), 0.2)
        ax_l.set_ylim(lo - 2 * pad, hi + 4 * pad)
        ax_l.set_ylabel('best lap time (s), lower is faster', color=INK_2, fontsize=10)
        if ax_l is not ax_p:
            ax_l.yaxis.set_label_position('right')
        style(ax_l, 'right' if ax_l is not ax_p else 'left')
        label(ax_l, x[0], y[0], f'first lap  {y[0]:.2f} s  (gen {x[0]})', LAP_COLOUR, dy=8, ha=side(x[0]))
        bi = int(np.nanargmin(y))
        if bi != 0:
            label(ax_l, x[bi], y[bi], f'best  {y[bi]:.2f} s  (gen {x[bi]})', LAP_COLOUR, dy=-10, ha=side(x[bi]))
        if first != 0:
            ax_p.axvline(gens[first], color=AXIS, lw=1, ls=(0, (4, 3)), zorder=1)
        axes.append(ax_l)

    ax_p.set_xlabel('generation', color=INK_2, fontsize=10)
    ax_p.set_xlim(gens[0], x_end)
    ax_p.xaxis.get_major_locator().set_params(integer=True)
    handles = [h for a in axes for h in a.get_lines() if not h.get_label().startswith('_')]
    if len(handles) > 1:                               # one series is named by its axis label
        ax_p.legend(handles, [h.get_label() for h in handles], loc='lower left', frameon=False,
                    fontsize=9, ncol=2, bbox_to_anchor=(0, 1.0), borderaxespad=0.3,
                    labelcolor=INK, handlelength=1.6)

    if first is None:
        sub = f'{len(gens)} generations, no lap completed yet (best got {prog.max():.0f}% of the way round)'
    else:
        b = first + int(np.nanargmin(lap[first:]))
        before = f' (best before it: {prog[first - 1]:.0f}%)' if first > 0 else ''
        sub = (f'{len(gens)} generations, first lap at generation {gens[first]}{before}, '
               f'best lap {lap[b]:.2f} s at generation {gens[b]}')
    fig.suptitle(f'{run["track"]}: best car by generation', x=0.06, y=0.985, ha='left',
                 fontsize=13, color=INK)
    fig.text(0.06, 0.925, sub, ha='left', fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor='white')


def make_plots(run_dir):
    """@brief Make every figure for a run and save them to <run_dir>/plots/ (no windows).

    @param run_dir Run folder (from run.py or train_map.py).
    @return str The plots folder, or None if the run has no finished generation yet.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if is_single_map(run_dir):
        run = load_single_map(run_dir)
        if not len(run['gens']):
            return None
        out_dir = os.path.join(run_dir, 'plots')
        os.makedirs(out_dir, exist_ok=True)
        try:
            plot_progress(run, os.path.join(out_dir, 'progress.png'))
        finally:
            plt.close('all')
        return out_dir
    run = load_run(run_dir)
    if not run['history']:
        return None
    out_dir = os.path.join(run_dir, 'plots')
    os.makedirs(out_dir, exist_ok=True)
    try:
        plot_scores(run, os.path.join(out_dir, 'scores.png'))
        plot_crashes(run, os.path.join(out_dir, 'crashes.png'))
        plot_overview(run, os.path.join(out_dir, 'overview.png'))
        plot_test(run, os.path.join(out_dir, 'test.png'))
    finally:
        plt.close('all')
    return out_dir


def main():
    """@brief Parse the arguments, make the figures, save them to <run>/plots/."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run', nargs='?', help='run folder (default: the newest in runs/)')
    parser.add_argument('--show', action='store_true', help='also open the figures in a window')
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run) if args.run else newest_run()
    out_dir = make_plots(run_dir)
    if out_dir is None:
        raise SystemExit(f'{run_dir} has no finished generation yet')
    print(f'saved plots to {out_dir}')
    if args.show:
        import webbrowser
        for name in ('progress', 'overview', 'scores', 'crashes', 'test'):
            path = os.path.join(out_dir, f'{name}.png')
            if os.path.exists(path):
                webbrowser.open(path)


if __name__ == '__main__':
    main()

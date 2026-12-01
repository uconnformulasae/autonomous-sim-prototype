"""
@file clip.py
@brief Record, render and replay runs on one track: one car (the "clip" of a best
run) or many racing together (a race clip, as demo.py makes).

A clip is the car's run saved step by step, so it can be watched again
without the weights or re-simulating anything:

    best_run.npz
        t, x, y, theta     time (s) and pose of the car after every physics step
        speed              actual forward speed (m/s)
        steer, cmd_speed   what the net asked for (rad, m/s)
        lap                laps completed so far
        track, map_path, start_pose, max_time, hidden, params   to re-simulate it
        crashed, fitness, progress_pct, distance_m, lap_times_s   the run's stats

A race clip holds the same per-step fields for every car, as (steps, cars) arrays,
plus each car's alive flag and progress at every step, per-car results, and
optionally a name per car (a head-to-head).

The recording drives the cars with exactly the same steps as race() in
testing_env.py, and the sim is deterministic, so a clip is the very run that
was scored in training.

    python clip.py runs/<run>/best_run.npz                 # play it in the sim window
    python clip.py runs/<run>/best_run.npz --speed 3       # three times real time
    python clip.py runs/<run>/best_run.npz --gif out.gif   # export an animated GIF (+ PNG)
    python clip.py runs/<run>/best.npz --track Budapest    # record a clip from weights, then play it
    python clip.py runs/<run>/demo/gen000.npz runs/<run>/demo/gen050.npz --wait   # race clips, in turn
    python clip.py runs/a/best.npz runs/b/best.npz --track BrandsHatch --names John baseline --wait
                                                           # head-to-head: the nets race each other at once
    python clip.py runs/a/best.npz runs/b/best.npz --track BrandsHatch --names John "super john" --solo --wait
                                                           # the same nets, each alone, one after the other

The window is the same one live races use (testing_env.add_race_view): the camera
keeps every car still racing in view; scroll or drag to take it over, C to give it
back. With --wait each race starts when you press SPACE. Close the window to stop.
"""

import argparse
import os
import time
import warnings

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from f110_gym.envs.base_classes import RaceCar
from nn_controller import SPEED_MAX, BatchPlanner, NNController, load_tracks
from fast_sim import make_env
from scoring import ScoreKeeper, centerline
from testing_env import NAMED_COLOURS, TIMESTEP, add_race_view, best_from_saved, is_window_closed, make_ghost_env


# ----------------------------------------------------------------------------- recording

def record_race(params, hidden, track, all_tracks, max_steps, env=None, fast=False, title='', names=None,
                colours=None):
    """@brief Race cars together on one track and record every car at every step.

    Mirrors testing_env.race() step for step (same reset, planner, scorer and loop),
    so each car's result equals the one it got in training. The cars are ghosts, as
    in training: they can't touch or see each other.

    @param params     Array (cars, P) of flat weight vectors.
    @param hidden     Hidden layer sizes.
    @param track      Track name.
    @param all_tracks Result of load_tracks().
    @param max_steps  Step limit.
    @param env        Optional env for this track with as many cars, to reuse.
    @param fast       Build the env with fast_sim (bit-identical to the gym env) when env is None.
    @param title      Line shown above the status when the race is played back.
    @param names      Optional name per car: playback then gives each car its own colour
                      and a line with its name (a head-to-head).
    @param colours    RGB per named car (default: NAMED_COLOURS in order).
    @return tuple (race clip dict, result dicts, env). The clip has t (steps,); x, y, theta,
            speed, steer, cmd_speed, progress, alive (steps, cars); per car fitness,
            crashed, progress_pct, distance_m, lap_time_s (NaN: no lap); and names and colours
            if names are given.
    """
    params = np.atleast_2d(params)
    n = len(params)
    map_path, start_pose = all_tracks[track]
    if env is None:
        env = make_env(map_path, n, fast)
    controllers = []
    for p in params:
        c = NNController(hidden=hidden)
        c.net.set_params(p)
        controllers.append(c)

    RaceCar.scan_simulator = env.unwrapped.scan_simulator  # this env's map; see make_ghost_env
    obs, _, _, _ = env.reset(np.array([start_pose] * n))
    planner = BatchPlanner(controllers)
    scorer = ScoreKeeper(n, obs, TIMESTEP, max_steps * TIMESTEP, centerline(map_path, start_pose))
    alive = scorer.alive

    def row(actions):
        return (obs['poses_x'].copy(), obs['poses_y'].copy(), obs['poses_theta'].copy(),
                np.asarray(obs['linear_vels_x'], dtype=np.float64).copy(), actions[:, 0].copy(),
                actions[:, 1].copy(), scorer.progress.copy(), alive.copy())

    t, rows = [0.0], [row(np.zeros((n, 2)))]
    sim_time, steps = 0.0, 0
    while alive.any() and steps < max_steps:
        actions = planner.plan(obs, alive)
        obs, step_reward, _, _ = env.step(actions)
        sim_time += step_reward
        steps += 1
        scorer.step(obs, sim_time)
        t.append(sim_time)
        rows.append(row(actions))

    results = scorer.results(obs, sim_time)
    cols = [np.array(c) for c in zip(*rows)]
    race = dict(zip(('x', 'y', 'theta', 'speed', 'steer', 'cmd_speed', 'progress', 'alive'), cols))
    race.update({
        't': np.array(t), 'track': track, 'map_path': map_path, 'start_pose': np.array(start_pose),
        'max_time': max_steps * TIMESTEP, 'hidden': np.array(hidden), 'params': params,
        'length': scorer.line.length, 'title': title,
        'fitness': np.array([r['fitness'] for r in results]),
        'crashed': np.array([r['crashed'] for r in results]),
        'progress_pct': np.array([r['progress_pct'] for r in results]),
        'distance_m': np.array([r['distance_m'] for r in results]),
        'lap_time_s': np.array([np.nan if r['lap_time_s'] is None else r['lap_time_s'] for r in results]),
    })
    if names is not None:
        race['names'] = np.array(names)
        race['colours'] = np.array(colours if colours is not None else
                                   [NAMED_COLOURS[i % len(NAMED_COLOURS)] for i in range(n)], dtype=np.uint8)
    return race, results, env


def record_run(params, hidden, track, all_tracks, max_steps, env=None, fast=False):
    """@brief Drive one car on one track and record every step (the clip of a best run).

    @param params     Flat weight vector.
    @param hidden     Hidden layer sizes.
    @param track      Track name.
    @param all_tracks Result of load_tracks().
    @param max_steps  Step limit.
    @param env        Optional 1-car env for this track, to reuse.
    @param fast       Build the env with fast_sim (bit-identical to the gym env) when env is None.
    @return tuple (clip dict, result dict, env).
    """
    race, (result,), env = record_race(np.asarray(params)[None, :], hidden, track, all_tracks,
                                       max_steps, env=env, fast=fast)
    t = race['t']
    # Lap done as the scorer judged it: 0 until the lap is complete, then 1.
    lap_times = np.array([] if result['lap_time_s'] is None else [result['lap_time_s']])
    lap = (t >= result['lap_time_s'] - 1e-9).astype(int) if len(lap_times) else np.zeros(len(t), int)
    clip = {
        't': t, **{k: race[k][:, 0] for k in ('x', 'y', 'theta', 'speed', 'steer', 'cmd_speed', 'progress')},
        'lap': lap, 'track': track, 'map_path': race['map_path'], 'start_pose': race['start_pose'],
        'max_time': race['max_time'], 'hidden': race['hidden'], 'params': np.asarray(params),
        'length': race['length'], 'crashed': result['crashed'], 'fitness': result['fitness'],
        'progress_pct': result['progress_pct'], 'distance_m': result['distance_m'], 'lap_times_s': lap_times,
    }
    result = {**result, 'lap_times_s': [round(float(x), 3) for x in lap_times],
              'max_speed_mps': round(float(np.abs(clip['speed']).max()), 3),
              'mean_speed_mps': round(result['distance_m'] / max(result['sim_time_s'], 1e-9), 3)}
    return clip, result, env


def save_clip(path, clip):
    """@brief Write a clip to .npz (write then rename, so a crash never leaves a half file).

    @param path Output path.
    @param clip Dict from record_run().
    """
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **clip)
    os.replace(tmp, path)


def load_clip(path):
    """@brief Read a clip written by save_clip().

    @param path .npz path.
    @return dict with plain Python values for the scalar fields.
    """
    data = np.load(path, allow_pickle=False)
    clip = {k: data[k] for k in data.files}
    for k in ('track', 'map_path', 'title', 'pick'):
        if k in clip:
            clip[k] = str(clip[k])
    if 'gen' in clip:  # race clips from demo.py
        clip['gen'] = int(clip['gen'])
    if 'names' in clip:  # head-to-head clips
        clip['names'] = [str(name) for name in clip['names']]
    if not os.path.exists(clip['map_path'] + '.yaml'):  # project moved: find the map by track name
        clip['map_path'] = load_tracks()[clip['track']][0]
    for k in ('max_time', 'length', 'fitness', 'progress_pct', 'distance_m', 'crashed'):
        if k in clip and clip[k].ndim == 0:  # one car (best_run.npz); race clips keep one per car.
            clip[k] = bool(clip[k]) if k == 'crashed' else float(clip[k])  # Old clips may lack some.
    return clip


# ----------------------------------------------------------------------------- GIF / PNG

BG = (24, 26, 32)
WALL = (205, 208, 215)
TEXT = (235, 235, 235)
CAR = (60, 220, 255)


def _speed_colour(v):
    """@brief Blue (slow) -> green -> yellow -> red (SPEED_MAX) for a speed in m/s."""
    f = float(np.clip(v / SPEED_MAX, 0.0, 1.0))
    stops = [(0.0, (60, 110, 255)), (0.4, (40, 200, 120)), (0.7, (250, 220, 50)), (1.0, (240, 50, 40))]
    for (f0, c0), (f1, c1) in zip(stops[:-1], stops[1:]):
        if f <= f1:
            a = (f - f0) / (f1 - f0)
            return tuple(int(c0[i] + a * (c1[i] - c0[i])) for i in range(3))
    return stops[-1][1]


def _font(size):
    """@brief Pillow's built-in font at a size (falls back to the fixed bitmap font)."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class TrackCanvas:
    """@brief The track image cropped to the walls, with world -> pixel conversion."""

    def __init__(self, map_path, width, margin_m=4.0):
        """@brief Load and style the map image.

        @param map_path Map path without extension (as in load_tracks()).
        @param width    Output width in pixels.
        @param margin_m Space kept round the walls (m).
        """
        with open(map_path + '.yaml') as f:
            meta = yaml.safe_load(f)
        img = Image.open(os.path.join(os.path.dirname(map_path), meta['image'])).convert('L')
        self.res = float(meta['resolution'])
        self.ox, self.oy = float(meta['origin'][0]), float(meta['origin'][1])
        self.h_full = img.height

        walls = np.array(img) < 128
        rows, cols = np.nonzero(walls)
        m = int(margin_m / self.res)
        r0, r1 = max(rows.min() - m, 0), min(rows.max() + m, img.height - 1)
        c0, c1 = max(cols.min() - m, 0), min(cols.max() + m, img.width - 1)
        self.r0, self.c0 = r0, c0
        self.scale = width / (c1 - c0 + 1)
        size = (width, int(round((r1 - r0 + 1) * self.scale)))

        # Thicken the walls so they survive the downscale, then tint.
        mask = Image.fromarray((walls * 255).astype(np.uint8)).crop((c0, r0, c1 + 1, r1 + 1))
        grow = max(1, int(round(1.5 / self.scale)) | 1)
        if grow > 1:
            mask = mask.filter(ImageFilter.MaxFilter(min(grow, 9)))
        mask = mask.resize(size, Image.BILINEAR)
        self.image = Image.composite(Image.new('RGB', size, WALL), Image.new('RGB', size, BG), mask)

    def px(self, x, y):
        """@brief World metres -> pixel (column, row) in the cropped, scaled image."""
        col = (np.asarray(x) - self.ox) / self.res
        row = self.h_full - 1 - (np.asarray(y) - self.oy) / self.res
        return (col - self.c0) * self.scale, (row - self.r0) * self.scale


def _car_polygon(cx, cy, theta, size):
    """@brief Arrow-shaped car outline (pixel coords) pointing along theta (y axis up in the world)."""
    pts = np.array([[1.0, 0.0], [-0.7, 0.55], [-0.4, 0.0], [-0.7, -0.55]]) * size
    c, s = np.cos(theta), np.sin(theta)
    xs = cx + pts[:, 0] * c - pts[:, 1] * s
    ys = cy - (pts[:, 0] * s + pts[:, 1] * c)  # image rows grow downwards
    return list(zip(xs, ys))


def _lap_text(clip, i):
    """@brief 'lap time 12.34 s' while the standing-start lap runs, 'LAP 36.53 s' once it is done."""
    if clip['lap'][i]:
        return f'LAP {clip["lap_times_s"][0]:.2f} s'
    return f'lap time {clip["t"][i]:5.2f} s'


def _hud(draw, clip, i, font, small, extra):
    """@brief Draw the text overlay for step i."""
    lines = [f'{clip["track"]}   t {clip["t"][i]:6.2f} s',
             f'speed {abs(clip["speed"][i]):4.1f} m/s   ' + _lap_text(clip, i)]
    y = 8
    for k, line in enumerate(lines):
        draw.text((10, y), line, fill=TEXT, font=font if k == 0 else small)
        y += 24 if k == 0 else 18
    if extra:
        draw.text((10, draw.im.size[1] - 22), extra, fill=(170, 170, 170), font=small)


def render_gif(clip, gif_path, fps=20, speed=2.0, width=800, png_path=None, title=''):
    """@brief Render a clip to an animated GIF (and optionally a still PNG of the whole run).

    The trail behind the car is coloured by speed (blue slow, red at SPEED_MAX).

    @param clip     Dict from record_run() / load_clip().
    @param gif_path Output .gif path (None to skip the GIF).
    @param fps      Frames per second of the GIF.
    @param speed    Playback speed (2.0: twice real time).
    @param width    Image width in pixels.
    @param png_path Output .png of the full run (None to skip).
    @param title    Extra line shown at the bottom (e.g. generation and score).
    """
    canvas = TrackCanvas(clip['map_path'], width)
    font, small = _font(18), _font(14)
    px, py = canvas.px(clip['x'], clip['y'])
    line_w = max(2, int(round(width / 400)))
    car_size = max(9, width / 45)
    end_note = 'CRASHED' if clip['crashed'] else 'LAP' if len(clip['lap_times_s']) else 'out of time'

    if png_path:
        still = canvas.image.copy()
        d = ImageDraw.Draw(still)
        for k in range(1, len(px), 2):
            d.line([(px[k - 1], py[k - 1]), (px[min(k + 1, len(px) - 1)], py[min(k + 1, len(px) - 1)])],
                   fill=_speed_colour(abs(clip['speed'][k])), width=line_w)
        d.polygon(_car_polygon(px[-1], py[-1], clip['theta'][-1], car_size), fill=CAR, outline=(255, 255, 255))
        _hud(d, clip, len(px) - 1, font, small, f'{title}  [{end_note}]'.strip())
        tmp = png_path[:-4] + '.tmp.png'
        still.save(tmp)
        os.replace(tmp, png_path)

    if not gif_path:
        return
    # One frame every `speed / fps` sim seconds; the trail layer is drawn incrementally.
    frame_times = np.arange(0.0, clip['t'][-1] + 1e-9, speed / fps)
    idx = np.searchsorted(clip['t'], frame_times).clip(0, len(px) - 1)
    trail = canvas.image.copy()
    td = ImageDraw.Draw(trail)
    frames, last = [], 0
    for i in idx:
        for k in range(last + 1, i + 1):
            td.line([(px[k - 1], py[k - 1]), (px[k], py[k])],
                    fill=_speed_colour(abs(clip['speed'][k])), width=line_w)
        last = max(last, i)
        frame = trail.copy()
        d = ImageDraw.Draw(frame)
        d.polygon(_car_polygon(px[i], py[i], clip['theta'][i], car_size), fill=CAR, outline=(255, 255, 255))
        _hud(d, clip, i, font, small, title)
        frames.append(frame.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    # Hold the last frame for 2 s.
    frames.extend([frames[-1]] * int(2 * fps))
    tmp = gif_path[:-4] + '.tmp.gif'
    frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=int(1000 / fps),
                   loop=0, optimize=False, disposal=1)
    os.replace(tmp, gif_path)


# ----------------------------------------------------------------------------- live playback

def as_race(clip):
    """@brief A clip of one car (best_run.npz) or a race clip, as race arrays for playback.

    @return dict: t (steps,); x, y, theta, speed, alive (steps, cars); progress (steps, cars)
            or None (clips from older versions); lap_time (cars,), NaN if no lap; stop (cars,),
            the step each car stopped at; length, map_path, track, title; names (cars,) and
            colours (cars, 3), or None.
    """
    if np.ndim(clip['x']) == 2:
        race = {k: clip[k] for k in ('t', 'x', 'y', 'theta', 'speed', 'alive', 'progress')}
        race['lap_time'] = np.asarray(clip['lap_time_s'], dtype=np.float64)
        title = clip.get('title', '')
    else:  # one car: its recording ends when it stops
        race = {k: np.asarray(clip[k])[:, None] for k in ('t', 'x', 'y', 'theta', 'speed')}
        race['t'] = np.asarray(clip['t'])
        race['progress'] = np.asarray(clip['progress'])[:, None] if 'progress' in clip else None
        laps = clip['lap_times_s']
        race['lap_time'] = np.array([laps[0] if len(laps) else np.nan])
        alive = np.ones((len(race['t']), 1), dtype=bool)
        alive[-1] = not (clip['crashed'] or len(laps))
        race['alive'] = alive
        title = clip['track']
    alive = race['alive']
    race['stop'] = np.where(alive.all(axis=0), len(alive) - 1, np.argmin(alive, axis=0))
    race['length'] = float(clip['length']) if 'length' in clip else \
        centerline(clip['map_path'], tuple(clip['start_pose'])).length
    race.update(map_path=clip['map_path'], track=clip['track'], title=title,
                names=list(clip['names']) if 'names' in clip else None, colours=clip.get('colours'))
    return race


def summary(race):
    """@brief One line on how a race ended."""
    lapped = ~np.isnan(race['lap_time'])
    n = len(lapped)
    if race.get('names'):
        return head_to_head(race)
    if n == 1:
        return (f'LAP {race["lap_time"][0]:.2f} s' if lapped[0] else
                'crashed' if not race['alive'][-1, 0] else 'out of time')
    if not lapped.any():
        best = '' if race['progress'] is None else \
            f': the furthest got {100 * race["progress"][-1].max() / race["length"]:.0f}% of the way round'
        return f'none of the {n} finished the lap{best}'
    return f'{int(lapped.sum())} of {n} finished the lap, the fastest in {np.nanmin(race["lap_time"]):.2f} s'


def head_to_head(race):
    """@brief Who won a race of named cars, and how each did, e.g.
    'baseline wins by 22.39 s: John lap 49.14 s, baseline lap 26.75 s' ('John lap 36.08 s' alone)."""
    names, lap = race['names'], race['lap_time']
    last = race['alive'][-1]
    pct = None if race['progress'] is None else 100 * race['progress'][-1] / race['length']

    def how(i):
        if not np.isnan(lap[i]):
            return f'lap {lap[i]:.2f} s'
        where = '' if pct is None else f' at {np.floor(pct[i]):.0f}%'
        return ('out of time' if last[i] else 'crashed') + where

    if len(names) == 1:
        return f'{names[0]} {how(0)}'
    lapped = np.flatnonzero(~np.isnan(lap))
    if len(lapped):
        order = lapped[np.argsort(lap[lapped], kind='stable')]
        if len(order) == 1:
            win = f'{names[order[0]]} wins, the only one to finish the lap'
        elif lap[order[1]] == lap[order[0]]:
            win = 'a dead heat'
        else:
            win = f'{names[order[0]]} wins by {lap[order[1]] - lap[order[0]]:.2f} s'
    elif pct is not None:
        win = f'{names[int(np.argmax(pct))]} wins, getting furthest round'
    else:
        win = 'no one finished the lap'
    return win + ': ' + ', '.join(f'{name} {how(i)}' for i, name in enumerate(names))


def play(clips, speed=1.0, hold=True, wait=False):
    """@brief Play clips in the f110 sim window, one after another, in real time.

    No physics: the recorded poses are drawn. A clip can hold one car or many; clips
    played together must share a track and a number of cars. Cars that stopped
    (crashed or finished) stay where they stopped.

    @param clips One clip, or a list (from record_run() / record_race() / load_clip()).
    @param speed Playback speed (1.0: real time).
    @param hold  Keep the window open at the end until it is closed.
    @param wait  Start each race only when SPACE is pressed (handy when screen recording).
    """
    races = [as_race(c) for c in (clips if isinstance(clips, (list, tuple)) else [clips])]
    n, map_path = races[0]['x'].shape[1], races[0]['map_path']
    if any(r['x'].shape[1] != n or r['map_path'] != map_path for r in races):
        raise ValueError('clips played together need the same track and number of cars')
    env = make_ghost_env(map_path, n)
    add_race_view(env)
    keys = {'space': False}

    def on_key_press(symbol, modifiers):
        from pyglet.window import key
        if symbol == key.SPACE:
            keys['space'] = True

    def show(race, i, note='', snap=False):
        """Draw step i: cars that stopped are drawn where they stopped."""
        j = np.minimum(i, race['stop'])
        cars = np.arange(n)
        alive = race['alive'][i]
        lapped = ~alive & ~np.isnan(race['lap_time'])
        env.unwrapped.render_obs = {'ego_idx': 0, 'poses_x': race['x'][j, cars], 'poses_y': race['y'][j, cars],
                          'poses_theta': race['theta'][j, cars], 'lap_times': race['t'][i:i + 1],
                          'lap_counts': lapped.astype(float)}
        env.unwrapped.view = {
            'alive': alive, 'time': race['t'][i], 'length': race['length'], 'title': race['title'],
            'progress': None if race['progress'] is None else race['progress'][j, cars],
            'lap_time': np.where(lapped, race['lap_time'], np.nan), 'speed': race['speed'][j, cars],
            'note': note, 'snap': snap, 'names': race['names'], 'colours': race['colours']}
        env.render(mode='human')
        if env.unwrapped.renderer is not None and not keys.get('hooked'):
            env.unwrapped.renderer.push_handlers(on_key_press=on_key_press)
            keys['hooked'] = True

    def result(race):
        """The result line under the status; a lone named car's own line already says it."""
        return '' if race['names'] and len(race['names']) == 1 else summary(race)

    def pause(race, i, note):
        keys['space'] = False
        while not keys['space']:
            show(race, i, note)

    try:
        for k, race in enumerate(races):
            show(race, 0, snap=True)
            if wait:
                pause(race, 0, '[press SPACE to start]')
            start, i, last = time.time(), 0, len(race['t']) - 1
            while i < last:
                # Skip ahead to the step that matches the wall clock, so playback keeps real speed.
                i = min(int(np.searchsorted(race['t'], (time.time() - start) * speed)), last)
                show(race, i)
            print(f'{race["track"]}: {summary(race)}' if race['names'] else
                  f'{race["title"]}: {summary(race)} ({race["t"][-1]:.2f} s)')
            if k + 1 < len(races) and wait:
                pause(race, last, '\n'.join(filter(None, (result(race), '[press SPACE for the next race]'))))
            elif k + 1 < len(races):
                show(race, last, result(race))
                time.sleep(2.0)
        if hold:
            print('Close the window to exit.')
            while True:
                show(races[-1], len(races[-1]['t']) - 1, result(races[-1]))
    except Exception as ex:
        if not is_window_closed(ex):
            raise


def default_name(path):
    """@brief A car's name from its weights file: the run folder, plus the file name unless it is best.npz."""
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    stem = os.path.splitext(os.path.basename(path))[0]
    return folder if stem == 'best' else f'{folder}/{stem}'


def main():
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('files', nargs='+', help='clips (best_run.npz, race clips) played in turn, or '
                        'weights files (best.npz) with --track: several race each other at once')
    parser.add_argument('--track', help='track to record on, when the files are weights files')
    parser.add_argument('--names', nargs='+', help='a name for each weights file, shown in the window '
                        '(default: their run folder names)')
    parser.add_argument('--solo', action='store_true', help='each weights file races alone, played one after '
                        'another in the order given (default: they race each other at once)')
    parser.add_argument('--max-time', type=float, default=90.0, help='sim seconds when recording from weights')
    parser.add_argument('--speed', type=float, default=1.0, help='playback speed (default real time)')
    parser.add_argument('--wait', action='store_true', help='start each race when SPACE is pressed')
    parser.add_argument('--gif', metavar='OUT', help='write an animated GIF (and OUT.png) of one car instead of playing')
    parser.add_argument('--fps', type=int, default=20, help='GIF frames per second')
    parser.add_argument('--width', type=int, default=800, help='GIF width in pixels')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')

    weights = [path for path in args.files if 'x' not in np.load(path).files]
    if weights and (len(weights) < len(args.files) or not args.track):
        parser.error('weights files (best.npz) need --track, and cannot be mixed with clips')
    if args.names and len(args.names) != len(weights):
        parser.error(f'--names needs one name per weights file ({len(weights)})')
    if args.solo and not weights:
        parser.error('--solo is for weights files recorded with --track')
    max_steps = int(args.max_time / TIMESTEP)
    if not weights:
        clips = [load_clip(path) for path in args.files]
    elif len(weights) == 1 and not args.names and not args.solo:
        params, hidden = best_from_saved(weights[0])
        clip, result, _ = record_run(params, hidden, args.track, load_tracks(), max_steps)
        print(f'Recorded {args.track}: {result}')
        clips = [clip]
    else:
        names = args.names or [default_name(path) for path in weights]
        nets = [best_from_saved(path) for path in weights]
        if not args.solo and any(hidden != nets[0][1] for _, hidden in nets):
            parser.error('these nets have different layer sizes, so they cannot race in one batch: '
                         + ', '.join(f'{name} {list(hidden)}' for name, (_, hidden) in zip(names, nets)))
        tracks = load_tracks()
        if args.solo:   # one race per net, each in the colour it would have in a head-to-head
            clips = [record_race(params, hidden, args.track, tracks, max_steps, title=f'{args.track}  -  {name}',
                                 names=[name], colours=[NAMED_COLOURS[k % len(NAMED_COLOURS)]])[0]
                     for k, (name, (params, hidden)) in enumerate(zip(names, nets))]
        else:
            race, _, _ = record_race(np.vstack([params for params, _ in nets]), nets[0][1], args.track, tracks,
                                     max_steps, title=f'{args.track}  -  ' + '  vs.  '.join(names), names=names)
            clips = [race]
        for clip in clips:
            print(f'Recorded {args.track}: {head_to_head(as_race(clip))}')

    if args.gif:
        if len(clips) != 1 or np.ndim(clips[0]['x']) != 1:
            parser.error('--gif takes one clip of one car (best_run.npz)')
        out = args.gif if args.gif.endswith('.gif') else args.gif + '.gif'
        from runlog import attach
        attach(os.path.dirname(os.path.abspath(out)) or '.', os.path.basename(out)[:-4] + '.txt')
        render_gif(clips[0], out, fps=args.fps, speed=args.speed if args.speed != 1.0 else 2.0,
                   width=args.width, png_path=out[:-4] + '.png')
        print(f'Saved {out} and {out[:-4]}.png')
    else:
        play(clips, speed=args.speed, wait=args.wait)


if __name__ == '__main__':
    main()

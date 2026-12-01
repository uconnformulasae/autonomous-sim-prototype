"""
@file clip.py
@brief Record, render and replay one car's run on one track (the "clip" of a best run).

A clip is the car's run saved step by step, so it can be watched again
without the weights or re-simulating anything:

    best_run.npz
        t, x, y, theta     time (s) and pose of the car after every physics step
        speed              actual forward speed (m/s)
        steer, cmd_speed   what the net asked for (rad, m/s)
        lap                laps completed so far
        track, map_path, start_pose, max_time, hidden, params   to re-simulate it
        crashed, fitness, progress_pct, distance_m, lap_times_s   the run's stats

The recording drives the car with exactly the same steps as race() in
testing_env.py, and the sim is deterministic, so a clip is the very run that
was scored in training (record_run() checks this when given the expected score).

    python clip.py runs/<run>/best_run.npz                 # play it in the sim window
    python clip.py runs/<run>/best_run.npz --speed 3       # three times real time
    python clip.py runs/<run>/best_run.npz --gif out.gif   # export an animated GIF (+ PNG)
    python clip.py runs/<run>/best.npz --track Budapest    # record a clip from weights, then play it

In the window: scroll to zoom, drag to pan, close the window to stop.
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
from testing_env import TIMESTEP, best_from_saved, is_window_closed, make_ghost_env


# ----------------------------------------------------------------------------- recording

def record_run(params, hidden, track, all_tracks, max_steps, env=None, fast=False):
    """@brief Drive one car on one track and record every step.

    Mirrors testing_env.race() step for step (same reset, planner, scorer and
    loop), so the result equals the one that car got in training.

    @param params     Flat weight vector.
    @param hidden     Hidden layer sizes.
    @param track      Track name.
    @param all_tracks Result of load_tracks().
    @param max_steps  Step limit.
    @param env        Optional 1-car env for this track, to reuse.
    @param fast       Build the env with fast_sim (bit-identical to the gym env) when env is None.
    @return tuple (clip dict, result dict, env).
    """
    map_path, start_pose = all_tracks[track]
    if env is None:
        env = make_env(map_path, 1, fast)
    c = NNController(hidden=hidden)
    c.net.set_params(params)

    RaceCar.scan_simulator = env.unwrapped.scan_simulator  # this env's map; see make_ghost_env
    obs, _, _, _ = env.reset(np.array([start_pose]))
    planner = BatchPlanner([c])
    scorer = ScoreKeeper(1, obs, TIMESTEP, max_steps * TIMESTEP, centerline(map_path, start_pose))
    alive = scorer.alive

    rows = [(0.0, obs['poses_x'][0], obs['poses_y'][0], obs['poses_theta'][0],
             obs['linear_vels_x'][0], 0.0, 0.0, 0)]
    sim_time, steps = 0.0, 0
    while alive.any() and steps < max_steps:
        actions = planner.plan(obs, alive)
        obs, step_reward, _, _ = env.step(actions)
        sim_time += step_reward
        steps += 1
        scorer.step(obs, sim_time)
        rows.append((sim_time, obs['poses_x'][0], obs['poses_y'][0], obs['poses_theta'][0],
                     obs['linear_vels_x'][0], actions[0, 0], actions[0, 1], int(obs['lap_counts'][0])))

    (result,) = scorer.results(obs, sim_time)
    arr = np.array(rows, dtype=np.float64)
    # Lap done as the scorer judged it: 0 until the lap is complete, then 1.
    lap_times = np.array([] if result['lap_time_s'] is None else [result['lap_time_s']])
    lap = (arr[:, 0] >= result['lap_time_s'] - 1e-9).astype(int) if len(lap_times) else np.zeros(len(arr), int)
    clip = {
        't': arr[:, 0], 'x': arr[:, 1], 'y': arr[:, 2], 'theta': arr[:, 3],
        'speed': arr[:, 4], 'steer': arr[:, 5], 'cmd_speed': arr[:, 6], 'lap': lap,
        'track': track, 'map_path': map_path, 'start_pose': np.array(start_pose),
        'max_time': max_steps * TIMESTEP, 'hidden': np.array(hidden), 'params': np.asarray(params),
        'crashed': result['crashed'], 'fitness': result['fitness'], 'progress_pct': result['progress_pct'],
        'distance_m': result['distance_m'], 'lap_times_s': lap_times,
    }
    result = {**result, 'lap_times_s': [round(float(x), 3) for x in lap_times],
              'max_speed_mps': round(float(np.abs(arr[:, 4]).max()), 3),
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
    for k in ('track', 'map_path'):
        clip[k] = str(clip[k])
    if not os.path.exists(clip['map_path'] + '.yaml'):  # project moved: find the map by track name
        clip['map_path'] = load_tracks()[clip['track']][0]
    for k in ('max_time', 'fitness', 'progress_pct', 'distance_m'):
        if k in clip:  # clips from older versions have score / race_score instead
            clip[k] = float(clip[k])
    clip['crashed'] = bool(clip['crashed'])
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

def play(clip, speed=1.0, hold=True):
    """@brief Play a clip in the f110 sim window (no physics: the recorded poses are drawn).

    @param clip  Dict from record_run() / load_clip().
    @param speed Playback speed (1.0: real time).
    @param hold  Keep the window open at the end until it is closed.
    """
    env = make_ghost_env(clip['map_path'], 1)
    i_ref = {'i': 0}

    def follow(e):
        i = i_ref['i']
        x = e.cars[0].vertices[::2]
        y = e.cars[0].vertices[1::2]
        top, bottom, left, right = max(y), min(y), min(x), max(x)
        e.score_label.text = (f'{clip["track"]}  t {clip["t"][i]:6.2f}s  speed {abs(clip["speed"][i]):4.1f} m/s  '
                              + _lap_text(clip, i))
        e.score_label.x = left
        e.score_label.y = top - 700
        e.left, e.right = left - 800, right + 800
        e.top, e.bottom = top + 800, bottom - 800

    env.add_render_callback(follow)
    lap_counts = np.zeros(1)
    start = time.time()
    i, n = 0, len(clip['t'])
    try:
        while i < n:
            # Skip ahead to the step that matches the wall clock, so playback keeps real speed.
            target = (time.time() - start) * speed
            i = min(int(np.searchsorted(clip['t'], target)), n - 1)
            i_ref['i'] = i
            lap_counts[0] = clip['lap'][i]
            env.render_obs = {'ego_idx': 0, 'poses_x': clip['x'][i:i + 1], 'poses_y': clip['y'][i:i + 1],
                              'poses_theta': clip['theta'][i:i + 1],
                              'lap_times': clip['t'][i:i + 1], 'lap_counts': lap_counts}
            env.render(mode='human_fast')
            if i == n - 1:
                break
        outcome = 'crashed' if clip['crashed'] else 'lap done' if len(clip['lap_times_s']) else 'out of time'
        print(f'{clip["track"]}: {outcome} at {clip["t"][-1]:.2f}s, {clip["distance_m"]:.1f} m'
              + (f', lap time {clip["lap_times_s"][0]:.2f}s' if len(clip['lap_times_s']) else ''))
        if hold:
            print('Close the window to exit.')
            while True:
                env.render(mode='human')
    except Exception as ex:
        if not is_window_closed(ex):
            raise


def main():
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('file', help='a clip (best_run.npz) or a weights file (best.npz) with --track')
    parser.add_argument('--track', help='track to record on, when FILE is a weights file')
    parser.add_argument('--max-time', type=float, default=60.0, help='sim seconds when recording from weights')
    parser.add_argument('--speed', type=float, default=1.0, help='playback speed (default real time)')
    parser.add_argument('--gif', metavar='OUT', help='write an animated GIF (and OUT.png) instead of playing')
    parser.add_argument('--fps', type=int, default=20, help='GIF frames per second')
    parser.add_argument('--width', type=int, default=800, help='GIF width in pixels')
    args = parser.parse_args()
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')

    data = np.load(args.file)
    if 'x' in data.files:
        clip = load_clip(args.file)
    else:
        if not args.track:
            parser.error('FILE is a weights file; pass --track to record a clip from it')
        params, hidden = best_from_saved(args.file)
        clip, result, _ = record_run(params, hidden, args.track, load_tracks(),
                                     int(args.max_time / TIMESTEP))
        print(f'Recorded {args.track}: {result}')

    if args.gif:
        out = args.gif if args.gif.endswith('.gif') else args.gif + '.gif'
        from runlog import attach
        attach(os.path.dirname(os.path.abspath(out)) or '.', os.path.basename(out)[:-4] + '.txt')
        render_gif(clip, out, fps=args.fps, speed=args.speed if args.speed != 1.0 else 2.0,
                   width=args.width, png_path=out[:-4] + '.png')
        print(f'Saved {out} and {out[:-4]}.png')
    else:
        play(clip, speed=args.speed)


if __name__ == '__main__':
    main()

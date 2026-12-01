"""
@file testing_env.py
@brief Race a population of randomly initialised neural nets on one track.

Creates n NNControllers (each with its own random weights), saves every net's
weights and biases, then races all n cars at once on the same track from the
same start pose and records how each did.

The cars are "ghosts" to each other (see make_ghost_env): car-to-car collisions
are off and no car sees the others in its LiDAR, so every car drives exactly as
it would alone. A crashed car is stopped and left where it is.

Outputs, in runs/<track>_<timestamp>/:
    weights.npz  params      (n, P) flat weights+biases per car, as MLP.get_params()
                 layer_sizes layer sizes of the MLP, to rebuild it
                 seeds       weight-init seed per car
    results.csv  car, seed, fitness, outcome, lap_time_s, progress_m, progress_pct, crashed,
                 death_time_s, sim_time_s, distance_m, median_speed_mps, laps (see scoring.py)

    death_time_s is the sim time of the crash, empty if the car never crashed
    (it completed its lap or hit --max-time).

Rendering is on by default: the camera follows the leading car (orange),
running cars are purple and crashed cars grey. When the race ends the window
stays open until you close it. Closing it mid-race stops the race early and
still saves the results.

    python testing_env.py -n 20
    python testing_env.py -n 50 --map Monza --max-time 30
    python testing_env.py -n 200 --headless                  # no window, much faster
    python testing_env.py --load runs/<run>/weights.npz      # re-race saved nets
"""

import argparse
import csv
import math
import os
import time

import numpy as np

from f110_gym.envs.base_classes import Integrator, RaceCar
from nn_controller import HERE, NUM_BEAMS, BatchPlanner, NNController, load_tracks, make_env
from runlog import attach, capture
from scoring import ScoreKeeper, centerline, describe


MAP = "Budapest"
NUM_AGENTS = 10
TIMESTEP = 0.01  # s, env physics step

# Car colours in the render window (RGB).
LEADER_COLOUR = (255, 140, 0)
ALIVE_COLOUR = (172, 97, 185)
DEAD_COLOUR = (110, 110, 110)
FINISHED_COLOUR = (70, 200, 100)
NAMED_COLOURS = ((255, 140, 0), (60, 190, 255), (255, 90, 170), (150, 220, 70))  # named cars, in order
WHITE = (255, 255, 255)
# Render window camera and labels (drawing units are 50 per metre).
VIEW_MIN_HALF = 800   # the camera never shows less than 16 m either side of the cars
VIEW_MARGIN = 400     # space kept round the outermost cars (8 m)
LABEL_PX = 20         # status text height on screen, whatever the zoom


def is_window_closed(ex):
    """@brief Whether an exception means the render window was closed.

    @param ex The exception caught from env.render().
    @return bool True if the user closed the window.
    """
    # EnvRenderer.on_close raises a plain Exception with this message.
    return 'window was closed' in str(ex)


def add_race_view(env):
    """@brief Register a render callback that shows a race, live or replayed.

    The callback reads env.unwrapped.view, a dict that race() (live) or clip.play()
    (replay) keeps up to date:
        alive     (cars,) bool, still racing
        progress  (cars,) furthest forward progress along the centerline (m), or None
        time      race clock (s)
        length    lap length (m)
        lap_time  (cars,) lap time of each car that has finished, NaN otherwise (optional)
        speed     (cars,) forward speed (m/s), shown for one car or named cars (optional)
        names     (cars,) a name per car, for a head-to-head (optional)
        colours   (cars, 3) RGB of each named car (optional; default NAMED_COLOURS in order)
        title     line shown above the status (optional)
        note      text shown under the status, split into lines at each newline (optional)
        snap      True to jump the camera into place instead of gliding (optional, cleared)

    Car colours: the leader (furthest along of the cars still racing) orange, the
    other racing cars purple, cars that finished the lap green, crashed cars grey.
    Named cars instead keep their own colour (NAMED_COLOURS, in order) unless they
    crash, and each gets a line in that colour under the status.
    The camera keeps every racing car in view (every car once none is racing), never
    closer than 32 m across. Scrolling or dragging takes the camera over; press C to
    give it back.

    @param env The gym env.
    """
    cam = {'ready': False, 'manual': False, 'centre': None, 'zoom': None}

    def take_over(*_):
        cam['manual'] = True

    def on_key_press(symbol, modifiers):
        from pyglet.window import key
        if symbol == key.C:
            cam['manual'], cam['centre'] = False, None

    def render_callback(e):
        if not cam['ready']:  # the window exists from the first render on
            import pyglet
            e.push_handlers(on_mouse_scroll=take_over, on_mouse_drag=take_over, on_key_press=on_key_press)
            cam['label'] = lambda: pyglet.text.Label('', font_size=36, anchor_x='center', anchor_y='top',
                                                     batch=e.batch)
            cam['title'], cam['extra'] = cam['label'](), []
            e.score_label.anchor_y = 'top'
            cam['ready'] = True
        v = env.unwrapped.view
        alive = v['alive']
        n = len(alive)
        progress = v['progress'] if v.get('progress') is not None else np.zeros(n)
        lap_time = v['lap_time'] if v.get('lap_time') is not None else np.full(n, np.nan)
        finished = ~np.isnan(lap_time)
        leader = int(np.argmax(np.where(alive, progress, -1))) if alive.any() else -1
        names, speed, colours = v.get('names'), v.get('speed'), v.get('colours')

        def own(i):
            return tuple(int(c) for c in colours[i]) if colours is not None else NAMED_COLOURS[i % len(NAMED_COLOURS)]

        for i, car in enumerate(e.cars):
            if names is not None:
                colour = own(i) if alive[i] or finished[i] else DEAD_COLOUR
            else:
                colour = (LEADER_COLOUR if i == leader else ALIVE_COLOUR if alive[i]
                          else FINISHED_COLOUR if finished[i] else DEAD_COLOUR)
            car.colors = list(colour) * 4

        if v.pop('snap', False):
            cam['centre'] = None
        if not cam['manual']:
            framed = e.poses[alive] if alive.any() else e.poses
            _frame_cars(e, cam, 50.0 * framed[:, :2])

        status, lines = [f'{v["time"]:.1f} s'], []   # lines: (text, colour) under the status
        pct = np.floor(100.0 * progress / v["length"])  # 99.6% is not the whole lap
        known = v.get('progress') is not None             # old clips have no progress
        if names is not None:
            for i, name in enumerate(names):
                if finished[i]:
                    state = f'LAP {lap_time[i]:.2f} s'
                elif not alive[i]:
                    state = 'crashed' + (f' at {pct[i]:.0f}% of the lap' if known else '')
                else:
                    state = (f'{pct[i]:.0f}% of the lap' if known else 'racing') + \
                        (f'     {abs(speed[i]):.1f} m/s' if speed is not None else '')
                lines.append((f'{name}     {state}', own(i)))
        elif n == 1:
            if speed is not None:
                status.append(f'{abs(speed[0]):.1f} m/s')
            if finished[0]:
                status.append(f'LAP {lap_time[0]:.2f} s')
            elif known:
                status.append(f'{pct[0]:.0f}% of the lap' + ('' if alive[0] else ', crashed'))
            elif not alive[0]:
                status.append('crashed')
        else:
            status += [f'racing {int(alive.sum())}/{n}', f'finished {int(finished.sum())}',
                       f'crashed {int((~alive & ~finished).sum())}']
            if leader >= 0 and known:
                status.append(f'leader {pct[leader]:.0f}% of the lap')
        lines += [(text, WHITE) for text in v.get('note', '').split('\n')]
        while len(cam['extra']) < len(lines):
            cam['extra'].append(cam['label']())
        lines += [('', WHITE)] * (len(cam['extra']) - len(lines))
        _place_labels(e, [(cam['title'], v.get('title', ''), 1.25, WHITE),
                          (e.score_label, '     '.join(status), 1.0, WHITE)]
                      + [(label, text, 1.0, colour) for label, (text, colour) in zip(cam['extra'], lines)])
    env.add_render_callback(render_callback)


def _frame_cars(e, cam, pts):
    """@brief Move the camera to fit points (drawing units), keeping the window's aspect ratio.

    Glides there (a fifth of the way each frame) unless cam['centre'] is None.
    """
    w, h = e.get_size()
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    half = np.maximum((hi - lo) / 2 + VIEW_MARGIN, VIEW_MIN_HALF)
    centre, zoom = (lo + hi) / 2, max(2 * half[0] / w, 2 * half[1] / h)
    if cam['centre'] is not None:
        centre = cam['centre'] + 0.2 * (centre - cam['centre'])
        zoom = cam['zoom'] * (zoom / cam['zoom']) ** 0.2
    cam['centre'], cam['zoom'] = centre, zoom
    e.zoom_level, e.zoomed_width, e.zoomed_height = zoom, zoom * w, zoom * h
    e.left, e.right = centre[0] - zoom * w / 2, centre[0] + zoom * w / 2
    e.bottom, e.top = centre[1] - zoom * h / 2, centre[1] + zoom * h / 2


def _place_labels(e, lines):
    """@brief Stack (label, text, scale, colour) lines at the top of the view, the same size on screen at any zoom.

    The labels live in world units, so they are laid out again whenever the camera
    moves. Moving a pyglet label only shifts its vertices, rounding each move to a
    whole unit, and those errors pile up into drift.
    """
    z = e.zoom_level
    y = e.top - 14 * z
    for label, text, scale, colour in lines:
        px = LABEL_PX * scale * z
        pt = 1.02 ** round(math.log(px * 0.75, 1.02))  # points, on a 2% grid so fonts get reused
        state = (text, (e.left + e.right) / 2, y, pt, colour)
        if getattr(label, '_placed', None) != state or label.text != text:  # the gym rewrites its own label
            if tuple(label.color[:3]) != colour:  # recolours the current glyphs at once: before the relayout
                label.color = (*colour, 255)
            label.begin_update()
            label.text, label.x, label.y, label.font_size = state[:4]
            label.end_update()
            label._placed = state
        y -= 1.6 * px


def make_population(n, base_seed):
    """@brief Make n controllers, each seeded base_seed + i so a run can be reproduced.

    @param n         Population size.
    @param base_seed Seed of car 0.
    @return tuple (controllers, seeds).
    """
    seeds = [base_seed + i for i in range(n)]
    return [NNController(seed=s) for s in seeds], seeds


def load_population(path):
    """@brief Load a population from a weights.npz file.

    @param path Path to the .npz written by save_weights().
    @return tuple (controllers, seeds).
    """
    data = np.load(path)
    controllers = []
    for params in data['params']:
        c = NNController(hidden=tuple(data['layer_sizes'][1:-1]))
        c.net.set_params(params)
        controllers.append(c)
    seeds = list(data['seeds']) if 'seeds' in data.files else list(range(len(controllers)))
    return controllers, seeds


def save_weights(path, controllers, seeds):
    """@brief Save a population as weights.npz (params, layer_sizes, seeds).

    @param path        Output .npz path.
    @param controllers The population.
    @param seeds       Weight-init seed of each car.
    """
    first = controllers[0].net
    layer_sizes = [first.weights[0].shape[0]] + [W.shape[1] for W in first.weights]
    tmp = os.path.splitext(path)[0] + '.tmp.npz'  # write then rename, so a crash never leaves a half file
    np.savez(tmp,
             params=np.stack([c.net.get_params() for c in controllers]),
             layer_sizes=np.array(layer_sizes),
             seeds=np.array(seeds))
    os.replace(tmp, path)


def _use_scan_beams(num_beams):
    """@brief Make every RaceCar built from now on use `num_beams` LiDAR beams.

    The env has no setting for this (the car's default is 1080), so the car's
    constructor is wrapped once to fill it in. Idempotent.

    @param num_beams Beams per scan.
    """
    if getattr(RaceCar.__init__, '_beams', None) == num_beams:
        return
    original = getattr(RaceCar.__init__, '_original', RaceCar.__init__)

    def init(self, *args, **kwargs):
        kwargs.setdefault('num_beams', num_beams)
        original(self, *args, **kwargs)

    init._original, init._beams = original, num_beams
    RaceCar.__init__ = init


def make_ghost_env(map_path, n):
    """@brief Make an n-car env where the cars cannot collide with or see each other.

    @param map_path Map path without extension.
    @param n        Number of cars.
    @return The gym env.
    """
    # RaceCar keeps one LiDAR simulator (and so one map) for the whole process,
    # and every new env loads its map into it. Clearing it first gives this env
    # a simulator of its own, which race() swaps back in, so envs for different
    # tracks can live in one process without racing on each other's maps.
    RaceCar.scan_simulator = None
    _use_scan_beams(NUM_BEAMS)
    env = make_env(map=map_path, map_ext='.png',
                   num_agents=n, timestep=TIMESTEP, integrator=Integrator.RK4)
    env.scan_simulator = RaceCar.scan_simulator
    sim = env.sim

    # Car-to-car collisions: replace the GJK check with "nobody touching".
    # Wall collisions are checked separately per car and still apply.
    def no_car_collisions():
        sim.collisions = np.zeros(sim.num_agents)
        sim.collision_idx = -1 * np.ones(sim.num_agents)
    sim.check_collision = no_car_collisions

    # LiDAR: skip ray-casting the other cars into each car's scan.
    for agent in sim.agents:
        agent.ray_cast_agents = lambda scan: scan
        _freeze_on_crash(agent)
    return env


def _freeze_on_crash(agent):
    """@brief Stop simulating a car once it crashes.

    A crashed car sits still and nothing reads its scan (the scorer only looks
    at living cars), so re-running its physics and LiDAR every step
    is wasted work. After the first crash its last scan is replayed instead.

    @param agent The RaceCar to patch.
    """
    update_pose, update_scan, reset = agent.update_pose, agent.update_scan, agent.reset
    frozen = {'scan': None}

    def patched_update_pose(steer, vel):
        if frozen['scan'] is not None:
            return frozen['scan']
        return update_pose(steer, vel)

    def patched_update_scan(agent_scans, idx):
        if frozen['scan'] is not None:
            agent_scans[idx] = frozen['scan']
            return
        update_scan(agent_scans, idx)
        if agent.in_collision:
            frozen['scan'] = agent_scans[idx]

    def patched_reset(pose):
        frozen['scan'] = None
        reset(pose)

    agent.update_pose = patched_update_pose
    agent.update_scan = patched_update_scan
    agent.reset = patched_reset


def race(env, controllers, start_pose, max_steps, render):
    """@brief Race all cars over one standing-start lap: each car drives until it
    completes the lap or crashes; the race ends when all have, or time runs out.

    @param env         Env from make_ghost_env().
    @param controllers One NNController per car.
    @param start_pose  (x, y, theta) shared by all cars.
    @param max_steps   Step limit.
    @param render      Whether to render.
    @return tuple (results, window_open). window_open is False if the render
            window was closed, which also ends the race early.
    """
    n = len(controllers)
    RaceCar.scan_simulator = env.unwrapped.scan_simulator  # this env's map; see make_ghost_env
    obs, _, _, _ = env.reset(np.array([start_pose] * n))
    planner = BatchPlanner(controllers)  # all cars' nets in one batched forward pass

    scorer = ScoreKeeper(n, obs, TIMESTEP, max_steps * TIMESTEP, centerline(env.unwrapped.map_name, start_pose))
    alive = scorer.alive
    # Shared with the render callback; the arrays are updated in place.
    view = env.unwrapped.view = {'alive': alive, 'progress': scorer.progress, 'time': 0.0,
                                 'length': scorer.line.length, 'lap_time': scorer.lap_time, 'snap': True}

    sim_time = 0.0
    steps = 0
    # The env's own done flag only tracks car 0, so it is ignored here.
    while alive.any() and steps < max_steps:
        actions = planner.plan(obs, alive)  # stopped (crashed or finished) cars get [0, 0]
        obs, step_reward, _, _ = env.step(actions)
        sim_time += step_reward
        steps += 1

        scorer.step(obs, sim_time)
        if render:
            view['time'] = sim_time
            view['speed'] = obs['linear_vels_x']
            try:
                env.render(mode='human')
            except Exception as ex:
                if not is_window_closed(ex):
                    raise
                print(f'Window closed at {sim_time:.2f}s; stopping the race early.')
                render = False
                break

    return scorer.results(obs, sim_time), render


def show_best(params, hidden, track, all_tracks, max_steps):
    """@brief Render one car on one track; the window stays up until closed.

    @param params     Flat weight vector of the car.
    @param hidden     Hidden layer sizes.
    @param track      Track name.
    @param all_tracks Result of load_tracks().
    @param max_steps  Step limit.
    """
    print(f'\nShowing the final best car on {track}. Close the window to exit.')
    c = NNController(hidden=hidden)
    c.net.set_params(params)
    map_path, start_pose = all_tracks[track]
    env = make_ghost_env(map_path, 1)
    add_race_view(env)
    (r,), window_open = race(env, [c], start_pose, max_steps, render=True)
    print(f'{track}: {describe(r)}  fitness {r["fitness"]:.4f}  dist={r["distance_m"]:.1f}m')
    if window_open:
        try:
            while True:
                env.render(mode='human')
        except Exception as ex:
            if not is_window_closed(ex):
                raise


def write_population(path, params, hidden):
    """@brief Save flat parameter vectors (one row per car) in the weights.npz format.

    @param path   Output .npz path.
    @param params Array (cars, P) of flat weight vectors.
    @param hidden Hidden layer sizes.
    """
    controllers = []
    for p in params:
        c = NNController(hidden=hidden)
        c.net.set_params(p)
        controllers.append(c)
    save_weights(path, controllers, list(range(len(controllers))))


def best_from_saved(path):
    """@brief Find the best car in a saved weights.npz (by results.csv next to it, if any).

    @param path Path to weights.npz or best.npz.
    @return tuple (flat params of the best car, hidden layer sizes).
    """
    controllers, _ = load_population(path)
    hidden = tuple(np.load(path)['layer_sizes'][1:-1])
    best = 0
    folder = os.path.dirname(os.path.abspath(path))
    results_csv = os.path.join(folder, 'results.csv')
    generations_csv = os.path.join(folder, 'generations.csv')
    scores = None
    if len(controllers) > 1 and os.path.exists(results_csv):
        with open(results_csv, newline='') as f:
            rows = list(csv.DictReader(f))
        key = 'fitness' if rows and 'fitness' in rows[0] else 'score'  # older files have 'score'
        scores = [float(r[key]) for r in rows]
    elif len(controllers) > 1 and os.path.exists(generations_csv):
        # a training run's population.npz is the population of the last logged generation
        with open(generations_csv, newline='') as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = max(int(r['gen']) for r in rows)
            key = 'fitness' if 'fitness' in rows[0] else 'geom_mean'  # older runs have 'geom_mean'
            by_car = {int(r['car']): float(r[key]) for r in rows if int(r['gen']) == last}
            if len(by_car) == len(controllers):
                scores = [by_car[i] for i in range(len(controllers))]
    if scores is not None and len(scores) == len(controllers):
        best = int(np.argmax(scores))
    return controllers[best].net.get_params(), hidden


def main():
    """@brief Command-line entry point: race n nets on one track and save the results."""
    ###################
    # CONFIGURE
    map = MAP
    n = NUM_AGENTS
    render = True
    ###################
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', type=int, default=n, help='number of neural nets')
    parser.add_argument('--map', default=map, help='track name from start_poses.csv')
    parser.add_argument('--seed', type=int, default=0, help='base seed for weight init')
    parser.add_argument('--max-time', type=float, default=60.0, help='sim seconds per car before stopping it')
    parser.add_argument('--load', help='race nets from a saved weights.npz instead of new random ones')
    parser.add_argument('--headless', action='store_true', help='no render window (faster)')
    args = parser.parse_args()
    capture()  # also written to console.txt in the run folder
    render = render and not args.headless

    tracks = load_tracks()
    if args.map not in tracks:
        parser.error(f'unknown track {args.map!r}; choose from: {", ".join(tracks)}')
    map_path, start_pose = tracks[args.map]

    if args.load:
        controllers, seeds = load_population(args.load)
    else:
        controllers, seeds = make_population(args.n, args.seed)

    run_dir = os.path.join(HERE, 'runs', f'{args.map.replace(" ", "")}_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(run_dir)
    attach(run_dir)
    save_weights(os.path.join(run_dir, 'weights.npz'), controllers, seeds)

    env = make_ghost_env(map_path, len(controllers))
    if render:
        add_race_view(env)

    max_steps = int(args.max_time / TIMESTEP)
    raced, window_open = race(env, controllers, start_pose, max_steps, render)
    results = [{'car': i, 'seed': seed, **r} for i, (seed, r) in enumerate(zip(seeds, raced))]
    for r in results:
        print(f"car {r['car']:3d}  {describe(r):12s}  fitness={r['fitness']:.4f}  "
              f"t={r['sim_time_s']:7.2f}s  dist={r['distance_m']:7.2f}m  "
              f"median v={r['median_speed_mps']:5.2f}m/s")

    with open(os.path.join(run_dir, 'results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    best = max(results, key=lambda r: r['fitness'])
    print(f"\nBest: car {best['car']}, {describe(best)} (fitness {best['fitness']:.4f}). Saved to {run_dir}")

    # Keep the final frame up until the window is closed.
    if window_open:
        print('Race over. Close the render window to exit.')
        try:
            while True:
                env.render(mode='human')
        except Exception as ex:
            if not is_window_closed(ex):
                raise

if __name__ == '__main__':
    main()

"""
@file fast_sim.py
@brief A much faster drop-in for make_ghost_env(): every car stepped in one numba kernel,
       with results bit-identical to the gym env, and checks that keep it that way.

The gym's Simulator.step() moves the cars one at a time from Python: per car
and per step it pushes the steering buffer with np.append, calls pid() and four
vehicle_dynamics_st() for RK4, ray-casts a LiDAR scan, draws noise and checks
for a crash, each call crossing the Python/numba boundary. The physics itself
is already compiled; the glue between the calls is what costs.

FastGhostEnv runs that same sequence for every car inside one compiled loop,
calling the gym's own compiled functions (pid, vehicle_dynamics_st, get_scan,
check_ttc_jit) with the same constants, taken from a real gym env built for
the same map. It reproduces make_ghost_env() exactly, for what this project uses:

    - cars never collide with or see each other (ghosts)
    - a crashed car is frozen: it stops moving, keeps its last scan, stays collided
    - RK4 integration, the 2-step steering delay, the iTTC crash check
    - LiDAR noise: every car's generator has the same seed, so all cars get the
      same noise each step, and one shared draw reproduces it exactly
    - lap counting and lap times, same zone and toggle rules as F110Env

It cannot render; anything with a window uses make_ghost_env().

Why the numbers can be trusted:
    1. `python fast_sim.py --verify` steps the gym env and FastGhostEnv side by
       side and compares EVERY observation field (scans, poses, speeds, yaw
       rates, collisions, lap counts, lap times) and the done flag at EVERY step,
       with scripted cars that complete several laps at different speeds, cars
       that crash, and random nets; then whole races through race(). Any
       difference, even in the last bit, fails. On success it records a
       fingerprint of the gym code it was checked against (fast_sim_verified.json).
    2. Before training, check_before_training() re-checks: if the gym code no
       longer matches that fingerprint, or a quick side-by-side run on the
       training track differs on this machine, training falls back to the gym
       env and says why. So a mismatch can cost speed, never correctness.

    python fast_sim.py --verify                     # full check on Budapest
    python fast_sim.py --verify --tracks Monza Spa  # other tracks
    python fast_sim.py --verify --all               # every track (slow)
"""

import argparse
import glob
import hashlib
import inspect
import json
import os
import time

import numpy as np
from numba import njit

from f110_gym.envs.base_classes import Integrator, RaceCar, Simulator
from f110_gym.envs.dynamic_models import pid, vehicle_dynamics_st
from f110_gym.envs.f110_env import F110Env
from f110_gym.envs.laser_models import ScanSimulator2D, check_ttc_jit, get_scan

HERE = os.path.dirname(os.path.abspath(__file__))
VERIFIED_FILE = os.path.join(HERE, 'fast_sim_verified.json')
## Noise std the gym adds to every beam (ScanSimulator2D.scan's default, read from the gym).
SCAN_NOISE_STD = inspect.signature(ScanSimulator2D.scan).parameters['std_dev'].default


# ----------------------------------------------------------------------------- the kernel

@njit(cache=True)
def _step_all(state, buf, buf_len, buf_size, frozen, scans, actions, noise, p, ts, lidar_dist,
              theta_dis, fov, num_beams, theta_index_increment, sines, cosines, eps, orig_x, orig_y,
              orig_c, orig_s, height, width, resolution, dt, max_range,
              scan_angles, car_cosines, side_distances, ttc_thresh, collisions):
    """@brief One physics step for every car that has not crashed (RaceCar.update_pose + update_scan).

    Arrays are updated in place. p holds the vehicle parameters in the order of
    vehicle_dynamics_st's arguments: mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max,
    sv_min, sv_max, v_switch, a_max, v_min, v_max. Every arithmetic expression is
    written in the same order as in RaceCar.update_pose so the rounding matches.
    """
    n = state.shape[0]
    for i in range(n):
        if frozen[i]:
            continue  # crashed: no physics, no new scan (the last scan is kept), stays collided
        # steering delay: newest command in front, the oldest comes out once the buffer is full
        raw = actions[i, 0]
        steer = 0.
        if buf_len[i] < buf_size:
            for k in range(buf_len[i], 0, -1):
                buf[i, k] = buf[i, k - 1]
            buf[i, 0] = raw
            buf_len[i] += 1
        else:
            steer = buf[i, buf_size - 1]
            for k in range(buf_size - 1, 0, -1):
                buf[i, k] = buf[i, k - 1]
            buf[i, 0] = raw

        x = state[i]
        accl, sv = pid(actions[i, 1], steer, x[3], x[2], p[11], p[13], p[15], p[14])
        u = np.array([sv, accl])
        k1 = vehicle_dynamics_st(x, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                                 p[10], p[11], p[12], p[13], p[14], p[15])
        k2_state = x + ts * (k1 / 2)
        k2 = vehicle_dynamics_st(k2_state, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                                 p[10], p[11], p[12], p[13], p[14], p[15])
        k3_state = x + ts * (k2 / 2)
        k3 = vehicle_dynamics_st(k3_state, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                                 p[10], p[11], p[12], p[13], p[14], p[15])
        k4_state = x + ts * k3
        k4 = vehicle_dynamics_st(k4_state, u, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
                                 p[10], p[11], p[12], p[13], p[14], p[15])
        c = ts * (1 / 6)
        new = x + c * (k1 + 2 * k2 + 2 * k3 + k4)
        if new[4] > 2 * np.pi:
            new[4] = new[4] - 2 * np.pi
        elif new[4] < 0:
            new[4] = new[4] + 2 * np.pi
        state[i, :] = new

        pose = np.empty(3)
        pose[0] = new[0] + lidar_dist * np.cos(new[4])
        pose[1] = new[1] + lidar_dist * np.sin(new[4])
        pose[2] = new[4]
        scan = get_scan(pose, theta_dis, fov, num_beams, theta_index_increment, sines, cosines, eps,
                        orig_x, orig_y, orig_c, orig_s, height, width, resolution, dt, max_range)
        scan += noise
        scans[i, :] = scan

        if check_ttc_jit(scan, state[i, 3], scan_angles, car_cosines, side_distances, ttc_thresh):
            state[i, 3:] = 0.
            frozen[i] = True
    for i in range(n):
        collisions[i] = 1. if frozen[i] else 0.


# ----------------------------------------------------------------------------- the env

class FastGhostEnv:
    """@brief n ghost cars on one map, stepped together in compiled code. See the file comment."""

    def __init__(self, map_path, n, template=None):
        """@brief Build the env.

        @param map_path Map path without extension (as in load_tracks()).
        @param n        Number of cars.
        @param template Optional 1-car env from make_ghost_env() for this map, to take
                        the map and constants from (one is built if not given).
        @exception RuntimeError If the template is set up in a way this env does not reproduce.
        """
        if template is None:
            from testing_env import make_ghost_env
            template = make_ghost_env(map_path, 1)
        sim = template.sim
        car = sim.agents[0]
        s = template.scan_simulator
        # Refuse anything this class does not reproduce, rather than silently differ.
        problems = []
        if car.integrator is not Integrator.RK4:
            problems.append(f'integrator {car.integrator} (only RK4 is reproduced)')
        if template.ego_idx != 0:
            problems.append('ego_idx != 0')
        if getattr(sim.check_collision, '__name__', '') != 'no_car_collisions':
            problems.append('car-to-car collisions are on (not a ghost env)')
        if template.map_name + '.yaml' != map_path + '.yaml':
            problems.append('template is for another map')
        if problems:
            raise RuntimeError('FastGhostEnv cannot reproduce this env: ' + '; '.join(problems))

        self.scan_simulator = s
        self.unwrapped = self
        self.map_name = map_path  # as F110Env, so race() can find the track's centerline
        self.num_agents = n
        self.timestep = template.timestep
        self.seed = car.seed
        self.ego_idx = 0
        pr = sim.params
        self._p = np.array([pr[k] for k in ('mu', 'C_Sf', 'C_Sr', 'lf', 'lr', 'h', 'm', 'I', 's_min', 's_max',
                                            'sv_min', 'sv_max', 'v_switch', 'a_max', 'v_min', 'v_max')],
                           dtype=np.float64)
        self._lidar_dist = float(car.lidar_dist)
        self._buf_size = int(car.steer_buffer_size)
        self._ttc = float(car.ttc_thresh)
        self._scan_args = (float(s.theta_dis), float(s.fov), int(s.num_beams), float(s.theta_index_increment),
                           s.sines, s.cosines, float(s.eps), float(s.orig_x), float(s.orig_y),
                           float(s.orig_c), float(s.orig_s), int(s.map_height), int(s.map_width),
                           float(s.map_resolution), s.dt, float(s.max_range))
        self._ttc_args = (RaceCar.scan_angles.copy(), RaceCar.cosines.copy(), RaceCar.side_distances.copy())
        self._num_beams = int(s.num_beams)
        self.state = np.zeros((n, 7))
        self.scans = np.zeros((n, self._num_beams))
        self._buf = np.zeros((n, max(self._buf_size, 1)))
        self._buf_len = np.zeros(n, dtype=np.int64)
        self.frozen = np.zeros(n, dtype=np.bool_)
        self.collisions = np.zeros(n)
        self.lap_times = np.zeros(n)
        self.lap_counts = np.zeros(n)

    def reset(self, poses):
        """@brief Put every car at its pose and take the zero-input first step, like F110Env.reset()."""
        poses = np.asarray(poses, dtype=np.float64)
        n = self.num_agents
        if poses.shape[0] != n:
            raise ValueError('Number of poses for reset does not match number of agents.')
        self.state[:] = 0.
        self.state[:, 0:2] = poses[:, 0:2]
        self.state[:, 4] = poses[:, 2]
        self._buf_len[:] = 0
        self.frozen[:] = False
        self.scans[:] = 0.
        self._rng = np.random.default_rng(seed=self.seed)
        self.current_time = 0.0
        self.near_starts = np.ones(n, dtype=bool)
        self.toggle_list = np.zeros(n)
        self.start_xs, self.start_ys = poses[:, 0].copy(), poses[:, 1].copy()
        th = -poses[self.ego_idx, 2]
        self.start_rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return self.step(np.zeros((n, 2)))

    def step(self, actions):
        """@brief Advance every car one physics step. Returns (obs, timestep, done, info) like F110Env.

        Like the gym, every observation array is new each step, except lap_times and
        lap_counts, which (as in F110Env) are the env's own arrays, updated in place.
        """
        noise = self._rng.normal(0., SCAN_NOISE_STD, size=self._num_beams)
        self.collisions = np.zeros(self.num_agents)
        _step_all(self.state, self._buf, self._buf_len, self._buf_size, self.frozen, self.scans,
                  np.ascontiguousarray(actions, dtype=np.float64), noise, self._p, self.timestep,
                  self._lidar_dist, *self._scan_args, *self._ttc_args, self._ttc, self.collisions)
        self.current_time = self.current_time + self.timestep
        done, finished = self._check_done()
        st = self.state
        obs = {'ego_idx': self.ego_idx, 'scans': self.scans.copy(), 'poses_x': st[:, 0].copy(),
               'poses_y': st[:, 1].copy(), 'poses_theta': st[:, 4].copy(), 'linear_vels_x': st[:, 3].copy(),
               'linear_vels_y': np.zeros(self.num_agents), 'ang_vels_z': st[:, 5].copy(),
               'collisions': self.collisions, 'lap_times': self.lap_times, 'lap_counts': self.lap_counts}
        return obs, self.timestep, done, {'checkpoint_done': finished}

    def _check_done(self):
        """@brief F110Env._check_done(), vectorised: same start zone, toggle and lap-time rules."""
        delta = self.start_rot @ np.stack((self.state[:, 0] - self.start_xs, self.state[:, 1] - self.start_ys))
        lat = delta[1, :]
        left, right = lat > 2, lat < -2
        lat[left] -= 2
        lat[right] = -2 - lat[right]
        lat[~(left | right)] = 0
        close = delta[0, :] ** 2 + lat ** 2 <= 0.1
        flip = close != self.near_starts   # entering or leaving the zone each count once
        self.toggle_list[flip] += 1
        self.near_starts = close
        self.lap_counts[:] = self.toggle_list // 2
        running = self.toggle_list < 4     # the lap timer stops after 2 laps
        self.lap_times[running] = self.current_time
        done = bool(self.collisions[self.ego_idx]) or bool(np.all(self.toggle_list >= 4))
        return done, self.toggle_list >= 4


_templates = {}


def make_fast_env(map_path, n):
    """@brief FastGhostEnv for n cars, sharing one template gym env per map in this process."""
    if map_path not in _templates:
        from testing_env import make_ghost_env
        _templates[map_path] = make_ghost_env(map_path, 1)
    return FastGhostEnv(map_path, n, _templates[map_path])


def make_env(map_path, n, fast):
    """@brief The race env every pipeline uses: FastGhostEnv if fast, else the gym ghost env.

    Both give identical results (see --verify); fast is just quicker. `fast` should be
    check_before_training()'s answer, so the gym env is used whenever the check fails.
    """
    if fast:
        return make_fast_env(map_path, n)
    from testing_env import make_ghost_env
    return make_ghost_env(map_path, n)


def clear_cache():
    """@brief Drop the template envs (each holds its map's distance transform, ~32 MB for 2000x2000)."""
    _templates.clear()


# ----------------------------------------------------------------------------- fingerprint

def gym_fingerprint():
    """@brief Hash of the gym and project code whose behaviour FastGhostEnv reproduces.

    The compiled physics functions are called directly, so changes to them carry
    over by themselves; what is hashed is the Python logic around them that this
    file re-implements (stepping, steering delay, RK4 combination, crash handling,
    resets, lap counting, noise, ghost patches, env construction).
    """
    import testing_env
    import nn_controller
    # testing_env wraps RaceCar.__init__ once an env is built; hash the gym's own constructor.
    car_init = getattr(RaceCar.__init__, '_original', RaceCar.__init__)
    parts = [car_init, RaceCar.reset, RaceCar.update_pose, RaceCar.update_scan, RaceCar.check_ttc,
             Simulator.__init__, Simulator.step, Simulator.reset, F110Env.__init__, F110Env.step,
             F110Env.reset, F110Env._check_done, ScanSimulator2D.scan, testing_env.make_ghost_env,
             testing_env._freeze_on_crash, testing_env._use_scan_beams, nn_controller.make_env]
    text = '\n'.join(inspect.getsource(f).replace('\r\n', '\n') for f in parts)
    text += f'\nNUM_BEAMS={nn_controller.NUM_BEAMS}\nTIMESTEP={testing_env.TIMESTEP}'
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- side-by-side checks

class PurePursuit:
    """@brief Scripted drivers that follow the track's centerline, each at its own speed and lookahead.

    Used only for checking: unlike random nets, they drive whole laps, so lap
    counting, lap times and long runs get compared too. The fast ones crash.
    """

    WHEELBASE = 0.3302

    def __init__(self, map_path, speeds, lookaheads):
        files = glob.glob(os.path.join(os.path.dirname(map_path), '*_centerline.csv'))
        if not files:
            raise FileNotFoundError(f'no centerline next to {map_path}')
        self.path = np.loadtxt(files[0], delimiter=',')[:, :2]
        self.speeds, self.lookaheads = np.asarray(speeds, float), np.asarray(lookaheads, float)
        self.idx = np.zeros(len(speeds), dtype=int)

    def plan(self, obs):
        """@brief [steer, speed] per car from its pose."""
        m = len(self.path)
        actions = np.zeros((len(self.speeds), 2))
        xs, ys, ths = np.asarray(obs['poses_x']), np.asarray(obs['poses_y']), np.asarray(obs['poses_theta'])
        for i in range(len(self.speeds)):
            window = (self.idx[i] + np.arange(60)) % m  # search ahead only, so close track sections never confuse it
            d = np.hypot(self.path[window, 0] - xs[i], self.path[window, 1] - ys[i])
            self.idx[i] = window[int(np.argmin(d))]
            j = self.idx[i]
            for _ in range(m):
                if np.hypot(self.path[j, 0] - xs[i], self.path[j, 1] - ys[i]) >= self.lookaheads[i]:
                    break
                j = (j + 1) % m
            dx, dy = self.path[j, 0] - xs[i], self.path[j, 1] - ys[i]
            alpha = np.arctan2(dy, dx) - ths[i]
            ld = max(np.hypot(dx, dy), 1e-6)
            actions[i] = np.clip(np.arctan2(2 * self.WHEELBASE * np.sin(alpha), ld), -0.4189, 0.4189), self.speeds[i]
        return actions


_FIELDS = ('scans', 'poses_x', 'poses_y', 'poses_theta', 'linear_vels_x', 'linear_vels_y', 'ang_vels_z',
           'collisions', 'lap_times', 'lap_counts')


def compare_envs(map_path, start_pose, drivers, n, steps):
    """@brief Step the gym ghost env and FastGhostEnv side by side and compare everything, every step.

    Both envs get the same actions, chosen from the gym env's observation, so the
    first difference is reported where it happens instead of snowballing.

    @param drivers Callable obs -> actions (n, 2).
    @return tuple (None or a description of the first difference, stats dict).
    """
    from testing_env import make_ghost_env
    gym_env = make_ghost_env(map_path, n)
    fast = FastGhostEnv(map_path, n, make_ghost_env(map_path, 1))
    RaceCar.scan_simulator = gym_env.scan_simulator  # the gym car steps scan through this global
    poses = np.array([start_pose] * n)
    g_out, f_out = gym_env.reset(poses), fast.reset(poses)
    for step in range(steps + 1):
        g_obs, f_obs = g_out[0], f_out[0]
        for k in _FIELDS:
            a, b = np.asarray(g_obs[k], dtype=np.float64), np.asarray(f_obs[k], dtype=np.float64)
            if a.shape != b.shape or not np.array_equal(a, b):
                bad = np.argwhere(a != b) if a.shape == b.shape else 'shape'
                return (f'step {step}: {k} differs (first at {bad[:3].tolist() if not isinstance(bad, str) else bad}; '
                        f'gym {a.ravel()[:3]} vs fast {b.ravel()[:3]})', {})
        if g_out[2] != f_out[2] or not np.array_equal(g_out[3]['checkpoint_done'], f_out[3]['checkpoint_done']):
            return f'step {step}: done flag differs', {}
        if step == steps or np.all(np.asarray(g_obs['collisions']) > 0):
            break
        actions = drivers(g_obs)
        g_out, f_out = gym_env.step(actions), fast.step(actions)
    lap = np.asarray(g_obs['lap_counts'])
    return None, {'steps': step, 'max_laps': int(lap.max()), 'cars_lapping': int((lap >= 1).sum()),
                  'crashed': int(np.asarray(g_obs['collisions']).sum()), 'cars': n}


def compare_races(map_path, start_pose, controllers, steps):
    """@brief Whole races through race() in both envs; every result field must match."""
    from testing_env import make_ghost_env, race
    slow, _ = race(make_ghost_env(map_path, len(controllers)), controllers, start_pose, steps, False)
    fast, _ = race(FastGhostEnv(map_path, len(controllers)), controllers, start_pose, steps, False)
    diffs = [(i, k, a[k], b[k]) for i, (a, b) in enumerate(zip(slow, fast)) for k in a if a[k] != b[k]]
    return (f'race results differ: {diffs[:5]}' if diffs else None), slow


def nn_drivers(n, seed, hidden=(64, 64)):
    """@brief Random nets wrapped as a driver callable (the same planner race() uses)."""
    from nn_controller import BatchPlanner, NNController
    planner = BatchPlanner([NNController(hidden=hidden, seed=seed + i) for i in range(n)])
    return lambda obs: planner.plan(obs, np.ones(n, dtype=bool))


def verify_track(track, all_tracks, full=True, log=print):
    """@brief Run the side-by-side checks on one track.

    @param full True: scripted cars for 3 laps' worth of time, random nets, and whole
                races. False: the quick pre-training check (15 s of sim time).
    @return str or None The first difference found, or None if everything matched.
    """
    from testing_env import make_population
    map_path, start = all_tracks[track]
    pp_speeds = [2.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.5, 12.0]
    pp_looks = [0.8, 1.2, 1.5, 1.8, 2.0, 2.4, 2.8, 3.0]
    try:
        length = np.linalg.norm(np.diff(PurePursuit(map_path, [1], [1]).path, axis=0), axis=1).sum()
        steps = int(3.2 * length / 6.0 / 0.01) if full else 1500
        pp = PurePursuit(map_path, pp_speeds, pp_looks)
        t = time.time()
        err, st = compare_envs(map_path, start, pp.plan, len(pp_speeds), steps)
        if err:
            return f'{track}, scripted cars: {err}'
        log(f'  {track}: scripted cars  identical for {st["steps"]} steps; {st["cars_lapping"]}/{st["cars"]} cars '
            f'completed laps (up to {st["max_laps"]}), {st["crashed"]} crashed  ({time.time() - t:.0f}s)')
    except FileNotFoundError:
        log(f'  {track}: no centerline file, skipping scripted cars')
    t = time.time()
    n = 24 if full else 12
    err, st = compare_envs(map_path, start, nn_drivers(n, 0), n, 3000 if full else 1500)
    if err:
        return f'{track}, random nets: {err}'
    log(f'  {track}: random nets     identical for {st["steps"]} steps, {st["crashed"]}/{n} crashed  '
        f'({time.time() - t:.0f}s)')
    if full:
        t = time.time()
        cars, _ = make_population(16, 7)
        err, _ = compare_races(map_path, start, cars, 3000)
        if err:
            return f'{track}, race(): {err}'
        log(f'  {track}: race() results identical for 16 cars  ({time.time() - t:.0f}s)')
    return None


def check_before_training(tracks, all_tracks):
    """@brief Decide whether training may use FastGhostEnv. Prints the decision.

    Requires (1) the gym code to match the fingerprint recorded by the last
    passing `--verify`, and (2) a quick side-by-side run on the first track to
    match exactly on this machine. Otherwise training uses the gym env.

    @return bool True to use the fast env.
    """
    import warnings
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')
    try:
        with open(VERIFIED_FILE) as f:
            verified = json.load(f)
    except (OSError, ValueError):
        verified = {}
    fp = gym_fingerprint()
    if verified.get('gym_fingerprint') != fp:
        print(f'Sim: GYM ENV (slow). The gym code differs from what fast_sim.py was verified against '
              f'(fingerprint {fp}, verified {verified.get("gym_fingerprint")}). '
              f'Run `python fast_sim.py --verify` to re-check and re-enable the fast sim.')
        return False
    t = time.time()
    err = verify_track(tracks[0], all_tracks, full=False, log=lambda *_: None)
    clear_cache()
    if err:
        print(f'Sim: GYM ENV (slow). Quick check of fast_sim against the gym env FAILED on this machine: {err}')
        return False
    print(f'Sim: fast (checked identical to the gym env on {tracks[0]} just now, {time.time() - t:.1f}s)')
    return True


def main():
    """@brief `--verify`: full side-by-side check; on success record the gym fingerprint."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--verify', action='store_true', help='compare against the gym env (required)')
    parser.add_argument('--tracks', nargs='+', default=['Budapest'], help='tracks to check (default Budapest)')
    parser.add_argument('--all', action='store_true', help='check every track')
    args = parser.parse_args()
    if not args.verify:
        parser.error('nothing to do; pass --verify')
    from runlog import attach
    log_dir = os.path.join(HERE, 'runs', f'verify_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(log_dir, exist_ok=True)
    attach(log_dir)  # the whole check is saved in runs/verify_<timestamp>/console.txt
    import warnings
    warnings.filterwarnings('ignore', message='Chosen integrator is RK4')
    from nn_controller import load_tracks
    all_tracks = load_tracks()
    tracks = list(all_tracks) if args.all else args.tracks
    unknown = [t for t in tracks if t not in all_tracks]
    if unknown:
        parser.error(f'unknown track(s) {unknown}')
    print(f'Comparing FastGhostEnv with the gym env, every observation field at every step:')
    for t in tracks:
        err = verify_track(t, all_tracks, full=True)
        if err:
            print(f'\nFAILED: {err}\nThe fast sim is NOT verified; training will use the gym env.')
            if os.path.exists(VERIFIED_FILE):
                os.remove(VERIFIED_FILE)
            raise SystemExit(1)
    with open(VERIFIED_FILE, 'w') as f:
        json.dump({'gym_fingerprint': gym_fingerprint(), 'tracks': tracks,
                   'date': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=2)
    print(f'\nPASSED: identical on {", ".join(tracks)}. Recorded gym fingerprint {gym_fingerprint()} '
          f'in {os.path.basename(VERIFIED_FILE)}.')


if __name__ == '__main__':
    main()

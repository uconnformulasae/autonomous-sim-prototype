"""
@file fast_sim.py
@brief A drop-in, much faster stand-in for make_ghost_env(): every car stepped in one numba kernel.

The gym's Simulator.step() moves the cars one at a time from Python: per car
and per step it pushes the steering buffer with np.append, calls pid() and four
vehicle_dynamics_st() for RK4, ray-casts a LiDAR scan, draws noise and checks
for a crash, each call crossing the Python/numba boundary. The physics itself
is already compiled; the glue between the calls is what costs.

FastGhostEnv runs that same sequence for every car inside one compiled loop,
calling the gym's own compiled functions (pid, vehicle_dynamics_st, get_scan,
check_ttc_jit) with the same constants, taken from a real gym env built for
the same map. Results are bit-identical to make_ghost_env() (check with
`python fast_sim.py`). It behaves like a ghost env:

    - cars never collide with or see each other
    - a crashed car is frozen: it stops moving and keeps its last scan
    - every car's LiDAR noise comes from its own generator seeded the same way,
      so all cars get the same noise each step: one draw is shared

It implements what race() uses: reset(poses), step(actions), the observation
keys race(), BatchPlanner and ScoreKeeper read, and lap counting identical to
F110Env. It cannot render; use make_ghost_env() for anything with a window.
"""

import numpy as np
from numba import njit

from f110_gym.envs.base_classes import RaceCar
from f110_gym.envs.dynamic_models import pid, vehicle_dynamics_st
from f110_gym.envs.laser_models import check_ttc_jit, get_scan


@njit(cache=True)
def _step_all(state, buf, buf_len, buf_size, frozen, scans, actions, noise, p, ts, lidar_dist,
              theta_dis, fov, num_beams, theta_index_increment, sines, cosines, eps, orig_x, orig_y,
              orig_c, orig_s, height, width, resolution, dt, max_range,
              scan_angles, car_cosines, side_distances, ttc_thresh, collisions):
    """@brief One physics step for every car that has not crashed (RaceCar.update_pose + update_scan).

    Arrays are updated in place. p holds the vehicle parameters in the order of
    vehicle_dynamics_st's arguments: mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max,
    sv_min, sv_max, v_switch, a_max, v_min, v_max.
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


class FastGhostEnv:
    """@brief n ghost cars on one map, stepped together in compiled code. See the file comment."""

    def __init__(self, map_path, n, template=None):
        """@brief Build the env.

        @param map_path Map path without extension (as in load_tracks()).
        @param n        Number of cars.
        @param template Optional 1-car env from make_ghost_env() for this map, to take
                        the map and constants from (one is built if not given).
        """
        if template is None:
            from testing_env import make_ghost_env
            template = make_ghost_env(map_path, 1)
        sim = template.sim
        car = sim.agents[0]
        s = template.scan_simulator
        self.scan_simulator = s
        self.unwrapped = self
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
        self.state[:] = 0.
        self.state[:, 0:2] = poses[:, 0:2]
        self.state[:, 4] = poses[:, 2]
        self._buf_len[:] = 0
        self.frozen[:] = False
        self.collisions = np.zeros(n)
        self._rng = np.random.default_rng(seed=self.seed)
        self.current_time = 0.0
        self.near_starts = np.ones(n, dtype=bool)
        self.toggle_list = np.zeros(n)
        self.start_xs, self.start_ys = poses[:, 0].copy(), poses[:, 1].copy()
        th = -poses[self.ego_idx, 2]
        self.start_rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return self.step(np.zeros((n, 2)))

    def step(self, actions):
        """@brief Advance every car one physics step. Returns (obs, timestep, done, info) like F110Env."""
        noise = self._rng.normal(0., 0.01, size=self._num_beams)
        self.collisions = np.zeros(self.num_agents)
        _step_all(self.state, self._buf, self._buf_len, self._buf_size, self.frozen, self.scans,
                  np.ascontiguousarray(actions, dtype=np.float64), noise, self._p, self.timestep,
                  self._lidar_dist, *self._scan_args, *self._ttc_args, self._ttc, self.collisions)
        self.current_time = self.current_time + self.timestep
        self._count_laps()
        st = self.state
        obs = {'ego_idx': self.ego_idx, 'scans': self.scans, 'poses_x': st[:, 0], 'poses_y': st[:, 1],
               'poses_theta': st[:, 4], 'linear_vels_x': st[:, 3], 'linear_vels_y': np.zeros(self.num_agents),
               'ang_vels_z': st[:, 5], 'collisions': self.collisions, 'lap_times': self.lap_times,
               'lap_counts': self.lap_counts}
        done = bool(self.collisions[self.ego_idx]) or bool(np.all(self.toggle_list >= 4))
        return obs, self.timestep, done, {'checkpoint_done': self.toggle_list >= 4}

    def _count_laps(self):
        """@brief F110Env._check_done()'s lap counting, vectorised (same zone and toggle rules)."""
        delta = self.start_rot @ np.stack((self.state[:, 0] - self.start_xs, self.state[:, 1] - self.start_ys))
        lat = delta[1, :].copy()
        left, right = lat > 2, lat < -2
        lat[left] -= 2
        lat[right] = -2 - lat[right]
        lat[~(left | right)] = 0
        close = delta[0, :] ** 2 + lat ** 2 <= 0.1
        flip = close != self.near_starts
        self.toggle_list[flip] += 1
        self.near_starts = close
        self.lap_counts[:] = self.toggle_list // 2
        running = self.toggle_list < 4
        self.lap_times[running] = self.current_time


def make_fast_env(map_path, n, _templates={}):
    """@brief FastGhostEnv for n cars, reusing one template gym env per map in this process."""
    if map_path not in _templates:
        from testing_env import make_ghost_env
        _templates[map_path] = make_ghost_env(map_path, 1)
    return FastGhostEnv(map_path, n, _templates[map_path])


def _self_test(track='Budapest', n=30, steps=3000):
    """@brief Race the same random cars in both envs and compare every result field."""
    import time
    import warnings
    warnings.filterwarnings('ignore')
    from nn_controller import load_tracks
    from testing_env import make_ghost_env, make_population, race
    map_path, start = load_tracks()[track]
    cars, _ = make_population(n, 0)
    t = time.time()
    slow, _ = race(make_ghost_env(map_path, n), cars, start, steps, False)
    t_slow = time.time() - t
    env = make_fast_env(map_path, n)
    race(env, cars, start, 10, False)  # compile
    t = time.time()
    fast, _ = race(env, cars, start, steps, False)
    t_fast = time.time() - t
    diffs = [(i, k) for i, (a, b) in enumerate(zip(slow, fast)) for k in a if a[k] != b[k]]
    print(f'{track}, {n} cars, {steps} steps: gym env {t_slow:.2f}s, fast env {t_fast:.2f}s '
          f'({t_slow / t_fast:.1f}x).  ' + ('All results identical.' if not diffs else f'DIFFERENCES: {diffs[:10]}'))
    return not diffs


if __name__ == '__main__':
    _self_test()

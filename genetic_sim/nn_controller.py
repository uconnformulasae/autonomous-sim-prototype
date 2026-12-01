"""
@file nn_controller.py
@brief Neural-network controller for the F1TENTH gym (draft).

A small fully connected network, written in plain NumPy, maps the car's
observation straight to an action. The weights are randomly initialised, so
the car will not drive well until they are trained (for example with an
evolutionary method such as CMA-ES, or with RL).

Network:
    inputs  (58) : 54 LiDAR bins (min over each bin, scaled to [0, 1]),
                   forward speed, yaw rate, previous steer, previous speed
    hidden       : 2 x 64, tanh
    outputs (2)  : steering angle -> tanh, scaled to [s_min, s_max]
                   speed          -> sigmoid, scaled to [speed_min, speed_max]

Track maps and start poses come from maps/start_poses/start_poses.csv (built by
maps/start_poses/extract_start_poses.py). Paths are
relative to this file, so it can be run from any folder:
    python nn_controller.py                          # Budapest, rendered
    python nn_controller.py --headless               # no window, prints a summary
    python nn_controller.py --map "Mexico City"      # any track in start_poses.csv
"""

import argparse
import csv
import time
import os
import gym
import numpy as np

from f110_gym.envs.base_classes import Integrator

HERE = os.path.dirname(os.path.abspath(__file__))
MAPS_DIR = os.path.join(HERE, 'maps', 'f1tenth_racetracks')
# Built by extract_start_poses.py: track, map, x, y, theta per track.
START_POSES_CSV = os.path.join(HERE, 'maps', 'start_poses', 'start_poses.csv')


def make_env(**kwargs):
    """@brief Create the F1TENTH env, without gym's wrappers.

    Importing f110_gym registers 'f110-v0', so the id is used without a
    'f110_gym:' prefix (newer gym versions read the prefix as part of the name).
    The env is returned unwrapped because gym's OrderEnforcing wrapper only
    accepts reset() with no arguments, and this env's reset() takes the poses.

    @param kwargs Env settings (map, map_ext, num_agents, timestep, integrator, ...).
    @return The F110Env.
    """
    return gym.make('f110-v0', **kwargs).unwrapped


def load_tracks():
    """@brief Read start_poses.csv.

    @return dict {track: (map path without extension, (x, y, theta))}.
    """
    tracks = {}
    with open(START_POSES_CSV, newline='') as f:
        for row in csv.DictReader(f):
            pose = (float(row['x']), float(row['y']), float(row['theta']))
            tracks[row['track']] = (os.path.join(MAPS_DIR, row['map']), pose)
    return tracks

# Vehicle limits, taken from the env's default params.
S_MIN, S_MAX = -0.4189, 0.4189  # steering angle (rad)
SPEED_MIN, SPEED_MAX = 0.5, 18.0  # commanded speed (m/s); capped below v_max for a sane draft
LIDAR_MAX_RANGE = 30.0  # m, scanner max range
NUM_BEAMS = 108  # LiDAR beams per scan; ray casting dominates run time, so fewer is much faster (the env's default is 1080)
LIDAR_BINS = 54  # network inputs; NUM_BEAMS must be a multiple of this
assert NUM_BEAMS % LIDAR_BINS == 0, 'NUM_BEAMS must be a multiple of LIDAR_BINS'

class MLP:
    """@brief Fully connected net with tanh hidden layers and a linear output layer."""

    def __init__(self, layer_sizes, rng):
        """@brief Create a net with Xavier/Glorot-uniform weights and zero biases.

        @param layer_sizes Sizes of every layer, input first, output last.
        @param rng         numpy Generator used for the initial weights.
        """
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # Xavier/Glorot uniform init, suited to tanh.
            limit = np.sqrt(6.0 / (n_in + n_out))
            self.weights.append(rng.uniform(-limit, limit, size=(n_in, n_out)))
            self.biases.append(np.zeros(n_out))

    def forward(self, x):
        """@brief Run the net.

        @param x Input vector.
        @return ndarray Raw (linear) output vector.
        """
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            x = np.tanh(x @ W + b)
        return x @ self.weights[-1] + self.biases[-1]

    # Flat parameter vector access, so an optimiser (e.g. CMA-ES) can tune the net.
    def get_params(self):
        """@brief All weights and biases as one flat vector.

        @return ndarray Flat parameter vector.
        """
        return np.concatenate([p.ravel() for p in self.weights + self.biases])

    def set_params(self, flat):
        """@brief Load weights and biases from a flat vector (see get_params()).

        @param flat Flat parameter vector of the right length.
        """
        i = 0
        for p in self.weights + self.biases:
            p[...] = flat[i:i + p.size].reshape(p.shape)
            i += p.size


class NNController:
    """@brief Turns a gym observation into [steer, speed] using the MLP."""

    def __init__(self, hidden=(64, 64), seed=None):
        """@brief Create a controller with a randomly initialised net.

        @param hidden Sizes of the hidden layers.
        @param seed   Seed for the weight init (None: random).
        """
        rng = np.random.default_rng(seed)
        n_inputs = LIDAR_BINS + 4
        self.net = MLP([n_inputs, *hidden, 2], rng)
        self.prev_steer = 0.0
        self.prev_speed = 0.0

    def reset(self):
        """@brief Clear the remembered previous steer and speed (call before a race)."""
        self.prev_steer = 0.0
        self.prev_speed = 0.0

    def features(self, obs, agent=0):
        """@brief Build the network input from an observation.

        @param obs   Gym observation dict.
        @param agent Index of the car in the observation.
        @return ndarray LIDAR_BINS scaled LiDAR minima followed by speed, yaw rate,
                previous steer and previous speed (all normalised).
        """
        scan = np.asarray(obs['scans'][agent], dtype=np.float64)
        # Min-pool each bin: the closest obstacle in that direction matters most.
        bins = scan.reshape(LIDAR_BINS, -1).min(axis=1)
        lidar = np.clip(bins / LIDAR_MAX_RANGE, 0.0, 1.0)

        state = np.array([
            obs['linear_vels_x'][agent] / SPEED_MAX,
            obs['ang_vels_z'][agent] / 5.0,
            self.prev_steer / S_MAX,
            self.prev_speed / SPEED_MAX,
        ])
        return np.concatenate([lidar, state])

    def plan(self, obs, agent=0):
        """@brief Choose the action for one car.

        @param obs   Gym observation dict.
        @param agent Index of the car in the observation.
        @return tuple (steer in rad, speed in m/s).
        """
        raw_steer, raw_speed = self.net.forward(self.features(obs, agent))

        # Steering head: tanh -> [-1, 1] -> [s_min, s_max].
        steer = S_MIN + (np.tanh(raw_steer) + 1.0) * 0.5 * (S_MAX - S_MIN)
        # Speed head: sigmoid -> [0, 1] -> [speed_min, speed_max].
        speed = SPEED_MIN + (1.0 / (1.0 + np.exp(-raw_speed))) * (SPEED_MAX - SPEED_MIN)

        self.prev_steer, self.prev_speed = steer, speed
        return steer, speed


class BatchPlanner:
    """@brief Runs many NNControllers' nets at once, same maths as NNController.plan().

    The weights of all cars are stacked per layer, so one batched matmul replaces
    a Python loop of tiny single-car forward passes. All nets must have the same
    layer sizes. Previous steer/speed are kept here, not in the controllers.
    """

    # When fewer than this fraction of cars are alive, only those are computed.
    SUBSET_BELOW = 0.25

    def __init__(self, controllers):
        """@brief Stack the controllers' weights.

        @param controllers List of NNController with identical architectures.
        """
        nets = [c.net for c in controllers]
        self.n = len(nets)
        self.W = [np.stack([net.weights[k] for net in nets]) for k in range(len(nets[0].weights))]
        self.b = [np.stack([net.biases[k] for net in nets])[:, None, :] for k in range(len(nets[0].weights))]
        self.reset()

    def reset(self):
        """@brief Clear the remembered previous steer and speed (call before a race)."""
        self.prev_steer = np.zeros(self.n)
        self.prev_speed = np.zeros(self.n)

    def plan(self, obs, alive):
        """@brief Choose actions for every living car.

        @param obs   Gym observation dict (arrays over cars).
        @param alive Boolean array, which cars to plan for.
        @return ndarray Actions (n, 2) = [steer rad, speed m/s]; zero for cars not alive.
        """
        idx = np.flatnonzero(alive)
        actions = np.zeros((self.n, 2))
        if len(idx) == 0:
            return actions
        subset = len(idx) < self.SUBSET_BELOW * self.n
        sel = idx if subset else slice(None)

        scans = np.asarray(obs['scans'], dtype=np.float64)[sel]
        lidar = np.clip(scans.reshape(len(scans), LIDAR_BINS, -1).min(axis=2) / LIDAR_MAX_RANGE, 0.0, 1.0)
        state = np.stack([
            np.asarray(obs['linear_vels_x'], dtype=np.float64)[sel] / SPEED_MAX,
            np.asarray(obs['ang_vels_z'], dtype=np.float64)[sel] / 5.0,
            self.prev_steer[sel] / S_MAX,
            self.prev_speed[sel] / SPEED_MAX,
        ], axis=1)
        x = np.concatenate([lidar, state], axis=1)[:, None, :]  # (cars, 1, inputs)

        last = len(self.W) - 1
        for k in range(last + 1):
            W = self.W[k][idx] if subset else self.W[k]
            b = self.b[k][idx] if subset else self.b[k]
            x = x @ W + b
            if k < last:
                x = np.tanh(x)
        raw = x[:, 0, :]

        steer = S_MIN + (np.tanh(raw[:, 0]) + 1.0) * 0.5 * (S_MAX - S_MIN)
        speed = SPEED_MIN + (1.0 / (1.0 + np.exp(-raw[:, 1]))) * (SPEED_MAX - SPEED_MIN)

        if subset:
            actions[idx, 0], actions[idx, 1] = steer, speed
            self.prev_steer[idx], self.prev_speed[idx] = steer, speed
        else:
            keep = alive.astype(bool)
            actions[keep, 0], actions[keep, 1] = steer[keep], speed[keep]
            self.prev_steer[keep], self.prev_speed[keep] = steer[keep], speed[keep]
        return actions


def main():
    """@brief Command-line entry point: drive one random net on one track."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true', help='run without rendering')
    parser.add_argument('--seed', type=int, default=None, help='seed for weight init')
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--map', default='Budapest', help='track name from start_poses.csv')
    parser.add_argument('--start', type=float, nargs=3, metavar=('X', 'Y', 'THETA'),
                        help='override the start pose from start_poses.csv')
    args = parser.parse_args()

    tracks = load_tracks()
    if args.map not in tracks:
        parser.error(f'unknown track {args.map!r}; choose from: {", ".join(tracks)}')
    # The env takes the map path without extension and appends .yaml / map_ext itself.
    map_path, start_pose = tracks[args.map]
    if args.start is not None:
        start_pose = args.start

    controller = NNController(seed=args.seed)
    print('Network parameters:', controller.net.get_params().size)

    env = make_env(map=map_path, map_ext='.png',
                   num_agents=1, timestep=0.01, integrator=Integrator.RK4)

    if not args.headless:
        def render_callback(e):
            # Follow car 0, like waypoint_follow.py.
            x = e.cars[0].vertices[::2]
            y = e.cars[0].vertices[1::2]
            top, bottom, left, right = max(y), min(y), min(x), max(x)
            e.score_label.x = left
            e.score_label.y = top - 700
            e.left, e.right = left - 800, right + 800
            e.top, e.bottom = top + 800, bottom - 800
        env.add_render_callback(render_callback)

    obs, step_reward, done, info = env.reset(np.array([start_pose]))
    controller.reset()

    laptime = 0.0
    steps = 0
    start = time.time()
    while not done and steps < args.max_steps:
        steer, speed = controller.plan(obs)
        obs, step_reward, done, info = env.step(np.array([[steer, speed]]))
        laptime += step_reward
        steps += 1
        if not args.headless:
            env.render(mode='human')

    print(f'Steps: {steps}  Sim time: {laptime:.2f}s  Real time: {time.time() - start:.2f}s  '
          f'Collided: {bool(obs["collisions"][0])}  Laps: {int(obs["lap_counts"][0])}')


if __name__ == '__main__':
    main()

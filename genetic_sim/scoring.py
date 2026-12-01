"""
@file scoring.py
@brief How cars are ranked. The rule, for every race in the project:

    1. A car that completes the lap beats every car that does not.
    2. Among cars that complete the lap, the fastest lap wins.
    3. Among cars that do not, the one that got furthest along the track wins
       (crashed or out of time makes no difference).

Every race is one standing-start lap: all cars start at rest on the start
line, and a car stops when it completes the lap or crashes.

The rule is folded into one number per race, its fitness, so it can be
compared, averaged and logged:

    did not finish   fitness = fraction of the lap driven, 0 to 1
                     (progress along the track's centerline / lap length)
    finished         fitness = 1 + fraction of the race time left when it
                     crossed the line, so above 1, and higher for a faster lap

Sorting by fitness is exactly the rule above.

"Furthest along the track" is measured along the track's centerline
(maps/<track>/*_centerline.csv), not by distance driven, so weaving does not
count as progress and driving backwards counts against it. The same progress
also guards the finish: the env counts a lap whenever a car re-enters the
start zone (about +/-0.3 m deep), so a car could drive out, U-turn on the
2.2 m wide track and come back for a fake lap. A lap only counts if the car
has made at least half a lap of forward progress when it reaches the line.

 - Centerline / centerline(): a track's centerline, started at the start pose
   and oriented along the start heading
 - fitness(): the number above
 - ScoreKeeper: tracks every car during a race (progress, crash, lap, speeds)
   and builds the results dicts at the end
 - combine_fitness(): one number per car over several tracks (run.py)

race() in testing_env.py makes a ScoreKeeper, calls step() after every physics
step and results() when the race is over.
"""

import glob
import os

import numpy as np

SEARCH_POINTS = 10  # centerline points searched either side of a car's last one (a car moves < 0.1 m a step)


class Centerline:
    """@brief A track's centerline as points with their distance along the lap from the start."""

    def __init__(self, map_path, start_pose):
        """@param map_path Map path without extension (as in load_tracks()).
        @param start_pose (x, y, theta) of the start; the line starts at the point nearest to it
                          and runs in the start heading's direction, whichever way the file runs.
        """
        files = glob.glob(os.path.join(os.path.dirname(map_path), '*_centerline.csv'))
        if not files:
            raise FileNotFoundError(f'no *_centerline.csv next to {map_path}: it is needed to measure '
                                    'how far along the track each car gets')
        xy = np.loadtxt(files[0], delimiter=',')[:, :2]
        i0 = int(np.argmin(np.linalg.norm(xy - np.asarray(start_pose[:2]), axis=1)))
        order = np.roll(np.arange(len(xy)), -i0)
        ahead = xy[order[min(3, len(xy) - 1)]] - xy[order[0]]
        if np.cos(np.arctan2(ahead[1], ahead[0]) - start_pose[2]) < 0:  # the file runs the other way
            order = np.concatenate([order[:1], order[:0:-1]])
        ## Points (N, 2), the start first.
        self.xy = xy[order]
        seg = np.linalg.norm(np.diff(np.vstack([self.xy, self.xy[:1]]), axis=0), axis=1)
        ## Distance of each point along the lap from the start (m).
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        ## Lap length (m).
        self.length = float(seg.sum())


_centerlines = {}


def centerline(map_path, start_pose):
    """@brief Centerline(map_path, start_pose), loaded once per process."""
    key = (map_path, tuple(float(v) for v in start_pose))
    if key not in _centerlines:
        _centerlines[key] = Centerline(map_path, start_pose)
    return _centerlines[key]


def fitness(progress_frac, lap_time, race_time):
    """@brief The ranking number of one race (see the file comment).

    @param progress_frac Fraction of the lap driven, 0 to 1.
    @param lap_time      Lap time (s), or None if the car did not complete the lap.
    @param race_time     Race length (s).
    @return float Below 1: did not finish (fraction driven). Above 1: finished (faster is higher).
    """
    if lap_time is not None:
        return 1.0 + (race_time - lap_time) / race_time
    return float(np.clip(progress_frac, 0.0, 1.0))


def combine_fitness(per_track, tracks):
    """@brief One number per car over several tracks: the mean of its fitness on each.

    @param per_track {track: [result dict per car]} as returned by Racer.race().
    @param tracks    The tracks to combine, in order.
    @return tuple (fitness (len(tracks), n_cars), mean fitness (n_cars,)).
    """
    fit = np.array([[r['fitness'] for r in per_track[t]] for t in tracks])
    return fit, fit.mean(axis=0)


def describe(r):
    """@brief Short text for a result: 'lap 36.53s', or how far it got and how it ended."""
    if r['lap_time_s'] is not None:
        return f'lap {r["lap_time_s"]:.2f}s'
    return f'{r["progress_pct"]:.0f}% {"crash" if r["crashed"] else "time"}'


class ScoreKeeper:
    """@brief Tracks every car during a race and builds the final results.

    race() makes one per race, calls step() after every env.step(), and
    results() at the end. The arrays (alive, distance, progress) are updated
    in place, so the render view can share them. A car stops (is no longer
    alive) when it crashes or completes the lap; the race ends when every car
    has stopped or time runs out.
    """

    def __init__(self, n, obs, dt, race_time, line):
        """@brief Set up tracking for a new race.

        @param n         Number of cars.
        @param obs       Observation from env.reset() (all cars on the start pose).
        @param dt        Physics timestep (s).
        @param race_time Race length (s): max_steps * dt.
        @param line      centerline() of the track.
        """
        self.dt = dt
        self.race_time = race_time
        self.line = line
        self.alive = np.ones(n, dtype=bool)
        self.death_time = np.full(n, np.nan)
        self.lap_time = np.full(n, np.nan)
        self.distance = np.zeros(n)                # metres driven
        self.progress = np.zeros(n)                # furthest forward progress along the centerline (m)
        self.speeds = [[] for _ in range(n)]
        self._net = np.zeros(n)                    # progress now (m): forward minus backward
        self._idx = np.zeros(n, dtype=int)         # nearest centerline point (cars start on point 0)
        self._laps = np.asarray(obs['lap_counts'], dtype=np.float64).copy()
        self._xy = np.column_stack([obs['poses_x'], obs['poses_y']])
        self._offsets = np.arange(-SEARCH_POINTS, SEARCH_POINTS + 1)

    def _track_progress(self, xy, cars):
        """@brief Move each car to its nearest centerline point and add the distance along the lap."""
        line = self.line
        cand = (self._idx[cars, None] + self._offsets) % len(line.xy)
        nearest = cand[np.arange(len(cand)), np.linalg.norm(line.xy[cand] - xy[cars, None], axis=2).argmin(1)]
        ds = line.s[nearest] - line.s[self._idx[cars]]
        ds = (ds + line.length / 2) % line.length - line.length / 2  # across the start line
        self._net[cars] += ds
        self._idx[cars] = nearest
        self.progress[cars] = np.maximum(self.progress[cars], self._net[cars])

    def step(self, obs, sim_time):
        """@brief Update every car from the observation after one env step.

        @param obs      Observation returned by env.step().
        @param sim_time Simulated time so far (s).
        """
        xy = np.column_stack([obs['poses_x'], obs['poses_y']])
        alive = self.alive
        if alive.any():
            self.distance[alive] += np.linalg.norm(xy - self._xy, axis=1)[alive]
            self._track_progress(xy, np.flatnonzero(alive))
        self._xy = xy
        speed = np.abs(np.asarray(obs['linear_vels_x'], dtype=np.float64))
        for i in np.flatnonzero(alive):
            self.speeds[i].append(speed[i])

        crashed = alive & np.asarray(obs['collisions'], dtype=bool)
        self.death_time[crashed] = sim_time
        laps = np.asarray(obs['lap_counts'], dtype=np.float64)
        # The env counted a lap (the car re-entered the start zone) after real forward progress.
        finished = alive & ~crashed & (laps > self._laps) & (self._net >= self.line.length / 2)
        self.lap_time[finished] = sim_time
        self._laps = laps.copy()
        self.alive &= ~(crashed | finished)

    def results(self, obs, sim_time):
        """@brief Build the results once the race is over.

        @param obs      Final observation.
        @param sim_time Total simulated time (s).
        @return list One dict per car: fitness, outcome ('lap', 'crashed' or 'out of time'),
                lap_time_s (None if the lap was not completed), progress_m and progress_pct
                (furthest along the centerline), crashed, death_time_s, sim_time_s (time driven),
                distance_m (driven), median_speed_mps, laps (1 if the lap was completed).
        """
        results = []
        length = self.line.length
        for i in range(len(self.alive)):
            crashed = not np.isnan(self.death_time[i])
            lap = None if np.isnan(self.lap_time[i]) else round(float(self.lap_time[i]), 3)
            frac = 1.0 if lap is not None else min(self.progress[i] / length, 1.0)
            results.append({
                'fitness': round(fitness(frac, lap, self.race_time), 6),
                'outcome': 'lap' if lap is not None else 'crashed' if crashed else 'out of time',
                'lap_time_s': lap,
                'progress_m': round(float(min(self.progress[i], length)), 3),
                'progress_pct': round(100.0 * frac, 2),
                'crashed': crashed,
                'death_time_s': round(float(self.death_time[i]), 3) if crashed else '',
                'sim_time_s': round(float(self.death_time[i] if crashed else lap if lap is not None
                                          else sim_time), 3),
                'distance_m': round(float(self.distance[i]), 3),
                'median_speed_mps': round(float(np.median(self.speeds[i])), 3) if self.speeds[i] else 0.0,
                'laps': int(lap is not None),
            })
        return results

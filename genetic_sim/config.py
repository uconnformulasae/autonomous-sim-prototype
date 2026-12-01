"""@file config.py
@brief Settings for run.py. Edit the values here, then run `python run.py`.
"""


def get_config():
    """@brief Build the settings dictionary used by run.py.

    @return dict Settings keyed by name:
        - n: cars per generation
        - gens_per_group: generations on each track group before moving on
        - tracks_per_group: tracks raced in parallel each generation
        - cycles: passes through all the training groups
        - sigma: std of the Gaussian noise added to mutated weights
        - mutation_rate: fraction of weights that get noise in each mutant
        - max_time: sim seconds per race
        - seed: seed for gen-0 nets and mutation noise
        - tracks: training tracks in order (None: every non-test track)
        - test_tracks: held-out tracks raced by the best car after every cycle
        - val_tracks: validation tracks, used only by `python run.py --grid` to compare settings
        - shuffle_tracks: shuffle the training track order once at the start
        - load: path to a weights.npz / best.npz to start from (None: random)
        - show_track: track to render the final best car on
        - workers: worker processes (0: 75% of CPU threads)
    """
    CONFIG = {
        'n': 500,                # cars per generation
        'gens_per_group': 3,     # generations on each group of tracks before moving to the next
        'tracks_per_group': 2,   # tracks raced in parallel each generation
        'cycles': 6,             # passes through all the training groups
        'sigma': 0.05,           # std of the Gaussian noise added to mutated weights
        'mutation_rate': 1.0,    # fraction of weights that get noise in each mutant
        'max_time': 60.0,        # sim seconds per race
        'seed': 0,               # seed for gen-0 nets and mutation noise
        'tracks': None,          # training tracks, in order (None: every track that is not a test track)
        'test_tracks': ['YasMarina', 'Zandvoort'],  # held out; the best car races them after every cycle
        'val_tracks': ['Monza', 'Spielberg'],  # validation set; only `run.py --grid` races it, never trained on
        'shuffle_tracks': False, # shuffle the training track order once at the start
        'load': None,            # path to a weights.npz / best.npz to start from (None: random nets)
        'show_track': None,      # track to render the final best car on (None: first test track; 'none': skip)
        'workers': 0,            # worker processes (0: 75% of CPU threads)
    }
    return CONFIG


def get_single_map_config():
    """@brief Settings for train_map.py: evolve one car to be as fast as possible on ONE track.

    @return dict Settings keyed by name:
        - map: the track to master (a name from start_poses.csv)
        - n: cars per generation: the best car so far (kept unchanged, not re-raced: the sim is
          deterministic) plus n - 1 slightly altered copies of it
        - sigma: starting std of the mutation noise
        - sigma_min / sigma_max: bounds the adaptive sigma stays within
        - sigma_grow: sigma is multiplied by this after a generation that beats the best ever
        - sigma_decay: ... and by this after one that does not (smaller steps to fine-tune)
        - sigma_spread: each child's noise is sigma * exp(sigma_spread * N(0, 1)), so every
          generation tries both small and large steps (0: all children use sigma)
        - stagnation_reset: generations without a new best before sigma jumps back to `sigma`
        - mutation_rate: fraction of weights that get noise in each child
        - max_time: sim seconds per race, or 'auto': long enough for one standing-start lap
          at 5 m/s on the map (from its centerline), so the car learns the whole lap it is timed on
        - seed: seed for gen-0 nets and all mutation noise
        - load: weights .npz to start from, e.g. a generalist from run.py (None: random nets)
        - max_gens: stop after this many generations (None: run until Ctrl+C or max_minutes)
        - max_minutes: stop after this much wall time (None: no limit)
        - clip_every: record the best run (trajectory + PNG) at most every this many generations
        - gif: render the best run to best_run.gif when training stops
        - clip_fps / clip_speed / clip_width: GIF frames per second, playback speed, width in px
        - workers: worker processes (0: 75% of CPU threads)
        - show: play the best run in the sim window when training stops
    """
    return {
        'map': 'Budapest',
        'n': 300,
        'sigma': 0.05,
        'sigma_min': 0.002,
        'sigma_max': 0.3,
        'sigma_grow': 1.1,
        'sigma_decay': 0.97,
        'sigma_spread': 0.7,
        'stagnation_reset': 80,
        'mutation_rate': 1.0,
        'max_time': 'auto',
        'seed': 0,
        'load': None,
        'max_gens': None,
        'max_minutes': None,
        'clip_every': 10,
        'gif': True,
        'clip_fps': 20,
        'clip_speed': 2.0,
        'clip_width': 800,
        'workers': 0,
        'show': False,
    }


def get_demo_config():
    """@brief Settings for demo.py: which generations of a train_map.py run to replay together
    in the sim window. Options on the command line override these.

    @return dict Settings keyed by name:
        - run: run folder, or just its name in runs/ (None: the run trained most recently)
        - gens: generations to replay, in this order. Each entry is a generation number,
          a name, or a range:
              'first-lap'   the first generation in which a car finished the lap
              'best'        the generation that produced the run's best car
              'last'        the run's last generation
              '0:last:50'   START:END:STEP, both ends included (here 0, 50, 100, ... and the last);
                            START:END is every generation in between
          `python demo.py --list` shows a run's key generations to choose from.
        - cars: cars per race
        - pick: 'best' (the generation's best cars) or 'sample' (its first cars as created,
          mostly bad copies of the best car)
        - speed: playback speed (1.0: real time)
        - wait: each race waits on its starting grid for SPACE (handy when screen recording)
    """
    return {
        'run': None,
        'gens': [0, 50],
        'cars': 20,
        'pick': 'best',
        'speed': 1.0,
        'wait': True,
    }


def get_grid():
    """@brief Values that `python run.py --grid` tries for each setting.

    Every combination of the listed values is trained and then scored on the
    validation tracks (config: val_tracks). The number of runs is the product of
    the list lengths, so keep the lists short. A setting with one value is held
    fixed; a setting left out takes its value from get_config().

    @return dict {setting name: list of values}. Names are keys of get_config():
            n, gens_per_group, tracks_per_group, cycles, sigma, mutation_rate, max_time.
    """
    return {
        'n': [200, 500],
        'gens_per_group': [3, 5],
        'tracks_per_group': [2],
        'cycles': [2],
        'sigma': [0.02, 0.05, 0.1],
        'mutation_rate': [0.25, 1.0],
        'max_time': [60.0],
    }

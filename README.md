# zftrack

Follows several near-identical animals in a video, keeps each one's identity, and says when an identity is uncertain.

![Artificial scene: input, nearest neighbour, and this tracker](docs/demo.gif)

> **Artificial software demonstration.** Every animal here is a shape drawn in code. This shows that the software works, not that it is accurate on real animals. The code was adapted from a private tracking project; no recordings, images, measurements, settings or results from it are included.

**The problem.** The animals look alike, rest and then move in sudden bursts, cross, and disappear for a moment. Matching each one to the nearest detection in the next frame mixes them up.

## Run it
Python 3.10 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install .
zftrack demo
```

This takes about one to two minutes on 8 cores. It draws the scenes, tracks them with both methods, and writes `demo_output/` with the animation, result tables and tracks. `zftrack demo --quick` scores 4 scenes instead of 20.

```bash
zftrack synth my_scene --fish 6 --seed 1          # one artificial scene with known identities
zftrack track my_scene/frames.npy --out runs      # detect and track; continues after an interruption
zftrack evaluate runs/<run> my_scene/truth.npy    # score it
python -m unittest discover -s tests -t .         # 24 tests
```

`track` also reads ordinary video files, but the included head template and settings only fit the artificial shapes.

## How it works
```
frames -> background -> head detector -> association -> tracks.csv + flags -> evaluation
          image.py      heads.py         tracker.py     runs.py               metrics.py, policy.py
```

- **Heads, not blobs.** A template of two eyes and a trunk is matched at 24 rotations, so touching animals stay separate. Matches on another animal's body are removed.
- **Association.** All tracks and detections are matched together at the lowest total cost. The cost grows slowly with distance, so "one rested, one jumped" beats "both moved a bit". Speed limits are per second, not per frame.
- **Uncertainty.** If a rival match is almost as good, the tracks are flagged `ambiguous`. The margin is a heuristic, not a probability. A track that reappears in an ambiguous spot gets a new ID instead of a guess.
- **Restartable runs.** Work is saved in chunks, and a result folder appears only when it is complete. Its name includes a hash of the input, settings and code.

Standard methods used: normalised template matching, the Hungarian algorithm, and heavy-tailed costs. The baseline is nearest-neighbour matching with a distance limit.

## Results on artificial scenes
20 test scenes of 10 s, 14.3 fish-minutes, with 3 or 6 animals. Both methods get the same detections (96% of heads found, over 99% of detections correct). Events per fish-minute:

| Frames used | Method | All ID changes | Moves to another animal | Breaks | Coverage | IDF1 |
|---|---|---|---|---|---|---|
| Every frame (50 fps) | nearest neighbour | 30.6 | 26.9 | 4.5 | 95.8% | 0.469 |
| | this tracker (default) | 16.0 | **9.7** | 6.6 | 95.9% | 0.586 |
| | this tracker, always guess | **11.6** | 11.1 | **0.7** | 96.0% | **0.686** |
| Every 4th (12.5 fps) | nearest neighbour | 30.1 | 19.1 | 13.2 | 88.1% | 0.394 |
| | this tracker (default) | 18.3 | **15.9** | 4.5 | 93.0% | 0.544 |
| | this tracker, always guess | **17.4** | 17.3 | **1.7** | 94.1% | **0.593** |

- **Moves to another animal:** a track continues on the wrong animal.
- **Breaks:** the track ends and a new ID starts on the same animal.
- **All ID changes:** both kinds, counted per animal. This is the number to compare. Columns are counted from different sides and do not add up.
- **Coverage:** share of visible heads that have a track on them.
- **IDF1:** how well one ID covers one animal for the whole clip (1 is perfect).

**The tradeoff.** Starting a new ID when unsure avoids some wrong identities but breaks tracks. Looking only at "moves" would make that look free: cutting every track into pieces brings it to zero. By default the tracker refuses to guess, which gives fewer moves but **more ID changes in total** than always guessing. Which is better depends on whether a wrong identity or a broken track does more harm. The switch is `fragment_on_ambiguity`.

Flags catch about 85% of moves to another animal, but at a price: 35-40% of track time is flagged for review in these crowded scenes.

Intervals, coverage, and a comparison with one shared abstention rule for both methods: [docs/results.md](docs/results.md).

## Limitations
- **The test is easier than reality.** The template is drawn by the same code as the animals, which vary only in size, contrast and tail shape. The rest-and-burst movement also suits the tracker's cost.
- `tune.py` chose settings for both methods on separate artificial scenes; the rest were set by hand. Confirmation is counted in frames, which costs the baseline coverage at the low frame rate.
- The animated scene was fixed in advance. It happens to favour this tracker more than the average scene does.
- 12 to 18 ID changes per fish-minute is still a lot. After a full overlap, position alone cannot tell identical animals apart.
- It gives head position and direction only: no body pose, no learned model, one camera view.
- An animal that never moves becomes part of the background.

## Authorship and licence
Graham set the goals, constraints and evaluation questions. The code, tests and text were written by an AI coding agent (Claude Code) under that direction.

This repository does not include a licence. Dependencies and their licences: [THIRD_PARTY.md](THIRD_PARTY.md).

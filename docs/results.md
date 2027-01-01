# Artificial demo results

**Software demonstration on shapes drawn in code. Not biological validation.**

20 test scenes of 10 s with 3 or 6 animals. Rates are per fish-minute; lower is better for the first four columns.

## Every frame (50 fps)

Shared detector: recall 96.0%, precision 99.9%. 14.3 fish-minutes.

| Method | All ID changes | Moves to another animal | ... of these unflagged | Breaks | Coverage | IDF1 | Time to review |
|---|---|---|---|---|---|---|---|
| nearest neighbour | 30.6 | 26.9 | 26.9 | 4.5 | 95.8% | 0.469 | 0% |
| this tracker | 16.0 | 9.7 | 1.5 | 6.6 | 95.9% | 0.586 | 40% |
| this tracker, always guess | 11.6 | 11.1 | 1.0 | 0.7 | 96.0% | 0.686 | 42% |

Difference from nearest neighbour, 95% bootstrap over scenes:

- this tracker: all ID changes -17.6 to -11.4, moves to another animal -20.5 to -13.6, breaks +0.7 to +3.6
- this tracker, always guess: all ID changes -22.4 to -15.1, moves to another animal -19.3 to -11.9, breaks -4.8 to -3.0

The same abstention rule on both trackers (start a new ID after a gap if another animal was within the radius):

| Radius (px) | Breaks: nearest / this | Moves: nearest / this | All ID changes: nearest / this |
|---|---|---|---|
| 0 | 4.5 / 0.7 | 26.9 / 11.1 | 30.6 / 11.6 |
| 20 | 18.8 / 18.0 | 16.4 / 5.7 | 34.6 / 23.5 |
| 40 | 25.1 / 31.6 | 14.9 / 4.3 | 39.4 / 35.7 |
| 60 | 25.9 / 34.0 | 14.8 / 4.1 | 40.1 / 37.9 |
| 90 | 27.4 / 35.5 | 14.8 / 4.1 | 41.5 / 39.4 |
| 130 | 28.0 / 36.1 | 14.8 / 4.1 | 42.1 / 40.0 |

## Every 4th frame (12.5 fps)

Shared detector: recall 96.1%, precision 99.9%. 14.29 fish-minutes.

| Method | All ID changes | Moves to another animal | ... of these unflagged | Breaks | Coverage | IDF1 | Time to review |
|---|---|---|---|---|---|---|---|
| nearest neighbour | 30.1 | 19.1 | 19.1 | 13.2 | 88.1% | 0.394 | 0% |
| this tracker | 18.3 | 15.9 | 2.4 | 4.5 | 93.0% | 0.544 | 35% |
| this tracker, always guess | 17.4 | 17.3 | 2.4 | 1.7 | 94.1% | 0.593 | 37% |

Difference from nearest neighbour, 95% bootstrap over scenes:

- this tracker: all ID changes -14.2 to -8.7, moves to another animal -5.5 to -0.5, breaks -10.1 to -7.2
- this tracker, always guess: all ID changes -15.2 to -9.5, moves to another animal -4.4 to +1.1, breaks -13.1 to -10.0

The same abstention rule on both trackers (start a new ID after a gap if another animal was within the radius):

| Radius (px) | Breaks: nearest / this | Moves: nearest / this | All ID changes: nearest / this |
|---|---|---|---|
| 0 | 13.2 / 1.7 | 19.1 / 17.3 | 30.1 / 17.4 |
| 20 | 14.8 / 4.8 | 17.5 / 14.9 | 30.2 / 18.1 |
| 40 | 16.4 / 12.2 | 16.4 / 12.3 | 30.6 / 23.1 |
| 60 | 17.7 / 16.3 | 15.5 / 11.3 | 31.2 / 26.2 |
| 90 | 19.5 / 18.1 | 15.0 / 10.8 | 32.6 / 27.6 |
| 130 | 20.2 / 19.0 | 14.8 / 10.7 | 33.0 / 28.3 |

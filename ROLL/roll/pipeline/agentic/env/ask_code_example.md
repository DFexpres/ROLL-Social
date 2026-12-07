[Machine Calibration]

**Core mechanic:** Continuous adjustment + feedback

**Goal:** Tune a machine to the correct settings.

**Setup:**
Machine has three parameters:

```
Temperature: 0-10
Pressure: 0-10
Speed: 0-10
```

Hidden ideal:

```
(7,3,8)
```

**Turn rules:**

1. Player A chooses an adjustment.
2. Player B receives feedback:

   * Too high.
   * Too low.
   * Correct.
3. Players alternate controlling different parameters.

**Scoring:**
Distance from target:

* Exact: 30 points.
* Each unit away: -2 points.

**Winning condition:**

* Finish with 20+ points.

**Cooperation challenge:**

* Players must combine observations over time.

Code the environments of the above game in the format of this pseudo code. Numeral values in the above game rules may randomly vary to increase diversity. If a game is too complicated to fit in this format, just skip it.

```python

```
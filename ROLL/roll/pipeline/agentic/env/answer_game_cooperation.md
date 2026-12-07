You are right: the previous games are mostly **coordination / stag hunt variants** where players choose between individual effort and mutual effort. Below are more structurally diverse cooperative two-player games. They use different mechanics: information asymmetry, negotiation, planning, voting, resource allocation, trust, timing, and adaptation.

---

[Blind Architect]

**Core mechanic:** Asymmetric information + communication

**Goal:** Build a structure that matches a hidden blueprint.

**Setup:**

* There is a hidden target shape represented by 5 numbers:

  * Example: `[3,1,4,2,5]`
* Player A sees the target.
* Player B must construct it.

**Turn rules:**

1. Player A can send one message per round:

   * A sequence of up to 3 numbers.
   * A clue such as "higher/lower" for one position.
2. Player B can modify one position of the structure.
3. The game lasts 6 rounds.

**Scoring:**

* Each correct position at the end: +3 points.
* Perfect match: +10 bonus.
* Incorrect positions: no penalty.

**Winning condition:**

* Players win together if they score 18+ points.

**Cooperation challenge:**

* Player A must decide what information is most valuable.
* Player B must interpret incomplete information.

---

[The Last Library]

**Core mechanic:** Collective prioritization under scarcity

**Goal:** Save the most valuable books before a disaster.

**Setup:**

* There are 10 books.
* Each book has:

  * Value: 1-10 points.
  * Weight: 1-5 units.
* The library can carry only 20 weight units.

Example:

```
Book A: Value 8, Weight 5
Book B: Value 3, Weight 1
```

**Turn rules:**

1. Each player secretly selects 3 books.
2. Reveal selections.
3. Players may negotiate:

   * Keep.
   * Replace.
   * Remove.
4. Final selection must fit weight capacity.

**Scoring:**

* Total value saved = team score.
* Bonus:

  * +10 if no player has more than 70% of the final value.

**Winning condition:**

* Score 50+ points.

**Cooperation challenge:**

* Players must sacrifice personal preferences for a better collective outcome.

---

[Signal Jam]

**Core mechanic:** Noisy communication + error correction

**Goal:** Decode a message through a broken communication channel.

**Setup:**

* Player A receives a 5-digit code.
* Player B must guess it.

**Turn rules:**
Each round:

1. Player A sends a 3-digit signal.
2. The system corrupts one random digit.
3. Player B guesses one digit of the code.
4. Maximum 8 rounds.

Example:

```
True signal: 542
Sent: 542
Received: 572
```

**Scoring:**

* Correct digit guessed: +2.
* Correct full code: +15.
* Failed guess: -1.

**Winning condition:**

* Reach 15 points.

**Cooperation challenge:**

* Players must develop communication protocols.

---

[Two Generals' Schedule]

**Core mechanic:** Negotiation + preference alignment

**Goal:** Schedule a meeting that satisfies both players.

**Setup:**
There are 7 possible time slots:

```
1 2 3 4 5 6 7
```

Each player secretly has preferences.

Example:
Player A:

```
1:5
2:2
3:8
4:1
5:4
6:7
7:3
```

Player B:

```
1:3
2:8
3:1
4:7
5:2
6:4
7:5
```

**Turn rules:**

1. Each round:

   * Players propose one slot.
   * They may reveal one preference.
2. After 5 rounds, choose one slot.

**Scoring:**

* Each player's score comes from their preference table.
* Team score = average of both scores.
* Agreement bonus: +10.

**Winning condition:**

* Team score >= 12.

**Cooperation challenge:**

* Players must find mutually acceptable compromises.

---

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

---

[The Expedition Map]

**Core mechanic:** Exploration + risk management

**Goal:** Cross a map safely.

**Setup:**
A path has 12 locations:

```
1-2-3-4-5-6-7-8-9-10-11-12
```

Each location contains:

* Reward.
* Danger.

Only one player may explore each turn.

**Turn rules:**
The explorer chooses:

* Move forward.
* Search.
* Return.

The other player chooses:

* Encourage (+risk, +reward).
* Warn (-risk, -reward).

**Scoring:**

* Treasure collected: +5 each.
* Injury: -5.
* Reaching destination: +20.

**Winning condition:**

* Team score >=30.

**Cooperation challenge:**

* Players balance ambition and safety.

---

[The Voting Machine]

**Core mechanic:** Strategic voting + preference aggregation

**Goal:** Decide on a sequence of projects.

**Setup:**
There are 5 projects:

```
A B C D E
```

Each project gives different benefits to each player.

**Turn rules:**

1. Players rank projects privately.
2. They vote on one project at a time.
3. They can exchange one promise:

   * "I support C if you support A later."

**Scoring:**

* Completed projects give their value.
* Failed agreements give 0.

**Winning condition:**

* Complete at least 4 projects.

**Cooperation challenge:**

* Players must create stable agreements.

---

[The Twin Puzzle]

**Core mechanic:** Parallel problem solving

**Goal:** Solve two linked puzzles.

**Setup:**
Two puzzles exist:

```
Puzzle A requires:
X + Y = 10

Puzzle B requires:
X x Y = 21
```

Each player receives different clues.

**Turn rules:**

* Players may exchange one clue per turn.
* They may attempt one solution every round.
* 6 rounds maximum.

**Scoring:**

* Solve first puzzle: +10.
* Solve second puzzle: +10.
* Solve both: +15 bonus.

**Winning condition:**

* Reach 25 points.

**Cooperation challenge:**

* Players must decide which information to share and when.

---

[The Resource Auction]

**Core mechanic:** Shared budget allocation

**Goal:** Buy the best combination of upgrades.

**Setup:**
Players have a shared budget of 20 coins.

Available upgrades:

```
Farm: cost 5, gives +8 food
Wall: cost 7, gives +10 defense
Lab: cost 8, gives +12 technology
```

**Turn rules:**

1. Players secretly bid coins for upgrades.
2. Highest combined bid wins.
3. Coins spent are removed.

**Scoring:**
Final score:

```
Food + Defense + Technology
```

Bonus:

* +10 if all three categories are above 5.

**Winning condition:**

* Score 30+.

**Cooperation challenge:**

* Players must coordinate spending without knowing exact intentions.

---

These games cover different cooperative mechanisms:

| Game                   | Main skill trained       |
| ---------------------- | ------------------------ |
| Blind Architect        | Communication efficiency |
| Last Library           | Collective optimization  |
| Signal Jam             | Error correction         |
| Two Generals' Schedule | Negotiation              |
| Machine Calibration    | Feedback learning        |
| Expedition Map         | Risk coordination        |
| Voting Machine         | Coalition building       |
| Twin Puzzle            | Information sharing      |
| Resource Auction       | Budget coordination      |

They are less like stag hunt because failure is not mainly caused by "one player refusing to cooperate"; instead, failure emerges from **miscommunication, poor planning, conflicting objectives, or inefficient coordination**.

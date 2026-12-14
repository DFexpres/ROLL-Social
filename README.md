# Social Deduction Games for LLM Social Skills Improvement

Code for AAAI 2027 paper *Social Deduction Games for LLM Social Skills Improvement*, including training an LLM with multi-turn RL on synthetic social games, and evaluating whether the
acquired social skills transfer to held-out social-intelligence benchmarks.

The pipeline has two halves:

1. **Train** (`ROLL/`) — GRPO training on text games grouped by the social ability they exercise
   (bluff, persuade, coordinate, …). Every game is a two-player, text-and-numbers environment; the
   opponent is a *separate* LLM served over an OpenAI-compatible endpoint.
2. **Evaluate** (`ToMBench/`, `LLM-Coordination/`, `MAgIC/`) — three external benchmarks, all driven
   through the same OpenAI-compatible endpoints, so a trained checkpoint and a baseline can be
   compared under identical serving conditions.

Everything talks to models over HTTP. Nothing loads weights in-process except the ROLL trainer
itself, so serving comes first.

---

## Layout

```
.
├── serve.sh              # launch the vLLM servers (do this first)
├── check.sh                   # which model is on which port?
├── clear.sh                   # kill the servers
│
├── ROLL/                      # RL training (overlay on the upstream ROLL repo)
│   ├── train.sh               # start GRPO training for one ability
│   ├── bin_to_hf.sh           # DeepSpeed checkpoint -HF safetensors
│   ├── bin_to_safetensors.py  # the converter bin_to_hf.sh drives
│   ├── examples/
│   │   ├── start_agentic_pipeline.py   # training entry point
│   │   ├── config/            # traj_envs_<ability>.yaml — per-env settings & prompt templates
│   │   └── agentic_demo/      # agentic_val_<ability>.yaml — full run config (model, GRPO, env mix)
│   └── roll/pipeline/agentic/env/
│       ├── create_env.py      # LLM-authored environment generator
│       ├── api.py             # opponent-LLM client used inside environments
│       ├── gem/chat_env.py    # the template create_env.py asks the LLM to fill in
│       └── <game>/env.py      # the generated / hand-tuned environments
│
├── ToMBench/                  # Theory-of-Mind multiple choice (Persuasion Story Task)
├── LLM-Coordination/          # Hanabi, Overcooked, Collab-Capture, Collab-Escape
└── MAgIC/                     # Chameleon, Undercover, Airport Fee, Prisoner, Public Good
```

---

## 0. Serve the models

All scripts in this repo assume one or more vLLM servers are already up on localhost. Edit
[`serve.sh`](serve.sh) and replace the placeholders:

```bash
LOG_DIR=/workspace/vLLM
MODELs=(/workspace/MODEL_NAME_1 /workspace/MODEL_NAME_2 /workspace/MODEL_NAME_3)
GPU_IDs=(GPU_ID_1 GPU_ID_2 GPU_ID_3)
VLLM_PORTs=(PORT_1 PORT_2 PORT_3)
```

The same `VLLM_PORTs` array must be mirrored into [`check.sh`](check.sh) and [`clear.sh`](clear.sh).

```bash
bash serve.sh    # one server per GPU, detached; sleeps 100 s then prints nvidia-smi
bash check.sh         # curl /v1/models on each port
bash clear.sh         # lsof + kill each port
```

A typical setup serves three roles at once: the **opponent** for training environments, the
**model under test**, and the **baseline opponent / answer parser** for MAgIC.

---

## 1. ROLL — training

**`ROLL/` is an overlay, not a standalone repo.** To stay within the submission size limit it
ships only the files this project adds or modifies — the rest of the framework (`roll/distributed`,
`roll/pipeline/agentic/agentic_pipeline.py`, `agentic_config.py`, the env managers, …) is not
included.
>
Download the upstream ROLL repository yourself and copy this directory over it, keeping the paths
as they are:
>
```bash
git clone https://github.com/alibaba/ROLL.git
cp -r AAAI_code/ROLL/* ROLL/          # merges roll/, examples/ and the three top-level scripts
cd ROLL                               # run everything below from the upstream repo root
```
>
Then follow upstream's installation instructions before training. The commands in this section
assume that merged tree, not `AAAI_code/ROLL/` on its own.

### Available configs

One ability = one `traj_envs_<ability>.yaml` (env definitions and prompt templates) + one
`agentic_val_<ability>.yaml` (run config: model, GRPO settings, env mix). The name you pass as
`GAME` in `train.sh` is the `agentic_val_` suffix:

```
rule  random  single  bluff  persuade  coordinate1  coordinate2
```

Which games each one trains and validates on is set by `train_env_manager.tags` and
`val_env_manager.tags`; per-run hyperparameters are in the same file.

### Point the environments at the opponent

Environments that need an LLM opponent call `llm_generate` from
[`roll/pipeline/agentic/env/api.py`](ROLL/roll/pipeline/agentic/env/api.py). Set `RIVAL_PORT` there
to whichever vLLM port serves the opponent (default `8341`), and `THINK` / `NUM_TOKENS` to taste.

### Run

Edit [`ROLL/train.sh`](ROLL/train.sh):

```bash
GAME=ABILITY                     # one of the config names above
TRAIN_GPU_DEVICE_ID=6,7          # must match num_gpus_per_node in the yaml
END=NUM_TRAIN_STEPS              # the last step you want a checkpoint at
SAVE_STEP=NUM_SAVE_CHECKPOINT_STEPS
```

then run it from the merged ROLL root:

```bash
bash train.sh
```

It stops any stale Ray cluster, wipes `output/`, and launches
[`examples/start_agentic_pipeline.py`](ROLL/examples/start_agentic_pipeline.py) detached with logs
at `tensorboard/$GAME.log`. That entry point composes `agentic_val_$GAME` through Hydra, overrides
`max_steps` / `save_steps` / `resume_from_checkpoint` from the command line, prints the fully
resolved config, and hands it to `AgenticPipeline`. Because the config is echoed with
`resolve=True`, the head of the log is the quickest way to confirm the settings actually took
effect.

**`END` is not `max_steps`.** The script passes `--max_steps $(expr $END + 2)`, for two separate
reasons that happen to stack:

- A step that is an exact multiple of `save_steps` does *not* get saved — the checkpoint lands one
  step later, so reaching `END` requires running to `END + 1`.
- ROLL is prone to crashing partway through writing the final checkpoint, so one more step is
  added to get past it.

So set `END` to the step you actually want a checkpoint at and let the script handle the rest; that
is also the number you give `bin_to_hf.sh` as `CHECKPOINT_STEP`.

To continue an interrupted run, add `--resume_from_checkpoint` to the `start_agentic_pipeline.py`
invocation. Checkpoints land in `checkpoint_config.output_dir`, which defaults to
`/data1/model/ROLL/${exp_name}`.

### Export a checkpoint

Edit [`ROLL/bin_to_hf.sh`](ROLL/bin_to_hf.sh) — `GAME`, `BASE_MODEL`, `CHECKPOINT` (checkpoint
root), `CHECKPOINT_STEP` — then:

```bash
bash bin_to_hf.sh
```

It picks the most recent run directory under `$CHECKPOINT` and hands
`checkpoint-$CHECKPOINT_STEP` to [`bin_to_safetensors.py`](ROLL/bin_to_safetensors.py), which
reloads the checkpoint, casts it back to the base model's `torch_dtype` (training checkpoints are
saved in fp32), and re-saves weights and tokenizer as safetensors at
`$BASE_MODEL-$GAME-round$CHECKPOINT_STEP` next to the checkpoint. `--base_path` is read for its
config only, so it must point at the *base* model the run started from. That output directory is
what you serve in step 0 for evaluation.

### Generating new environments

[`create_env.py`](ROLL/roll/pipeline/agentic/env/create_env.py) builds a whole ability group from a
single word. Point its `client` at any capable model, run it from the merged ROLL root, and answer
the prompt. Other knobs at the top of the file:

- `NUM_ENV_GROUPS_TRAIN` — Environment configs and seeds vary between different groups.
- `NUM_ENV_GROUPS_VAL` — Environment configs and seeds vary between different groups.
- `TRAIN_RATIO` — The proportion of training games among all games.

```bash
python roll/pipeline/agentic/env/create_env.py
# Input the ability that you want to improve: cooperation
```

It then:

1. asks the model for several mechanically distinct two-player games for that ability, saving the
   rules to `roll/pipeline/agentic/env/answer_game_<ability>.md`;
2. asks it to implement each game against the template in
   [`gem/chat_env.py`](ROLL/roll/pipeline/agentic/env/gem/chat_env.py), writing
   `<game>/code.md`, `<game>/env.py` and `<game>/__init__.py`;
3. appends `gem.register(...)` lines for the new games to
   [`env/__init__.py`](ROLL/roll/pipeline/agentic/env/__init__.py);
4. emits `examples/config/traj_envs_<ability>.yaml` and
   `examples/agentic_demo/agentic_val_<ability>.yaml` by filling in the `*_format.yaml` templates,
   splitting games into train/val by `TRAIN_RATIO`.

Games the model fails to implement are skipped with a message; check the corresponding `code.md`
before deciding whether to hand-write them. The generated envs are drafts — review reward shaping
and randomization before training on them.

---

## 2. ToMBench — Theory of Mind

Multi-threading feature is added.

Self-contained: 400 questions from the Persuasion Story Task, four options each, scored by exact
match on the parsed answer index.

Set `PORT` in [`ToMBench/test.py`](ToMBench/test.py) to the port serving the model under test.
Other knobs at the top of the file:

- `SYSTEM_PROMPT` — `choice_system_prompt` (CoT then `<<X>>`), `choice_instant_system_prompt`
  (answer only), or `choice_think_system_prompt` (`<thinking>`/`<answer>` tags). The answer regex is
  derived from whichever you pick.
- `THINK` — toggles the server-side thinking template (`chat_template_kwargs.enable_thinking`).
- `REPEAT` — how many times to replay the whole set (default 64) for a tighter accuracy estimate.

```bash
cd ToMBench
bash run.sh          # detached; progress in log.txt
```

Per-question transcripts go to `<PORT>.json`; the final accuracy is the last line of `log.txt`.

---

## 3. LLM-Coordination — cooperative games

Multi-threading feature is added.

Four pure-coordination games. From the upstream benchmark (Agashe et al., 2023); see
[`LLM-Coordination/README.md`](LLM-Coordination/README.md) for the environments themselves.

```bash
cd LLM-Coordination
conda create -n llm_coordination python=3.9 && conda activate llm_coordination
pip install -r requirements.txt
pip install -e .
```

Edit [`LLM-Coordination/run.sh`](LLM-Coordination/run.sh):

```bash
GAME=hanabi_agent    # hanabi_agent | overcooked_agent | collab_capture | collab_escape
MODEL_NAME=MODEL_NAME
MODEL_PORT=MODEL_PORT
NUM_TRIALS=256
```

```bash
bash run.sh
```

`--model_name` is the served model path (also used as the results directory) and `--model_path` is
the base URL, assembled as `http://localhost:$MODEL_PORT/v1/`. Results are written under
`src/agentic_evals/$MODEL_NAME/${GAME}_result/`, with the run log next to it.

Hanabi writes one JSON per game rather than a single summary, so aggregate it separately — set
`folder` at the bottom of [`hanabi_statistic.py`](LLM-Coordination/hanabi_statistic.py) to that
result directory and run it for mean score and standard error:

```bash
python hanabi_statistic.py
```

It reads whatever games have finished so far and ignores files without a usable `score`, so you can
run it **while the benchmark is still going** to see where the average is heading and cut a run
short instead of waiting out all 256 trials.

---

## 4. MAgIC — competition benchmark

Multi-threading feature is added.

Five games (Chameleon, Undercover, Airport Fee, Prisoner's Dilemma, Public Good) played by the model
under test against a fixed baseline opponent, scored on win rate plus judgement, reasoning,
deception, self-awareness, cooperation, coordination and rationality.

```bash
cd MAgIC
pip install -r requirement.txt
```

Fill in the `TODO`s in [`MAgIC/run.sh`](MAgIC/run.sh):

```bash
OPENAI_API_KEY=EMPTY       # any non-empty value for a local vLLM server
RESULT_DIR=...             # relative to /workspace
PARSER_NAME=...            # model used to parse free-form answers
PARSER_URL=...             # its base URL, e.g. http://localhost:8342/v1/
TEST_NAME=...  TEST_PORT=...
BASE_NAME=...  BASE_PORT=...
```

Models are addressed as `<path>@<port>`; the OpenAI backend splits on `@` and builds
`http://localhost:<port>/v1/`. The airport-fee and public-good environments additionally call
`PARSER_NAME`/`PARSER_URL` to normalize free-form replies into numbers, so those two must be set
even when the test and base models are local.

```bash
bash run.sh
```

[`arena_runner.py`](MAgIC/arena_runner.py) runs all seven configurations (Chameleon and Undercover
are each played from both sides), 32 games each, then calls
[`metrics_release.py`](MAgIC/metrics_release.py) to write `metrics.json` under the result
directory. Progress goes to `log.txt`.

The runners at the repo root use a 32-thread pool; the serial originals are kept in
[`MAgIC/single_thread/`](MAgIC/single_thread/) for debugging, since concurrent games interleave
their log output.

---

## End-to-end

```bash
# 1. serve the opponent for training
bash serve.sh && bash check.sh

# 2. train one ability, from the merged upstream-ROLL tree (see the note in §1)
cd /path/to/ROLL && bash train.sh             # watch tensorboard/$GAME.log
bash bin_to_hf.sh                             # export the checkpoint

# 3. re-serve: trained checkpoint + baseline (+ parser for MAgIC)
cd - && bash clear.sh && bash serve.sh

# 4. evaluate
cd ../ToMBench         && bash run.sh
cd ../LLM-Coordination && bash run.sh         # once per GAME
cd ../MAgIC            && bash run.sh
```

Run every benchmark against both the trained checkpoint and the untrained base model — the reported
result is the transfer gap between them, not either number alone.

---

## Credits

- **ROLL** — https://github.com/alibaba/ROLL
- **ToMBench** — https://github.com/zhchen18/ToMBench
- **LLM-Coordination** — https://github.com/eric-ai-lab/llm_coordination
- **MAgIC** — https://github.com/cathyxl/MAgIC
- **vLLM** — https://github.com/vllm-project/vllm
- **Social IQa** — https://huggingface.co/datasets/allenai/social_i_qa

Each subdirectory keeps its upstream license where one was provided.

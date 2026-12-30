# CoPAVE baseline experiments

The [historical comparison](../results/README.md) evaluates six methods on 40 matched LIBERO-PRO episodes. Each uses the same initial π0.5 v44 weights, already fine-tuned on LIBERO. The frozen policy provides the reference for paired VLS and fixed slow-loop evaluation.

## Evaluation protocol

The [development protocol](configs/development_protocol.json) describes the 40 task and perturbation combinations in the parent study. The [task selection](configs/task_selection.json) fixes their evaluation order and restricts the comparison to ten environment changes and ten position swaps. Each contributes two development states. The [training plan](configs/training_plan.json) supplies the original online-pool state and seeds for each parent task. Training and evaluation use disjoint states.

The release omits sealed evaluation and verifier splits. It checks the reduced file's own digest and retains the original manifest hash as the seed input. The [protocol tests](../tests/test_development_protocol.py) compare the ordered development contexts with a digest computed from the original 40 episodes. The [paired reference checks](reference.py) also verify checkpoint and tokenizer files, native outcomes, episode order and split before evaluation.

## Configurations

| Configuration | Purpose |
| --- | --- |
| [v44](configs/v44.json) | Frozen policy with no steering. A complete evaluation supplies the reference for both paired baselines. |
| [VLS](configs/vls.json) | Frozen weights, 40 particles, 10 flow steps, guidance 80, diversity 10 and a 10-step execution chunk. |
| [CLARE](configs/clare.json) | Expandable adapters trained on corrected demonstrations. |
| [MLR-IFA](configs/mlr_ifa.json) | Replay with a 1 GiB budget and a 50% replay fraction. |
| [RL²-VLA](configs/rl2_vla.json) | Offline training with the recorded reference recipe, including a ten-member Q ensemble and 500,000 QAM steps. |
| [Fixed slow loop](configs/slow_loop_expansion.json) | Update after each task, merge with α = 0.8, and evaluate every task seen so far. |
| [Continual VLA RL](configs/continual_vla_rl.json) | Separate experimental configuration. The six archived rows do not include this method. |

**VLS versions differ.** The archived VLS comparison used external stage recognition and GPT-5.1 reward generation. The [included evaluator](vls.py) holds stage 1 fixed with the online planner disabled. Set `COPAVE_REWARD_MODEL` for online generation or specify `reward_model` in a private copy of the [VLS settings](configs/vls.json). It records `copave_fixed_stage_1` in the output. Report this variant separately from the archived 13/40. Cached guidance must match the episode context. Review generated reward code and the [runtime requirements](../docs/runtime.md) before running.

## Entry points and inputs

Run the Python modules from the repository root. Planning reads configuration and manifests without loading a policy. GPU execution requires a compatible simulator, the modified LeRobot installation, the v44 checkpoint and the matching tokenizer. Set `CUDA_VISIBLE_DEVICES` to one physical GPU and configure the EGL index independently.

- **Reference.** `python -m baseline plan --config baseline/configs/v44.json` reports the selected tasks and missing assets. `python -m baseline evaluate --config baseline/configs/v44.json --run-name v44` writes the full reference under `workspace/baseline_runs/v44/`. Keep both `summary.json` and `episodes.jsonl`.
- **Steering.** `python -m baseline.vls plan` checks the selected contexts and any available reference. `python -m baseline.vls evaluate --run-name v44_vls` runs the paired fixed-stage variant. The VLM client requires credentials. Guidance requests can transmit scene images and incur charges.
- **Demonstrations.** [Preparation](prepare_demonstrations.py) converts accepted LIBERO recordings and LeRobot exports to the v44 input contract. It preserves action alignment, uses end-effector state and both gripper fingers, and corrects both camera images. Its output is `workspace/baseline_runs/prepared_sources/all_tasks.json`. The original recordings, exports and replay data must be supplied separately.
- **Other learners.** The [baseline CLI](cli.py) accepts `--config` and a unique `--run-name`. CLARE and MLR-IFA training require `--task-data` pointing at the prepared manifest. RL²-VLA trains from `--rollouts` created by the separate collection command. Pass a trained stage through `evaluate --artifact` to evaluate it. Omitting the artifact evaluates frozen v44.
- **Fixed slow loop.** `python -m baseline.slow_loop_expansion prepare --config baseline/configs/slow_loop_expansion.json` verifies the reference, the 20 demonstration sources and training parameters. The `run` command launches training, merging and evaluation. It requires Accelerate and a LeRobot trainer with source-aware sampling and checkpoint support.

Each slow-loop stage trains for 1,000 optimizer steps at effective batch size 32. The first stage samples new demonstrations and replay equally. Later stages mix 50% new demonstrations, 25% earlier demonstrations and 25% replay. Evaluation never decides whether to advance. Stage 0 in the matrix is the original v44 reference. The following 20 stages contain 420 evaluation episodes in total. The [matrix](../results/slow_loop_matrix.csv) leaves unseen tasks blank. Only the final stage contributes to the six-row comparison.

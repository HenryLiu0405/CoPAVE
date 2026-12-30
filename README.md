# CoPAVE

**Agentic Self-Improvement through Policy–Verifier Co-Evolution**

When a robot struggles with a task, should it try a different trajectory with the same policy or learn a new behavior? CoPAVE studies this decision in simulated manipulation. A vision–language–action policy generates candidate motions. A learned verifier estimates whether another attempt is worth the remaining budget. As the policy changes, the verifier can learn from what the updated policy actually achieves.

[![CoPAVE architecture. The fast loop steers the policy and assesses recovery. The slow loop reuses or learns a policy update. Both feed versioned experience back to the verifier.](assets/copave_architecture.png)](assets/copave_architecture.png)

## How the two loops interact

1. **Act.** Vision–Language Steering (VLS) guides sampling from the current π0.5 policy. The controller executes the first candidate that passes safety checks and retains every sampled trajectory.
2. **Assess.** At a recovery decision, the verifier combines frozen image and instruction features, the full candidate set, executed actions and the remaining retry budget. Its two outputs represent **RE-STEER** and **EXPANSION**.
3. **Finish the rollout.** LIBERO-PRO success stops execution immediately. An early expansion proposal is recorded while the original rollout continues. Only a completed unsuccessful rollout can enter the slow loop.
4. **Adapt.** A planner reviews past experience and proposes a stored parameter update or selects demonstrations for fine-tuning. The system checks the resulting policy on the triggering task and prior tasks. Later outcomes can revise verifier labels for future decisions.

The planner works on evidence, data selection and learning schedules. The formal configuration keeps it out of online trajectory ranking.

## LIBERO-PRO development baselines

Each method was evaluated on the same 40 episodes across 20 tasks, with two initial states per task. All methods start from π0.5 v44, a checkpoint already fine-tuned on LIBERO.

| Method | Environment | Position | Overall | Success rate |
| --- | ---: | ---: | ---: | ---: |
| π0.5 v44 | 12/20 | 3/20 | 15/40 | 37.5% |
| π0.5 v44 + VLS | 9/20 | 4/20 | 13/40 | 32.5% |
| CLARE | 11/20 | 2/20 | 13/40 | 32.5% |
| MLR-IFA | 11/20 | 8/20 | 19/40 | 47.5% |
| RL²-VLA | 10/20 | 4/20 | 14/40 | 35.0% |
| Fixed slow loop (α = 0.8) | 11/20 | 7/20 | 18/40 | 45.0% |

The fixed slow loop updated the policy on every task without learned routing. **The archive has no paired episode records for full CoPAVE.** These are development results only.

[Baseline code and configurations](baseline/README.md) · [Evaluation protocol](results/README.md) · [Per-task counts](results/per_task.csv) · [20-stage retention matrix](results/slow_loop_matrix.csv)

## Reading the code

| Question | Implementation |
| --- | --- |
| How does steering change trajectory sampling? | [π0.5 steering](core/pi05_steer.py) · [Feynman–Kac resampling](core/fkd_class.py) |
| What can the verifier observe? | [Frozen scene encoder](mode_gate/scene_encoder.py) · [Verifier](mode_gate/verifier.py) |
| When can the system change the policy? | [Rollout controller](mode_gate/state_machine.py) · [Formal settings](configs/candidate_experiment.json) |
| How are past decisions reviewed? | [Experience records](mode_gate/experiences.py) · [Verifier feedback](mode_gate/verifier_feedback.py) |
| How are policy updates selected and tested? | [Slow loop](mode_gate/slow_loop.py) · [Policy updates](mode_gate/candidates.py) · [Promotion checks](mode_gate/promotion.py) |

## Working with the archive

The [development protocol](baseline/configs/development_protocol.json) and [task selection](baseline/configs/task_selection.json) retain the original 40 paired development contexts. The included VLS evaluator holds the first stage fixed. The historical VLS row used external stage recognition.

The [runtime notes](docs/runtime.md) describe the steering parameters, external dependencies and data needed to run the experiments. This snapshot includes the implementation, selected offline tests and aggregated results. It excludes checkpoints, demonstrations, private planner settings and original run logs.

The [test dependencies](requirements-test.txt) cover CPU checks only. From the repository root, run `python -m pytest -q tests` in a test environment. The tests run offline on CPU without launching a simulator or loading the v44 checkpoint.

## Credits

CoPAVE grew out of work by Hengyi Liu and Zhuo Li on a codebase derived from [Vision–Language Steering](https://github.com/Vision-Language-Steering/code). See the [source acknowledgments](NOTICE.md) and [inherited license](LICENSE).

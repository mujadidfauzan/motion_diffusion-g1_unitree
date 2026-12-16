# HUMODIFF

### Class-Conditioned Diffusion Models for Humanoid Robot Motion Generation

![Status](https://img.shields.io/badge/Status-Active%20Research-blue) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo-222222) ![Robot](https://img.shields.io/badge/Robot-Unitree%20G1-orange)

**Motion Diffusion · Humanoid Robotics · Generative Modeling · Motion Control**

## Overview

HUMODIFF is an ongoing research project investigating diffusion-based full-body motion generation for humanoid robots. The project uses human motion retargeted to the Unitree G1 humanoid to learn distributions of robot-compatible reference trajectories, initially conditioned on three motion classes: **walking, jumping, and running**.

Given Gaussian noise and a desired motion class, a learned denoiser progressively generates a sequence of floating-base poses and articulated joint configurations. Generated trajectories are decoded and visualized in MuJoCo, with physical motion tracking planned as a separate research stage.

Rather than proposing a single architecture, HUMODIFF establishes a controlled experimental framework for comparing flattened MLP, temporal U-Net, and Transformer-based diffusion models under a shared data representation, training protocol, and evaluation methodology.

> **Research status:** Data processing, diffusion scheduler, conditional MLP implementation, and local training verification are complete. Full baseline GPU training and generated-motion evaluation are pending. No physical execution or sim-to-real performance is claimed.

## Research Objectives

- Develop a reproducible class-conditioned diffusion pipeline for full-body humanoid motion generation.
- Investigate how temporal modeling architectures affect motion fidelity, diversity, and temporal coherence.
- Evaluate the effectiveness of motion conditioning across walking, jumping, and running.
- Examine the gap between kinematically plausible generated trajectories and physically executable humanoid motion.
- Establish a foundation for future history-conditioned generation and physics-based motion tracking.

## Research Questions

| ID  | Research question                                                                                                | Proposed evaluation                                                            |
| --- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| RQ1 | Can a class-conditioned DDPM generate recognizable and diverse humanoid motion trajectories from Gaussian noise? | Class consistency, motion statistics, diversity, visual inspection             |
| RQ2 | How do MLP, temporal U-Net, and Transformer denoisers compare under a shared experimental protocol?              | Per-class fidelity, smoothness, diversity, parameter count, computational cost |
| RQ3 | How do motion representation, conditioning, and sampling choices affect generated motion quality?                | Controlled ablations, class consistency, validity, sampling latency            |
| RQ4 | How well do generated kinematic references translate into physically executable humanoid motions?                | Future physics-based tracking, tracking error, stability, contact consistency  |

RQ1–RQ3 concern motion generation. RQ4 is a planned extension requiring a physical tracking controller; it is not answered by kinematic playback alone.

## Methodology

```mermaid
flowchart TD
    A[LAFAN1 retargeted G1 motion] --> B[Semantic annotation and verification]
    B --> C[Subject-based split and motion windowing]
    C --> D[Local root representation and train-only normalization]
    D --> E[Forward diffusion]
    E --> F[Class-conditioned denoiser]
    T[Diffusion timestep] --> F
    K[Motion class] --> F
    F --> L[Epsilon prediction loss]
    L --> M[Trained diffusion model]
    N[Gaussian noise and selected class] --> O[Iterative reverse diffusion]
    M --> O
    O --> P[Decode and validity checks]
    P --> Q[MuJoCo kinematic playback]
    P -. Future work .-> R[Physics-based motion tracking]
```

### Motion Representation

Each frame is represented by 36 features:

| Component                                    | Dimensions |
| -------------------------------------------- | ---------: |
| Floating-base position                       |          3 |
| Floating-base orientation (quaternion, XYZW) |          4 |
| Articulated joint angles                     |         29 |
| **Total**                                    |     **36** |

The baseline uses `local_pose_36`: horizontal root translation and orientation are expressed relative to the initial position and heading of each window, while root height and joint angles are retained. Quaternion continuity is handled during preprocessing, and feature normalization statistics are fitted exclusively on training windows.

At 30 FPS, a 60-frame window represents a two-second motion segment. A stride of 15 frames produces 75% overlap within each annotated segment.

### Diffusion Formulation

The forward process follows the standard DDPM formulation:

$$
x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon, \qquad \epsilon \sim \mathcal{N}(0,I)
$$

The denoiser predicts the injected noise given the noisy trajectory, diffusion timestep, and motion class:

$$
\hat{\epsilon}=\epsilon_\theta(x_t,t,c)
$$

The training objective is:

$$
\mathcal{L}(\theta)=\mathbb{E}_{x_0,t,c,\epsilon}\left[\|\epsilon-\epsilon_\theta(x_t,t,c)\|_2^2\right]
$$

During generation, the planned DDPM sampler starts from Gaussian noise and iteratively reconstructs a class-conditioned motion trajectory. The floating-base trajectory is a reference, not a directly actuated robot command.

### Baseline Architecture

```text
Noisy motion (B, 60, 36) --> Flatten (B, 2160) --+
Timestep (B,) --> Sinusoidal embedding (B, 128) --+--> Concatenate (B, 2352)
Class ID (B,) --> Learnable embedding (B, 64) ---+           |
                                                           v
                                            Linear 2352 -> 512 + SiLU
                                            Linear  512 -> 512 + SiLU
                                            Linear  512 -> 512 + SiLU
                                            Linear  512 -> 2160
                                                           |
                                                           v
                                            Predicted noise (B, 60, 36)
```

| Model           | Temporal modeling                  | Status                                 |
| --------------- | ---------------------------------- | -------------------------------------- |
| Conditional MLP | Flattened fixed-horizon trajectory | Implemented; local verification passed |
| Temporal U-Net  | Multiscale temporal convolution    | Planned                                |
| Transformer     | Attention-based temporal modeling  | Planned                                |

The MLP contains **2,838,320 trainable parameters**, including the learnable class embedding. The sinusoidal timestep embedding is non-trainable.

## Dataset

HUMODIFF uses the [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), specifically its Unitree G1 configuration. A manually annotated pilot subset isolates semantically consistent walking, jumping, and running segments.

### Pilot dataset v0.1

| Motion class | Class ID | Annotated segments |     Frames | Train windows | Validation windows |
| ------------ | -------: | -----------------: | ---------: | ------------: | -----------------: |
| Walk         |        0 |                 25 |      5,996 |           256 |                 58 |
| Jump         |        1 |                 14 |      1,898 |            60 |                 18 |
| Run          |        2 |                  7 |      6,538 |           144 |                268 |
| **Total**    |          |             **46** | **14,432** |       **460** |            **344** |

- Source files: 8 annotated CSV sequences
- Annotated motion duration: approximately 481 seconds
- Training subjects: 1, 3, and 5; validation subject: 2
- Split performed before windowing to avoid overlapping-window leakage across splits
- Class-balanced training sampling with replacement; sequential validation

**Dataset limitations:** The pilot is small, overlapping windows are correlated, and motion takes are shared across subjects. The subject-held-out validation split is not an independent unseen-take test set. Validation is also class-imbalanced. These limitations constrain generalization claims and motivate a larger future benchmark.

## Experimental Protocol

| Configuration                | MLP baseline                                 |
| ---------------------------- | -------------------------------------------- |
| Motion horizon / stride      | 60 / 15 frames                               |
| Diffusion timesteps          | 1,000                                        |
| Beta schedule                | Linear, 0.0001 to 0.02                       |
| Prediction target            | Gaussian noise (epsilon)                     |
| Reverse variance             | Fixed posterior variance                     |
| Optimizer                    | AdamW                                        |
| Learning rate / weight decay | 1e-4 / 1e-4                                  |
| Batch size                   | 64                                           |
| Gradient clipping            | Global norm 1.0                              |
| Planned training epochs      | 500                                          |
| Planned optimizer updates    | 4,000                                        |
| Precision                    | FP32                                         |
| Training / validation seed   | 42 / 1234                                    |
| Checkpoint selection         | Minimum macro-average validation epsilon MSE |

Validation uses a reproducible noise and timestep sequence. Both overall and per-class MSE are recorded, with macro-average MSE used for checkpoint selection to reduce the influence of the majority validation class.

## Preliminary Engineering Results

The following results are **local implementation sanity checks**, not motion-generation benchmark results.

| Verification                       | Observed result                                        |
| ---------------------------------- | ------------------------------------------------------ |
| Conditional MLP integration        | PASS on CPU                                            |
| CPU training smoke test            | 16 optimizer updates over 2 epochs                     |
| Checkpoint reload                  | Verified                                               |
| Fixed-noise memorization           | Final MSE: 6.989e-5; reduction: 99.993%                |
| Random-noise tiny-subset denoising | Fixed-bank MSE: 1.005533 to 0.985103 (2.03% reduction) |
| Full baseline GPU training         | Pending                                                |

Both overfit experiments use 12 training windows. Fixed-noise memorization verifies the optimization pathway, while the modest random-noise improvement provides preliminary evidence of denoising learning on the same subset. Neither experiment establishes generalization or generated-motion quality.

## Planned Evaluation

| Dimension                     | Candidate metrics                                                            |
| ----------------------------- | ---------------------------------------------------------------------------- |
| Denoising                     | Overall and per-class epsilon MSE, macro MSE                                 |
| Motion fidelity               | Root speed, displacement, height, joint-motion statistics, class consistency |
| Temporal coherence            | Joint velocity, acceleration, trajectory smoothness                          |
| Diversity                     | Pairwise trajectory distances and motion-statistic coverage                  |
| Kinematic validity            | Quaternion validity, joint-limit violations, nonfinite values                |
| Efficiency                    | Parameter count, training cost, sampling latency                             |
| Physical feasibility (future) | Tracking error, falls, contact consistency, stability                        |

Final metric definitions and comparison protocols will be established before architecture benchmarking. Independent generated samples should not be treated as paired ground-truth reconstructions.

## Getting Started

### Environment

The development environment uses Python 3.10, PyTorch, NumPy, SciPy, MuJoCo, PyYAML, TensorBoard, and pytest. CPU development and CUDA training use separate environments.

From the repository root, after setting up the project environment:

```bash
source activate_env.sh
python scripts/check_environment.py
python -m pytest -q
```

### Dataset preparation

```bash
python scripts/download_dataset.py
python scripts/prepare_dataset.py
python scripts/verify_processed_dataset.py
```

Preprocessing requires the pilot annotation manifest and associated dataset configuration. See the dataset preparation artifacts for the exact data version and split. Dataset downloads remain subject to the upstream license.

### Local training verification

```bash
python scripts/inspect_model.py
python scripts/train_mlp.py --device cpu --epochs 2 --run-id cpu_smoke --smoke
python scripts/overfit_mlp.py --run-id tiny_subset_seed42
```

Use new run IDs if these experiment directories already exist.

### GPU baseline training

Follow the [remote GPU training guide](docs/remote_gpu_training.md) to install a compatible CUDA-enabled PyTorch build and transfer the verified dataset.

```bash
python scripts/check_training_environment.py --device cuda
python scripts/train_mlp.py --device cuda --epochs 2 --run-id gpu_smoke --smoke
python scripts/train_mlp.py --device cuda --epochs 500 --run-id mlp_baseline_seed42
```

### Monitoring

```bash
tensorboard --logdir results/training/mlp_ddpm/v0.1
```

Each training run records resolved configuration, environment metadata, metrics, dataset fingerprints, TensorBoard logs, and best, last, and periodic checkpoints.

## Repository Structure

```text
HUMODIFF/
├── configs/                  # Dataset, representation, diffusion, model, training
├── humodiff/
│   ├── data/                 # Loading, annotation, preprocessing, DataLoader
│   ├── diffusion/            # DDPM scheduler and verification
│   ├── models/               # Conditional denoiser and embeddings
│   ├── simulation/           # MuJoCo robot mapping and motion playback
│   └── training/             # Trainer, metrics, checkpoints, reproducibility
├── scripts/                  # Data preparation, inspection, training, verification
├── tests/                    # Unit and integration tests
├── docs/                     # Remote training and transfer documentation
├── data/                     # Local dataset and annotation artifacts
└── results/                  # Research roadmap and experiment reports
```

## Research Roadmap

- [x] Phase 1 — Dataset, simulation, and semantic cleaning
- [x] Phase 2 — Class-labelled motion data processing
- [x] Phase 3 — Diffusion mathematics and scheduler
- [ ] Phase 4 — Class-conditioned MLP DDPM (local verification complete; GPU training and evaluation pending)
- [ ] Phase 5 — Temporal U-Net, classifier-free guidance, and DDIM
- [ ] Phase 6 — Transformer-based denoising
- [ ] Phase 7 — Comparative evaluation and research report
- [ ] Phase 8 — Advanced conditioning and physics-based motion execution

See the [detailed research plan](results/PLAN.md) and [MLP training verification report](results/training/mlp_ddpm/v0.1/README.md).

## Scope and Limitations

HUMODIFF currently targets offline, fixed-horizon kinematic reference generation. It does not yet provide continuous motion synthesis, real-time control, guaranteed dynamic feasibility, or hardware deployment. MuJoCo pose playback is distinct from physics-based tracking: a floating-base pose cannot be commanded directly through the robot's joint actuators. Future work will investigate history conditioning and tracking controllers to bridge this gap.

## References and Acknowledgements

This project builds on established diffusion and motion-generation research and open-source robotics resources:

- Ho, Jain, and Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), NeurIPS 2020.
- Tevet et al. [Human Motion Diffusion Model](https://arxiv.org/abs/2209.14916), ICLR 2023.
- [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset).
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- [Humanoids Motion Generation](https://github.com/hanqing-shi/Humanoids-Motion-Generation), an inspiration for motion-data preparation.

## License

Repository licensing is to be finalized by the project author. Third-party datasets, robot assets, and dependencies remain subject to their respective licenses. No redistribution rights are implied by this README.

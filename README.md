# RainFlow

<p align="center">
  <a href="https://arxiv.org/abs/2611.09663"><img src="https://img.shields.io/badge/arXiv-2611.09663-b31b1b.svg" alt="arXiv"></a>
</p>

Quantitative precipitation estimation from satellite infrared observations with
conditional flow matching.

<p align="center">
  <img src="assets/graphical_abstract.png" alt="RainFlow graphical abstract" width="100%">
</p>

## Idea

The model doesn't predict rain rate directly. Instead it learns a velocity field
that transports a random Gaussian sample `x0` to a real rain field `x1` along a
straight path, over a continuous time `t ∈ [0, 1]`. Training regresses that
velocity in closed form — no simulation, no multi-step denoising needed to get a
training signal.

At inference, the learned velocity is integrated with an ODE solver from `t=0`
(noise) to `t=1` (rain), optionally steered by classifier-free guidance.
Because the model is generative rather than a point estimator,
sampling the same input multiple times gives an ensemble that expresses the
retrieval's uncertainty, instead of one deterministic answer.

- **Residual mode:** instead of generating the rain field, the model generates a
  normalised correction to a deterministic estimate `x_det`, which is also given to it
  as a conditioning channel.
- **Time sampling:** training timesteps are drawn as `t = u^k` with `u ~ U[0, 1]`
  (`k = 3` in the shipped configs), which puts more training weight near `t = 0`, pure noise.

- `cfm/` — the flow-matching math (probability path, target velocity, loss).
- `models/` — the UNet that predicts velocity from `(t, noisy field, IR condition)`.
- `utils/` — data loading, normalization, ODE samplers, training/checkpoint plumbing.

## Data

Each training sample is a single `.npy` file holding a dict:

- `rain_rate` — the target field, `[H, W]`.
- one entry per conditioning channel (e.g. an IR/WV satellite band), also `[H, W]`.
- `rain_rate_det` — the deterministic estimate `x_det`, `[H, W]`, read only in residual
  mode. Both modes use the same files.

A CSV manifest per split lists the absolute path to every sample for that split. The
training config's `channels` field picks which dict keys are used as conditioning, and
in what order. Placeholder manifests showing the format are in
[splits/placeholders/](splits/placeholders/): copy them to
`splits/{train,val,test}_residual_split.csv` and point them at your data. Every
config, direct and residual, reads these.

Before training, both streams are transformed into model space using per-channel
statistics from [normalisation_data/](normalisation_data/).

## Running it

```bash
python train.py --config configs/FM_version_6.yaml
python inference.py --config configs/infer.yaml
```

For residual mode, use `configs/FM_residual_version_6.yaml` and
`configs/infer_residual.yaml`.

All settings — architecture, optimization, solver, guidance — live in the two YAML
configs, so a run is fully reproducible from its config file alone. Inference reads
most of its setup (channels, transforms, architecture) straight from the training
checkpoint, so its own config only needs to specify what changes at inference time:
which checkpoint, which ODE solver, how many ensemble members.

Each training run writes checkpoints, preview figures, and a loss log under
`results/<exp_name>/`; each inference run writes predictions and previews under
`results/<exp_name>/inference/`.

## Environment

Python >= 3.10. Core dependencies:

- `torch` — model, training loop, checkpointing
- `torchdiffeq` — adaptive (`dopri5`) ODE solver used at inference
- `numpy`, `pandas` — data loading and normalization stats
- `pyyaml` — config files
- `matplotlib` — training/inference preview figures
- `tqdm` — progress bars

## Citation

If you use this code, please cite:

```bibtex
@misc{meignin2026rainflow,
  title         = {RainFlow: Flow Matching for Infrared-Only Quantitative Precipitation Estimation},
  author        = {Meignin, Matthieu and Mallet, C{\'e}cile and Viltard, Nicolas},
  year          = {2026},
  eprint        = {2611.09663},
  archivePrefix = {arXiv},
  primaryClass  = {physics.ao-ph},
  doi           = {10.48550/arXiv.2611.09663},
  url           = {https://arxiv.org/abs/2611.09663}
}
```

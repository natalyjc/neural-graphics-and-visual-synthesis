# Tiny Plenoxels

This project implements calibrated camera rays,
axis-aligned cube intersections, bounded sampling, an explicit density/RGB
spherical-harmonic voxel grid, differentiable volume rendering, and an RMSProp
training/evaluation loop.

Camera rays use the standard NeRF/OpenGL camera convention (+x right, +y up,
and -z forward), matching the Tiny-NeRF poses.

AI Assistance disclosure: GitHub copilot was used to generate the implementation. ChatGPT was used to ask questions and understand what was going on behind the hood. 

## Step-by-step

Run these commands from the repository root.

1. Install the project and its test dependency:

   ```bash
   python -m pip install -e ".[dev]"
   ```

2. Run the tests for camera rays, hit/miss/grazing intersections, sampling, and voxel queries:

   ```bash
   python -m pytest -q
   ```

3. Validate the single editable configuration:

   ```bash
   python -m plenoxels_tiny.cli validate
   ```

4. Check the configured grid's parameter shapes, positive density decoder, and out-of-bounds behavior:

   ```bash
   python -m plenoxels_tiny.cli check-grid
   ```

5. To use Tiny-NeRF (optional), download the NPZ configured by `configs/default.yaml`:

   ```bash
   python scripts/download_tiny_nerf.py
   ```

6. Inspect downsampled camera rays against the reconstruction cube before using data:

   ```bash
   python -m plenoxels_tiny.cli inspect-data
   ```

   The inspection uses the first `dataset.max_views` views and reserves the next
   complete view(s) as holdout. It prints per-training-view minimum and mean
   intersection coverage. If coverage is zero for a view, adjust
   `scene.bounds_min` and `scene.bounds_max` in `configs/default.yaml` together
   with the scene coordinate system before continuing.

7. Train the voxel grid, evaluate on the reserved complete view, and save
   reconstruction artifacts:

   ```bash
   python -m plenoxels_tiny.cli train
   ```

   The command writes `metrics.jsonl`, `model.pt`, the effective `config.yaml`,
   and `heldout_target.png`, `heldout_prediction.png`, and
   `heldout_absolute_error.png` into `training.output_dir`.

8. Run Ablation 1: nearest vs. trilinear
:

   ```bash
   python -m plenoxels_tiny.cli --config configs/ablation_interpolation_nearest.yaml train
   python -m plenoxels_tiny.cli --config configs/ablation_interpolation_trilinear.yaml train
   ```
9. Run Ablation 2: RMSProp vs. SGD paper derived comparison:

   ```bash
      python -m plenoxels_tiny.cli --config configs/ablation_optimizer_rmsprop.yaml train
      python -m plenoxels_tiny.cli --config configs/ablation_optimizer_sgd.yaml train
      ```
10. Run Coarse-to-find upsampling variation experiment


      ```bash
      python -m plenoxels_tiny.cli --config configs/variation_coarse_to_fine_fixed.yaml train
      python -m plenoxels_tiny.cli --config configs/variation_coarse_to_fine.yaml train
      python -m plenoxels_tiny.cli pilot-optimizer-sweep
      ```
11. Generate convergence curves for each run and CSV summary


      ```bash
      python -m pip install -e ".[plots]"
      python scripts/summarize_runs.py
      ```

## Parameters

Edit `configs/default.yaml` to change the dataset path/URL, number of training
and holdout views, image downsampling, scene cube, samples per ray, grid
resolution, SH degree, initial raw density, or training settings. The grid stores raw density as
`[1, 1, D, H, W]` and RGB SH coefficients as `[1, 3B, D, H, W]`, where
`B = (L + 1)^2`. Density is decoded with softplus. Query points are world-space
`(x, y, z)`, normalized to `[-1, 1]` using the configured cube. 5-D
`grid_sample` receives `(x, y, z)` coordinates corresponding to input axes
`(W, H, D)`; trilinear interpolation uses `mode="bilinear"` and
`align_corners=True`. Out-of-bounds samples use zero padding and decoded density
is explicitly zero outside the cube.

Spherical harmonics use real orthonormal basis functions ordered by degree and
then `m=-l,...,+l`, with the explicit xyz formulas in `plenoxels_tiny/sh.py`.
View directions are normalized ray directions from camera toward the scene.
The RGB coefficient combination is decoded with sigmoid. Degrees 0, 1, and 2
are supported.

Volume rendering uses `alpha = -expm1(-sigma * delta)` and exclusive
transmittance from a cumulative sum of log survival probabilities. The
background is explicitly set by `training.background` (white by default).
Returned sample weights are normalized only if floating-point rounding would
make their sum exceed one.

Training samples random minibatches only from rays that intersect the cube and
uses the A1 sampler, configurable nearest or trilinear grid queries, A3 color
evaluation, and A4 compositor together. RMSProp is the default optimizer; SGD
is also available. The reconstruction term is
pixel RGB mean-squared error. TV is full-grid L1 on adjacent differences of
**raw density** and **raw SH coefficients**, with separate weights
`training.tv_density_weight` and `training.tv_sh_weight`. Each TV term averages
absolute neighboring differences over all voxels and channels for each spatial
axis, then sums the three axis means. Thus its scale is channel-normalized but
depends on the per-voxel change at the chosen resolution; it is not divided by
world-space voxel spacing. Density TV affects geometry more directly, while SH
TV smooths appearance and view-dependent variation. Excessive weights can
remove detail.

Run the matched studies with `configs/ablation_interpolation_{nearest,
trilinear}.yaml`, `configs/ablation_optimizer_{rmsprop,sgd}.yaml`, and
`configs/variation_coarse_to_fine{,_fixed}.yaml`. The first pair differs only
in interpolation; the optimizer pair declares the shared pilot learning-rate
range in `study.pilot_learning_rates`; the variation pair compares fixed
32^3 training with a 16^3 warm-up, followed by trilinear upsampling of **raw
density and raw SH coefficients** at step 250. At that transition optimizer
state is reset and learning rate is halved. The hypothesis and success
threshold are recorded in both variation configs. Each run writes held-out
PSNR and elapsed time to `metrics.jsonl` at `training.eval_every` intervals,
plus final target, prediction, absolute-error images, and a model checkpoint.

Run the 100-step optimizer learning-rate pilot for both RMSProp and SGD (three
learning rates each) with:

```bash
python -m plenoxels_tiny.cli pilot-optimizer-sweep
```

The six runs use `0.001`, `0.01`, and `0.05` and write to
`outputs/pilot_{rmsprop,sgd}_lr_{learning_rate}`.

Regenerate the per-run convergence plots and a one-row-per-run CSV summary
from the saved output directories:

```bash
python -m pip install -e ".[plots]"
python scripts/summarize_runs.py
```

The script saves `convergence.png` beside each run's metrics and writes
`outputs/run_summary.csv`. Each plot shows training loss and held-out PSNR
versus training step; the CSV includes the run configuration, seed, final
held-out PSNR, logged runtime, and approximate model memory. To use a different
output root, pass `--output-dir PATH`.

Nearest-neighbor interpolation still propagates gradients to selected voxel
values, so density and SH values can optimize even though almost-everywhere
coordinate derivatives are zero. Trilinear interpolation blends neighboring
values continuously and permits coordinates between voxel centers to affect
the field, providing effective sub-voxel resolution. The nearest field instead
has piecewise-constant cells and discontinuities at cell boundaries. Held-out
PSNR and images should be considered alongside runtime and the generated
convergence curves; reduced image, grid, and step scales may not preserve
paper-scale trends.

Held-out PSNR is computed over complete held-out views. The active-voxel
fraction counts voxels whose decoded density exceeds
`training.active_sigma_threshold`. Approximate model memory counts parameters,
gradients, and optimizer state (when applicable); it excludes activations and
other runtime allocations. PSNR uses a minimum MSE of `1e-12` to keep perfect
or near-perfect reconstructions finite in the log.

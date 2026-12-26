# hotCores

***ATTENTION!*** Pun intended. I have a summarized writeup here: [https://atharvapk.com/readings/lab-notebook/attention-in-2-5d]([url](https://atharvapk.com/readings/lab-notebook/attention-in-2-5d)). It's shorter than this, and written freely by hand. The stuff here gets into the nitty gritty, but kind of detracts from my "learning experience." I'm sure that's what you'd rather read about!!

HotCores is a 2.5D multi-core thermal surrogate written in pure JAX and Optax, paired with a cell-centered finite-volume solver in SciPy. Instead of rasterizing a plate onto a fixed pixel grid for a CNN, the model takes an unordered set of physical objects (heat-generating cores and an insulating cap), couples them with self-attention, and evaluates the continuous temperature field $T(x, y)$ at arbitrary query coordinates with cross-attention.

---

## The Physical System

The setup is a thin square conducting plate $[0, 1]^2$ of thickness $t$ with a variable number of circular heat-generating cores embedded in a background matrix ($k_{\text{matrix}} = 1.0$). Each core has its own center $(x, y)$, radius $r$, power density $q$, and thermal conductivity $k_{\text{core}}$.

To keep the problem 2D computationally while still carrying 3D heat-transfer behavior, the plate loses heat out its top surface ($+z$) through convective fins ($m^2 = 12.0$) to ambient air at $T_\infty = 25^\circ\text{C}$, except under a movable rectangular insulating cap where $m^2 = 0$ and heat gets trapped. The perimeter uses a fixed chassis-style mix of boundary conditions: isothermal cold rails ($T = 25^\circ\text{C}$) along the left and right edges ($x = 0, 1$), and insulated housing walls ($\partial T / \partial y = 0$) along the top and bottom ($y = 0, 1$).

![System Schematic](figures/diagrams/system_sketch.png)

Applying energy conservation to a 3D differential control volume $\Delta x \times \Delta y \times t$ collapses the plate to a single steady-state PDE:

$$-\nabla_{2D} \cdot \bigl(k(x, y)\,\nabla_{2D} T\bigr) + m^2(x, y)\,\bigl(T - T_\infty\bigr) = q(x, y)$$

In `src/hotcores/physics/solver.py`, I discretized this on a $64 \times 64$ cell-centered finite-volume grid. Because conductivity jumps across core-to-matrix interfaces, each interior face uses the harmonic mean $G_e = \frac{2 k_P k_E}{k_P + k_E}$ (two half-cell thermal resistors in series), which automatically shuts conduction to zero if either side is an insulator. Left and right cold rails sit half a cell away ($\Delta/2$), giving boundary conductance $2k_P$, while top and bottom walls contribute zero flux. SciPy's sparse direct solver (`spsolve`) solves a scene in ~6 ms. The solver is checked in `tests/test_solver.py` against exact global energy conservation ($< 10^{-10}$ relative error), an analytical 1D fin solution with uniform generation ($< 5 \times 10^{-4}$ max error), spatial symmetry, and insulating-cap monotonicity.

![Dataset Gallery](figures/dataset/dataset_gallery.png)

The dataset splits into 3,000 training scenes (2–5 cores), 200 in-distribution validation scenes (2–5 cores), and 200 out-of-distribution (OOD) test scenes with 6–7 cores—core counts the model never sees during training.

---

## Architecture: Self- and Cross-Attention in Pure JAX

Everything on the ML side (`encoding.py`, `attention.py`, `perceiver.py`, `trainer.py`) is written in functional JAX (`jax.numpy`, `jit`, `vmap`, `value_and_grad`) and Optax, with no higher-level neural network framework hiding the matrix math.

![Architecture Diagram](figures/diagrams/architecture.jpg)

1. **Object Tokenization (`M_max = 8`, `d_feat = 9`):** Each hot core and insulating cap is packed into a shared 9-feature row `[x, y, half_w, half_h, power_norm, k_norm, cap_strength, is_core, is_cap]`. Because `jax.jit` compiles for static shapes, scenes with fewer than 8 objects are zero-padded and paired with a boolean mask that sets empty slots to `-1e9` before `softmax`, giving them zero weight.
2. **Fourier Positional Encoding:** Raw $(x, y)$ coordinates fed into a standard MLP blur sharp hotspot boundaries due to spectral bias. Mapping coordinates to `[x, y, sin(2*pi*coords@B), cos(2*pi*coords@B)]` gives both tokens and query points multi-frequency spatial harmonics so small displacements near a core edge produce distinct representations.
3. **Self-Attention Encoder (2 layers, 4 heads, `d_model = 64`, `d_k = 16`):** Objects attend to each other (`8 × 8` masked attention) before any spatial querying happens. Without this step, a core token only knows its own local parameters and has no way of encoding that an insulating cap is sitting over it or that a neighboring core is elevating its local temperature.
4. **Cross-Attention Field Decoder (2 layers, 4 heads):** Arbitrary query points $(x_q, y_q)$ supply the queries $Q$, while the self-attended objects supply keys $K$ and values $V$ (`N_q × 8`). Because none of the learned weights depend on $N_q$, the model trains on 512 randomly sampled points per scene and evaluates on full $64 \times 64$ or zero-shot $128 \times 128$ grids without retraining.

`tests/test_model.py` verifies exact padding-mask isolation (arbitrary values in padded rows cause zero output change) and exact permutation invariance (shuffling object token order leaves the predicted field unchanged).

---

## What Broke and What Fixed It

The progression across runs turned out to be the most instructive part of the project. All models below are evaluated on the exact same 200 validation scenes (2–5 cores) and 200 OOD scenes (6–7 cores):

| Run | Pairwise Geometry Features | Train Scenes | Best Epoch | Val Rel $L^2$ | Val MAE | Val Peak Err | OOD Rel $L^2$ | OOD Peak Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | None (absolute Fourier coords only) | 1,200 | 50 | 45.27% | 2.77 °C | 5.60 °C | 33.08% | 8.16 °C |
| `rel_geom` | `dx, dy, r, ln(r), 1/r, nx, ny, circle, box` | 3,000 | 60 | 11.02% | 0.74 °C | 2.47 °C | 13.93% | 3.66 °C |
| `crosshair_fix-absdxdy` | Replaced `dx, dy` with `abs(dx), abs(dy)` | 3,000 | 25* | 13.28% | 0.86 °C | 2.70 °C | 13.71% | 3.14 °C |
| `crosshair_fix-bellcurve` | 1D Gaussians on `nx` and `ny` separately | 3,000 | 25* | 19.96% | 1.31 °C | 3.26 °C | 16.34% | 3.92 °C |
| `radial_2d_full` | 2D isotropic radial `r_norm` + 2D Gaussian | 3,000 | 40 | **11.01%** | 0.77 °C | **2.36 °C** | 14.33% | 3.99 °C |

*\*25-epoch diagnostic runs used `N_q = 256` for fast iteration.*

**1. Absolute coordinates overfit (`45.27%` Val Rel $L^2$):**
In the vanilla baseline, training loss dropped 300× while validation error flatlined at 45%. Feeding absolute $(x_q, y_q)$ and $(x_j, y_j)$ through separate MLPs forces dot-product attention to reconstruct pairwise Euclidean distance and box containment indirectly. Adding explicit relative pairwise geometry (`dx, dy, dist, log(dist)`—matching the 2D Laplace Green's function $\ln r$—plus containment indicators) as learned attention score biases and cross-attention value offsets cut validation error by ~4× down to 11.02% and OOD error from 33.08% to 13.93%.

**2. Hunting down the `+` crosshair artifact:**
Even after error dropped to 11%, inspecting `figures/rel_geom/predictions.png` showed an axis-aligned `+` error artifact centered on every circular core, and `figures/rel_geom/cross_attention.png` showed faint horizontal and vertical stripes extending across the whole plate through each core's center.

Testing `abs(dx), abs(dy)` made the `+` rays noticeably stronger, which pointed to axis-aligned creases. Replacing `nx` and `ny` with 1D Gaussian bell curves still did not remove the stripes—which exposed the actual geometric cause: any 1D function of `dx` alone (even a smooth bell curve) stays high along the entire vertical line $x = x_{\text{core}}$, and any 1D function of `dy` alone draws a horizontal line along $y = y_{\text{core}}$. Replacing those two separable 1D stripes with a 2D radial norm $r_{\text{norm}} = \sqrt{n_x^2 + n_y^2}$ and a 2D Gaussian $\exp(-0.5\,r_{\text{norm}}^2)$ removed both the `+` error artifact and the attention stripes, reached 11.01% Val Rel $L^2$ twenty epochs earlier (Epoch 40), and brought Val Peak Error down to 2.36 °C (and 0.05 °C on the 5-core test plate below).

![2D Radial Predictions vs Ground Truth](figures/radial_2d_full/predictions.png)

![Cross-Attention Spatial Maps](figures/radial_2d_full/cross_attention.png)

![Self-Attention Coupling Matrix](figures/radial_2d_full/self_attention.png)

![Zero-Shot Super-Resolution](figures/radial_2d_full/super_resolution.png)

---

## Early Stopping & Structured Head Pruning

Two efficiency checks rounded out the project:

- **Validation Early Stopping:** Looking at `figures/radial_2d_full/training_curve.png`, `val_rel_l2` flattened after Epoch 40 while training loss kept drifting downward. I added `EarlyStopper(patience=2, min_delta=0.002)` to `trainer.py` and wired `--patience` / `--min-delta` into `scripts/train.py` to avoid wasting compute past convergence.
- **Structured Head Pruning (Zero-Retraining Ablation):** Rather than unstructured weight pruning (not worthwhile on a 171k-parameter model), `scripts/prune_heads.py` zeroes each attention head's 16-row slice of `o_proj["W"]` one at a time on the trained `radial_2d_full` checkpoint.

![Structured Head Pruning Diagnostic](figures/radial_2d_full/head_pruning.png)

All 16 heads turned out to be active—removing any single head raised validation error by `+1.37%` to `+23.20%`. Two heads stood out: removing `Self-L0 H2` alone pushed Val Rel $L^2$ from `11.01%` to `34.21%` (showing how much global coupling Layer-0 self-attention carries), and removing `Cross-L0 H1` nearly tripled peak hotspot error (`2.36 °C` to `6.99 °C`). Under cumulative pruning, OOD error degraded much faster than in-distribution validation error (`14.33%` to `18.79%` after dropping just one head), so keeping all 4 heads per layer is justified here.

---

## Reproducing the Runs

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.11+:

```bash
# 1. Install dependencies and run all 16 physics, model, and training tests
uv sync
uv run pytest -v

# 2. Generate train (3,000), val (200), and OOD test (200) FVM datasets
PYTHONPATH=src MPLCONFIGDIR=/tmp/mplconfig uv run --no-sync python scripts/generate_data.py

# 3. Train (default uses 2D radial relative-geometry attention + early stopping)
PYTHONPATH=src MPLCONFIGDIR=/tmp/mplconfig uv run --no-sync python scripts/train.py --epochs 60 --run-name radial_2d_full

# 4. Generate predictions, attention maps, and 128x128 super-resolution figures
PYTHONPATH=src MPLCONFIGDIR=/tmp/mplconfig uv run --no-sync python scripts/visualize.py --ckpt checkpoints/radial_2d_full_model.pkl --run-name radial_2d_full

# 5. Run the zero-retraining structured head-pruning diagnostic
PYTHONPATH=src MPLCONFIGDIR=/tmp/mplconfig uv run --no-sync python scripts/prune_heads.py --ckpt checkpoints/radial_2d_full_model.pkl --run-name radial_2d_full
```

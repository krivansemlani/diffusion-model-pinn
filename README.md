# Physics-Informed Neural Network — 1D Diffusion / Heat Equation

This repository contains a Jupyter notebook, `DiffusionModel.ipynb`, which demonstrates a simple Physics-Informed Neural Network (PINN) implemented in PyTorch to solve a 1D diffusion (heat) equation on the domain x ∈ [-1, 1], t ∈ [0, 1].

The notebook builds synthetic training data from the analytical solution

u(x, t) = exp(-t) * sin(π x)

and trains a feed-forward neural network to satisfy the PDE and boundary/initial conditions using collocation points (Latin Hypercube sampling) and supervised boundary data.

## What is included

- `DiffusionModel.ipynb` — The main notebook containing data generation, PINN model definition, training loop, and visualization.
- `requirements.txt` — Python packages needed to run the notebook.
- `.gitignore` — Useful ignores for Python/Jupyter projects.
- `LICENSE` — MIT license.

## Key ideas in the notebook

- Use a small fully-connected neural network to approximate u(x, t).
- Enforce boundary/initial conditions with labeled training samples.
- Enforce the PDE by sampling collocation points in the input domain and minimizing the PDE residual (via automatic differentiation).
- Use Latin Hypercube Sampling (from `pyDOE`) to place collocation points.

## Dependencies

Primary dependencies are listed in `requirements.txt`. Main libraries used:

- torch (PyTorch) — deep learning and autograd
- numpy
- matplotlib
- scikit-learn
- pyDOE — Latin Hypercube Sampling
- scipy

Install in a clean virtual environment (recommended):

```bash
# macOS / zsh example
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## How to run

1. Open the notebook:

```bash
jupyter notebook DiffusionModel.ipynb
```

2. Run cells top-to-bottom. The notebook:

- sets ranges and sampling parameters (x_min, x_max, t_min, t_max, Nu, Nf, etc.),
- creates training (boundary/initial) and collocation datasets,
- defines the neural network (`FCN` class) and loss functions,
- trains the model with Adam, and
- visualizes the learned solution versus ground truth.

Optional: If you have a CUDA-enabled GPU and a compatible PyTorch build, the notebook will attempt to use it automatically.

## Tuning parameters

- `layers` — network architecture, e.g., `[2, 32, 32, 1]` means input 2 (x,t), two hidden layers of 32 neurons each, output 1.
- `Nu` — number of supervised boundary/initial training points.
- `Nf` — number of collocation points used to evaluate the PDE residual.
- `steps` and `lr` — number of training iterations and Adam learning rate.

## Known issues & notes

- The notebook contains a few rough edges (left as-is from the original exploration). In particular:
  - In the `FCN.lossPDE` implementation the variable `f_hat` is referenced but not defined inside the method scope. The notebook outside the class defines a tensor named `f_hat = torch.zeros(...)` and sometimes the code relies on that global. If you run into a NameError: `f_hat` not defined, edit `lossPDE` to accept `f_hat` as an argument or reference the global `f_hat` explicitly (not ideal). A better fix is to change the signature to `def lossPDE(self, x_PDE, f_hat):` and update callers accordingly.
  - Some tensor/dtype/device handling is done in multiple places; ensure tensors moved to the device (CPU/GPU) before calling model/loss functions.

These are minor and common when migrating exploratory notebooks to a production-ready repository; if you'd like, I can open a PR to fix the `lossPDE` scoping issue and make training reproducible end-to-end.

## Suggestions / next steps (optional)

- Convert the notebook into a small Python package or script for automated training runs.
- Add unit tests for the model's PDE residual computation (small inputs) to ensure correctness.
- Add a small script to export trained model weights and a visualization script that can run from the command line.

## License

This project is released under the MIT License — see `LICENSE`.

## Contact / Contributions

If you want enhancements (fixes, tests, a CLI runner, or GitHub Actions for CI), tell me which you'd like me to implement next.


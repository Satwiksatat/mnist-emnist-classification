# PRNN Coursework 1

Neural network coursework for Pattern Recognition, Neural Networks and Deep Learning (KCL).

## Contents

- `PRNN_assign.py` — MNIST CNN assignment implementation
- `mnist_nn.py` / `mnist_nn_test.py` — MNIST training and evaluation
- `emnist_nn.py` / `emnist_nn_test.py` — EMNIST digits training and evaluation
- `merged_nn.py` — Combined MNIST + EMNIST model
- `usps_test.py` — USPS digit evaluation

## Setup

```bash
pip install -r requirements.txt
```

Place `emnist-digits-train.csv` and `emnist-digits-test.csv` in the project root (not tracked in git due to size). Trained model weights are saved locally as `*.h5`.

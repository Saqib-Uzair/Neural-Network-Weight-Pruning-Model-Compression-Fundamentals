"""
Weight Pruning Experiment: Accuracy vs. Model Sparsity
--------------------------------------------------------
Goal: train a small neural network, then progressively prune (zero out)
its smallest-magnitude weights, and measure how accuracy and model size
change as sparsity increases. This is a small, hands-on demonstration of
model compression -- a core technique for deploying models on
resource-constrained hardware.

Runs entirely on CPU in under a minute. No GPU or external dataset
download required (uses sklearn's built-in digits dataset: 8x8 images
of handwritten digits, 10 classes).
"""

import time
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------
digits = load_digits()
X, y = digits.data.astype("float32"), digits.target.astype("int64")
X = (X - X.mean()) / X.std()  # normalize

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train_t = torch.tensor(X_train)
y_train_t = torch.tensor(y_train)
X_test_t = torch.tensor(X_test)
y_test_t = torch.tensor(y_test)

# ---------------------------------------------------------------------
# 2. Define a small fully-connected network
# ---------------------------------------------------------------------
class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def train(model, epochs=60, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out, y_train_t)
        loss.backward()
        optimizer.step()
    return model


def evaluate(model):
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).argmax(dim=1)
        acc = (preds == y_test_t).float().mean().item()
    return acc


def count_nonzero_params(model):
    total, nonzero = 0, 0
    for p in model.parameters():
        total += p.numel()
        nonzero += torch.count_nonzero(p).item()
    return nonzero, total


def measure_inference_time(model, x, runs=200):
    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        end = time.perf_counter()
    return (end - start) / runs * 1000  # ms per inference batch


# ---------------------------------------------------------------------
# 3. Train the baseline (unpruned) model
# ---------------------------------------------------------------------
print("Training baseline model...")
base_model = SmallNet()
train(base_model)
base_acc = evaluate(base_model)
base_nonzero, base_total = count_nonzero_params(base_model)
base_time = measure_inference_time(base_model, X_test_t)

print(f"\nBaseline -> accuracy: {base_acc*100:.2f}%, "
      f"nonzero params: {base_nonzero}/{base_total}, "
      f"avg inference time: {base_time:.4f} ms\n")

# ---------------------------------------------------------------------
# 4. Prune at increasing sparsity levels and re-measure
# ---------------------------------------------------------------------
sparsity_levels = [0.2, 0.4, 0.6, 0.8, 0.9]

print("sparsity,accuracy_pct,nonzero_params,total_params,inference_ms")
print(f"0.0,{base_acc*100:.2f},{base_nonzero},{base_total},{base_time:.4f}")

for sparsity in sparsity_levels:
    # Work on a fresh copy of the trained model so each sparsity level
    # is applied independently to the same starting point.
    pruned_model = copy.deepcopy(base_model)

    # Apply global unstructured magnitude pruning: across all weight
    # tensors combined, zero out the smallest-magnitude `sparsity`
    # fraction of weights. This is the standard baseline pruning method.
    parameters_to_prune = [
        (pruned_model.fc1, "weight"),
        (pruned_model.fc2, "weight"),
        (pruned_model.fc3, "weight"),
    ]
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )

    # Make the pruning permanent (removes the mask/reparam wrapper so
    # weight counts reflect actual zeros, not just a hidden mask).
    for module, param_name in parameters_to_prune:
        prune.remove(module, param_name)

    acc = evaluate(pruned_model)
    nonzero, total = count_nonzero_params(pruned_model)
    inf_time = measure_inference_time(pruned_model, X_test_t)

    print(f"{sparsity},{acc*100:.2f},{nonzero},{total},{inf_time:.4f}")

print("\nDone. Copy the CSV block above into a spreadsheet to plot "
      "accuracy vs. sparsity and inference time vs. sparsity.")
"""
Example: Tangent-space baseline for LibriBrain speech detection.

Trains a logistic-regression classifier on tangent-space features of
channel-covariance matrices. This is the Riemannian-geometry pipeline
used as a baseline in the LibriBrain paper (arXiv:2506.10165), based on
Barachant et al., "Classification of covariance matrices using a
Riemannian-based kernel for BCI applications" (Neurocomputing, 2014).

Pipeline:
  1. Load windowed MEG through the LibriBrain dataset + SpeechDetection task.
  2. Reduce each window's per-time-point labels to one window label
     (speech if at least half the window is speech).
  3. Subsample channels (every --channel-stride-th) to keep covariance
     matrices small: the tangent space of n-channel covariances has
     n(n+1)/2 dimensions.
  4. Estimate one covariance matrix per window (OAS shrinkage), map the
     matrices to tangent space, and fit logistic regression.
  5. Report macro-F1 and balanced accuracy on the validation run next to
     a majority-class baseline.

By default this uses three Sherlock1 training runs plus the validation
run (a few GB of downloads on first run). Pass --train-runs with more
run keys, or --max-windows 0 to use every window, to scale up.

Requires: pip install pyriemann scikit-learn
"""

import argparse

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from pnpl.datasets import LibriBrain
from pnpl.tasks import SpeechDetection

DEFAULT_TRAIN_RUNS = [
    ("0", "1", "Sherlock1", "1"),
    ("0", "2", "Sherlock1", "1"),
    ("0", "3", "Sherlock1", "1"),
]
VALIDATION_RUN = ("0", "11", "Sherlock1", "2")


def collect_windows(dataset, channel_stride, max_windows, seed):
    """Collect (windows, labels) as numpy arrays from a LibriBrain dataset."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(dataset))
    if max_windows:
        order = order[:max_windows]
    windows, labels = [], []
    for i in order:
        data, label = dataset[int(i)]
        windows.append(data[::channel_stride].numpy())
        # Per-time-point labels -> one window label (majority speech).
        labels.append(int((label.numpy() > 0.5).mean() >= 0.5))
    return np.stack(windows), np.array(labels)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-path", default="./data",
                        help="Dataset directory (downloads go here).")
    parser.add_argument("--train-runs", nargs="*", default=None,
                        help="Run keys as subject:session:task:run "
                             "(default: the first three Sherlock1 runs).")
    parser.add_argument("--window", type=float, default=1.0,
                        help="Window length in seconds.")
    parser.add_argument("--channel-stride", type=int, default=4,
                        help="Keep every n-th channel (306 -> 77 at the default).")
    parser.add_argument("--max-windows", type=int, default=4000,
                        help="Cap windows per split (random subset) to keep the "
                             "example quick. 0 uses every window.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train_runs = ([tuple(key.split(":")) for key in args.train_runs]
                  if args.train_runs else DEFAULT_TRAIN_RUNS)
    task = SpeechDetection(tmin=0.0, tmax=args.window)

    train = LibriBrain(data_path=args.data_path, task=task,
                       include_run_keys=train_runs)
    validation = LibriBrain(data_path=args.data_path, task=task,
                            include_run_keys=[VALIDATION_RUN])
    print(f"train windows: {len(train)} | validation windows: {len(validation)}")

    X_train, y_train = collect_windows(train, args.channel_stride,
                                       args.max_windows, args.seed)
    X_val, y_val = collect_windows(validation, args.channel_stride,
                                   args.max_windows, args.seed)

    covariances = Covariances(estimator="oas").transform(
        np.concatenate([X_train, X_val]))
    C_train, C_val = covariances[:len(X_train)], covariances[len(X_train):]

    tangent = TangentSpace(metric="riemann")
    Z_train = tangent.fit_transform(C_train)
    Z_val = tangent.transform(C_val)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Z_train, y_train)
    predictions = clf.predict(Z_val)

    majority = np.full_like(y_val, np.bincount(y_train).argmax())
    print(f"majority baseline   macro-F1 {f1_score(y_val, majority, average='macro'):.4f}"
          f" | balanced acc {balanced_accuracy_score(y_val, majority):.4f}")
    print(f"tangent space + LR  macro-F1 {f1_score(y_val, predictions, average='macro'):.4f}"
          f" | balanced acc {balanced_accuracy_score(y_val, predictions):.4f}")


if __name__ == "__main__":
    main()

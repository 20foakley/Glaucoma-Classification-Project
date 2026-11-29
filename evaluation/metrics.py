import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_auroc_ci(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a class-stratified percentile 95% confidence interval for AUROC."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    if (
        labels.ndim != 1
        or probabilities.ndim != 1
        or labels.size != probabilities.size
    ):
        raise ValueError(
            "Labels and probabilities must be same-length one-dimensional arrays."
        )
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("AUROC confidence intervals require both label classes.")

    rng = np.random.default_rng(seed)
    bootstrap_aucs = np.empty(n_bootstrap, dtype=float)
    for iteration in range(n_bootstrap):
        sample = np.concatenate(
            (
                rng.choice(positive, size=positive.size, replace=True),
                rng.choice(negative, size=negative.size, replace=True),
            )
        )
        bootstrap_aucs[iteration] = roc_auc_score(
            labels[sample], probabilities[sample]
        )

    lower, upper = np.percentile(bootstrap_aucs, [2.5, 97.5])
    return float(lower), float(upper)

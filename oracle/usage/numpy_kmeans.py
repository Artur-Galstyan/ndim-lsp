import numpy as np


def load_measurements(rng, n=300):
    centers = np.array([[0.0, 0.0, 1.0], [4.0, 4.0, -1.0], [-4.0, 3.0, 0.0]])
    which = rng.integers(0, len(centers), size=n)
    points = centers[which] + rng.normal(scale=0.7, size=(n, 3))
    points[rng.random(n) < 0.05] = np.nan
    return points, which


def standardize(x, eps=1e-8):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return (x - mean) / (std + eps), mean, std


def train_test_split(x, y, test_fraction=0.2, seed=0):
    order = np.random.default_rng(seed).permutation(len(x))  # no shape: depends on the data
    n_test = int(len(x) * test_fraction)
    test, train = order[:n_test], order[n_test:]  # no shape: depends on the data
    return x[train], x[test], y[train], y[test]


def pairwise_sq_dists(a, b):
    diff = a[:, None, :] - b[None, :, :]  # no shape: depends on the data
    return (diff**2).sum(axis=-1)


def kmeans(x, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(len(x), size=k, replace=False)]
    for _ in range(iters):
        dists = pairwise_sq_dists(x, centroids)  # no shape: depends on the data
        labels = dists.argmin(axis=1)  # no shape: depends on the data
        updated = np.stack([x[labels == j].mean(axis=0) for j in range(k)])
        if np.allclose(updated, centroids):
            break
        centroids = updated
    inertia = dists[np.arange(len(x)), labels].sum()
    return centroids, labels, inertia


def pca(x, components=2):
    centered = x - x.mean(axis=0, keepdims=True)  # no shape: depends on the data
    u, s, vt = np.linalg.svd(centered, full_matrices=False)  # no shape: depends on the data
    explained = s**2 / np.sum(s**2)  # no shape: depends on the data
    projected = centered @ vt[:components].T  # no shape: depends on the data
    return projected, explained[:components]


def one_hot(labels, k):
    out = np.zeros((labels.size, k))
    out[np.arange(labels.size), labels] = 1
    return out


def sliding_windows(series, width, stride):
    starts = np.arange(0, len(series) - width + 1, stride)
    index = starts[:, None] + np.arange(width)
    return series[index]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    points, truth = load_measurements(rng)
    valid = ~np.isnan(points).any(axis=1)
    points, truth = points[valid], truth[valid]  # no shape: depends on the data

    features, mean, std = standardize(points)  # no shape: depends on the data
    x_train, x_test, y_train, y_test = train_test_split(features, truth)  # no shape: depends on the data
    centroids, labels, inertia = kmeans(x_train, k=3)  # no shape: depends on the data
    test_labels = pairwise_sq_dists(x_test, centroids).argmin(axis=1)  # no shape: depends on the data
    contingency = one_hot(y_test, 3).T @ one_hot(test_labels, 3)

    projected, explained = pca(features)  # no shape: depends on the data
    cov = np.cov(features, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    signal = np.sin(np.linspace(0, 20, 200))
    windows = sliding_windows(signal, width=32, stride=8)
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(32), axis=1))
    smoothed = np.convolve(signal, np.ones(5) / 5, mode="same")
    print(contingency, projected.shape, explained, eigvals, spectrum.shape, smoothed.shape)

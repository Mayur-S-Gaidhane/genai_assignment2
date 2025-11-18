import numpy as np
import torch

def generate_synthetic_purchase100(n_samples=10000, input_dim=600, n_classes=100, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n_samples, input_dim)).astype('float32')
    W = rng.normal(size=(input_dim, n_classes)).astype('float32')
    logits = X.dot(W)
    y = logits.argmax(axis=1).astype('int64')
    return X, y

def create_shards_and_slices(X, y, K=10, S=2):
    n = X.shape[0]
    idx = np.arange(n)
    shards = []
    shard_size = n // K
    for k in range(K):
        start = k*shard_size
        end = n if k==K-1 else (k+1)*shard_size
        sidx = idx[start:end]
        slice_size = len(sidx) // S
        slices = []
        for s in range(S):
            sstart = s*slice_size
            send = len(sidx) if s==S-1 else (s+1)*slice_size
            slices.append(sidx[sstart:send])
        shards.append(slices)
    return shards

def to_tensor_dataset(X, y):
    import torch
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y).long()
    return X_t, y_t

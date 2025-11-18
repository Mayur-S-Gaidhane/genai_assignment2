import os, time, yaml, csv, argparse
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from code.sisa.models import SmallMLP
from code.sisa.data_utils import generate_synthetic_purchase100, create_shards_and_slices, to_tensor_dataset

def train_slice(model, X, y, epochs=5, batch_size=32, device='cpu'):
    model = model.to(device)
    ds = TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
    return model

def aggregate_heads(models):
    agg = {}
    for name, param in models[0].state_dict().items():
        agg[name] = sum(m.state_dict()[name].float() for m in models) / len(models)
    new = SmallMLP()
    new.load_state_dict({k:agg[k] for k in agg})
    return new

def evaluate(model, X, y, device='cpu'):
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        pred = probs.argmax(axis=1)
    acc = (pred == y.numpy()).mean()
    return acc, probs

def run_sisa(config_path='code/sisa/config.yaml', quick=False):
    cfg = yaml.safe_load(open(config_path))
    K = cfg.get('K',10)
    S = cfg.get('S',2)
    epochs = cfg.get('epochs_per_slice',5 if not quick else 1)
    batch_size = cfg.get('batch_size',32)
    results_dir = cfg.get('results_dir','results')
    os.makedirs(results_dir, exist_ok=True)

    X, y = generate_synthetic_purchase100(n_samples=5000 if quick else 10000, input_dim=600, n_classes=100, seed=cfg.get('seed',0))
    shards = create_shards_and_slices(X, y, K=K, S=S)
    X_t, y_t = to_tensor_dataset(X, y)

    shard_models = []
    shard_times = []
    for k, slices in enumerate(shards):
        start_shard = time.time()
        model = SmallMLP()
        for s_idx, s_indices in enumerate(slices):
            X_slice = X_t[s_indices]
            y_slice = y_t[s_indices]
            model = train_slice(model, X_slice, y_slice, epochs=epochs, batch_size=batch_size)
        shard_models.append(model)
        shard_times.append(time.time()-start_shard)

    agg_model = aggregate_heads(shard_models)
    acc, _ = evaluate(agg_model, X_t, y_t)
    csv_file = os.path.join(results_dir, 'sisa_baseline_metrics.csv')
    with open(csv_file,'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['K','S','epochs_per_slice','accuracy','total_shard_time'])
        w.writerow([K,S,epochs,acc,sum(shard_times)])
    print('Baseline accuracy:', acc, 'logs at', csv_file)
    return agg_model, (X_t, y_t)

if __name__ == '__main__':
    run_sisa()

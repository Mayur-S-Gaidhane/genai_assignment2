import os, time, yaml, csv, random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from code.sisa.models import SmallMLP
from code.sisa.data_utils import generate_synthetic_purchase100, create_shards_and_slices, to_tensor_dataset
from sklearn.metrics import roc_auc_score

def train_slice(model, X, y, epochs=5, batch_size=32, device='cpu'):
    model = model.to(device)
    ds = TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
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

def run_experiments(config_path='code/sisa/config.yaml'):
    cfg = yaml.safe_load(open(config_path))
    K = cfg.get('K',10); S = cfg.get('S',2)
    epochs = cfg.get('epochs_per_slice',5)
    batch_size = cfg.get('batch_size',32)
    seed = cfg.get('seed',42)
    results_dir = cfg.get('results_dir','results')
    os.makedirs(results_dir, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    X, y = generate_synthetic_purchase100(n_samples=10000, input_dim=600, n_classes=100, seed=seed)
    shards = create_shards_and_slices(X, y, K=K, S=S)
    X_t, y_t = to_tensor_dataset(X, y)
    rng = np.random.RandomState(seed+1)
    perm = rng.permutation(len(X))
    hold_size = min(2000, len(X)//5)
    hold_idx = perm[:hold_size]
    nonmember_X = X_t[hold_idx]
    nonmember_y = y_t[hold_idx]

    # Baseline
    start = time.time()
    shard_models = []
    shard_times = []
    for k, slices in enumerate(shards):
        t0 = time.time()
        model = SmallMLP()
        for s_indices in slices:
            X_slice = X_t[s_indices]
            y_slice = y_t[s_indices]
            model = train_slice(model, X_slice, y_slice, epochs=epochs, batch_size=batch_size)
        shard_models.append(model)
        shard_times.append(time.time()-t0)
    agg_model = aggregate_heads(shard_models)
    baseline_acc, baseline_probs = evaluate(agg_model, X_t, y_t)
    baseline_time = time.time()-start
    with open(os.path.join(results_dir,'baseline_metrics.csv'),'w',newline='') as f:
        w = csv.writer(f); w.writerow(['K','S','epochs_per_slice','accuracy','total_time']); w.writerow([K,S,epochs,baseline_acc,baseline_time])

    # MIA baseline
    def compute_mia_auc(model, members_X, nonmembers_X, members_y, nonmembers_y):
        _, member_probs = evaluate(model, members_X, members_y[:len(members_X)])
        _, nonmember_probs = evaluate(model, nonmembers_X, nonmembers_y[:len(nonmembers_X)])
        member_conf = member_probs.max(axis=1)
        nonmember_conf = nonmember_probs.max(axis=1)
        labels = np.concatenate([np.ones(len(member_conf)), np.zeros(len(nonmember_conf))])
        scores = np.concatenate([member_conf, nonmember_conf])
        return roc_auc_score(labels, scores)

    mia_baseline = compute_mia_auc(agg_model, X_t[:1000], nonmember_X[:1000], y_t, nonmember_y)
    with open(os.path.join(results_dir,'mia_metrics.csv'),'w',newline='') as f:
        w = csv.writer(f); w.writerow(['model','mia_auc']); w.writerow(['baseline', mia_baseline])

    deletion_fracs = [0.01, 0.05]
    deletion_results = []
    for frac in deletion_fracs:
        n = len(X)
        n_del = int(n*frac)
        del_idx = set(random.sample(range(n), n_del))

        # Naive retrain (simple re-run with fewer epochs for speed)
        t0 = time.time()
        shard_models_naive = []
        for k, slices in enumerate(shards):
            model = SmallMLP()
            for s_indices in slices:
                X_slice = X_t[s_indices]
                y_slice = y_t[s_indices]
                model = train_slice(model, X_slice, y_slice, epochs=max(1, epochs//2), batch_size=batch_size)
            shard_models_naive.append(model)
        agg_naive = aggregate_heads(shard_models_naive)
        naive_time = time.time()-t0
        naive_acc, _ = evaluate(agg_naive, X_t, y_t)

        # SISA selective retrain
        t0 = time.time()
        shard_models_sisa = []
        retrained_slices = 0
        total_slices = K*S
        for k, slices in enumerate(shards):
            model = SmallMLP()
            for s_indices in slices:
                if any(i in del_idx for i in s_indices):
                    retrained_slices += 1
                    X_slice = X_t[s_indices]
                    y_slice = y_t[s_indices]
                    model = train_slice(model, X_slice, y_slice, epochs=epochs, batch_size=batch_size)
                else:
                    pass
            shard_models_sisa.append(model)
        agg_sisa = aggregate_heads(shard_models_sisa)
        sisa_time = time.time()-t0
        sisa_acc, _ = evaluate(agg_sisa, X_t, y_t)

        mia_naive = compute_mia_auc(agg_naive, X_t[:1000], nonmember_X[:1000], y_t, nonmember_y)
        mia_sisa = compute_mia_auc(agg_sisa, X_t[:1000], nonmember_X[:1000], y_t, nonmember_y)

        fraction_retrained = retrained_slices / total_slices
        time_saved = 1 - (sisa_time / naive_time) if naive_time>0 else 0.0
        deletion_results.append({
            'frac': frac,
            'n_deleted': n_del,
            'naive_time': naive_time,
            'sisa_time': sisa_time,
            'naive_acc': naive_acc,
            'sisa_acc': sisa_acc,
            'fraction_retrained': fraction_retrained,
            'mia_naive': mia_naive,
            'mia_sisa': mia_sisa
        })

    with open(os.path.join(results_dir,'deletion_results.csv'),'w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['frac','n_deleted','naive_time','sisa_time','naive_acc','sisa_acc','fraction_retrained','mia_naive','mia_sisa'])
        for r in deletion_results:
            w.writerow([r['frac'], r['n_deleted'], r['naive_time'], r['sisa_time'], r['naive_acc'], r['sisa_acc'], r['fraction_retrained'], r['mia_naive'], r['mia_sisa']])

    print('Done. Baseline acc', baseline_acc, 'mia_baseline', mia_baseline)
    print('Deletion results saved to', os.path.join(results_dir,'deletion_results.csv'))

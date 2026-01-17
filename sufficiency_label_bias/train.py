import argparse
import collections
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import pickle
import torch
import scipy.special
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from torch.utils.data import TensorDataset, DataLoader
from sufficiency_label_bias import TabularDataset, hparams_registry
from sufficiency_label_bias.metrics import eval_metrics_from_loader, eval_metrics, predict_on_set
from sufficiency_label_bias import early_stopping
from sufficiency_label_bias.algorithms import get_algorithm_class, ALGORITHMS
from sufficiency_label_bias.utils import InfiniteDataLoader, print_row, estimate_transition_matrix, convert_groups
from sufficiency_label_bias.RealDataset import CivilComments, Clothing1M, CIFAR10NS, CIFAR100NS
from tqdm import trange

torch.serialization.add_safe_globals([early_stopping.EarlyStopping, np.core.multiarray.scalar, np.dtype, np.dtypes.BoolDType, np.dtypes.Int64DType])

tabular_datasets = list(TabularDataset.dataset_params.keys())
if 'grades' in tabular_datasets:
    tabular_datasets.remove('grades')

parser = argparse.ArgumentParser()
parser.add_argument('--output_dir', type=str, required = True)
parser.add_argument('--data_dir', type=str, default = '/data/healthy-ml/gobi1/data/WILDS/')
parser.add_argument('--dataset', type=str, choices = tabular_datasets + ['civilcomments', 'clothing1m', 'cifar10ns', 'cifar100ns', 'grades'], required = True)
parser.add_argument('--algorithm', type=str, default="MI_Forward", choices=ALGORITHMS)
parser.add_argument('--base_loss', type=str, default="ERM", choices=['ERM', 'GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'])
parser.add_argument('--ablate_our_method', action='store_true')
parser.add_argument('--hparams_seed', type=int, default=0, help='Seed for random hparams (0 for "default hparams")')
parser.add_argument('--hparams', type=str, help='JSON-serialized hparams dict', required = False)
parser.add_argument('--seed', type=int, default=0, help='Seed for everything else, most notably the dataset split')
parser.add_argument('--balance_groups', action = 'store_true', help="balance groups in both training and test by subsampling")
parser.add_argument('--noise_type', type=str, default="uniform", choices=['uniform', 'attr_uniform', 'attr_label'])
parser.add_argument('--noise_mean', type = float)
parser.add_argument('--num_workers', type = int, default = 8)
parser.add_argument('--transition_mat', type=str, default = 'true', choices=['true', 'estimated'])
parser.add_argument('--debug', action = 'store_true') 
parser.add_argument('--oracle', action = 'store_true') # train on clean labels, only for grades dataset; otherwise use noise_mean = 0
parser.add_argument('--use_es', action='store_true')  #early stopping
parser.add_argument('--checkpoint_freq', type = int, default = 100)
parser.add_argument('--val_subset', type = int, default = None, help = 'use a subset of the validation set for early stopping')
parser.add_argument('--es_strategy', choices=['metric'], default='metric')
parser.add_argument('--es_metric', type=str, default='min_attr:AUROC')
parser.add_argument('--es_patience', type=int, default=4, help='Stop after this many checkpoints w/ no improvement')
parser.add_argument('--stratified_sampling', action='store_true', help='Use class-stratified sampling for training batches')
args = parser.parse_args()

output_dir = Path(args.output_dir)
output_dir.mkdir(parents = True, exist_ok = True)

def logit(x, eps = 1e-7):
    return scipy.special.logit(np.clip(x, eps, 1 - eps))

print('Args:')
for k, v in sorted(vars(args).items()):
    print('\t{}: {}'.format(k, v))

if args.hparams_seed == 0:
    hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
else:
    hparams = hparams_registry.random_hparams(args.algorithm, args.dataset, hparams_registry.seed_hash(args.hparams_seed))
if args.hparams:
    hparams.update(json.loads(args.hparams))

hparams['ablate_our_method'] = args.ablate_our_method
hparams['base_loss'] = args.base_loss

print('HParams:')
for k, v in sorted(hparams.items()):
    print('\t{}: {}'.format(k, v))

with open(os.path.join(output_dir, 'args.json'), 'w') as f:
    json.dump(vars(args), f, indent=4)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
device = "cuda" if torch.cuda.is_available() else "cpu"

def compute_noise_matrix(num_classes, num_groups):
    if args.noise_type == 'uniform':
        mat = np.full((num_classes, num_classes), args.noise_mean / (num_classes - 1))
        np.fill_diagonal(mat, 1 - args.noise_mean)
        noise_mat = {i: mat for i in range(num_groups)}
    elif args.noise_type == 'attr_uniform':
        noise_mat = {}
        for i in range(num_groups - 1):
            mat = np.full((num_classes, num_classes), (args.noise_mean) / (num_classes - 1))
            np.fill_diagonal(mat, 1 - args.noise_mean)
            noise_mat[i] = mat
        noise_mat[num_groups - 1] = np.eye(num_classes)
    elif args.noise_type == 'attr_label':
        noise_mat = {}    
        if num_classes == 2:
            P = np.array([[1., 0], [args.noise_mean, 1. - args.noise_mean]])
        else:
            P = np.eye(num_classes)
            P[0, 0], P[0, 1] = 1. - args.noise_mean, args.noise_mean
            for i in range(1, num_classes - 1):
                P[i, i], P[i, i + 1] = 1. - args.noise_mean, args.noise_mean
            P[num_classes - 1, num_classes - 1], P[num_classes - 1, 0] = 1. - args.noise_mean, args.noise_mean
        for i in range(num_groups - 1):
            noise_mat[i] = P.copy()
        noise_mat[num_groups - 1] = np.eye(num_classes)
    return noise_mat

if args.dataset in tabular_datasets and args.dataset != 'grades':
    dataset = TabularDataset.Dataset(args.dataset, use_sensitive = hparams['use_sensitive'])
    num_classes = dataset.num_classes

    noise_mat = compute_noise_matrix(num_classes, dataset.num_groups)

    X_train, X_val, X_test, y_train, y_val, y_test, ny_train, ny_val, ny_test, g_train, g_val, g_test = dataset.get_data(seed = args.seed, force_resplit = True,
                                                                                            balance_groups = args.balance_groups, 
                                                                                            noise_mat = noise_mat)

    datasets = {
        'tr_ny': TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(g_train).long(), torch.from_numpy(ny_train).long()),
        'va': TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(g_val).long(), torch.from_numpy(y_val).long()),
        'va_ny': TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(g_val).long(), torch.from_numpy(ny_val).long()),
        'te': TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(g_test).long(), torch.from_numpy(y_test).long()),
        'te_ny': TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(g_test).long(), torch.from_numpy(ny_test).long())
    }
    num_classes = dataset.num_classes

    if args.transition_mat == 'true':
        transition_mat = noise_mat
    elif args.transition_mat == 'estimated':
        script_dir = os.path.dirname(os.path.abspath(__file__))
        transition_mat = np.load(os.path.join(script_dir, '..', 'notebooks', 'transition_mats', f'{args.dataset}_{args.noise_type}_{args.noise_mean}.npy'), allow_pickle=True).item()
elif args.dataset == 'grades':
    dataset = TabularDataset.Dataset('grades', use_sensitive=hparams['use_sensitive'])
    num_classes = dataset.num_classes

    X_train, X_val, X_test, y_train, y_val, y_test, ny_train, ny_val, ny_test, g_train, g_val, g_test = dataset.get_data(
        seed=args.seed,
        balance_groups=args.balance_groups,
        noise_mat={} # no noise applied
    )
    train_dataset = TensorDataset(torch.from_numpy(X_train).float(),
                                  torch.from_numpy(g_train).long(),
                                  torch.from_numpy(ny_train).long() if not args.oracle else torch.from_numpy(y_train).long())
    train_dataset.a = g_train
    transition_mat = {}
    for a in [0, 1]: 
        mask_a = g_train == a
        y_a = y_train[mask_a]
        noisy_y_a = ny_train[mask_a]
        transition_mat[a] = estimate_transition_matrix(noisy_y_a, y_a, num_classes)
    train_dataset.transition_mat = transition_mat
    train_dataset.NUM_CLASSES = num_classes

    datasets = {
        'tr_ny': train_dataset,
        'va': TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(g_val).long(), torch.from_numpy(y_val).long()),
        'va_ny': TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(g_val).long(), torch.from_numpy(ny_val).long()),
        'te': TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(g_test).long(), torch.from_numpy(y_test).long()),
        'te_ny': TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(g_test).long(), torch.from_numpy(ny_test).long())
    }
else:
    if args.dataset == 'civilcomments':
        train_dataset = CivilComments(args.data_dir, 'tr_ny' if args.noise_mean > 0 else 'tr', args.seed) # oracle when args.noise_mean == 0
        datasets = {
            'tr_ny': train_dataset,
            'va': CivilComments(args.data_dir, 'va', args.seed),
            'va_ny': CivilComments(args.data_dir, 'va_ny', args.seed),
            'te': CivilComments(args.data_dir, 'te', args.seed),
            'te_ny': CivilComments(args.data_dir, 'te_ny', args.seed)
        }
    elif args.dataset == 'clothing1m':
        assert args.transition_mat == 'estimated'
        train_dataset = Clothing1M(args.data_dir, 'tr_ny', args.seed)
        datasets = {
            'tr_ny': train_dataset,
            'va': Clothing1M(args.data_dir, 'va', args.seed),
            'va_ny': Clothing1M(args.data_dir, 'va_ny', args.seed),
            'te': Clothing1M(args.data_dir, 'te', args.seed)
        }
    elif args.dataset.startswith('cifar'):
        dataset_class = CIFAR10NS if args.dataset == 'cifar10ns' else CIFAR100NS
        train_dataset = dataset_class(args.data_dir, 'tr_ny' if args.noise_mean > 0 else 'tr', args.seed)
        datasets = {
            'tr_ny': train_dataset,
            'va': dataset_class(args.data_dir, 'va', args.seed),
            'va_ny': dataset_class(args.data_dir, 'va_ny', args.seed),
            'te': dataset_class(args.data_dir, 'te', args.seed),
        }
    num_classes = datasets['tr_ny'].NUM_CLASSES

    if args.transition_mat == 'true':
        transition_mat = train_dataset.transition_mat
    elif args.transition_mat == 'estimated':
        script_dir = os.path.dirname(os.path.abspath(__file__))
        transition_mat = np.load(os.path.join(script_dir, '..', 'notebooks', 'transition_mats', f'{args.dataset}_{args.noise_type}_{args.noise_mean}.npy'), allow_pickle=True).item() # for real datasets noise_type and noise_mean are arbitrary

# compute the marginal transition matrix from per-group transition matrices
if args.dataset in tabular_datasets:
    group_sizes = {}
    for g in range(dataset.num_groups):
        group_sizes[g] = np.sum(g_train == g)
else:
    group_sizes = {}
    if hasattr(train_dataset, 'a'):
        for g in np.unique(train_dataset.a):
            if isinstance(train_dataset.a, torch.Tensor):
                group_sizes[g] = torch.sum(train_dataset.a == g).item()
            else:
                group_sizes[g] = np.sum(train_dataset.a == g)
    else:
        if args.dataset == 'clothing1m':
            group_sizes = train_dataset.df['face'].astype(int).value_counts().to_dict()
        else:
            for i in range(len(train_dataset)):
                _, g, _ = train_dataset[i]

                if isinstance(g, torch.Tensor):
                    g = g.item()
                if g not in group_sizes:
                    group_sizes[g] = 0
                group_sizes[g] += 1

if args.transition_mat == 'true':
    total_samples = sum(group_sizes.values())
    marginal_transition_mat = np.zeros_like(next(iter(transition_mat.values())), dtype=float)
    for g, size in group_sizes.items():
        weight = size / total_samples
        marginal_transition_mat += weight * transition_mat[g]

    transition_mat['marginal'] = marginal_transition_mat

train_loader = InfiniteDataLoader(
            dataset=datasets['tr_ny'],
            batch_size=min(len(datasets['tr_ny']), hparams['batch_size']),
            num_workers=args.num_workers,
            stratified=args.stratified_sampling
    )
split_names = [k for k in datasets.keys() if k != 'tr_ny']  
eval_loaders = [DataLoader(
    dataset=dset,
    batch_size=max(128, hparams['batch_size'] * 2),
    num_workers=args.num_workers,
    shuffle=False)
    for dset in [datasets[split] for split in split_names]
]

if args.val_subset:
    checkpoint_ds = torch.utils.data.Subset(datasets['va_ny'], np.random.choice(np.arange(len(datasets['va_ny'])), 
                                                                                min(args.val_subset, len(datasets['va_ny'])), replace = False))
else:
    checkpoint_ds = datasets['va_ny']

checkpoint_loader = DataLoader(
    dataset=checkpoint_ds,
    batch_size=max(128, hparams['batch_size'] * 2),
    num_workers=args.num_workers,
    shuffle=False)

algorithm_class = get_algorithm_class(args.algorithm)
algorithm = algorithm_class(args.dataset, num_classes, X_train.shape[1] if args.dataset in tabular_datasets or args.dataset == 'grades' else None, hparams, transition_mat, len(datasets['tr_ny'])).to(device)

es_group = args.es_metric.split(':')[0]
es_metric = args.es_metric.split(':')[1]
es = early_stopping.EarlyStopping(
    patience=args.es_patience, lower_is_better=early_stopping.lower_is_better[es_metric])
best_model_path = os.path.join(output_dir, 'model.best.pkl')

steps_per_epoch = len(datasets['tr_ny']) / hparams['batch_size']
checkpoint_vals = collections.defaultdict(lambda: [])
train_minibatches_iterator = iter(train_loader)
max_steps = hparams['max_steps'] if not args.debug else 100

last_results_keys = None
for step in trange(0, max_steps):
    if args.use_es and es.early_stop:
        print(f"Early stopping at step {step} with best {args.es_metric}={es.best_score}.")
        break
    step_start_time = time.time()
    x, g, ny, idxs = next(train_minibatches_iterator)
    minibatch_device = (x.to(device), g.to(device), ny.to(device), idxs.to(device))
    algorithm.train()

    step_vals = algorithm.update(minibatch_device, step)
    checkpoint_vals['step_time'].append(time.time() - step_start_time)
    
    for key, val in step_vals.items():
        checkpoint_vals[key].append(val)
    
    if (step % args.checkpoint_freq == 0) or (step == max_steps - 1):
        results = {
            'step': step,
            'epoch': step / steps_per_epoch,
        }
        for key, val in checkpoint_vals.items():
            results[key] = np.mean(val)

        has_nan = False
        for param in algorithm.parameters():
            if torch.isnan(param).any():
                has_nan = True
                break
        
        if has_nan:
            print(f"NaN weights detected at step {step}. Stopping training and loading last epoch weights.")
            last_epoch_path = os.path.join(output_dir, f"model.pkl")
            if os.path.exists(last_epoch_path):
                algorithm.load_state_dict(torch.load(last_epoch_path, weights_only = False)['model_dict'])
            break
    
        full_val_metrics = eval_metrics_from_loader(algorithm, checkpoint_loader, device)

        results['nval_AUROC'] = full_val_metrics['overall']['AUROC']
        results['nval_worst_AUROC'] = full_val_metrics['min_attr']['AUROC']

        results_keys = list(results.keys())
        if results_keys != last_results_keys:
            print("\n")
            print_row([key for key in results_keys if key not in {'mem_gb', 'step_time'}], colwidth=12)
            last_results_keys = results_keys
        print_row([results[key] for key in results_keys if key not in {'mem_gb', 'step_time'}], colwidth=12)

        save_dict = {
            "args": vars(args),
            "best_es_metric": es.best_score,
            "start_step": step + 1,
            "model_hparams": hparams,
            "model_dict": algorithm.state_dict(),
            "early_stopper": es,
        }

        torch.save(save_dict, os.path.join(output_dir, f"model.pkl"))

        if args.use_es:
            if args.es_strategy == 'metric':
                es_metric_val = full_val_metrics[es_group][es_metric]

            es(es_metric_val, step, save_dict, best_model_path)
        
if args.use_es:
    algorithm.load_state_dict(torch.load(os.path.join(output_dir, "model.best.pkl"), weights_only = False)['model_dict'])

algorithm.eval()

preds = {split: predict_on_set(algorithm, loader, device) for split, loader in zip(split_names, eval_loaders)}

if args.algorithm == 'MC': # multicalibration post-processing
    from multicalibration import MulticalibrationPredictor
    preds['tr_ny'] = predict_on_set(algorithm, DataLoader(
        dataset=datasets['tr_ny'],
        batch_size=max(128, hparams['batch_size'] * 2),
        num_workers=args.num_workers,
        shuffle=False),
    device) 

    hkrr_params = {
        'alpha': hparams['mc_alpha'],           # Permitted subgroup calibration violation
        'lambda': hparams['mc_lambda'],          # Prediction discretization granularity
        'max_iter': hparams['mc_iters'],        # Maximum num iterations (circuit depth)
        'randomized': True,     # Randomized subgroup ordering within each circuit level
        'use_oracle': False,    # Use of statistical query oracle
    }

    mcb = MulticalibrationPredictor('HKRR', num_classes = num_classes)
    # flip noisy training labels to obtain pseudo-clean labels using inverse T^g
    ny_train = preds['tr_ny'][0]
    g_train_arr = preds['tr_ny'][1]
    clean_y = np.empty_like(ny_train)
    for g_val in np.unique(g_train_arr):
        mask = (g_train_arr == g_val)
        if not mask.any():
            continue
        Tinv = np.linalg.inv(transition_mat[int(g_val)])
        cols = Tinv[:, ny_train[mask]].T  # shape N_g x C
        probs = scipy.special.softmax(cols, axis=1)
        sampled = [np.random.choice(num_classes, p=p_row) for p_row in probs]
        clean_y[mask] = sampled

    mcb.fit(preds['tr_ny'][2], clean_y, convert_groups(g_train_arr, np.unique(g_train_arr)), hkrr_params)
    for split in preds:
        calibrated_probs = mcb.predict(preds[split][2], convert_groups(preds[split][1], np.unique(preds[split][1])))
        if num_classes > 2:
            row_sums = calibrated_probs.sum(axis=1, keepdims=True)
            calibrated_probs = calibrated_probs / row_sums # sometimes sum is not equal to 1 in multiclass
        preds[split] = (preds[split][0], preds[split][1], calibrated_probs) # (y, g, p)
    
final_results = {split: eval_metrics(preds[split][-1], preds[split][0], preds[split][1], add_arrays=True, transition_mat = transition_mat)
                     for split in preds}

arrays = {}
metrics = {}
for split in final_results:
    arrays[split] = {}
    metrics[split] = {}
    for key in final_results[split]:
        if key in ['y', 'a', 'preds']:
            arrays[split][key] = final_results[split][key]
        else:
            metrics[split][key] = final_results[split][key]

metrics['transition_mat'] = transition_mat
metrics['hparams'] = hparams

pickle.dump(arrays, open(os.path.join(output_dir, 'arrays.pkl'), 'wb'))
pickle.dump(metrics, open(os.path.join(output_dir, 'final_results.pkl'), 'wb'))

with (output_dir/'done').open('w') as f:
    f.write('done')

if args.debug:
    import IPython; IPython.embed()

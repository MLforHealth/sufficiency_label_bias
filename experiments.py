import os
import json
from pathlib import Path
from itertools import product


def combinations_base(grid):
    return list(dict(zip(grid.keys(), values)) for values in product(*grid.values()))

def combinations(grid):
    sub_exp_names = set()
    args = []
    for i in grid:
        if isinstance(grid[i], dict):
            for j in grid[i]:
                sub_exp_names.add(j)
    if len(sub_exp_names) == 0:
        return combinations_base(grid)

    for i in grid:
        if isinstance(grid[i], dict):
            assert set(list(grid[i].keys())) == sub_exp_names, f'{i} does not have all sub exps ({sub_exp_names})'
    for n in sub_exp_names:
        sub_grid = grid.copy()
        for i in sub_grid:
            if isinstance(sub_grid[i], dict):
                sub_grid[i] = sub_grid[i][n]
        args += combinations_base(sub_grid)
    return args


def get_hparams(experiment):
    if experiment not in globals():
        raise NotImplementedError
    return globals()[experiment]().get_hparams()


def get_script_name(experiment):
    if experiment not in globals():
        raise NotImplementedError
    return globals()[experiment].fname

def add_data_path(hparam):
    dataset = hparam['dataset']
    if dataset == 'civilcomments':
        hparam['data_dir'] = '/data/healthy-ml/gobi1/data/WILDS'
    elif dataset == 'clothing1m':
        hparam['data_dir'] = '/data/healthy-ml/gobi1/data/Clothing1M'
    elif dataset.startswith('cifar'):
        hparam['data_dir'] = '/data/healthy-ml/scratch/haoran/data'
    return hparam


class eval_synthetic():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(20)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['MI_Forward'],
            'base_loss': ['ERM', 'GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'],
            'ablate_our_method': [True, False]
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams)]
    

class eval_real(): 
    fname = 'train'
    def __init__(self):
        self.hparams1 = {
            'dataset': ['civilcomments', 'cifar10ns'],
            'hparams_seed': list(range(10)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'val_subset': [4096],
            'noise_type': ['attr_uniform'],
            'noise_mean': [0.75], # doesn't matter for real data as long as > 0
            'algorithm': ['MI_Forward'],
            'transition_mat': ['true'],
            'base_loss': {
                'exp1': ['GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'],
                'exp2': ['ERM']
            },
            'ablate_our_method': {
                'exp1': [False, True],
                'exp2': [False]
            }
        }

        self.hparams2 = {
            'dataset': ['clothing1m'],
            'hparams_seed': list(range(7)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'val_subset': [4096],
            'noise_type': ['attr_uniform'],
            'noise_mean': [0.75], # doesn't matter for real data as long as > 0
            'algorithm': ['MI_Forward'],
            'transition_mat': ['estimated'],
            'base_loss': {
                'exp1': ['GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'],
                'exp2': ['ERM']
            },
            'ablate_our_method': {
                'exp1': [False, True],
                'exp2': [False]
            }
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams1) + combinations(self.hparams2)]

class eval_erm_real():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': ['civilcomments', 'clothing1m', 'cifar10ns'],
            'hparams_seed': list(range(10)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'val_subset': [4096],
            'noise_type': ['attr_uniform'],
            'noise_mean': [0.75], # doesn't matter for real data as long as > 0
            'algorithm': ['MI_Forward'],
            'base_loss': ['ERM'],
            'ablate_our_method': [True]
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams)]

class erm_oracle():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'lsac', 'crime'],
            },
            'hparams_seed': list(range(20)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform'],
            'noise_mean': {
                'exp1': [0.0],
            },
            'algorithm': ['MI_Forward'],
            'base_loss': ['ERM'],
            'ablate_our_method': [True]
        }

    def get_hparams(self):
        return combinations(self.hparams)

class erm_oracle_real():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': ['civilcomments', 'clothing1m', 'cifar10ns'],
            'hparams_seed': list(range(10)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'val_subset': [4096],
            'noise_type': ['attr_uniform'],
            'noise_mean': [0.0],
            'algorithm': ['MI_Forward'],
            'base_loss': ['ERM'],
            'ablate_our_method': [True]
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams)]

class group_peer_baseline():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(20)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['GroupPeer']
        }

    def get_hparams(self):
        return combinations(self.hparams)


class eval_synthetic_est():
    fname = 'train'
    def __init__(self):
        self.hparams1 = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(10)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'transition_mat': ['estimated'],
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['MI_Forward'],
            'base_loss': ['ERM', 'GCE', 'forward', 'backward', 'peer', 'DMI', 'ELR'],
            'ablate_our_method': [True, False]
        }

        self.hparams2 = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(10)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'transition_mat': ['estimated'],
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['MinSuf'],
            'base_loss': ['ERM', 'GCE', 'forward', 'backward', 'peer', 'DMI', 'ELR'],
            'ablate_our_method': [False]
        }

        self.hparams3 = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(10)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'transition_mat': ['estimated'],
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['GroupPeer'],
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams1) + combinations(self.hparams2) + combinations(self.hparams3)]



class multicalibration():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': {
                'exp1': ['adult', 'acs_income', 'crime'],
                'exp2': ['lsac']
            },
            'hparams_seed': list(range(20)),
            'balance_groups': [True],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform', 'attr_label'],
            'noise_mean': {
                'exp1': [0.75],
                'exp2': [0.4],
            },
            'algorithm': ['MC'],
            'base_loss': ['ERM'],
            'ablate_our_method': [ False]
        }

    def get_hparams(self):
        return combinations(self.hparams)

class rebuttal_new_dataset():
    fname = 'train'
    def __init__(self):
        self.hparams = {
            'dataset': ['grades'],
            'hparams_seed': list(range(20)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform'], 
            'noise_mean': [0.0], # real dataset
            'algorithm': {
                'exp1': ['MI_Forward', 'MinSuf'],
                'exp2': ['GroupPeer'],
            },
            'transition_mat': ['true'],
            'base_loss': {
                'exp1': ['ERM', 'GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'],
                'exp2': ['ERM'],
                'exp3': ['ERM', 'GCE', 'forward', 'backward', 'ELR', 'peer', 'DMI'],
            },
            'ablate_our_method': {
                'exp1': [False, True],
                'exp2': [False],
            }
        }

        self.hparams2 = {
            'dataset': ['grades'],
            'hparams_seed': list(range(20)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform'], 
            'noise_mean': [0.0], # real dataset
            'algorithm': {
                'exp1': ['MC']
            },
            'transition_mat': ['true'],
            'base_loss': {
                'exp1': ['ERM']
            },
            'ablate_our_method': {
                'exp1': [False]
            }
        }

        self.hparams3 = {
            'dataset': ['grades'],
            'hparams_seed': list(range(20)),
            'balance_groups': [False],
            'seed': [0, 1], 
            'noise_type': ['attr_uniform'], 
            'noise_mean': [0.0], # real dataset
            'algorithm': {
                'exp1': ['MI_Forward']
            },
            'transition_mat': ['true'],
            'base_loss': {
                'exp1': ['ERM']
            },
            'ablate_our_method': {
                'exp1': [True]
            },
            'oracle': [True]
        }

    def get_hparams(self):
        return [add_data_path(i) for i in combinations(self.hparams)] + [add_data_path(i) for i in combinations(self.hparams2)] + [add_data_path(i) for i in combinations(self.hparams3)]

import numpy as np
import hashlib


def _define_hparam(hparams, hparam_name, default_val, random_val_fn):
    hparams[hparam_name] = (hparams, hparam_name, default_val, random_val_fn)

def seed_hash(*args):
    """
    Derive an integer hash from all args, for use as a random seed.
    """
    args_str = str(args)
    return int(hashlib.md5(args_str.encode("utf-8")).hexdigest(), 16) % (2**31)

def _hparams(algorithm, dataset, random_seed):
    """
    Global registry of hyperparams. Each entry is a (default, random) tuple.
    New algorithms / networks / etc. should add entries here.
    """
    hparams = {}

    def _hparam(name, default_val, random_val_fn):
        """Define a hyperparameter. random_val_fn takes a RandomState and
        returns a random hyperparameter value."""
        assert name not in hparams
        random_state = np.random.RandomState(
            seed_hash(random_seed, name)
        )
        hparams[name] = (default_val, random_val_fn(random_state))

    _hparam('use_sensitive', False, lambda r: r.choice([False]))
    if dataset == 'civilcomments':
        _hparam('batch_size', 32, lambda r: int(2**r.randint(4, 6)))
        _hparam('lr', 1e-5, lambda r: 10**r.uniform(-6, -3))
        _hparam('max_steps', 1500, lambda r:  r.randint(750, 2000))
    elif dataset in ['clothing1m','cifar10ns', 'cifar100ns']:
        _hparam('batch_size', 64, lambda r: int(2**r.randint(4, 7)))
        _hparam('lr', 1e-3, lambda r: 10**r.uniform(-5, -2))
        _hparam('max_steps', 3000, lambda r:  r.randint(2000, 4000))        
    else:
        _hparam('max_steps', 1500, lambda r:  r.randint(750, 2000))
        _hparam('batch_size', 256, lambda r: int(2**r.randint(6, 11)))
        _hparam('lr', 1e-3, lambda r: 10**r.uniform(-5, -2))

    _hparam('group_specific_heads', True, lambda r: r.choice([True]))
    
    _hparam('mlp_depth', 3, lambda r: r.randint(2, 5))
    _hparam('mlp_width', 128, lambda r: r.randint(32, 256))
    _hparam('mlp_dropout', 0.1, lambda r: r.uniform(0, 0.5))

    _hparam('gce_q', 0.7, lambda r: r.uniform(0, 1))
    _hparam('mi_lambda', 1, lambda r: 10**r.uniform(-0.5, 1))
    _hparam('mi_warmup_steps', 30, lambda r: r.randint(20, 100))        
    _hparam('heads_lr', 5e-3, lambda r: 10**r.uniform(-3, -2))
    _hparam('head_update_freq', 3, lambda r: r.randint(1, 8))    
    _hparam('clamp_mi', True, lambda r: r.choice([False, True]))
    _hparam('elr_lambda', 3.0, lambda r: r.uniform(1.0, 5.0))
    _hparam('elr_beta', 0.7, lambda r: r.uniform(0.5, 0.9))
    _hparam('peer_alpha', 1.0, lambda r: r.uniform(0, 2))
    
    _hparam('mc_alpha', 0.1, lambda r: 10**r.uniform(-3, 0))
    _hparam('mc_lambda', 0.1, lambda r: 10**r.uniform(-3, 0))
    _hparam('mc_iters', 100, lambda r: r.randint(50, 200))

    # suf method
    _hparam('suf_p', 1, lambda r: r.choice([1, 2]))
    _hparam('clamp_suf', True, lambda r: r.choice([False, True]))
    
    return hparams

def default_hparams(algorithm, dataset):
    return {a: b for a, (b, c) in _hparams(algorithm, dataset, 0).items()}

def random_hparams(algorithm, dataset, seed):
    return {a: c for a, (b, c) in _hparams(algorithm, dataset, seed).items()}
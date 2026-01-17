import numpy as np
import json
from imblearn.under_sampling import RandomUnderSampler
import torch

def convert_groups(group_list, group_set):
    """
    From multicalibration library
    Convert a list of group indices to a list of lists of indices, where each entry is a list of all indices of 
        data belonging to a certain subgroup.
    """
    subgroups = []
    for i in group_set:
        # Indices of datapoints belonging to subgroup i in numpy
        subgroup_indices = np.where(group_list == i)[0]
        subgroups.append(subgroup_indices)

    return subgroups

def random_subsample(idx, g, seed= 0):
    rs = RandomUnderSampler(sampling_strategy='auto', random_state = seed)    
    return rs.fit_resample(idx.values.reshape(-1, 1), g)[0].squeeze()

def estimate_transition_matrix(ny, y, num_classes):
    mat = np.zeros((num_classes, num_classes))
                
    for true_class in range(num_classes):
        mask_class = y == true_class
        if np.sum(mask_class) > 0:
            noisy_classes = ny[mask_class]
            for noisy_class in range(num_classes):
                mat[true_class, noisy_class] = np.mean(noisy_classes == noisy_class)
    
    return mat

def multiclass_noisify(y, P, rng):
    """ Flip classes according to transition probability matrix T.
    It expects a number between 0 and the number of classes - 1.
    From https://github.com/UCSC-REAL/SimiFeat/blob/main/data/utils.py#L102
    """
    assert P.shape[0] == P.shape[1]
    assert np.max(y) < P.shape[0]

    np.testing.assert_array_almost_equal(P.sum(axis=1), np.ones(P.shape[1]))
    assert (P >= 0.0).all()

    m = y.shape[0]
    new_y = y.copy()

    for idx in np.arange(m):
        i = y[idx]
        flipped = rng.multinomial(1, P[i, :], 1)[0]
        new_y[idx] = np.where(flipped == 1)[0]

    return new_y

def binary_noisify(y, P, rng):
    noisy_y = np.zeros_like(y)
    
    for true_label in [0, 1]:
        mask = y == true_label
        if np.any(mask):
            p_flip = P[true_label, 1 - true_label] 
            flip_mask = rng.random(np.sum(mask)) < p_flip
            noisy_y[mask] = true_label ^ flip_mask  # XOR with flip mask to flip labels
    
    return noisy_y

def noise_label(noise_mat, y, g, rng):
    y = y.copy()
    for g_i in noise_mat:
        mask = (g == g_i)
        if noise_mat[list(noise_mat.keys())[0]].shape[0] > 2:
            y[mask] = multiclass_noisify(y[mask], noise_mat[g_i], rng)
        else:
            y[mask] = binary_noisify(y[mask], noise_mat[g_i], rng)
    return y

class NumpyEncoder(json.JSONEncoder):
    # https://github.com/hmallen/numpyencoder/blob/f8199a61ccde25f829444a9df4b21bcb2d1de8f2/numpyencoder/numpyencoder.py
    """ Custom encoder for numpy data types """
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)

        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)

        elif isinstance(obj, (np.complex_, np.complex64, np.complex128)):
            return {'real': obj.real, 'imag': obj.imag}

        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()

        elif isinstance(obj, np.bool_):
            return bool(obj)

        elif isinstance(obj, np.void):
            return None

        return json.JSONEncoder.default(self, obj)    
    


class _InfiniteSampler(torch.utils.data.Sampler):
    """Wraps another Sampler to yield an infinite stream."""
    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            for batch in self.sampler:
                yield batch

class StratifiedInfiniteSampler(torch.utils.data.Sampler):
    """Stratified sampler that maintains class proportions in each batch."""
    def __init__(self, dataset, batch_size, replacement=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.replacement = replacement
        
        if hasattr(dataset, 'y'):
            self.labels = dataset.y
        else:
            self.labels = []
            for i in range(len(dataset)):
                data = dataset[i]
                if len(data) >= 3:  # x, g, y, ...
                    self.labels.append(data[2].item())
                else:
                    raise ValueError("Dataset items must contain at least (x, g, y)")
        self.labels = np.array(self.labels)
        
        # Get unique classes and their counts
        self.classes, self.class_counts = np.unique(self.labels, return_counts=True)
        self.class_weights = self.class_counts / len(self.labels)
        
        # Create indices for each class
        self.class_indices = {c: np.where(self.labels == c)[0] for c in self.classes}
        
    def __iter__(self):
        while True:
            # Calculate number of samples needed from each class
            class_samples = {c: int(self.batch_size * w) for c, w in zip(self.classes, self.class_weights)}
            
            # Add remaining samples to make up batch_size
            remaining = self.batch_size - sum(class_samples.values())
            if remaining > 0:
                # Distribute remaining samples proportionally
                for c in self.classes:
                    if remaining <= 0:
                        break
                    class_samples[c] += 1
                    remaining -= 1
            
            # Sample from each class
            for c in self.classes:
                indices = self.class_indices[c]
                if self.replacement:
                    selected = np.random.choice(indices, size=class_samples[c], replace=True)
                else:
                    selected = np.random.choice(indices, size=class_samples[c], replace=False)
                for idx in selected:
                    yield idx
            
    def __len__(self):
        raise ValueError("Infinite sampler has no length")

class InfiniteDataLoader:
    def __init__(self, dataset, batch_size, num_workers, stratified=False):
        super().__init__()
        
        # Create a dataset wrapper that includes indices
        class IndexedDataset(torch.utils.data.Dataset):
            def __init__(self, dataset):
                self.dataset = dataset
                
            def __len__(self):
                return len(self.dataset)
                
            def __getitem__(self, idx):
                data = self.dataset[idx]
                # Return the original data plus the index
                return (*data, idx)
        
        indexed_dataset = IndexedDataset(dataset)
        
        if stratified:
            sampler = StratifiedInfiniteSampler(dataset, batch_size)
            batch_sampler = torch.utils.data.BatchSampler(
                sampler,
                batch_size=batch_size,
                drop_last=True
            )
        else:
            sampler = torch.utils.data.RandomSampler(indexed_dataset, replacement=True)
            batch_sampler = torch.utils.data.BatchSampler(
                sampler,
                batch_size=batch_size,
                drop_last=True
            )

        self._infinite_iterator = iter(torch.utils.data.DataLoader(
            indexed_dataset,
            num_workers=num_workers,
            batch_sampler=_InfiniteSampler(batch_sampler)
        ))

    def __iter__(self):
        while True:
            yield next(self._infinite_iterator)

    def __len__(self):
        raise ValueError

def print_row(row, colwidth=10, latex=False):
    if latex:
        sep = " & "
        end_ = "\\\\"
    else:
        sep = "  "
        end_ = ""

    def format_val(x):
        if np.issubdtype(type(x), np.floating):
            x = "{:.4f}".format(x)
        return str(x).ljust(colwidth)[:colwidth]

    print(sep.join([format_val(x) for x in row]), end_)
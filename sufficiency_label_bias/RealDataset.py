from wilds.datasets.civilcomments_dataset import CivilCommentsDataset
import numpy as np
from transformers import BertTokenizer
import torch
from pathlib import Path
import pandas as pd
from torchvision import transforms
from PIL import Image
import torchvision
import os
from sufficiency_label_bias.utils import estimate_transition_matrix

IN_MEAN = [0.485, 0.456, 0.406]
IN_STD = [0.229, 0.224, 0.225]

class Clothing1M():
    SPLITS = ['tr_ny', 'va_ny', 'va', 'te']
    NUM_CLASSES = 14
    def __init__(self, data_dir, split_name, seed):
        self.data_dir = data_dir
        self.df = pd.read_csv(Path(data_dir)/'all_with_face_labels.csv')
        mapping = {
            'tr_ny': 'noisy_train',
            'va_ny': 'noisy_val',
            'va': 'val',
            'te': 'test'
        }
        self.df = self.df[self.df['split'] == mapping[split_name]]

        if split_name == 'tr_ny':
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )
        
        self.transition_mat = { # dummy transition matrix
            0: np.eye(14),
            1: np.eye(14)
        }

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        idx = int(idx)
        row = self.df.iloc[idx]
        path = row['filename']
        img_path = Path(self.data_dir)/path
        image = Image.open(img_path)
        return self.transform(image.convert('RGB')), int(row['face']), int(row['label'])
        

class CivilComments():    
    SPLITS = ['tr', 'tr_ny', 'va_ny', 'te_ny', 'va', 'te']
    NUM_CLASSES = 2
    def __init__(self, data_dir, split_name, seed):
        self.ds = CivilCommentsDataset(root_dir = data_dir)
        split_val = {
            'tr': 0, # clean train, used for oracle
            'tr_ny': 0,
            'va_ny': 1,
            'te_ny': 2,
            'va': 1,
            'te': 2
        }
        rng = np.random.default_rng(seed)
        mask = self.ds.split_array == split_val[split_name]
        # soft_labels = self.ds._metadata_df['severe_toxicity'].values[mask]
        soft_labels = self.ds._metadata_df['toxicity'].values[mask]
        hard_labels = self.ds._y_array.numpy()[mask]

        a_idx = self.ds._metadata_fields.index('identity_any')

        self.a = 1 - self.ds._metadata_array[mask, a_idx]               
        
        if split_name.endswith('ny'):
            self.y = rng.random(len(soft_labels)) < soft_labels
            self.transition_mat = {}

            for a in np.unique(self.a):
                mask_a = self.a == a
                y_a = self.y[mask_a]
                hard_labels_a = hard_labels[mask_a]
                
                p_y1_given_y0 = np.mean(y_a[hard_labels_a == 0])
                p_y0_given_y1 = 1 - np.mean(y_a[hard_labels_a == 1])
                
                self.transition_mat[a] = np.array([
                    [1 - p_y1_given_y0, p_y1_given_y0],
                    [p_y0_given_y1, 1 - p_y0_given_y1]
                ])
        else:
            self.y = hard_labels
            self.transition_mat = {}
            for a in np.unique(self.a):
                self.transition_mat[a] = np.array([
                    [1, 0],
                    [0, 1]
                ])

        self.x = np.array(self.ds._text_array)[mask].tolist()
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.x[idx],
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        for k in encoding.keys():
            encoding[k] = encoding[k].squeeze(0)

        return encoding, int(self.a[idx]), int(self.y[idx])
    
    
class CIFAR10NS():
    SKEWED_CLASSES = list(range(1, 3, 2))
    SPLITS = ['tr', 'tr_ny', 'va_ny', 'va', 'te']
    NUM_CLASSES = 10
    def __init__(self, data_dir, split_name, seed):
        self.split_name = split_name
        self.rng = np.random.default_rng(seed)
        if split_name.startswith('tr'):
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )

        if 'tr' in split_name or 'va' in split_name:
            self.ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
            self.noisy_y = torch.load(Path(__file__).parent.resolve()/'datasets/CIFAR-10_human.pt')['worse_label']
        else:
            self.ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True)

        self.y = np.array(self.ds.targets)
        
        self.a = np.zeros(len(self.ds))
        for idx in range(len(self.ds)):
            y = self.y[idx]
            is_skewed = y in self.SKEWED_CLASSES 
            if is_skewed:
                # 95% color, 5% grayscale for skewed classes
                self.a[idx] = 1 if self.rng.random() < 0.95 else 0
            else:
                # 95% grayscale, 5% color for non-skewed classes
                self.a[idx] = 1 if self.rng.random() < 0.05 else 0

        if 'ny' in split_name:
            self.transition_mat = {}
            for a in [0, 1]: 
                mask_a = self.a == a
                y_a = self.y[mask_a]
                noisy_y_a = self.noisy_y[mask_a]
                self.transition_mat[a] = estimate_transition_matrix(noisy_y_a, y_a, self.NUM_CLASSES)
        else:
            self.transition_mat = {}
            for a in [0, 1]:
                self.transition_mat[a] = np.array([
                    [1, 0],
                    [0, 1]
                ])
        
    def _to_grayscale(self, img):
        return transforms.functional.rgb_to_grayscale(img, num_output_channels=3)
        
    def __len__(self):
        return len(self.ds)
    
    def __getitem__(self, idx):
        x, y = self.ds[idx]
        
        if self.a[idx] == 0:
            x = self._to_grayscale(x)
        
        x = self.transform(x)
        
        if 'ny' in self.split_name:
            return x, int(self.a[idx]), int(self.noisy_y[idx])
        else:
            return x, int(self.a[idx]), int(y)

class CIFAR100NS(CIFAR10NS):
    SKEWED_CLASSES = list(range(1, 5, 2))
    NUM_CLASSES = 100
    
    def __init__(self, data_dir, split_name, seed):
        self.split_name = split_name
        self.rng = np.random.default_rng(seed)
        if split_name == 'tr_ny':
            self.transform = transforms.Compose(
                [
                    transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.33)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(IN_MEAN, IN_STD)
                ]
            )

        if 'tr' in split_name or 'va' in split_name:
            self.ds = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True)
            self.noisy_y = torch.load(Path(__file__).parent.resolve()/'datasets/CIFAR-100_human.pt')['noisy_label']
        else:
            self.ds = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True)

        self.y = np.array(self.ds.targets)
        
        self.a = np.zeros(len(self.ds))
        for idx in range(len(self.ds)):
            y = self.y[idx]
            is_skewed = y in self.SKEWED_CLASSES
            if is_skewed:
                # 95% color, 5% grayscale for skewed classes
                self.a[idx] = 1 if self.rng.random() < 0.95 else 0
            else:
                # 95% grayscale, 5% color for non-skewed classes
                self.a[idx] = 1 if self.rng.random() < 0.05 else 0

        if 'ny' in split_name:
            self.transition_mat = {}
            for a in [0, 1]: 
                mask_a = self.a == a
                y_a = self.y[mask_a]
                noisy_y_a = self.noisy_y[mask_a]
                
                mat = np.zeros((self.NUM_CLASSES, self.NUM_CLASSES))
                
                for true_class in range(self.NUM_CLASSES):
                    mask_class = y_a == true_class
                    if np.sum(mask_class) > 0:
                        noisy_classes = noisy_y_a[mask_class]
                        for noisy_class in range(self.NUM_CLASSES):
                            mat[true_class, noisy_class] = np.mean(noisy_classes == noisy_class)
                
                self.transition_mat[a] = mat

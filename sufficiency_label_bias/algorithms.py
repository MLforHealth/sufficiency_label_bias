import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
import copy
import numpy as np
from sufficiency_label_bias import models
from sklearn.linear_model import LogisticRegression

ALGORITHMS = [
    'MI_Forward',
    'MinSuf',
    'GroupPeer',
    'MC'
]

def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]


def get_network(dataset_name, num_classes, input_size, hparams):
    if dataset_name == 'civilcomments':
        return models.BERT(num_classes)
    elif dataset_name in ['clothing1m', 'cifar10ns', 'cifar100ns']:
        return models.ResNet18(num_classes)
    else:
        return models.MLP(input_size, num_classes, hparams)

class elr_loss(nn.Module):
    def __init__(self, num_examp, num_classes=10, lambda_=3, beta=0.7):
        """Early Learning Regularization. https://github.com/shengliu66/ELR
        Parameters
        * `num_examp` Total number of training examples.
        * `num_classes` Number of classes in the classification problem.
        * `lambda_` Regularization strength; must be a positive float, controlling the strength of the ELR.
        * `beta` Temporal ensembling momentum for target estimation.
        """
        super(elr_loss, self).__init__()
        self.num_classes = num_classes
        self.USE_CUDA = torch.cuda.is_available()
        self.target = torch.zeros(num_examp, self.num_classes).cuda() if self.USE_CUDA else torch.zeros(num_examp, self.num_classes)
        self.beta = beta
        self.lambda_ = lambda_
        

    def forward(self, index, output, label):
        """Early Learning Regularization.
        Args
        * `index` Training sample index, due to training set shuffling, index is used to track training examples in different iterations.
        * `output` Model's logits, same as PyTorch provided loss functions.
        * `label` Labels, same as PyTorch provided loss functions.
        """
        y_pred = F.softmax(output, dim=1)
        y_pred = torch.clamp(y_pred, 1e-4, 1.0-1e-4)
        y_pred_ = y_pred.data.detach()
        self.target[index] = self.beta * self.target[index] + (1-self.beta) * ((y_pred_)/(y_pred_).sum(dim=1, keepdim=True))
        ce_loss = F.cross_entropy(output, label)
        elr_reg = ((1-(self.target[index] * y_pred).sum(dim=1)).log()).mean()
        final_loss = ce_loss + self.lambda_ * elr_reg
        return final_loss

class ERM(nn.Module):
    def __init__(self, dataset_name, num_classes, input_size, hparams, transition_matrix):
        super().__init__()
        self.hparams = hparams
        self.network = get_network(dataset_name, num_classes, input_size, hparams)
        self.transition_matrix = transition_matrix
        self.loss = torch.nn.CrossEntropyLoss(reduction="none")
        self.optimizer = torch.optim.Adam(
                self.network.parameters(),
                lr=hparams['lr']
        )

    def update(self, minibatch, step):
        all_x, all_g, all_ny, _ = minibatch
        logits = self.network(all_x)
        loss = self.loss(logits, all_ny).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item()}
    
    def predict(self, x, g = None):
        return self.network(x)
        
class MI_Forward(ERM):
    def __init__(self, dataset_name, num_classes, input_size, hparams, transition_matrix, num_train_examples):
        super().__init__(dataset_name, num_classes, input_size, hparams, transition_matrix)
        if hparams['ablate_our_method']:
            self.lam = 0
        else:
            self.lam = hparams['mi_lambda']
        self.warmup_steps = hparams.get('mi_warmup_steps', 0)
        self.head_update_freq = hparams.get('head_update_freq', 10)
        self.eps = 1e-7
        self.T_inv = {}
        for g in transition_matrix:
            self.T_inv[g] = torch.linalg.inv(torch.from_numpy(transition_matrix[g]).float())
            
        self.num_classes = num_classes
        self.num_groups = len([g for g in transition_matrix if g != 'marginal'])
        self.group_specific = hparams.get("group_specific_heads", False)
        
        self.y_on_z_head = nn.Linear(num_classes, num_classes)

        if hparams['base_loss'] == 'GCE':
            self.pred_loss = self.gce
        elif hparams['base_loss'] == 'backward':
            self.pred_loss = lambda x: self._backward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'forward':
            self.pred_loss = lambda x: self._forward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'ERM':
            self.pred_loss = self._erm
        elif hparams['base_loss'] == 'ELR':
            self.elr_loss_fn = elr_loss(
                num_examp=num_train_examples,
                num_classes=num_classes,
                lambda_=hparams['elr_lambda'],
                beta=hparams['elr_beta']
            )
            self.pred_loss = self.elr
        elif hparams['base_loss'] == 'peer':
            self.peer_alpha = hparams['peer_alpha']
            self.pred_loss = self.peer
        elif hparams['base_loss'] == 'DMI':
            self.pred_loss = self.dmi
        else:
            raise ValueError(f"Invalid base loss: {hparams['base_loss']}")

        if self.group_specific:
            self.y_on_z_a_heads = nn.ModuleDict({
                str(g): nn.Linear(num_classes, num_classes) for g in range(self.num_groups)
            })
        else:
            self.y_on_z_a_head = nn.Linear(num_classes + 1, num_classes)

        heads_params = list(self.y_on_z_head.parameters())
        if self.group_specific:
            for head in self.y_on_z_a_heads.values():
                heads_params += list(head.parameters())
        else:
            heads_params += list(self.y_on_z_a_head.parameters())

        self.heads_optimizer = torch.optim.Adam(
            heads_params,
            lr=hparams.get('heads_lr', hparams['lr'])
        )
    
    def _erm(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.loss(logits, noisy_y).mean()
    
    def elr(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.elr_loss_fn(indices, logits, noisy_y)
    
    def dmi(self, inputs):
        logits, noisy_y, _, _ = inputs 
        probs = F.softmax(logits, dim=1)   
        one_hot = F.one_hot(noisy_y, num_classes=self.num_classes).float()  
        U = probs.t().matmul(one_hot) / probs.size(0)  
        sign, logabsdet = torch.slogdet(U)
        return -logabsdet  
    
    def _backward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        all_losses = -torch.log(probs.clamp(min=self.eps))

        corrected = torch.zeros_like(all_losses)
        if use_marginal:
            Tinv = self.T_inv['marginal'].to(all_losses.device)
            corrected = (Tinv @ all_losses.T).T
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    Tinv = self.T_inv[g.item()].to(all_losses.device)  
                    corrected[mask] = (Tinv @ all_losses[mask].T).T

        return corrected[torch.arange(len(noisy_y), device=probs.device), noisy_y].mean()
    
    def _forward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        
        noisy_probs = torch.zeros_like(probs)
        
        if use_marginal:
            T = torch.from_numpy(self.transition_matrix['marginal']).float().to(probs.device)
            noisy_probs = torch.matmul(probs, T)
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    T = torch.from_numpy(self.transition_matrix[g.item()]).float().to(probs.device)
                    noisy_probs[mask] = torch.matmul(probs[mask], T)
        
        return F.nll_loss(torch.log(noisy_probs.clamp(min=self.eps)), noisy_y)
    
    def peer(self, inputs):
        logits, noisy_y, groups, _ = inputs                        # unpack
        ce_true = F.cross_entropy(logits, noisy_y, reduction='none')

        with torch.no_grad():
            perm = torch.randperm(noisy_y.size(0), device=noisy_y.device)
        peer_y = noisy_y[perm]

        ce_peer = F.cross_entropy(logits, peer_y, reduction='none')
        loss = ce_true - self.peer_alpha * ce_peer
        return loss.mean()
    
    def gce(self, inputs):
        logits, noisy_y, groups, _ = inputs  
        preds = F.softmax(logits, dim = 1)
        target_preds = preds.gather(1, noisy_y.unsqueeze(1)).squeeze(1)
        loss = (1 - target_preds**self.hparams['gce_q']) / self.hparams['gce_q']
        return loss.mean()
    
    def calc_loss(self, logits, all_g, all_ny, step, indices=None):
        pred_loss = self.pred_loss([logits, all_ny, all_g, indices])

        if step < self.warmup_steps:
            return pred_loss, torch.tensor(0.0, device=pred_loss.device)
        
        z = logits
        y_on_z_pred = torch.softmax(self.y_on_z_head(z), dim=1)

        if self.group_specific:
            y_on_z_a_pred = torch.zeros_like(y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    y_on_z_a_pred[mask] = torch.softmax(head(z[mask]), dim=1)
        else:
            z_a = torch.cat([z, all_g.float().unsqueeze(1)], dim=1)
            y_on_z_a_pred = torch.softmax(self.y_on_z_a_head(z_a), dim=1)
        
        h_y_on_z = self._backward_ce(y_on_z_pred, all_ny, all_g)
        h_y_on_z_a = self._backward_ce(y_on_z_a_pred, all_ny, all_g)

        if self.hparams['clamp_mi']:
            mi_diff = torch.clamp(h_y_on_z, min = 0, max = np.log(self.num_classes)) - torch.clamp(h_y_on_z_a, min = 0, max = np.log(self.num_classes))
            mi_diff = torch.clamp(mi_diff, min = 0, max = np.log(self.num_classes))
        else:
            mi_diff = h_y_on_z - h_y_on_z_a

        return pred_loss, mi_diff
        
    def update_heads(self, logits, all_g, ny):
        z = logits
        raw_y_on_z_pred = self.y_on_z_head(z)

        if self.group_specific:
            raw_y_on_z_a_pred = torch.zeros_like(raw_y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    raw_y_on_z_a_pred[mask] = head(z[mask])
        else:
            z_a = torch.cat([z, all_g.float().unsqueeze(1)], dim=1)
            raw_y_on_z_a_pred = self.y_on_z_a_head(z_a)

        loss_y_on_z = self._forward_ce(raw_y_on_z_pred, ny, all_g)
        loss_y_on_z_a = self._forward_ce(raw_y_on_z_a_pred, ny, all_g)
        
        total_head_loss = loss_y_on_z + loss_y_on_z_a  
        return total_head_loss

    def update(self, minibatch, step):
        # if self.hparams['base_loss'] == 'ERM':
        #     return super().update(minibatch, step)
        
        all_x, all_g, all_ny, indices = minibatch
            
        logits = self.network(all_x)
        
        head_loss = torch.tensor(0.0, device=logits.device)

        if self.lam > 0: 
            for i in range(self.head_update_freq):
                head_loss = self.update_heads(logits.detach(), all_g, all_ny)
                self.heads_optimizer.zero_grad()
                head_loss.backward()
                self.heads_optimizer.step()
            
            pred_loss, mi_loss = self.calc_loss(logits, all_g, all_ny, step, indices)
            loss = pred_loss + self.lam * mi_loss
        else: 
            pred_loss = self.pred_loss([logits, all_ny, all_g, indices])
            mi_loss = torch.tensor(0.0, device=pred_loss.device)
            loss = pred_loss

        self.optimizer.zero_grad()
        loss.backward()       
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0) 
        self.optimizer.step()

        return {'pred_loss': pred_loss.item(), 'mi_loss': mi_loss.item(), 'head_loss': head_loss.item()}


class MI_Forward2(ERM):
    def __init__(self, dataset_name, num_classes, input_size, hparams, transition_matrix, num_train_examples):
        super().__init__(dataset_name, num_classes, input_size, hparams, transition_matrix)
        if hparams['ablate_our_method']:
            self.lam = 0
        else:
            self.lam = hparams['mi_lambda']
        self.warmup_steps = hparams.get('mi_warmup_steps', 0)
        self.head_update_freq = hparams.get('head_update_freq', 10)
        self.eps = 1e-7
        self.T_inv = {}
        for g in transition_matrix:
            self.T_inv[g] = torch.linalg.inv(torch.from_numpy(transition_matrix[g]).float())
            
        self.num_classes = num_classes
        self.num_groups = len([g for g in transition_matrix if g != 'marginal'])
        self.group_specific = hparams.get("group_specific_heads", False)
        
        self.y_on_z_head = nn.Linear(num_classes, num_classes)

        if hparams['base_loss'] == 'GCE':
            self.pred_loss = self.gce
        elif hparams['base_loss'] == 'backward':
            self.pred_loss = lambda x: self._backward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'forward':
            self.pred_loss = lambda x: self._forward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'ERM':
            self.pred_loss = self._erm
        elif hparams['base_loss'] == 'ELR':
            self.elr_loss_fn = elr_loss(
                num_examp=num_train_examples,
                num_classes=num_classes,
                lambda_=hparams['elr_lambda'],
                beta=hparams['elr_beta']
            )
            self.pred_loss = self.elr
        elif hparams['base_loss'] == 'peer':
            self.peer_alpha = hparams['peer_alpha']
            self.pred_loss = self.peer
        elif hparams['base_loss'] == 'DMI':
            self.pred_loss = self.dmi
        else:
            raise ValueError(f"Invalid base loss: {hparams['base_loss']}")

        if self.group_specific:
            self.y_on_z_a_heads = nn.ModuleDict({
                str(g): nn.Linear(num_classes, num_classes) for g in range(self.num_groups)
            })
        else:
            self.y_on_z_a_head = nn.Linear(num_classes + 1, num_classes)

        heads_params = list(self.y_on_z_head.parameters())
        if self.group_specific:
            for head in self.y_on_z_a_heads.values():
                heads_params += list(head.parameters())
        else:
            heads_params += list(self.y_on_z_a_head.parameters())

        self.heads_optimizer = torch.optim.Adam(
            heads_params,
            lr=hparams.get('heads_lr', hparams['lr'])
        )
    
    def _erm(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.loss(logits, noisy_y).mean()
    
    def elr(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.elr_loss_fn(indices, logits, noisy_y)
    
    def dmi(self, inputs):
        logits, noisy_y, _, _ = inputs 
        probs = F.softmax(logits, dim=1)   
        one_hot = F.one_hot(noisy_y, num_classes=self.num_classes).float()  
        U = probs.t().matmul(one_hot) / probs.size(0)  
        sign, logabsdet = torch.slogdet(U)
        return -logabsdet  
    
    def _backward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        all_losses = -torch.log(probs.clamp(min=self.eps))

        corrected = torch.zeros_like(all_losses)
        if use_marginal:
            Tinv = self.T_inv['marginal'].to(all_losses.device)
            corrected = (Tinv @ all_losses.T).T
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    Tinv = self.T_inv[g.item()].to(all_losses.device)  
                    corrected[mask] = (Tinv @ all_losses[mask].T).T

        return corrected[torch.arange(len(noisy_y), device=probs.device), noisy_y].mean()
    
    def _forward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        
        noisy_probs = torch.zeros_like(probs)
        
        if use_marginal:
            T = torch.from_numpy(self.transition_matrix['marginal']).float().to(probs.device)
            noisy_probs = torch.matmul(probs, T)
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    T = torch.from_numpy(self.transition_matrix[g.item()]).float().to(probs.device)
                    noisy_probs[mask] = torch.matmul(probs[mask], T)
        
        return F.nll_loss(torch.log(noisy_probs.clamp(min=self.eps)), noisy_y)
    
    def peer(self, inputs):
        logits, noisy_y, groups, _ = inputs                        # unpack
        ce_true = F.cross_entropy(logits, noisy_y, reduction='none')

        with torch.no_grad():
            perm = torch.randperm(noisy_y.size(0), device=noisy_y.device)
        peer_y = noisy_y[perm]

        ce_peer = F.cross_entropy(logits, peer_y, reduction='none')
        loss = ce_true - self.peer_alpha * ce_peer
        return loss.mean()
    
    def gce(self, inputs):
        logits, noisy_y, groups, _ = inputs  
        preds = F.softmax(logits, dim = 1)
        target_preds = preds.gather(1, noisy_y.unsqueeze(1)).squeeze(1)
        loss = (1 - target_preds**self.hparams['gce_q']) / self.hparams['gce_q']
        return loss.mean()
    
    def calc_loss(self, logits, all_g, all_ny, step, indices=None):
        pred_loss = self.pred_loss([logits, all_ny, all_g, indices])

        if step < self.warmup_steps:
            return pred_loss, torch.tensor(0.0, device=pred_loss.device)
        
        y_on_z_pred = self.y_on_z_head(logits)

        if self.group_specific:
            y_on_z_a_pred = torch.zeros_like(y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    y_on_z_a_pred[mask] = head(logits[mask])
        else:
            z_a = torch.cat([logits, all_g.float().unsqueeze(1)], dim=1)
            y_on_z_a_pred = self.y_on_z_a_head(z_a)
        
        h_y_on_z = self._backward_ce(y_on_z_pred, all_ny, all_g)
        h_y_on_z_a = self._backward_ce(y_on_z_a_pred, all_ny, all_g)

        if self.hparams['clamp_mi']:
            mi_diff = torch.clamp(h_y_on_z, min = 0, max = np.log(self.num_classes)) - torch.clamp(h_y_on_z_a, min = 0, max = np.log(self.num_classes))
            mi_diff = torch.clamp(mi_diff, min = 0, max = np.log(self.num_classes))
        else:
            mi_diff = h_y_on_z - h_y_on_z_a

        return pred_loss, mi_diff
        
    def update_heads(self, logits, all_g, ny):
        z = logits
        raw_y_on_z_pred = self.y_on_z_head(z)

        if self.group_specific:
            raw_y_on_z_a_pred = torch.zeros_like(raw_y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    raw_y_on_z_a_pred[mask] = head(z[mask])
        else:
            z_a = torch.cat([z, all_g.float().unsqueeze(1)], dim=1)
            raw_y_on_z_a_pred = self.y_on_z_a_head(z_a)

        loss_y_on_z = self._forward_ce(raw_y_on_z_pred, ny, all_g)
        loss_y_on_z_a = self._forward_ce(raw_y_on_z_a_pred, ny, all_g)
        
        total_head_loss = loss_y_on_z + loss_y_on_z_a  
        return total_head_loss

    def update(self, minibatch, step):
        # if self.hparams['base_loss'] == 'ERM':
        #     return super().update(minibatch, step)
        
        all_x, all_g, all_ny, indices = minibatch
            
        logits = self.network(all_x)
        
        head_loss = torch.tensor(0.0, device=logits.device)

        if self.lam > 0: 
            for i in range(self.head_update_freq):
                head_loss = self.update_heads(logits.detach(), all_g, all_ny)
                self.heads_optimizer.zero_grad()
                head_loss.backward()
                self.heads_optimizer.step()
            
            pred_loss, mi_loss = self.calc_loss(logits, all_g, all_ny, step, indices)
            loss = pred_loss + self.lam * mi_loss
        else: 
            pred_loss = self.pred_loss([logits, all_ny, all_g, indices])
            mi_loss = torch.tensor(0.0, device=pred_loss.device)
            loss = pred_loss

        self.optimizer.zero_grad()
        loss.backward()       
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0) 
        self.optimizer.step()

        return {'pred_loss': pred_loss.item(), 'mi_loss': mi_loss.item(), 'head_loss': head_loss.item()}



class MinSuf(ERM):
    def __init__(self, dataset_name, num_classes, input_size, hparams, transition_matrix, num_train_examples):
        super().__init__(dataset_name, num_classes, input_size, hparams, transition_matrix)
        if hparams['ablate_our_method']:
            self.lam = 0
        else:
            self.lam = hparams['mi_lambda']
        self.warmup_steps = hparams.get('mi_warmup_steps', 0)
        self.head_update_freq = hparams.get('head_update_freq', 10)
        self.eps = 1e-7
        self.T_inv = {}
        for g in transition_matrix:
            self.T_inv[g] = torch.linalg.inv(torch.from_numpy(transition_matrix[g]).float())
            
        self.num_classes = num_classes
        self.num_groups = len([g for g in transition_matrix if g != 'marginal'])
        self.group_specific = hparams.get("group_specific_heads", False)
        
        self.y_on_z_head = nn.Linear(num_classes, num_classes)

        if hparams['base_loss'] == 'GCE':
            self.pred_loss = self.gce
        elif hparams['base_loss'] == 'backward':
            self.pred_loss = lambda x: self._backward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'forward':
            self.pred_loss = lambda x: self._forward_ce(*x[:3], use_marginal = True)
        elif hparams['base_loss'] == 'ERM':
            self.pred_loss = self._erm
        elif hparams['base_loss'] == 'ELR':
            self.elr_loss_fn = elr_loss(
                num_examp=num_train_examples,
                num_classes=num_classes,
                lambda_=hparams['elr_lambda'],
                beta=hparams['elr_beta']
            )
            self.pred_loss = self.elr
        elif hparams['base_loss'] == 'peer':
            self.peer_alpha = hparams['peer_alpha']
            self.pred_loss = self.peer
        elif hparams['base_loss'] == 'DMI':
            self.pred_loss = self.dmi
        else:
            raise ValueError(f"Invalid base loss: {hparams['base_loss']}")

        if self.group_specific:
            self.y_on_z_a_heads = nn.ModuleDict({
                str(g): nn.Linear(num_classes, num_classes) for g in range(self.num_groups)
            })
        else:
            self.y_on_z_a_head = nn.Linear(num_classes + 1, num_classes)

        heads_params = list(self.y_on_z_head.parameters())
        if self.group_specific:
            for head in self.y_on_z_a_heads.values():
                heads_params += list(head.parameters())
        else:
            heads_params += list(self.y_on_z_a_head.parameters())

        self.heads_optimizer = torch.optim.Adam(
            heads_params,
            lr=hparams.get('heads_lr', hparams['lr'])
        )
    
    def _erm(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.loss(logits, noisy_y).mean()
    
    def elr(self, inputs):
        logits, noisy_y, groups, indices = inputs
        return self.elr_loss_fn(indices, logits, noisy_y)
    
    def dmi(self, inputs):
        logits, noisy_y, _, _ = inputs 
        probs = F.softmax(logits, dim=1)   
        one_hot = F.one_hot(noisy_y, num_classes=self.num_classes).float()  
        U = probs.t().matmul(one_hot) / probs.size(0)  
        sign, logabsdet = torch.slogdet(U)
        return -logabsdet  
    
    def _backward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        all_losses = -torch.log(probs.clamp(min=self.eps))

        corrected = torch.zeros_like(all_losses)
        if use_marginal:
            Tinv = self.T_inv['marginal'].to(all_losses.device)
            corrected = (Tinv @ all_losses.T).T
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    Tinv = self.T_inv[g.item()].to(all_losses.device)  
                    corrected[mask] = (Tinv @ all_losses[mask].T).T

        return corrected[torch.arange(len(noisy_y), device=probs.device), noisy_y].mean()
    
    def _forward_ce(self, logits, noisy_y, groups, use_marginal = False):
        probs = F.softmax(logits, dim = 1)
        
        noisy_probs = torch.zeros_like(probs)
        
        if use_marginal:
            T = torch.from_numpy(self.transition_matrix['marginal']).float().to(probs.device)
            noisy_probs = torch.matmul(probs, T)
        else:
            for g in torch.unique(groups):
                mask = (groups == g)
                if mask.any():
                    T = torch.from_numpy(self.transition_matrix[g.item()]).float().to(probs.device)
                    noisy_probs[mask] = torch.matmul(probs[mask], T)
        
        return F.nll_loss(torch.log(noisy_probs.clamp(min=self.eps)), noisy_y)
    
    def peer(self, inputs):
        logits, noisy_y, groups, _ = inputs
        ce_true = F.cross_entropy(logits, noisy_y, reduction='none')

        with torch.no_grad():
            perm = torch.randperm(noisy_y.size(0), device=noisy_y.device)
        peer_y = noisy_y[perm]

        ce_peer = F.cross_entropy(logits, peer_y, reduction='none')
        loss = ce_true - self.peer_alpha * ce_peer
        return loss.mean()
    
    def gce(self, inputs):
        logits, noisy_y, groups, _ = inputs  
        preds = F.softmax(logits, dim = 1)
        target_preds = preds.gather(1, noisy_y.unsqueeze(1)).squeeze(1)
        loss = (1 - target_preds**self.hparams['gce_q']) / self.hparams['gce_q']
        return loss.mean()
    
    def calc_loss(self, logits, all_g, all_ny, step, indices=None):
        pred_loss = self.pred_loss([logits, all_ny, all_g, indices])

        if step < self.warmup_steps:
            return pred_loss, torch.tensor(0.0, device=pred_loss.device)
        
        z = logits
        y_on_z_pred = torch.softmax(self.y_on_z_head(z), dim=1)

        if self.group_specific:
            y_on_z_a_pred = torch.zeros_like(y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    y_on_z_a_pred[mask] = torch.softmax(head(z[mask]), dim=1)
        else:
            z_a = torch.cat([z, all_g.float().unsqueeze(1)], dim=1)
            y_on_z_a_pred = torch.softmax(self.y_on_z_a_head(z_a), dim=1)

        suf_loss = torch.tensor(0.0, device=logits.device)
        p = self.hparams['suf_p']
        
        marginal_posterior = y_on_z_pred
        group_posteriors = y_on_z_a_pred
        
        for g in torch.unique(all_g):
            mask = (all_g == g)
            if not mask.any():
                continue
                
            g = int(g.item())
            
            T_g_inv = self.T_inv[g].float().to(logits.device)
            T_inv = self.T_inv['marginal'].float().to(logits.device)
            
            posterior_shift_1 = (T_g_inv.T @ group_posteriors[mask].T).T
            # posterior_shift_2 = (T_g_inv.T @ marginal_posterior[mask].T).T
            # noise_mismatch_1 = (T_g_inv.T @ marginal_posterior[mask].T).T
            noise_mismatch_2 = (T_inv.T @ marginal_posterior[mask].T).T

            if self.hparams['clamp_suf']:
                posterior_shift_1 = F.softmax(posterior_shift_1, dim=1)
                # posterior_shift_2 = F.softmax(posterior_shift_2, dim=1)
                # noise_mismatch_1 = F.softmax(noise_mismatch_1, dim=1)
                noise_mismatch_2 = F.softmax(noise_mismatch_2, dim=1)
            
            combined = posterior_shift_1 - noise_mismatch_2
            combined = combined.abs().pow(p).sum(dim = 1).mean()
            group_loss = (combined/self.num_classes).pow(1.0/p)
            
            suf_loss += group_loss * mask.float().mean()

        return pred_loss, suf_loss
        
    def update_heads(self, logits, all_g, ny):
        z = logits
        raw_y_on_z_pred = self.y_on_z_head(z)

        if self.group_specific:
            raw_y_on_z_a_pred = torch.zeros_like(raw_y_on_z_pred)
            for g in torch.unique(all_g):
                mask = (all_g == g)
                if mask.any():
                    head = self.y_on_z_a_heads[str(int(g.item()))]
                    raw_y_on_z_a_pred[mask] = head(z[mask])
        else:
            z_a = torch.cat([z, all_g.float().unsqueeze(1)], dim=1)
            raw_y_on_z_a_pred = self.y_on_z_a_head(z_a)

        loss_y_on_z = F.cross_entropy(raw_y_on_z_pred, ny)
        loss_y_on_z_a = F.cross_entropy(raw_y_on_z_a_pred, ny)
        
        total_head_loss = loss_y_on_z + loss_y_on_z_a  
        return total_head_loss

    def update(self, minibatch, step):        
        all_x, all_g, all_ny, indices = minibatch
            
        logits = self.network(all_x)
        
        head_loss = torch.tensor(0.0, device=logits.device)

        if self.lam > 0: 
            for i in range(self.head_update_freq):
                head_loss = self.update_heads(logits.detach(), all_g, all_ny)
                self.heads_optimizer.zero_grad()
                head_loss.backward()
                self.heads_optimizer.step()
            
            pred_loss, mi_loss = self.calc_loss(logits, all_g, all_ny, step, indices)
            loss = pred_loss + self.lam * mi_loss
        else: 
            pred_loss = self.pred_loss([logits, all_ny, all_g, indices])
            mi_loss = torch.tensor(0.0, device=pred_loss.device)
            loss = pred_loss

        self.optimizer.zero_grad()
        loss.backward()       
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0) 
        self.optimizer.step()

        return {'pred_loss': pred_loss.item(), 'mi_loss': mi_loss.item(), 'head_loss': head_loss.item()}


class GroupPeer(ERM):
    def __init__(self, dataset_name, num_classes, input_size,
                 hparams, transition_matrix, *args, **kwargs):
        super().__init__(dataset_name, num_classes, input_size,
                         hparams, transition_matrix)
        
        assert num_classes == 2

        self.peer_alpha = hparams.get('peer_alpha', 1.0)

        self.deltas = {}
        for g, T in transition_matrix.items():
            if g == 'marginal':
                continue
            T = np.asarray(T, dtype=float)
            n_minus, n_plus = T[1, 0], T[0, 1]
            self.deltas[g] = max(1e-4, 1.0 - n_minus - n_plus)   # clamp

    @staticmethod
    def _choose_peer_idx(groups: torch.Tensor) -> torch.Tensor:
        peer = torch.empty_like(groups, dtype=torch.long)
        for g in torch.unique(groups):
            idx = (groups == g).nonzero(as_tuple=True)[0]
            perm = idx[torch.randperm(idx.size(0), device=groups.device)]
            peer[idx] = perm
        return peer

    def _gw_peer_loss(self, logits, noisy_y, groups):
        ce_true = F.cross_entropy(logits, noisy_y, reduction='none')

        peer_idx = self._choose_peer_idx(groups)
        ce_peer = F.cross_entropy(logits, noisy_y[peer_idx], reduction='none')

        delta_vec = torch.tensor([self.deltas[int(g.item())] for g in groups],
                                 device=logits.device, dtype=logits.dtype)

        return ((ce_true - self.peer_alpha * ce_peer) / delta_vec).mean()

    def update(self, minibatch, step):
        all_x, all_g, all_ny, _ = minibatch

        logits = self.network(all_x)
        loss   = self._gw_peer_loss(logits, all_ny, all_g)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item()}

class MC(nn.Module):
    def __init__(self, dataset_name: str, num_classes: int, input_size: int,
                 hparams: dict, transition_matrix: dict, *args, **kwargs):
        super().__init__()
        self.hparams = hparams
        self.num_classes = num_classes

        # Base prediction network and optimiser (identical to ERM).
        self.network = get_network(dataset_name, num_classes, input_size, hparams)
        self.loss = nn.CrossEntropyLoss(reduction="none")
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=hparams['lr'])

        # Cache inverses of the per-group transition matrices.
        self.T_inv = {}
        for g, T in transition_matrix.items():
            if g == 'marginal':
                # Skip the marginal matrix (not needed here).
                continue
            self.T_inv[g] = torch.linalg.inv(torch.tensor(T, dtype=torch.float32))

        self._eps = 1e-8 

    @torch.no_grad()
    def _sample_clean_labels(self, noisy_y: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        """Return a *sampled* pseudo-clean label for every example in the batch."""
        sampled = torch.empty_like(noisy_y)
        for g in torch.unique(groups):
            mask = (groups == g)
            if not mask.any():
                continue
            g_key = int(g.item())
            Tinv = self.T_inv[g_key].to(noisy_y.device)  # C x C
            # Gather the appropriate columns of T_inv for each example.
            cols = Tinv[:, noisy_y[mask]].T               # N_g x C
            probs = torch.softmax(cols, dim=1).clamp(min=self._eps)
            sampled[mask] = torch.multinomial(probs, 1).squeeze(1)
        return sampled

    def predict(self, x, g = None):
        return self.network(x)

    def update(self, minibatch, step): 
        x, g, noisy_y, _ = minibatch
        clean_y = self._sample_clean_labels(noisy_y, g)

        logits = self.network(x)
        loss = self.loss(logits, clean_y).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item()}

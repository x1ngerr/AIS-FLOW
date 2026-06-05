from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .utils import clear_memory, get_device


class VIMEEncoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, latent_dim, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim))

    def forward(self, x):
        return self.encoder(x)


class MaskEstimator(nn.Module):

    def __init__(self, latent_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim), nn.Sigmoid())

    def forward(self, z):
        return self.net(z)


class FeatureEstimator(nn.Module):

    def __init__(self, latent_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim))

    def forward(self, z):
        return self.net(z)


class Predictor(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_classes=2, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim // 2), nn.BatchNorm1d(hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, num_classes))

    def forward(self, x):
        return self.net(x)


class VIME:

    def __init__(self, input_dim, hidden_dim=256, latent_dim=64, p_m=0.3, alpha=1.0, beta=1.0, K=3, learning_rate=0.001, batch_size=64, pretrain_epochs=100, semisup_epochs=50, feature_mode='concat', early_stopping_patience=30, verbose=True):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim or max(input_dim, 64)
        self.p_m = p_m
        self.alpha = alpha
        self.beta = beta
        self.K = min(K, 10)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.pretrain_epochs = pretrain_epochs
        self.semisup_epochs = semisup_epochs
        self.feature_mode = feature_mode
        self.early_stopping_patience = early_stopping_patience
        self.verbose = verbose
        self.device = get_device()
        self._build_networks()
        self.history = {'pretrain_loss': [], 'val_loss': [], 'best_val_loss': float('inf')}

    def _build_networks(self):
        self.encoder = VIMEEncoder(self.input_dim, self.hidden_dim, self.latent_dim).to(self.device)
        self.mask_estimator = MaskEstimator(self.latent_dim, self.hidden_dim, self.input_dim).to(self.device)
        self.feature_estimator = FeatureEstimator(self.latent_dim, self.hidden_dim, self.input_dim).to(self.device)
        pred_dim = self.input_dim + self.latent_dim if self.feature_mode == 'concat' else self.latent_dim
        self.predictor = Predictor(pred_dim, self.hidden_dim).to(self.device)
        self.pretrain_optimizer = optim.AdamW(list(self.encoder.parameters()) + list(self.mask_estimator.parameters()) + list(self.feature_estimator.parameters()), lr=self.learning_rate, weight_decay=0.0001)
        self.semisup_optimizer = optim.AdamW(list(self.encoder.parameters()) + list(self.predictor.parameters()), lr=self.learning_rate * 0.5, weight_decay=0.0001)

    def _generate_mask(self, x, p_m=None):
        return np.random.binomial(1, p_m or self.p_m, x.shape).astype(np.float32)

    def _augment(self, x, mask):
        x_bar = x.copy()
        for i in range(x.shape[1]):
            if np.random.random() > 0.5:
                x_bar[:, i] = np.random.permutation(x[:, i])
            else:
                x_bar[:, i] = x[:, i] + np.random.normal(0, 0.1, x.shape[0])
        return (mask * x_bar + (1 - mask) * x).astype(np.float32)

    def train_self_supervised(self, X_train, X_val=None):
        if self.verbose:
            print('\n' + '=' * 60)
            print('VIME Self-Supervised Pretraining')
            print('=' * 60)
        X_train = X_train.astype(np.float32)
        if X_val is None:
            idx = np.random.permutation(len(X_train))
            cut = int(len(X_train) * 0.9)
            (X_train, X_val) = (X_train[idx[:cut]], X_train[idx[cut:]])
        else:
            X_val = X_val.astype(np.float32)
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_train).to(self.device)), batch_size=self.batch_size, shuffle=True, drop_last=True)
        val_tensor = torch.FloatTensor(X_val).to(self.device)
        (best_loss, best_state, wait) = (float('inf'), None, 0)
        for epoch in range(self.pretrain_epochs):
            self.encoder.train()
            self.mask_estimator.train()
            self.feature_estimator.train()
            total = 0
            for (bx,) in loader:
                bn = bx.cpu().numpy()
                mask = self._generate_mask(bn)
                xt = torch.FloatTensor(self._augment(bn, mask)).to(self.device)
                mt = torch.FloatTensor(mask).to(self.device)
                z = self.encoder(xt)
                loss = F.binary_cross_entropy(self.mask_estimator(z), mt) + self.alpha * F.smooth_l1_loss(self.feature_estimator(z), bx)
                self.pretrain_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.mask_estimator.parameters()) + list(self.feature_estimator.parameters()), 1.0)
                self.pretrain_optimizer.step()
                total += loss.item()
            val_loss = self._validate_pretrain(val_tensor)
            avg = total / len(loader)
            self.history['pretrain_loss'].append(avg)
            self.history['val_loss'].append(val_loss)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {k: copy.deepcopy(v.state_dict()) for (k, v) in [('enc', self.encoder), ('mask', self.mask_estimator), ('feat', self.feature_estimator)]}
                wait = 0
            else:
                wait += 1
            if self.verbose and ((epoch + 1) % 20 == 0 or epoch == 0 or epoch == self.pretrain_epochs - 1):
                print(f'  Epoch [{epoch + 1:3d}/{self.pretrain_epochs}] Train: {avg:.4f} | Val: {val_loss:.4f}')
            if wait >= self.early_stopping_patience:
                if self.verbose:
                    print(f'  Early stopping at epoch {epoch + 1}')
                break
        if best_state:
            self.encoder.load_state_dict(best_state['enc'])
            self.mask_estimator.load_state_dict(best_state['mask'])
            self.feature_estimator.load_state_dict(best_state['feat'])
            self.history['best_val_loss'] = best_loss
        if self.verbose:
            print(f'  Best val loss: {best_loss:.4f}')
        clear_memory()

    def _validate_pretrain(self, val_tensor):
        self.encoder.eval()
        self.mask_estimator.eval()
        self.feature_estimator.eval()
        with torch.no_grad():
            bn = val_tensor.cpu().numpy()
            mask = self._generate_mask(bn)
            xt = torch.FloatTensor(self._augment(bn, mask)).to(self.device)
            mt = torch.FloatTensor(mask).to(self.device)
            z = self.encoder(xt)
            return (F.binary_cross_entropy(self.mask_estimator(z), mt) + self.alpha * F.smooth_l1_loss(self.feature_estimator(z), val_tensor)).item()

    def train_semi_supervised(self, X_labeled, y_labeled, X_unlabeled=None):
        X_labeled = X_labeled.astype(np.float32)
        X_unlabeled = X_labeled if X_unlabeled is None else X_unlabeled.astype(np.float32)
        Xl_t = torch.FloatTensor(X_labeled).to(self.device)
        yl_t = torch.LongTensor(y_labeled).to(self.device)
        Xu_t = torch.FloatTensor(X_unlabeled).to(self.device)
        l_loader = DataLoader(TensorDataset(Xl_t, yl_t), batch_size=self.batch_size, shuffle=True, drop_last=True)
        u_loader = DataLoader(TensorDataset(Xu_t), batch_size=self.batch_size, shuffle=True, drop_last=True)
        best_loss = float('inf')
        best_state = None
        wait = 0
        for epoch in range(self.semisup_epochs):
            self.encoder.train()
            self.predictor.train()
            sup_tot = cons_tot = n = 0
            u_iter = iter(u_loader)
            for (bx, by) in l_loader:
                z = self.encoder(bx)
                feat = torch.cat([bx, z], dim=1) if self.feature_mode == 'concat' else z
                sup_loss = F.cross_entropy(self.predictor(feat), by)
                try:
                    (bu,) = next(u_iter)
                except StopIteration:
                    u_iter = iter(u_loader)
                    (bu,) = next(u_iter)
                zu = self.encoder(bu)
                fu = torch.cat([bu, zu], dim=1) if self.feature_mode == 'concat' else zu
                p0 = torch.softmax(self.predictor(fu), dim=1)
                cons = 0.0
                for _ in range(self.K):
                    bn = bu.cpu().numpy()
                    mask = self._generate_mask(bn)
                    aug = torch.FloatTensor(self._augment(bn, mask)).to(self.device)
                    za = self.encoder(aug)
                    fa = torch.cat([aug, za], dim=1) if self.feature_mode == 'concat' else za
                    pa = torch.softmax(self.predictor(fa), dim=1)
                    cons += torch.mean(torch.sum(p0 * (torch.log(p0 + 1e-08) - torch.log(pa + 1e-08)), dim=1))
                cons /= self.K
                loss = sup_loss + self.beta * cons
                self.semisup_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(self.encoder.parameters()) + list(self.predictor.parameters()), 1.0)
                self.semisup_optimizer.step()
                sup_tot += sup_loss.item()
                cons_tot += cons.item()
                n += 1
            avg_sup = sup_tot / n
            if avg_sup < best_loss:
                best_loss = avg_sup
                best_state = copy.deepcopy({'enc': self.encoder.state_dict(), 'pred': self.predictor.state_dict()})
                wait = 0
            else:
                wait += 1
            if wait >= self.early_stopping_patience:
                print(f'  Semi-supervised early stopping at epoch {epoch + 1}')
                break
        if best_state:
            self.encoder.load_state_dict(best_state['enc'])
            self.predictor.load_state_dict(best_state['pred'])
        clear_memory()

    def encode(self, X):
        self.encoder.eval()
        with torch.no_grad():
            return self.encoder(torch.FloatTensor(X.astype(np.float32)).to(self.device)).cpu().numpy()

    def get_features(self, X, mode=None):
        mode = mode or self.feature_mode
        if mode == 'original':
            return X
        elif mode == 'encode':
            return self.encode(X)
        elif mode == 'concat':
            return np.concatenate([X, self.encode(X)], axis=1)
        else:
            raise ValueError(f'Unknown mode: {mode}')

    def cleanup(self):
        for attr in ['encoder', 'mask_estimator', 'feature_estimator', 'predictor', 'pretrain_optimizer', 'semisup_optimizer']:
            if hasattr(self, attr):
                delattr(self, attr)
        clear_memory()

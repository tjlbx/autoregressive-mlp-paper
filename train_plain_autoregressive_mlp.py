import argparse
import logging
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset


class SimpleScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X):
        return X * self.std_ + self.mean_


def resolve_record_paths(config, root=Path('.')):
    """Return sorted, disjoint training and validation record paths.

    With ``validation_dir`` configured, ``train`` contains training records
    only, and its count must equal ``train_num``. Otherwise retain the legacy
    first-``train_num`` split of the sorted files in the training directory.
    ``validation_dir`` is relative to ``data/<data_tag>``.
    """
    train_num = config.get('train_num')
    if isinstance(train_num, bool) or not isinstance(train_num, int) or train_num <= 0:
        raise ValueError('train_num must be a positive integer.')
    data_tag = config.get('data_tag', config.get('tag'))
    if not isinstance(data_tag, str) or not data_tag:
        raise ValueError('A non-empty data_tag or tag is required.')
    data_dir = Path(root) / 'data' / data_tag

    def record_paths(directory):
        if not directory.is_dir():
            raise FileNotFoundError(f'Record directory does not exist: {directory}')
        return [str(path) for path in sorted(
            (path for path in directory.iterdir() if path.is_file() and path.name.endswith('.txt')),
            key=lambda path: path.name,
        )]

    train_paths = record_paths(data_dir / 'train')
    validation_name = config.get('validation_dir')
    if validation_name is None:
        if train_num >= len(train_paths):
            raise ValueError(
                f'train_num={train_num} must be smaller than the {len(train_paths)} '
                'training-directory records to leave a non-empty validation split.'
            )
        return train_paths[:train_num], train_paths[train_num:]

    if not isinstance(validation_name, str) or not validation_name.strip():
        raise ValueError('validation_dir must name a non-empty relative directory.')
    validation_relative = Path(validation_name)
    if validation_relative.is_absolute() or '..' in validation_relative.parts:
        raise ValueError('validation_dir must be relative to data/<data_tag>.')
    if len(train_paths) != train_num:
        raise ValueError(
            f'Explicit validation mode requires exactly train_num={train_num} '
            f'records in {data_dir / "train"}; found {len(train_paths)}.'
        )
    val_paths = record_paths(data_dir / validation_relative)
    if not val_paths:
        raise ValueError('The explicit validation directory contains no .txt records.')
    overlapping_names = {Path(path).name for path in train_paths} & {
        Path(path).name for path in val_paths
    }
    if overlapping_names:
        raise ValueError(
            'Record filenames overlap between training and validation: '
            + ', '.join(sorted(overlapping_names))
        )
    return train_paths, val_paths


def load_txt_files(filepaths, load_cols, disp_cols, delimiter='\t', padding_needed=100):
    loads_list, tops_list = [], []
    for f in filepaths:
        data = np.loadtxt(f, delimiter=delimiter)
        loads = data[:, load_cols]
        top_disp = data[:, disp_cols]
        padded_loads = np.pad(loads, pad_width=((padding_needed, 0), (0, 0)), mode='constant', constant_values=0)
        padded_top_disp = np.pad(top_disp, pad_width=((padding_needed, 0), (0, 0)), mode='constant', constant_values=0)
        loads_list.append(padded_loads)
        tops_list.append(padded_top_disp)
        print(f"Loaded {f}: loads shape {loads.shape}, top_disp shape {top_disp.shape}, padded shape {padded_loads.shape}")
    return loads_list, tops_list


class AutoregressiveMLPDataset(Dataset):
    def __init__(self, loads_list, tops_list, indices, L, K, load_scaler, top_scaler, stride=1, scale=True):
        self.loads_list = []
        self.tops_list = []
        self.L, self.K = L, K
        self.stride = stride
        file_indices = []
        starts = []

        for local_idx, i in enumerate(indices):
            loads = loads_list[i]
            tops = tops_list[i]
            if scale:
                loads = load_scaler.transform(loads)
                tops = top_scaler.transform(tops)

            loads = loads.astype(np.float32, copy=False)
            tops = tops.astype(np.float32, copy=False)
            count = max((loads.shape[0] - (L + K)) // stride + 1, 0)
            self.loads_list.append(loads)
            self.tops_list.append(tops)
            if count:
                file_indices.append(np.full(count, local_idx, dtype=np.int32))
                starts.append(np.arange(count, dtype=np.int32) * stride)

        if file_indices:
            self.file_indices = np.concatenate(file_indices)
            self.starts = np.concatenate(starts)
        else:
            self.file_indices = np.empty(0, dtype=np.int32)
            self.starts = np.empty(0, dtype=np.int32)

    def __len__(self):
        return len(self.starts)

    def _make_sample(self, file_idx, s):
        loads = self.loads_list[file_idx]
        tops = self.tops_list[file_idx]
        enc_input = np.concatenate([
            loads[s:s + self.L].reshape(-1),
            loads[s + self.L:s + self.L + self.K].reshape(-1),
            tops[s:s + self.L].reshape(-1),
        ]).astype(np.float32, copy=False)
        target = tops[s + self.L:s + self.L + self.K].reshape(-1)
        return enc_input, target

    def __getitem__(self, idx):
        return self._make_sample(int(self.file_indices[idx]), int(self.starts[idx]))

    def get_batch(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        batch_size = len(indices)
        load_dim = self.loads_list[0].shape[1]
        disp_dim = self.tops_list[0].shape[1]
        x = np.empty((batch_size, self.L * load_dim + self.K * load_dim + self.L * disp_dim), dtype=np.float32)
        y = np.empty((batch_size, self.K * disp_dim), dtype=np.float32)

        file_ids = self.file_indices[indices]
        starts = self.starts[indices]
        load_offsets = np.arange(self.L, dtype=np.int32)
        future_offsets = self.L + np.arange(self.K, dtype=np.int32)
        for file_id in np.unique(file_ids):
            out_idx = np.flatnonzero(file_ids == file_id)
            s = starts[out_idx]
            loads = self.loads_list[int(file_id)]
            tops = self.tops_list[int(file_id)]
            past_loads = loads[s[:, None] + load_offsets].reshape(len(out_idx), -1)
            future_loads = loads[s[:, None] + future_offsets].reshape(len(out_idx), -1)
            past_disp = tops[s[:, None] + load_offsets].reshape(len(out_idx), -1)
            target = tops[s[:, None] + future_offsets].reshape(len(out_idx), -1)
            x[out_idx] = np.concatenate([past_loads, future_loads, past_disp], axis=1)
            y[out_idx] = target
        return torch.from_numpy(x), torch.from_numpy(y)


class PlainMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims, act='gelu'):
        super().__init__()
        act_layer = {'gelu': nn.GELU, 'silu': nn.SiLU, 'mish': nn.Mish}[act.lower()]
        dims = [in_dim] + hidden_dims
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(act_layer())
        layers.append(nn.Linear(hidden_dims[-1], out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler, device, epochs, logger, plot_interval, save_interval, tag):
    train_losses, val_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for enc_in, dec_tgt in train_loader:
            enc_in, dec_tgt = enc_in.to(device), dec_tgt.to(device)
            optimizer.zero_grad()
            pred = model(enc_in)
            loss = criterion(pred, dec_tgt)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * enc_in.size(0)
        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for enc_in, dec_tgt in val_loader:
                enc_in, dec_tgt = enc_in.to(device), dec_tgt.to(device)
                pred = model(enc_in)
                loss = criterion(pred, dec_tgt)
                val_loss += loss.item() * enc_in.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch}: Train {train_loss:.8f}, Val {val_loss:.8f}")
        if logger:
            logger.info(f"Epoch {epoch}: Train {train_loss:.8f}, Val {val_loss:.8f}")

        if epoch % plot_interval == 0:
            plt.figure()
            plt.plot(train_losses, label="Train Loss")
            plt.plot(val_losses, label="Val Loss")
            plt.xlabel("Epoch")
            plt.ylabel("MSE Loss")
            plt.legend()
            plt.title("Plain MLP Training Curve")
            plt.savefig(f"loss_curve/{tag}/loss_curve1.png", dpi=200)
            plt.close()

        if epoch % save_interval == 0:
            torch.save(model.state_dict(), f"checkpoints/{tag}/pth/model_epoch{epoch}.pth")
            print(f"Model saved at epoch {epoch}")


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--config', type=str, required=True, help='Config suffix, e.g. xxx for config/config_xxx.yaml.')
    args = argparser.parse_args()

    config = load_config(f'config/config_{args.config}.yaml')
    tag = config['tag']
    data_tag = config.get('data_tag', tag)

    os.makedirs(f'log/{tag}', exist_ok=True)
    os.makedirs(f'loss_curve/{tag}', exist_ok=True)
    os.makedirs(f'checkpoints/{tag}/scale', exist_ok=True)
    os.makedirs(f'checkpoints/{tag}/pth', exist_ok=True)

    logging.basicConfig(filename=f'log/{tag}/training.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger()
    logger.info(f"start plain MLP training with config: {tag}, data_tag: {data_tag}")

    L, K = config['L'], config['K']
    hidden_dims = config['hidden_dims']
    BATCH_SIZE, EPOCHS = config['BATCH_SIZE'], config['EPOCHS']
    cuda_device_id = config['cuda_device_id']
    train_num = config['train_num']
    load_cols = config['load_cols']
    disp_cols = config['disp_cols']
    L_num = len(load_cols)
    D_num = len(disp_cols)
    plot_interval = config['plot_interval']
    save_interval = config['save_interval']
    continue_checkpoint = config.get('continue_checkpoint', None)
    scale = config.get('scale', False)
    learning_rate = float(config.get('learning_rate', 5e-4))
    delimiter = config.get('delimiter', '\t')
    num_workers = int(config.get('num_workers', 4))
    DEVICE = torch.device(f"cuda:{cuda_device_id}" if torch.cuda.is_available() else "cpu")

    train_paths, val_paths = resolve_record_paths(config)
    filepaths = train_paths + val_paths
    logger.info('Record split: %d training records, %d validation records', len(train_paths), len(val_paths))
    loads_list, tops_list = load_txt_files(filepaths, load_cols=load_cols, disp_cols=disp_cols, delimiter=delimiter, padding_needed=L)

    load_scaler, top_scaler = SimpleScaler(), SimpleScaler()
    if continue_checkpoint:
        with open(f'checkpoints/{tag}/scale/load_scaler.pkl', 'rb') as f:
            load_scaler = pickle.load(f)
        with open(f'checkpoints/{tag}/scale/top_scaler.pkl', 'rb') as f:
            top_scaler = pickle.load(f)
        print("Scalers loaded from checkpoint.")
    else:
        all_loads = np.vstack(loads_list[:train_num])
        all_tops = np.vstack(tops_list[:train_num])
        print('all_loads shape:', all_loads.shape)
        print('all_tops shape:', all_tops.shape)
        load_scaler.fit(all_loads)
        top_scaler.fit(all_tops)

        with open(f'checkpoints/{tag}/scale/load_scaler.pkl', 'wb') as f:
            pickle.dump(load_scaler, f)
        with open(f'checkpoints/{tag}/scale/top_scaler.pkl', 'wb') as f:
            pickle.dump(top_scaler, f)
        print("Scalers saved.")

    indices = np.arange(len(loads_list))
    train_idx, val_idx = indices[:train_num], indices[train_num:]

    train_ds = AutoregressiveMLPDataset(loads_list, tops_list, train_idx, L, K, load_scaler, top_scaler, stride=1, scale=scale)
    val_ds = AutoregressiveMLPDataset(loads_list, tops_list, val_idx, L, K, load_scaler, top_scaler, stride=1, scale=scale)
    loader_kwargs = dict(batch_size=BATCH_SIZE, num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = 4

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    in_dim = L * L_num + K * L_num + L * D_num
    out_dim = K * D_num
    model = PlainMLP(in_dim, out_dim, hidden_dims=hidden_dims, act='gelu').to(DEVICE)

    if continue_checkpoint:
        model.load_state_dict(torch.load(f"checkpoints/{tag}/pth/{continue_checkpoint}", map_location=DEVICE))
        print(f"Model loaded from {continue_checkpoint}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Plain MLP params: Total {total_params:,}, Trainable {trainable_params:,}")
    logger.info(f"Plain MLP params: Total {total_params:,}, Trainable {trainable_params:,}")
    logger.info("This script uses a plain fully connected MLP without residual connections or LayerNorm.")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=5e-8)
    criterion = nn.MSELoss()

    train_model(model, train_loader, val_loader, optimizer, criterion, scheduler, DEVICE, EPOCHS, logger, plot_interval, save_interval, tag)

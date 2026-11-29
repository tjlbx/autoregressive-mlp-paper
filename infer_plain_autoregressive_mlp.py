import argparse
import logging
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml


def pearson_corrcoef(x, y):
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sqrt(np.sum((x - x_mean) ** 2) * np.sum((y - y_mean) ** 2))
    return numerator / denominator


class SimpleScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X):
        return X * self.std_ + self.mean_


def load_txt_files(filepaths, load_cols, disp_cols, delimiter='\t', padding_needed=100):
    loads_list, tops_list = [], []
    print('filepaths:', filepaths)
    for f in filepaths:
        data = np.loadtxt(f, delimiter=delimiter)
        loads = data[:, load_cols]
        top_disp = data[:, disp_cols]
        padded_loads = np.pad(loads, pad_width=((padding_needed, 0), (0, 0)), mode='constant', constant_values=0)
        padded_top_disp = np.pad(top_disp, pad_width=((padding_needed, 0), (0, 0)), mode='constant', constant_values=0)
        loads_list.append(padded_loads)
        tops_list.append(padded_top_disp)
        print(f"Loaded {f}: loads shape {loads.shape}, response shape {top_disp.shape}, padded shape {padded_loads.shape}")
    return loads_list, tops_list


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


def autoregressive_inference(model, loads_list, tops_list, L, K, load_scaler, top_scaler, device, tag, scale=True):
    model.eval()
    all_predictions = []
    all_r_values = []

    for i, (loads, tops) in enumerate(zip(loads_list, tops_list)):
        if scale:
            loads = load_scaler.transform(loads)
            tops = top_scaler.transform(tops)

        T = loads.shape[0]
        D_num = tops.shape[1]
        predictions = []
        past_loads = loads[:L, :]
        past_disp = tops[:L, :]

        with torch.no_grad():
            for t in range(L, T, K):
                if t + K <= T:
                    future_loads = loads[t:t + K, :]
                else:
                    future_loads = np.zeros((K, loads.shape[1]), dtype=loads.dtype)
                    future_loads[:T - t, :] = loads[t:T, :]

                enc_input = np.concatenate([
                    past_loads.flatten(),
                    future_loads.flatten(),
                    past_disp.flatten(),
                ]).astype(np.float32)
                enc_input_tensor = torch.tensor(enc_input, dtype=torch.float32).unsqueeze(0).to(device)
                pred_tops = model(enc_input_tensor).cpu().numpy().reshape(K, D_num)
                predictions.extend(pred_tops)

                past_loads = np.concatenate([past_loads, future_loads], axis=0)[-L:, :]
                past_disp = np.concatenate([past_disp, pred_tops], axis=0)[-L:, :]

        predictions = np.array(predictions)[:T - L, :]
        print('top shape:', tops.shape, 'pred shape:', predictions.shape)

        if scale:
            predictions_real = top_scaler.inverse_transform(predictions)
            true_values_real = top_scaler.inverse_transform(tops[L:, :])
        else:
            predictions_real = predictions
            true_values_real = tops[L:, :]

        r_this = []
        for j in range(D_num):
            r_value = pearson_corrcoef(true_values_real[:, j], predictions_real[:, j])
            print(f'Sample {i}, Dimension {j}: Pearson r = {r_value:.4f}')
            all_r_values.append(r_value)
            r_this.append(r_value)

        all_predictions.append(predictions_real)

        for j in range(D_num):
            plt.figure(figsize=(15, 5))
            plt.plot(true_values_real[:, j], label="True")
            plt.plot(predictions_real[:, j], label="Pred", alpha=0.7, linestyle='--', color='red')
            error = true_values_real[:, j] - predictions_real[:, j]
            print('max error:', np.max(np.abs(error)))
            plt.plot(error, label="Error", alpha=0.5, linestyle=':', color='green')
            plt.title(f"Plain MLP Autoregressive Prediction - Sample {i}_{j} (r = {r_this[j]:.4f})")
            plt.xlabel("Time step")
            plt.ylabel("Response")
            plt.legend()
            plt.savefig(f"inference/{tag}/{i}_{j}.png", dpi=200)
            plt.close()

    return all_predictions, all_r_values


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--config', type=str, required=True, help='Config suffix, e.g. xxx for config/config_xxx.yaml.')
    args = argparser.parse_args()

    config = load_config(f'config/config_{args.config}.yaml')
    logging.basicConfig(filename='inference.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger()

    tag = config['tag']
    data_tag = config.get('data_tag', tag)
    os.makedirs(f'inference/{tag}', exist_ok=True)

    L, K = config['L'], config['K']
    hidden_dims = config['hidden_dims']
    cuda_device_id = config['cuda_device_id']
    load_cols = config['load_cols']
    disp_cols = config['disp_cols']
    L_num = len(load_cols)
    D_num = len(disp_cols)
    inference_checkpoint = config['inference_checkpoint']
    scale = config.get('scale', False)
    delimiter = config.get('delimiter', '\t')
    DEVICE = torch.device(f"cuda:{cuda_device_id}" if torch.cuda.is_available() else "cpu")

    logger.info(f"start plain MLP inference with config: {tag}, data_tag: {data_tag}, checkpoint: {inference_checkpoint}")

    names = sorted(i for i in os.listdir(f"data/{data_tag}/test/") if i.endswith('.txt'))
    filepaths = [f"data/{data_tag}/test/{i}" for i in names]
    loads_list, tops_list = load_txt_files(filepaths, load_cols=load_cols, disp_cols=disp_cols, delimiter=delimiter, padding_needed=L)

    with open(f'checkpoints/{tag}/scale/load_scaler.pkl', 'rb') as f:
        load_scaler = pickle.load(f)
    with open(f'checkpoints/{tag}/scale/top_scaler.pkl', 'rb') as f:
        top_scaler = pickle.load(f)
    print("Scalers loaded.")

    in_dim = L * L_num + K * L_num + L * D_num
    out_dim = K * D_num
    model = PlainMLP(in_dim, out_dim, hidden_dims=hidden_dims, act='gelu').to(DEVICE)
    model.load_state_dict(torch.load(f"checkpoints/{tag}/pth/{inference_checkpoint}", map_location=DEVICE))
    print("Model loaded from", f"checkpoints/{tag}/pth/{inference_checkpoint}")

    all_predictions, all_r_values = autoregressive_inference(
        model, loads_list, tops_list, L, K, load_scaler, top_scaler, DEVICE, tag, scale=scale
    )

    logger.info("Pearson r values for each sample:")
    for i, r_value in enumerate(all_r_values):
        print(f"Sample {i}: Pearson r = {r_value:.4f}")
        logger.info(f"Sample {i}: Pearson r = {r_value:.4f}")
    print(f"Average Pearson r across all samples: {np.mean(all_r_values):.4f}")
    logger.info(f"Average Pearson r across all samples: {np.mean(all_r_values):.4f}")
    logger.info('done \n')

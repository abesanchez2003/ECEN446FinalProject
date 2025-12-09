import sys
import os
import numpy as np
import torch

import Configrations
import LinearBlkCodes as lbc
import Iterative_BP_CNN as ibd
from ConvNet import ConvNetTorch
import DataIO

# Config
top_config = Configrations.TopConfig()
top_config.parse_cmd_line(sys.argv)

# Folders
os.makedirs('TrainingData', exist_ok=True)
os.makedirs('TestData', exist_ok=True)

# Covariance file
if not os.path.isfile(top_config.cov_1_2_file):
    raise FileNotFoundError(f"Covariance file not found: {top_config.cov_1_2_file}")

train_config = Configrations.TrainingConfig(top_config)
net_config = Configrations.NetConfig(top_config)
code = lbc.LDPC(top_config.N_code, top_config.K_code, top_config.file_G, top_config.file_H)

if top_config.function == 'GenData':
    noise_io = DataIO.NoiseIO(top_config.N_code, False, None, top_config.cov_1_2_file)
    ibd.generate_noise_samples(code, top_config, net_config, train_config,
                               top_config.BP_iter_nums_gen_data, top_config.currently_trained_net_id,
                               'Training', noise_io, top_config.model_id)
    ibd.generate_noise_samples(code, top_config, net_config, train_config,
                               top_config.BP_iter_nums_gen_data, top_config.currently_trained_net_id,
                               'Test', noise_io, top_config.model_id)

elif top_config.function == 'Train':
    feature_len = top_config.N_code
    label_len = top_config.N_code

    feat_path = os.path.join('TrainingData', 'features.bin')
    lab_path  = os.path.join('TrainingData', 'labels.bin')
    if not (os.path.isfile(feat_path) and os.path.isfile(lab_path)):
        raise FileNotFoundError("TrainingData features.bin/labels.bin not found. Run with --function GenData first.")

    train_io = DataIO.TrainingDataIO(
        feature_filename=feat_path,
        label_filename=lab_path,
        total_trainig_samples=train_config.total_training_samples,
        feature_length=feature_len,
        label_length=label_len
    )

    model = ConvNetTorch(net_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)
    criterion = torch.nn.MSELoss()

    steps = train_config.training_steps
    mb = train_config.mini_batch_size
    for step in range(steps):
        X_np, Y_np = train_io.load_next_mini_batch(mb, factor_of_start_pos=1)
        X = torch.from_numpy(X_np).to(device)
        Y = torch.from_numpy(Y_np).to(device)
        opt.zero_grad()
        Yhat = model(X)
        loss = criterion(Yhat, Y)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"step={step}/{steps} loss={loss.item():.6f}")

    out_ckpt = os.path.join('TrainingData', f'cnn_{top_config.model_id}.pt')
    torch.save(model.state_dict(), out_ckpt)
    print(f"Saved checkpoint: {out_ckpt}")

elif top_config.function == 'Simulation':
    batch_size = 5000
    if top_config.analyze_res_noise:
        simutimes_for_anal_res_power = int(np.ceil(5e6 / float(top_config.K_code * batch_size)) * batch_size)
        ibd.analyze_residual_noise(code, top_config, net_config, simutimes_for_anal_res_power, batch_size)
    simutimes_range = np.array([
        np.ceil(1e7 / float(top_config.K_code * batch_size)) * batch_size,
        np.ceil(1e8 / float(top_config.K_code * batch_size)) * batch_size
    ], np.int32)
    ibd.simulation_colored_noise(code, top_config, net_config, simutimes_range, 1000, batch_size)
import numpy as np
import datetime
import BP_Decoder
import torch
from ConvNet import ConvNetTorch
from infer_torch import run_inference_torch
import LinearBlkCodes as lbc
import DataIO

# emprical distribution
def stat_prob(x, prob=None):
    qstep = 0.01
    min_v = -10.0
    max_v = 10.0
    bins = int(np.round((max_v - min_v) / qstep))
    x = np.reshape(x, [1, np.size(x)])
    hist, _ = np.histogram(x, bins=bins, range=[min_v, max_v])
    pdf = hist.astype(np.float32)
    pdf = pdf / (np.sum(pdf) + 1e-12)
    return pdf

# denoising and calculate LLR for next decoding
def denoising_and_calc_LLR_awgn(res_noise_power, y_receive, output_pre_decoder, torch_model, device):
    noise_before_cnn = y_receive - (output_pre_decoder * (-2) + 1)
    noise_after_cnn = run_inference_torch(torch_model.to(device), noise_before_cnn.astype(np.float32))
    s_mod_plus_res_noise = y_receive - noise_after_cnn
    LLR = s_mod_plus_res_noise * 2.0 / (res_noise_power + 1e-12)
    return LLR.astype(np.float32)

def calc_LLR_epdf(prob, s_mod_plus_res_noise):
    qstep = 0.01
    min_v = -10
    id = ((s_mod_plus_res_noise - 1 - min_v) / qstep).astype(np.int32)
    id[id < 0] = 0
    id[id > np.size(prob) - 1] = np.size(prob) - 1
    p0 = prob[id]
    id = ((s_mod_plus_res_noise + 1 - min_v) / qstep).astype(np.int32)
    id[id < 0] = 0
    id[id > np.size(prob) - 1] = np.size(prob) - 1
    p1 = prob[id]
    LLR = np.log(np.divide(p0 + 1e-7, p1 + 1e-7))
    return LLR

def denoising_and_calc_LLR_epdf(prob, y_receive, output_pre_decoder, torch_model, device):
    noise_before_cnn = y_receive - (output_pre_decoder * (-2) + 1)
    noise_after_cnn = run_inference_torch(torch_model.to(device), noise_before_cnn.astype(np.float32))
    s_mod_plus_res_noise = y_receive - noise_after_cnn
    LLR = calc_LLR_epdf(prob, s_mod_plus_res_noise)
    return LLR.astype(np.float32)

def denoising_and_calc_LLR_awgn(res_noise_power, y_receive, output_pre_decoder, torch_model, device):
    noise_before_cnn = y_receive - (output_pre_decoder * (-2) + 1)
    noise_after_cnn = run_inference_torch(torch_model.to(device), noise_before_cnn.astype(np.float32))
    s_mod_plus_res_noise = y_receive - noise_after_cnn
    LLR = s_mod_plus_res_noise * 2.0 / res_noise_power
    return LLR

def denoising_and_calc_LLR_epdf(prob, y_receive, output_pre_decoder, torch_model, device):
    noise_before_cnn = y_receive - (output_pre_decoder * (-2) + 1)
    noise_after_cnn = run_inference_torch(torch_model.to(device), noise_before_cnn.astype(np.float32))
    s_mod_plus_res_noise = y_receive - noise_after_cnn
    LLR = calc_LLR_epdf(prob, s_mod_plus_res_noise)
    return LLR

def simulation_colored_noise(linear_code, top_config, net_config, simutimes_range, target_err_bits_num, batch_size):
    # Setup decoder
    H_matrix = linear_code.H.astype(np.int32)
    bp_decoder = BP_Decoder.BP_NetDecoder(H_matrix, batch_size)

    # Torch models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    denoising_net_num = getattr(top_config, 'denoising_net_num', 1)
    torch_models = {}
    for net_id in range(denoising_net_num):
        m = ConvNetTorch(net_config)
        m.eval()
        torch_models[net_id] = m

    # BP iterations per stage
    bp_iter_num = getattr(top_config, 'BP_iter_nums_simu', np.array([5, 5], dtype=np.int32))
    if bp_iter_num.size < denoising_net_num + 1:
        bp_iter_num = np.pad(bp_iter_num, (0, denoising_net_num + 1 - bp_iter_num.size), constant_values=bp_iter_num[-1])

    # SNR set
    SNRset = getattr(top_config, 'eval_SNRs', np.array([0, 0.5, 1, 1.5, 2], dtype=np.float32))

    bit_errs_iter = np.zeros(denoising_net_num + 1, dtype=np.int64)
    total_bits = 0

    for SNR in SNRset:
        # Random bits and modulation
        x_bits = np.random.randint(0, 2, size=(batch_size, linear_code.K), dtype=np.int32)
        x_coded = linear_code.enc_src_bits(x_bits)
        s_mod = (-2 * x_coded + 1).astype(np.float32)

        # AWGN channel
        sigma2 = 1.0 / (10 ** (SNR / 10.0))
        noise = np.random.randn(*s_mod.shape).astype(np.float32) * np.sqrt(sigma2)
        y_receive = s_mod + noise

        LLR = 2.0 * y_receive / (sigma2 + 1e-12)

        for iter_idx in range(0, denoising_net_num + 1):
            u_BP_decoded = bp_decoder.decode(LLR.astype(np.float32), int(bp_iter_num[min(iter_idx, bp_iter_num.size-1)]))
            output_x = linear_code.dec_src_bits(u_BP_decoded)
            bit_errs_iter[iter_idx] += np.sum(output_x != x_bits)
            total_bits += output_x.size

            if iter_idx < denoising_net_num:
                res_noise_power = sigma2
                LLR = denoising_and_calc_LLR_awgn(res_noise_power, y_receive, u_BP_decoded, torch_models[iter_idx], device)

        if total_bits >= target_err_bits_num * 100:
            break

    ber = bit_errs_iter / max(1, total_bits)
    print('BER per stage:', ber)
    return ber

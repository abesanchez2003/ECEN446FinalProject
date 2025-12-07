import numpy as np
import os
import argparse

## TopConfig defines some top configurations. Other configurations are set based on TopConfig.
class TopConfig:
    def __init__(self):
        # select functions to be executed, including generating data(GenData), training(Train), and simulation(Simulation)
        self.function = 'Simulation'  # GenData | Train | Simulation

        # code
        self.N_code = 576
        self.K_code = 432
        self.file_G = format('./LDPC_matrix/LDPC_gen_mat_%d_%d.txt' % (self.N_code, self.K_code))
        self.file_H = format('./LDPC_matrix/LDPC_chk_mat_%d_%d.txt' % (self.N_code, self.K_code))

        # noise information
        self.corr_para = 0.5
        self.corr_para_simu = self.corr_para
        self.cov_1_2_file = f'./Noise/cov_1_2_corr_para{self.corr_para:.2f}.dat'
        self.cov_1_2_file_simu = self.cov_1_2_file

        # BP decoding
        self.BP_iter_nums_gen_data = np.array([5])     # the number of BP iterations
        self.BP_iter_nums_simu = np.array([5,5])

        # cnn config
        self.currently_trained_net_id = 0
        self.cnn_net_number = 1
        self.layer_num = 4
        self.filter_sizes = np.array([9,3,3,15])
        self.feature_map_nums = np.array([64,32,16,1])
        self.restore_network_from_file = False
        self.model_id = np.array([0])

        # Trianing
        self.normality_test_enabled = True
        self.normality_lambda = 1
        self.SNR_set_gen_data = np.array([0,0.5,1,1.5,2,2.5,3], dtype=np.float32)

        # Simulation
        self.eval_SNRs = np.array([0,0.5,1,1.5,2,2.5,3], np.float32)
        self.same_model_all_nets = False
        self.analyze_res_noise = True
        self.update_llr_with_epdf = False

    def parse_cmd_line(self, argv):
        # Lightweight argparse layer (existing flags still work)
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument('--function', choices=['GenData','Train','Simulation'])
        parser.add_argument('--corr', type=float)
        parser.add_argument('--net_id', type=int)
        parser.add_argument('--model_id', type=int, nargs='*')
        args, _ = parser.parse_known_args(argv[1:])
        if args.function:
            self.function = args.function
        if args.corr is not None:
            self.corr_para = args.corr
            self.corr_para_simu = self.corr_para
            self.cov_1_2_file = f'./Noise/cov_1_2_corr_para{self.corr_para:.2f}.dat'
            self.cov_1_2_file_simu = self.cov_1_2_file
        if args.net_id is not None:
            self.currently_trained_net_id = args.net_id
        if args.model_id:
            self.model_id = np.array(args.model_id, dtype=np.int32)
        # Legacy manual parsing preserved below
        if len(argv) == 1:
            return
        id = 1
        while id < len(argv):
            if argv[id]=='-Func':
                self.function = argv[id+1]
                print('Function is set to %s' % argv[id+1])
            # noise information
            elif argv[id]=='-CorrPara':
                self.corr_para = float(argv[id+1])
                self.cov_1_2_file = format('./Noise/cov_1_2_corr_para%.2f.dat' % self.corr_para)
                print('Corr para is set to %.2f' % self.corr_para)
            # Simulation
            elif argv[id]=='-UpdateLLR_Epdf':
                self.update_llr_with_epdf = (argv[id+1] == 'True')
            elif argv[id]=='-EvalSNR':
                self.eval_SNRs = np.fromstring(argv[id+1], np.float32, sep=' ')
                print('eval_SNRs is set to %s' % np.array2string(self.eval_SNRs))
            elif argv[id]=='-AnalResNoise':
                self.analyze_res_noise = (argv[id+1] == 'True')
                print('analyze_res_noise is set to %s' % str(self.analyze_res_noise))
            elif argv[id]=='-SimuCorrPara':
                self.corr_para_simu = float(argv[id+1])
                self.cov_1_2_file_simu = format('./Noise/cov_1_2_corr_para%.2f.dat' % self.corr_para_simu)
                print('Corr para for simulation is set to %.2f' % self.corr_para_simu)
            elif argv[id]=='-SameModelAllNets':
                self.same_model_all_nets = (argv[id+1]=='True')
                print('same_model_all_nets is set to %s' % str(self.same_model_all_nets))
            # BP decoding
            elif argv[id]=='-BP_IterForGenData':
                self.BP_iter_nums_gen_data = np.fromstring(argv[id+1], np.int32, sep=' ')
                print('BP iter for gen data is set to: %s' % np.array2string(self.BP_iter_nums_gen_data))
            elif argv[id]=='-BP_IterForSimu':
                self.BP_iter_nums_simu = np.fromstring(argv[id+1], np.int32, sep=' ')
                print('BP iter for simulation is set to: %s' % np.array2string(self.BP_iter_nums_simu))
            # CNN config
            elif argv[id]=='-NetNumber':
                self.cnn_net_number = np.int32(argv[id+1])
            elif argv[id]=='-CNN_Layer':
                self.layer_num = np.int32(argv[id+1])
                print('CNN layer number is set to %d' % self.layer_num)
            elif argv[id]=='-FilterSize':
                self.filter_sizes = np.fromstring(argv[id+1], np.int32, sep=' ')
                print('Filter sizes are set to %s' % np.array2string(self.filter_sizes))
            elif argv[id]=='-FeatureMap':
                self.feature_map_nums = np.fromstring(argv[id + 1], np.int32, sep=' ')
                print('Feature map numbers are set to %s' % np.array2string(self.feature_map_nums))
            # training
            elif argv[id]=='-ModelId':
                self.model_id = np.fromstring(argv[id + 1], np.int32, sep=' ')
                print('Model id is set to %s' % (np.array2string(self.model_id)))
            elif argv[id]=='-NormTest':
                self.normality_test_enabled = (argv[id+1] == 'True')
                print('Normality test: %s' % str(self.normality_test_enabled))
            elif argv[id]=='-NormLambda':
                self.normality_lambda = np.float32(argv[id+1])
                print('Normality lambda is set to %f' % self.normality_lambda)
            elif argv[id]=='-SNR_GenData':
                self.SNR_set_gen_data = np.fromstring(argv[id+1], dtype=np.float32, sep=' ')
                print('SNR set for generating data is set to %s.' % np.array2string(self.SNR_set_gen_data))
            else:
                print('Invalid parameter %s!' % argv[id])
                exit(0)
            id = id + 2
        # Ensure data folders exist
        os.makedirs('TrainingData', exist_ok=True)
        os.makedirs('TestData', exist_ok=True)
        # Sync simulation covariance if robustness test not used
        if self.corr_para_simu == self.corr_para:
            self.cov_1_2_file_simu = self.cov_1_2_file


class TrainingConfig:
    def __init__(self, top_config: TopConfig):
        # Data generation SNRs follow the top level config
        self.SNR_set_gen_data = top_config.SNR_set_gen_data

        # File locations for generated features/labels
        self.training_feature_file = os.path.join('TrainingData', 'features.bin')
        self.training_label_file = os.path.join('TrainingData', 'labels.bin')
        self.test_feature_file = os.path.join('TestData', 'features.bin')
        self.test_label_file = os.path.join('TestData', 'labels.bin')

        # Keep minibatch sizes divisible by the number of SNR points
        samples_per_snr = 100
        snr_points = len(self.SNR_set_gen_data)
        self.training_minibatch_size = samples_per_snr * snr_points
        self.test_minibatch_size = samples_per_snr * snr_points

        # Total samples (can be adjusted later if needed)
        self.training_sample_num = self.training_minibatch_size * 100
        self.test_sample_num = self.test_minibatch_size * 10

        # Training hyperparameters
        self.normality_test_enabled = top_config.normality_test_enabled
        self.normality_lambda = top_config.normality_lambda
        self.epoch_num = 5000


class NetConfig:
    def __init__(self, top_config: TopConfig):
        self.total_layers = int(top_config.layer_num)
        self.filter_sizes = np.array(top_config.filter_sizes, dtype=np.int32)
        self.feature_map_nums = np.array(top_config.feature_map_nums, dtype=np.int32)

        # CNN input/output lengths match the code length
        self.feature_length = top_config.N_code
        self.label_length = top_config.N_code

        # Save/restore behavior (restore the full network by default)
        self.save_layers = self.total_layers
        self.restore_layers = 0

        # Output locations for trained models and residual noise stats
        self.model_folder = 'Model/'
        self.residual_noise_property_folder = 'TrainingData/'
        os.makedirs(self.model_folder, exist_ok=True)
        os.makedirs(self.residual_noise_property_folder, exist_ok=True)

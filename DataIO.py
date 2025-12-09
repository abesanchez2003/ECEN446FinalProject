import numpy as np

class TrainingDataIO:
    def __init__(self, feature_filename, label_filename, total_trainig_samples, feature_length, label_length):
        self.fin_label = open(label_filename, "rb")
        self.fin_feature = open(feature_filename, "rb")
        self.total_trainig_samples = total_trainig_samples
        self.feature_length = feature_length
        self.label_length = label_length

    def __del__(self):
        self.fin_feature.close()
        self.fin_label.close()

    def load_next_mini_batch(self, mini_batch_size, factor_of_start_pos=1):
        remain_samples = mini_batch_size
        sample_id = np.random.randint(self.total_trainig_samples)
        features = np.zeros((0), dtype=np.float32)
        labels = np.zeros((0), dtype=np.float32)

        if mini_batch_size > self.total_trainig_samples:
            raise ValueError("Mini batch size should not be larger than total sample size")

        self.fin_feature.seek((self.feature_length * 4) * (sample_id // factor_of_start_pos * factor_of_start_pos), 0)
        self.fin_label.seek((self.label_length * 4) * (sample_id // factor_of_start_pos * factor_of_start_pos), 0)

        while True:
            new_feature = np.fromfile(self.fin_feature, np.float32, self.feature_length * remain_samples)
            new_label = np.fromfile(self.fin_label, np.float32, self.label_length * remain_samples)
            features = np.concatenate((features, new_feature))
            labels = np.concatenate((labels, new_label))
            remain_samples -= len(new_feature) // self.feature_length
            if remain_samples == 0:
                break
            self.fin_feature.seek(0, 0)
            self.fin_label.seek(0, 0)

        features = features.reshape((mini_batch_size, self.feature_length))
        labels = labels.reshape((mini_batch_size, self.label_length))
        return features, labels

class TestDataIO:
    def __init__(self, feature_filename, label_filename, test_sample_num, feature_length, label_length):
        self.fin_label = open(label_filename, "rb")
        self.fin_feature = open(feature_filename, "rb")
        self.test_sample_num = test_sample_num
        self.feature_length = feature_length
        self.label_length = label_length
        self.all_features = np.zeros(0, dtype=np.float32)
        self.all_labels = np.zeros(0, dtype=np.float32)
        self.data_position = 0

    def __del__(self):
        self.fin_feature.close()
        self.fin_label.close()

    def seek_file_to_zero(self):
        self.fin_feature.seek(0, 0)
        self.fin_label.seek(0, 0)

    def load_batch_for_test(self, batch_size):
        if batch_size > self.test_sample_num:
            raise ValueError("Batch size should not be larger than total sample size")
        if np.size(self.all_features) == 0:
            self.all_features = np.fromfile(self.fin_feature, np.float32, self.feature_length * self.test_sample_num)
            self.all_labels = np.fromfile(self.fin_label, np.float32, self.label_length * self.test_sample_num)
            self.all_features = np.reshape(self.all_features, [self.test_sample_num, self.feature_length])
            self.all_labels = np.reshape(self.all_labels, [self.test_sample_num, self.label_length])

        features = self.all_features[self.data_position:(self.data_position + batch_size), :]
        labels = self.all_labels[self.data_position:(self.data_position + batch_size), :]
        self.data_position += batch_size
        if self.data_position >= self.test_sample_num:
            self.data_position = 0
        return features, labels

class NoiseIO:
    def __init__(self, blk_len, read_from_file, noise_file, cov_1_2_mat_file_gen_noise, rng_seed=None):
        self.read_from_file = read_from_file
        self.blk_len = blk_len
        self.rng_seed = rng_seed

        if read_from_file:
            self.fin_noise = open(noise_file, 'rb')
        else:
            self.rng = np.random.RandomState(rng_seed)
            with open(cov_1_2_mat_file_gen_noise, 'rb') as fin_cov_file:
                cov_1_2_mat = np.fromfile(fin_cov_file, np.float32, blk_len * blk_len)
            self.cov_1_2_mat = np.reshape(cov_1_2_mat, [blk_len, blk_len]).astype(np.float32)
            cov_func = np.matmul(self.cov_1_2_mat, self.cov_1_2_mat)
            print('Correlation function (first 10): ', cov_func[0, 0:10])

    def __del__(self):
        if self.read_from_file:
            self.fin_noise.close()

    def reset_noise_generator(self):
        if self.read_from_file:
            self.fin_noise.seek(0, 0)
        else:
            self.rng = np.random.RandomState(self.rng_seed)

    def generate_noise(self, batch_size):
        if self.read_from_file:
            noise = np.fromfile(self.fin_noise, np.float32, batch_size * self.blk_len)
            noise = np.reshape(noise, [batch_size, self.blk_len])
        else:
            noise_awgn = self.rng.randn(batch_size, self.blk_len).astype(np.float32)
            noise = np.matmul(noise_awgn, self.cov_1_2_mat).astype(np.float32)
        return noise
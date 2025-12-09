import numpy as np

def atanh_np(x):
    return 0.5 * np.log((1.0 + x) / (1.0 - x + 1e-12))

class GetMatrixForBPNet:
    def __init__(self, test_H, loc_nzero_row):
        self.H = test_H.astype(np.int32)
        self.m, self.n = np.shape(test_H)
        self.H_sum_line = np.sum(self.H, axis=0)
        self.H_sum_row = np.sum(self.H, axis=1)
        self.loc_nzero_row = loc_nzero_row
        self.num_all_edges = np.size(self.loc_nzero_row[1, :])

        self.loc_nzero1 = self.loc_nzero_row[1, :] * self.n + self.loc_nzero_row[0, :]
        self.loc_nzero2 = np.sort(self.loc_nzero1)
        self.loc_nzero_line = np.append([np.mod(self.loc_nzero2, self.n)], [self.loc_nzero2 // self.n], axis=0)
        self.loc_nzero4 = self.loc_nzero_line[0, :] * self.n + self.loc_nzero_line[1, :]
        self.loc_nzero5 = np.sort(self.loc_nzero4)

    def get_Matrix_VC(self):
        H_x_to_xe0 = np.zeros([self.num_all_edges, self.n], np.float32)
        H_sum_by_V_to_C = np.zeros([self.num_all_edges, self.num_all_edges], dtype=np.float32)
        H_xe_last_to_y = np.zeros([self.n, self.num_all_edges], dtype=np.float32)
        Map_row_to_line = np.zeros([self.num_all_edges, 1])

        for i in range(0, self.num_all_edges):
            Map_row_to_line[i] = np.where(self.loc_nzero1 == self.loc_nzero2[i])

        map_H_row_to_line = np.zeros([self.num_all_edges, self.num_all_edges], dtype=np.float32)
        for i in range(0, self.num_all_edges):
            map_H_row_to_line[i, int(Map_row_to_line[i])] = 1

        count = 0
        for i in range(0, self.n):
            temp = count + self.H_sum_line[i]
            H_sum_by_V_to_C[count:temp, count:temp] = 1
            H_xe_last_to_y[i, count:temp] = 1
            H_x_to_xe0[count:temp, i] = 1
            for j in range(0, self.H_sum_line[i]):
                H_sum_by_V_to_C[count + j, count + j] = 0
            count = count + self.H_sum_line[i]
        return H_x_to_xe0, np.matmul(H_sum_by_V_to_C, map_H_row_to_line), np.matmul(H_xe_last_to_y, map_H_row_to_line)

    def get_Matrix_CV(self):
        H_sum_by_C_to_V = np.zeros([self.num_all_edges, self.num_all_edges], dtype=np.float32)
        Map_line_to_row = np.zeros([self.num_all_edges, 1])
        for i in range(0, self.num_all_edges):
            Map_line_to_row[i] = np.where(self.loc_nzero4 == self.loc_nzero5[i])

        map_H_line_to_row = np.zeros([self.num_all_edges, self.num_all_edges], dtype=np.float32)
        for i in range(0, np.size(self.loc_nzero1)):
            map_H_line_to_row[i, int(Map_line_to_row[i])] = 1

        count = 0
        for i in range(0, self.m):
            temp = count + self.H_sum_row[i]
            H_sum_by_C_to_V[count:temp, count:temp] = 1
            for j in range(0, self.H_sum_row[i]):
                H_sum_by_C_to_V[count + j, count + j] = 0
            count = count + self.H_sum_row[i]
        return np.matmul(H_sum_by_C_to_V, map_H_line_to_row)

class BP_NetDecoder:
    def __init__(self, H, batch_size):
        _, self.v_node_num = np.shape(H)
        ii, jj = np.nonzero(H)
        loc_nzero_row = np.array([ii, jj])
        self.num_all_edges = np.size(loc_nzero_row[1, :])
        gm1 = GetMatrixForBPNet(H[:, :], loc_nzero_row)
        self.H_sumC_to_V = gm1.get_Matrix_CV()
        self.H_x_to_xe0, self.H_sumV_to_C, self.H_xe_v_sumc_to_y = gm1.get_Matrix_VC()
        self.batch_size = batch_size

    def one_bp_iteration(self, xe_v2c_pre_iter, xe_0):
        xe_tanh = np.tanh(xe_v2c_pre_iter / 2.0)
        sign = np.sign(xe_tanh)
        # product of tanh messages per check, using log-space trick from original
        xe_sum_log_img = self.H_sumC_to_V @ (((1 - sign) / 2.0) * np.pi)
        xe_sum_log_real = self.H_sumC_to_V @ np.log(1e-8 + np.abs(xe_tanh))
        xe_product = np.exp(xe_sum_log_real) * np.cos(xe_sum_log_img)
        xe_pd_modified = xe_product + np.sign(xe_product) * (-2e-7)
        xe_v_sumc = 2.0 * atanh_np(xe_pd_modified)
        xe_c_sumv = xe_0 + (self.H_sumV_to_C @ xe_v_sumc)
        return xe_v_sumc, xe_c_sumv

    def decode(self, llr_in, bp_iter_num):
        real_batch_size, num_v_node = np.shape(llr_in)
        if real_batch_size != self.batch_size:
            pad = np.zeros([self.batch_size - real_batch_size, num_v_node], dtype=np.float32)
            llr_pad = np.concatenate([llr_in, pad], axis=0)
        else:
            llr_pad = llr_in
        llr_into_bp_net = llr_pad.T  # (v_nodes, batch)

        xe_0 = self.H_x_to_xe0 @ llr_into_bp_net
        xe_v2c_pre_iter = xe_0.copy()
        for _ in range(max(1, bp_iter_num - 1)):
            xe_v_sumc, xe_c_sumv = self.one_bp_iteration(xe_v2c_pre_iter, xe_0)
            xe_v2c_pre_iter = xe_c_sumv

        bp_out_llr = llr_into_bp_net + (self.H_xe_v_sumc_to_y @ xe_v_sumc)
        dec = ((1 - np.sign(bp_out_llr)) // 2).astype(np.int32).T
        if real_batch_size != self.batch_size:
            dec = dec[:real_batch_size, :]
        return dec
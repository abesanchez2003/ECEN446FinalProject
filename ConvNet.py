import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNetTorch(nn.Module):
    def __init__(self, net_config):
        super().__init__()
        f = net_config.filter_sizes
        c = net_config.feature_map_nums
        self.conv1 = nn.Conv1d(1, int(c[0]), kernel_size=int(f[0]), padding=int(f[0]) // 2)
        self.conv2 = nn.Conv1d(int(c[0]), int(c[1]), kernel_size=int(f[1]), padding=int(f[1]) // 2)
        self.conv3 = nn.Conv1d(int(c[1]), int(c[2]), kernel_size=int(f[2]), padding=int(f[2]) // 2)
        self.conv4 = nn.Conv1d(int(c[2]), int(c[3]), kernel_size=int(f[3]), padding=int(f[3]) // 2)
        self.bn1 = nn.BatchNorm1d(int(c[0]))
        self.bn2 = nn.BatchNorm1d(int(c[1]))
        self.bn3 = nn.BatchNorm1d(int(c[2]))

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        # x: (batch, N_code)
        x = x.unsqueeze(1)                # (batch, 1, N_code)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)                 # (batch, out_ch, N_code)
        if x.size(1) == 1:
            x = x.squeeze(1)              # (batch, N_code)
        return x
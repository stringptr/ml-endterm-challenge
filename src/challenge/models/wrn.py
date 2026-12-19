"""Wide ResNet (Zagoruyko & Komodakis, 2016), pre-activation blocks.

Reference implementation: https://github.com/kuangliu/pytorch-cifar (MIT).
"""

import torch.nn as nn
import torch.nn.functional as F


class WideBasic(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch and stride == 1
            else nn.Conv2d(in_ch, out_ch, 1, stride, bias=False)
        )

    def forward(self, x):
        out = self.dropout(self.conv1(F.relu(self.bn1(x))))
        out = self.conv2(F.relu(self.bn2(out)))
        return out + self.shortcut(x)


class WideResNet(nn.Module):
    # WRN-depth-k: n_blocks = (depth - 4) / 6
    def __init__(self, depth=28, widen=4, dropout=0.0, num_classes=10):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        ch = [16, 16 * widen, 32 * widen, 64 * widen]
        self.conv1 = nn.Conv2d(3, ch[0], 3, 1, 1, bias=False)
        self.block1 = self._stage(ch[0], ch[1], 1, n, dropout)
        self.block2 = self._stage(ch[1], ch[2], 2, n, dropout)
        self.block3 = self._stage(ch[2], ch[3], 2, n, dropout)
        self.bn = nn.BatchNorm2d(ch[3])
        self.fc = nn.Linear(ch[3], num_classes)

    @staticmethod
    def _stage(in_ch, out_ch, stride, n, dropout):
        layers = [WideBasic(in_ch, out_ch, stride, dropout)]
        layers += [WideBasic(out_ch, out_ch) for _ in range(n - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block3(self.block2(self.block1(x)))
        x = F.relu(self.bn(x))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

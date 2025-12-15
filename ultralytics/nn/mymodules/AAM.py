import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward


class AAM(nn.Module):
    def __init__(self, c1, c2, wave='haar'):
        super().__init__()
        assert c2 % 4 == 0, f"out_channels({c2}) must be divisible by 4"
        self.dwt = DWTForward(J=1, wave=wave, mode='zero')

        branch_c = c2 // 4

        # 对多通道输入，直接使用卷积处理整体 LL/LH/HL/HH 张量
        self.conv_ll = nn.Conv2d(c1, branch_c, 3, padding=1)
        self.conv_lh = nn.Conv2d(c1, branch_c, 3, padding=1)
        self.conv_hl = nn.Conv2d(c1, branch_c, 3, padding=1)
        self.conv_hh = nn.Conv2d(c1, branch_c, 3, padding=1)

        self.fuse = nn.Sequential(
            nn.Conv2d(c2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )

        self.shortcut = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        )

    def forward(self, x):
        print("x1 shape:", x.shape)  # 建议保留
        # print("x[:, :, 0, :, :].shape:", x[:, :, 0, :, :].shape)

        B, C, H, W = x.shape

        # 自动填充奇数
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            H, W = H + pad_h, W + pad_w

        yl, yh = self.dwt(x)  # yl: [B, C, H//2, W//2], yh[0]: [B, C, 3, H//2, W//2]

        yh0 = yh[0]  # [B, C, 3, H//2, W//2]
        LH = self.conv_lh(yh0[:, :, 0, :, :])
        HL = self.conv_hl(yh0[:, :, 1, :, :])
        HH = self.conv_hh(yh0[:, :, 2, :, :])
        LL = self.conv_ll(yl)

        out = torch.cat([LL, LH, HL, HH], dim=1)  # [B, c2, H//2, W//2]
        return self.fuse(out) + self.shortcut(x)


# if __name__ == "__main__":
#     x = torch.randn(2, 64, 223, 225)  # 任意尺寸
#     aam = AAM(64, 128)
#     out = aam(x)
#     print(f"input: {x.shape}, output: {out.shape}")  # 预期: [2, 128, 112, 113]
# def __init__(self, c1, c2, wave='haar'):
#     super().__init__()
#     print(f"AAM init with c1={c1}, c2={c2}")


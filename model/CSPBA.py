import torch
import torch.nn as nn

class ChannelAttentionConv(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttentionConv, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 输入 x 的形状为 (B, C, H, W)
        avg_out = torch.mean(x, dim=(2, 3), keepdim=True)  # 全局平均池化 (B, C, 1, 1)

        # 使用 torch.amax 或分步 torch.max
        try:
            max_out = torch.amax(x, dim=(2, 3), keepdim=True)  # 全局最大池化 (B, C, 1, 1)
        except AttributeError:
            # 如果 torch.amax 不可用，使用逐步 torch.max
            max_out, _ = torch.max(x, dim=2, keepdim=True)
            max_out, _ = torch.max(max_out, dim=3, keepdim=True)

        # 平均池化通路
        avg_out = self.conv2(self.relu(self.conv1(avg_out)))  # (B, C, 1, 1)
        # 最大池化通路
        max_out = self.conv2(self.relu(self.conv1(max_out)))  # (B, C, 1, 1)

        # 相加并归一化
        attention = self.sigmoid(avg_out + max_out)  # (B, C, 1, 1)
        return x * attention  # 广播乘法，重新加权 (B, C, H, W)



class SpatialAttentionConv(nn.Module):
    def __init__(self):
        super(SpatialAttentionConv, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3, bias=False)  # 使用 7x7 卷积感受更大的空间范围
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 输入 x 的形状为 (B, C, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)  # 通道平均 (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # 通道最大 (B, 1, H, W)

        # 拼接后卷积生成空间权重
        attention = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        attention = self.conv(attention)  # 卷积生成注意力权重 (B, 1, H, W)
        attention = self.sigmoid(attention)  # 归一化到 [0, 1]
        return x * attention  # 按元素乘，返回空间增强的特征


class BlockAttentionConv(nn.Module):
    def __init__(self, in_channels, block_size=4, reduction=16):
        super(BlockAttentionConv, self).__init__()
        self.spatial_attention = SpatialAttentionConv()
        self.channel_attention = ChannelAttentionConv(in_channels, reduction)
        self.block_size = block_size
        self.alpha = nn.Parameter(torch.tensor(0.5))


    def forward(self, x):

        # 输入 x 的形状为 (B, C, H, W)
        b, c, h, w = x.size()
        # 确保 H 和 W 是 block_size 的倍数
        # print(x.shape)
        if(self.block_size != 1):
            assert h % self.block_size == 0 and w % self.block_size == 0, "Input size must be divisible by block_size"

        h_block = h // self.block_size
        w_block = w // self.block_size

        # 将特征划分为块
        x = x.view(b, c, h_block, self.block_size, w_block, self.block_size)  # (B, C, H_b, P, W_b, P)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()  # (B, H_b, W_b, C, P, P)
        x = x.view(-1, c, self.block_size, self.block_size)  # 每个块的特征 (B * H_b * W_b, C, P, P)

        # 分别对每个块应用空间注意力和通道注意力
        spx = self.spatial_attention(x)
        chx = self.channel_attention(x)
        x = x + (self.alpha*chx + (1-self.alpha)*spx)

        # 恢复到原始特征图
        x = x.view(b, h_block, w_block, c, self.block_size, self.block_size)  # (B, H_b, W_b, C, P, P)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()  # (B, C, H_b, P, W_b, P)
        x = x.view(b, c, h, w)  # (B, C, H, W)

        return x


if __name__ == "__main__":
    input_tensor = torch.randn(2, 64, 32, 32)  # 输入 (B, C, H, W)
    block_attention = BlockAttentionConv(in_channels=64, block_size=4, reduction=16)
    output = block_attention(input_tensor)
    print("输出特征图的形状:", output.shape)  # 输出应为 (2, 64, 32, 32)

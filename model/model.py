import numpy as np
from CSPBA import BlockAttentionConv
from Res2Net import res2net50_v1b_26w_4s
import torch
import torch.nn as nn
import torch.nn.functional as F



class SobelEdgeExtract(nn.Module):
    def __init__(self):
        super(SobelEdgeExtract, self).__init__()

        # 定义 Sobel 核 (3x3)
        sobel_x_kernel = torch.tensor([[-1., 0., 1.],
                                       [-2., 0., 2.],
                                       [-1., 0., 1.]]).unsqueeze(0).unsqueeze(0)

        sobel_y_kernel = torch.tensor([[-1., -2., -1.],
                                       [0., 0., 0.],
                                       [1., 2., 1.]]).unsqueeze(0).unsqueeze(0)

        # 使用分组卷积来处理多个通道
        self.sobel_x = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)
        self.sobel_y = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)

        # 固定 Sobel 核
        self.sobel_x.weight = nn.Parameter(sobel_x_kernel, requires_grad=False)
        self.sobel_y.weight = nn.Parameter(sobel_y_kernel, requires_grad=False)

    def forward(self, x):
        """
        x: 输入图像 (B, C, H, W)
        返回: 每通道的 Sobel 边缘特征 (B, C, H, W)
        """
        batch_size, channels, height, width = x.shape

        # 将输入 reshape 为 (B*C, 1, H, W) 来处理所有通道
        x_reshaped = x.view(-1, 1, height, width)

        # 计算 Sobel 边缘特征
        edge_x = self.sobel_x(x_reshaped)
        edge_y = self.sobel_y(x_reshaped)

        # 计算梯度幅值，并防止 NaN 或 Inf
        edge_magnitude = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)

        # 将结果 reshape 回 (B, C, H, W)
        edge_magnitude = edge_magnitude.view(batch_size, channels, height, width)

        return edge_magnitude


def loadweights(model):
    path = "/"
    print('Load weights {}.'.format(path))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_dict = model.state_dict()
    pretrained_dict = torch.load(path, map_location=device)
    print(pretrained_dict.keys())
    print(model_dict.keys())
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if
                       k in model_dict and np.shape(model_dict[k]) == np.shape(v)}
    # 更新模型参数
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    print(
        f"Model weights loaded successfully with partial matching.pretrained_dict:{len(pretrained_dict.keys())},model_dict:{len(model_dict.keys())}")

class DoubleStreamModel(nn.Module):
    def __init__(self, dims=[256, 512, 1024, 2048]):
        super(DoubleStreamModel, self).__init__()
        self.size = 384
        self.res2net =res2net50_v1b_26w_4s()

        self.edgeextract = SobelEdgeExtract()

        self.rgbbo1 = BlockAttentionConv(in_channels=dims[0], block_size=12, reduction=16)
        self.rgbbo2 = BlockAttentionConv(in_channels=dims[1], block_size=12, reduction=16)
        self.rgbbo3 = BlockAttentionConv(in_channels=dims[2], block_size=12, reduction=16)
        self.rgbbo4 = BlockAttentionConv(in_channels=dims[3], block_size=12, reduction=16)

        self.getmask0 = nn.Conv2d(dims[0], 1, kernel_size=1)
        self.getmask1 = nn.Conv2d(dims[1], 1, kernel_size=1)
        self.getmask2 = nn.Conv2d(dims[2], 1, kernel_size=1)
        self.getmask3 = nn.Conv2d(dims[3], 1, kernel_size=1)

        self.channel_reduction_4_to_3 = nn.Conv2d(dims[3], dims[2], kernel_size=1)
        self.channel_reduction_3_to_2 = nn.Conv2d(dims[2], dims[1], kernel_size=1)
        self.channel_reduction_2_to_1 = nn.Conv2d(dims[1], dims[0], kernel_size=1)

        self.edge_res2net =res2net50_v1b_26w_4s()
        self.edge_bo1 = BlockAttentionConv(in_channels=dims[0], block_size=12, reduction=16)
        self.edge_bo2 = BlockAttentionConv(in_channels=dims[1], block_size=12, reduction=16)
        self.edge_bo3 = BlockAttentionConv(in_channels=dims[2], block_size=12, reduction=16)
        self.edge_bo4 = BlockAttentionConv(in_channels=dims[3], block_size=12, reduction=16)

        self.edge_getmask0 = nn.Conv2d(dims[0], 1, kernel_size=1)
        self.edge_getmask1 = nn.Conv2d(dims[1], 1, kernel_size=1)
        self.edge_getmask2 = nn.Conv2d(dims[2], 1, kernel_size=1)
        self.edge_getmask3 = nn.Conv2d(dims[3], 1, kernel_size=1)

        self.edge_channel_reduction_4_to_3 = nn.Conv2d(dims[3], dims[2], kernel_size=1)
        self.edge_channel_reduction_3_to_2 = nn.Conv2d(dims[2], dims[1], kernel_size=1)
        self.edge_channel_reduction_2_to_1 = nn.Conv2d(dims[1], dims[0], kernel_size=1)

        loadweights(self.res2net)
        loadweights(self.edge_res2net)

    def forward(self, x):

        x1, x2, x3, x4 = self.res2net(x)

        # 边缘流特征提取
        edge_x = self.edgeextract(x)  # Sobel 提取边缘
        edge_x1, edge_x2, edge_x3, edge_x4 = self.edge_res2net(edge_x)

        # 计算 RGB 特征提取后的边缘特征
        rgb_ex_edge4 = self.edgeextract(x4)
        rgb_ex_edge3 = self.edgeextract(x3)
        rgb_ex_edge2 = self.edgeextract(x2)
        rgb_ex_edge1 = self.edgeextract(x1)

        # ========== RGB 流前向传播 ==========
        # 最深层
        x4 = self.rgbbo4(x4+edge_x4)
        mask4 = self.getmask3(x4)

        # 第三层
        x4_upsampled = F.interpolate(x4, size=x3.shape[2:], mode='bilinear', align_corners=True)
        x4_upsampled = self.channel_reduction_4_to_3(x4_upsampled)
        x3 = self.rgbbo3(x3 + x4_upsampled+edge_x3)
        mask3 = self.getmask2(x3)

        # 第二层
        x3_upsampled = F.interpolate(x3, size=x2.shape[2:], mode='bilinear', align_corners=True)
        x3_upsampled = self.channel_reduction_3_to_2(x3_upsampled)
        x2 = self.rgbbo2(x2 + x3_upsampled+edge_x2)
        mask2 = self.getmask1(x2)

        # 第一层
        x2_upsampled = F.interpolate(x2, size=x1.shape[2:], mode='bilinear', align_corners=True)
        x2_upsampled = self.channel_reduction_2_to_1(x2_upsampled)
        x1 = self.rgbbo1(x1 + x2_upsampled+edge_x1)
        mask1 = self.getmask0(x1)

        # ========== 边缘流前向传播 ==========
        # 最深层
        edge_x4 = self.edge_bo4(edge_x4 + rgb_ex_edge4)
        edge_mask4 = self.edge_getmask3(edge_x4)

        # 第三层
        edge_x4_upsampled = F.interpolate(edge_x4, size=edge_x3.shape[2:], mode='bilinear', align_corners=True)
        edge_x4_upsampled = self.edge_channel_reduction_4_to_3(edge_x4_upsampled)
        edge_x3 = self.edge_bo3(edge_x3 + edge_x4_upsampled + rgb_ex_edge3)
        edge_mask3 = self.edge_getmask2(edge_x3)

        # 第二层
        edge_x3_upsampled = F.interpolate(edge_x3, size=edge_x2.shape[2:], mode='bilinear', align_corners=True)
        edge_x3_upsampled = self.edge_channel_reduction_3_to_2(edge_x3_upsampled)
        edge_x2 = self.edge_bo2(edge_x2 + edge_x3_upsampled + rgb_ex_edge2)
        edge_mask2 = self.edge_getmask1(edge_x2)

        # 第一层
        edge_x2_upsampled = F.interpolate(edge_x2, size=edge_x1.shape[2:], mode='bilinear', align_corners=True)
        edge_x2_upsampled = self.edge_channel_reduction_2_to_1(edge_x2_upsampled)
        edge_x1 = self.edge_bo1(edge_x1 + edge_x2_upsampled + rgb_ex_edge1)
        edge_mask1 = self.edge_getmask0(edge_x1)

        mask1 = F.interpolate(mask1, size=(self.size, self.size), mode='bilinear', align_corners=True)
        mask2 = F.interpolate(mask2, size=(self.size,self.size), mode='bilinear', align_corners=True)
        mask3 = F.interpolate(mask3, size=(self.size, self.size), mode='bilinear', align_corners=True)
        mask4 = F.interpolate(mask4, size=(self.size, self.size), mode='bilinear', align_corners=True)

        edge_mask1 = F.interpolate(edge_mask1, size=(self.size, self.size), mode='bilinear', align_corners=True)
        edge_mask2 = F.interpolate(edge_mask2, size=(self.size, self.size), mode='bilinear', align_corners=True)
        edge_mask3 = F.interpolate(edge_mask3, size=(self.size, self.size), mode='bilinear', align_corners=True)
        edge_mask4 = F.interpolate(edge_mask4, size=(self.size, self.size), mode='bilinear', align_corners=True)

        # 输出所有层的掩码
        return mask1, mask2, mask3, mask4, edge_mask1, edge_mask2, edge_mask3, edge_mask4



if __name__ == '__main__':
    model = DoubleStreamModel()
    x = torch.randn(2, 3, 512,512)
    rgb_mask1,rgb_mask2,rgb_mask3,rgb_mask4,edge_mask1,edge_mask2,edge_mask3,edge_mask4 = model(x)
    print(rgb_mask1.shape)
    print(rgb_mask2.shape)
    print(rgb_mask3.shape)
    print(rgb_mask4.shape)
    print(edge_mask1.shape)
    print(edge_mask2.shape)
    print(edge_mask3.shape)
    print(edge_mask4.shape)



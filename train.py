import torch
import os
from torch import nn
from torch.utils.data import random_split, ConcatDataset, DataLoader
from tqdm import tqdm
import torch.optim as optim
import torch.nn.functional as F
import time
from sklearn import metrics
from utils import computeLocalizationMetrics, dice_loss
from utils import write_logger, set_random_seed
import datetime
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import transforms
from model import DoubleStreamModel

tb = SummaryWriter()
testi = 1
set_random_seed(1221)
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

print("cuda ", torch.cuda.is_available())


now = datetime.datetime.now()
filename_log = 'Results-' + str(now) + '.txt'

checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

transform = transforms.Compose([
     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # 归一化
])
img_size = 384
need_test = False
train_dataset, test_dataset = random_split(overall_dataset, [train_size, test_size])
training_generator = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4,drop_last = True)

validation_generator = DataLoader(test_dataset, batch_size=4, shuffle=True, num_workers=4,drop_last = True)


model = DoubleStreamModel().to(device)
optimizer = optim.Adam(model.parameters(),lr=1e-4, betas=(0.9, 0.999),weight_decay=5e-4)
criterion = nn.BCELoss(reduction='mean').to(device)

checkpoint_path = os.path.join('checkpoints', 'daul_res2net50_pretrain_v1.pth')
if os.path.isfile(checkpoint_path):
    # 加载模型、优化器和调度器的状态
    checkpoint = torch.load(checkpoint_path)
    try:
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print("Missing keys:", missing_keys)
        print("Unexpected keys:", unexpected_keys)
        print("Model weights loaded successfully with partial matching.")
        print("Checkpoint loaded successfully.")
    except Exception as e:
        print(e, "error")
else:
    print(f"Checkpoint file '{checkpoint_path}' not found. Training from scratch.")


max_val_auc = 0
max_val_iou = [0.0, 0.0]
max_f1 = 0

start_time = time.time()
for epoch in range(30):
    for sample in tqdm(training_generator):
        model.train()
        optimizer.zero_grad()

        img = sample[0].to(device)
        tar = sample[1].to(device)

        edge_tar = tar.unsqueeze(1)
        sobel_x = torch.tensor([[-1., 0., 1.],
                                [-2., 0., 2.],
                                [-1., 0., 1.]]).view(1, 1, 3, 3).to(device)  # 水平方向核
        sobel_y = torch.tensor([[-1., -2., -1.],
                                [ 0.,  0.,  0.],
                                [ 1.,  2.,  1.]]).view(1, 1, 3, 3).to(device)  # 垂直方向核
        edge_x = F.conv2d(edge_tar, sobel_x, padding=1)
        edge_y = F.conv2d(edge_tar, sobel_y, padding=1)
        edge_tar = torch.sqrt(edge_x ** 2 + edge_y ** 2)
        edge_tar = edge_tar.squeeze()

        rgb_mask1,rgb_mask2,rgb_mask3,rgb_mask4,edge_mask1,edge_mask2,edge_mask3,edge_mask4 = model(img)

        rgb_mask1 = torch.sigmoid(rgb_mask1)
        rgb_mask2 = torch.sigmoid(rgb_mask2)
        rgb_mask3 = torch.sigmoid(rgb_mask3)
        rgb_mask4 = torch.sigmoid(rgb_mask4)

        edge_mask1 = torch.sigmoid(edge_mask1)
        edge_mask2 = torch.sigmoid(edge_mask2)
        edge_mask3 = torch.sigmoid(edge_mask3)
        edge_mask4 = torch.sigmoid(edge_mask4)
        #
        rgb_mask1 = rgb_mask1.squeeze()
        rgb_mask2 = rgb_mask2.squeeze()
        rgb_mask3 = rgb_mask3.squeeze()
        rgb_mask4 = rgb_mask4.squeeze()
        edge_mask1 = edge_mask1.squeeze()
        edge_mask2 = edge_mask2.squeeze()
        edge_mask3 = edge_mask3.squeeze()
        edge_mask4 = edge_mask4.squeeze()

        tar = tar.clamp(0, 1)
        edge_tar = edge_tar.clamp(0, 1)
        rgb_loss1 = criterion(rgb_mask1, tar) + dice_loss(rgb_mask1, tar)
        rgb_loss2 = criterion(rgb_mask2, tar) + dice_loss(rgb_mask2, tar)
        rgb_loss3 = criterion(rgb_mask3, tar) + dice_loss(rgb_mask3, tar)
        rgb_loss4 = criterion(rgb_mask4, tar) + dice_loss(rgb_mask4, tar)

        edge_loss1 = criterion(edge_mask1, edge_tar) + dice_loss(edge_mask1, edge_tar)
        edge_loss2 = criterion(edge_mask2, edge_tar) + dice_loss(edge_mask2, edge_tar)
        edge_loss3 = criterion(edge_mask3, edge_tar) + dice_loss(edge_mask3, edge_tar)
        edge_loss4 = criterion(edge_mask4, edge_tar) + dice_loss(edge_mask4, edge_tar)

        loss1 = (rgb_loss1 + edge_loss1)*0.4
        loss2 = (rgb_loss2 + edge_loss2)*0.3
        loss3 = (rgb_loss3 + edge_loss3)*0.2
        loss4 = (rgb_loss4 + edge_loss4)*0.1

        total_loss = loss1 + loss2 + loss3 + loss4
        total_loss.backward()

        optimizer.step()

    if need_test:
        with torch.no_grad():
            model.eval()
            val_pred = []
            val_tar = []
            auc = []
            f1 = []
            f1th = []
            for img, tar in tqdm(validation_generator):
                img, tar = img.to(device), tar.to(device)
                rgb_mask1, rgb_mask2, rgb_mask3, rgb_mask4, edge_mask1, edge_mask2, edge_mask3, edge_mask4 = model(img)  # 4 256 256
                pred = rgb_mask1
                pred = F.interpolate(pred, img.shape[2:], mode='bilinear', align_corners=True)
                y_score = pred

                for yy_true, yy_pred in zip(tar.cpu().numpy(), y_score.cpu().numpy()):
                    try:
                        this = metrics.roc_auc_score(yy_true.astype(int).ravel(), yy_pred.ravel())
                        that = metrics.roc_auc_score(yy_true.astype(int).ravel(), (1 - yy_pred).ravel())
                        auc.append(max(this, that))

                        F1_best, F1_th = computeLocalizationMetrics(yy_pred, yy_true)
                        f1.append(F1_best)
                        f1th.append(F1_th)

                    except ValueError:
                        pass

            val_auc = np.mean(auc)
            mf1 = np.mean(f1)
            midf1 = np.mean(f1th)

            val_pred = []
            val_tar = []
            max_val_auc = val_auc
            max_f1 = mf1

            checkpoint_path = os.path.join(checkpoint_dir, f'daul_progressive_{epoch}.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, checkpoint_path)
            testi += 1
            logs = {'epoch': epoch, 'Validation AUC': val_auc,
                        'Max Validaton_AUC': max_val_auc,  "max_f1": mf1,
                        "mean_f1": midf1}
            tb.add_scalar("auc", val_auc, epoch + 1)
            write_logger(filename_log, **logs)

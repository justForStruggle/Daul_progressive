
def extractGTs(gt, erodeKernSize=15, dilateKernSize=11):
    from scipy.ndimage import minimum_filter, maximum_filter
    gt1 = minimum_filter(gt, erodeKernSize)
    gt0 = np.logical_not(maximum_filter(gt, dilateKernSize))
    return gt0, gt1

def computeF1(FP, TP, FN, TN):
    return 2 * TP / np.maximum((2 * TP + FN + FP), 1e-32)

def computeMetrics_th(values, gt, gt0, gt1, th):
    values = values > th
    values = values.flatten().astype(np.uint8)
    gt = gt.flatten().astype(np.uint8)
    gt0 = gt0.flatten().astype(np.uint8)
    gt1 = gt1.flatten().astype(np.uint8)

    gt = gt[(gt0 + gt1) > 0]
    values = values[(gt0 + gt1) > 0]

    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(gt, values, labels=[0, 1])

    TN = cm[0, 0]
    FN = cm[1, 0]
    FP = cm[0, 1]
    TP = cm[1, 1]

    return FP, TP, FN, TN

def computeMetricsContinue(values, gt0, gt1):
    values = values.flatten().astype(np.float32)
    gt0 = gt0.flatten().astype(np.float32)
    gt1 = gt1.flatten().astype(np.float32)

    inds = np.argsort(values)
    inds = inds[(gt0[inds] + gt1[inds]) > 0]
    vet_th = values[inds]
    gt0 = gt0[inds]
    gt1 = gt1[inds]

    TN = np.cumsum(gt0)
    FN = np.cumsum(gt1)
    FP = np.sum(gt0) - TN
    TP = np.sum(gt1) - FN

    msk = np.pad(vet_th[1:] > vet_th[:-1], (0, 1), mode='constant', constant_values=True)
    FP = FP[msk]
    TP = TP[msk]
    FN = FN[msk]
    TN = TN[msk]
    vet_th = vet_th[msk]

    return FP, TP, FN, TN, vet_th

def computeLocalizationMetrics(map, gt):
    gt0, gt1 = extractGTs(gt)

    # best threshold
    try:
        FP, TP, FN, TN, _ = computeMetricsContinue(map, gt0, gt1)
        f1 = computeF1(FP, TP, FN, TN)
        f1i = computeF1(TN, FN, TP, FP)
        F1_best = max(np.max(f1), np.max(f1i))
    except:
        import traceback
        traceback.print_exc()
        F1_best = np.nan

    # fixed threshold
    try:
        FP, TP, FN, TN = computeMetrics_th(map, gt, gt0, gt1, 0.5)
        f1 = computeF1(FP, TP, FN, TN)
        f1i = computeF1(TN, FN, TP, FP)
        F1_th = max(f1, f1i)
    except:
        import traceback
        traceback.print_exc()
        F1_th = np.nan

    return F1_best, F1_th


def dice_loss(pred, target, epsilon=1e-6):
    """
    Dice Loss for binary segmentation.
    Args:
        pred (torch.Tensor): Predicted tensor of shape [B, 1, H, W] or [B, H, W].
        target (torch.Tensor): Ground truth tensor of shape [B, 1, H, W] or [B, H, W].
        epsilon (float): Small value to avoid division by zero.
    Returns:
        torch.Tensor: Dice Loss value.
    """
    # Flatten tensors to [B, -1]
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)

    # Calculate intersection and union
    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)

    # Dice coefficient
    dice = (2 * intersection + epsilon) / (union + epsilon)

    # Dice Loss
    return 1 - dice.mean()


import os
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
import sys
import random
from torchvision.transforms.functional import normalize


# 计算IOU
def compute_iou(y_pred, y_true, threshold=0.5):
    y_pred_bin = (y_pred >= threshold).astype(int)  # 二值化
    intersection = np.logical_and(y_pred_bin, y_true).sum()
    union = np.logical_or(y_pred_bin, y_true).sum()
    return intersection / (union + 1e-8)


# 计算MCC
def compute_mcc(y_pred, y_true, threshold=0.5):
    y_pred_bin = (y_pred >= threshold).astype(int)  # 二值化
    TP = np.sum((y_pred_bin == 1) & (y_true == 1))
    TN = np.sum((y_pred_bin == 0) & (y_true == 0))
    FP = np.sum((y_pred_bin == 1) & (y_true == 0))
    FN = np.sum((y_pred_bin == 0) & (y_true == 1))

    numerator = (TP * TN - FP * FN)
    denominator = np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))

    return numerator / denominator if denominator > 0 else 0


# 计算FPR
def calculate_fpr(gt_flat, pred_binary):
    true_negative = np.logical_and(np.logical_not(gt_flat), np.logical_not(pred_binary)).sum()
    false_positive = np.logical_and(np.logical_not(gt_flat), pred_binary).sum()
    fpr = false_positive / (false_positive + true_negative + 1e-8)  # Add a small epsilon to avoid division by zero
    return fpr


def get_dataset_mean(training_generator):
    mean = 0.
    std = 0.
    nb_samples = 0.
    for data, _ in training_generator:
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples


def batch_intersection_union(predict, target, num_class):
    _, predict = torch.max(predict, 1)
    if target.shape == torch.Size([4, 3, 256, 256]):
        _, target = torch.max(target, 1)

    predict = predict + 1  # no intersection indexes will be 0. Overlaps with background, thus, as a solution, is why all indexes are incrased by 1
    target = target + 1

    predict = predict * (target > 0).long()
    intersection = predict * (predict == target).long()

    area_inter = torch.histc(intersection.float(), bins=num_class, max=num_class, min=1)
    area_pred = torch.histc(predict.float(), bins=num_class, max=num_class, min=1)
    area_lab = torch.histc(target.float(), bins=num_class, max=num_class, min=1)
    area_union = area_pred + area_lab - area_inter
    assert (area_inter <= area_union).all(), "Intersection area should be smaller than Union area"
    return area_inter.cpu().numpy(), area_union.cpu().numpy()

def write_logger(filename_log, **kwargs):
    if not os.path.isdir('results'):
        os.mkdir('results')
    f = open('results/' + filename_log, "a")
    if kwargs['epoch'] == 0:
        f.write("Training CONFIGS are: ")
        f.write("\n")

    for key, value in kwargs.items():
        f.write(str(key) + ": " + str(value) + "\n")
    f.write("\n")
    f.close()


def set_random_seed(seed, deterministic=False):
    """Set random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def calfeaturevectors(feat, mask):
    # feat and mask both should be BXCXHXW
    out = torch.mul(feat.unsqueeze(dim=1), mask.unsqueeze(dim=2)).float()
    sum_feat = torch.sum(out, dim=(3, 4))
    mask_sum = torch.sum(mask, dim=(2, 3))
    mean_feat = sum_feat / ((mask_sum + 1e-16).unsqueeze(dim=2))
    return mean_feat


def one_hot(label, n_class, device=None):
    # label should be BXHXW
    B, H, W = label.shape
    encoded = torch.zeros(size=(B, n_class, H, W))
    if device:
        encoded = encoded.to(device)
    encoded = encoded.scatter_(1, label.unsqueeze(1), 1)
    return encoded


def denormalize(tensor, mean, std):
    mean = np.array(mean)
    std = np.array(std)

    _mean = -mean / std
    _std = 1 / std
    return normalize(tensor, _mean, _std)


class Denormalize(object):
    def __init__(self, mean, std):
        mean = np.array(mean)
        std = np.array(std)
        self._mean = -mean / std
        self._std = 1 / std

    def __call__(self, tensor):
        if isinstance(tensor, np.ndarray):
            return (tensor - self._mean.reshape(-1, 1, 1)) / self._std.reshape(-1, 1, 1)
        return normalize(tensor, self._mean, self._std)


def set_bn_momentum(model, momentum=0.1):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = momentum


def fix_bn(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def mkdir(path):
    if not os.path.exists(path):
        os.mkdir(path)


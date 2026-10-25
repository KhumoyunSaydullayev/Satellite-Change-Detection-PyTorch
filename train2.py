"""
================================================================================
TRAINING - SIAMESE U-NET + CBAM (V2 — TRAIN ACCURACY QOSHILGAN)
================================================================================
O'zgarishlar:
  - Har epoch da train accuracy, f1, iou, precision, recall hisoblanadi
  - accuracy_curve.png — Train vs Val Accuracy (loss_curve ga o'xshash)
  - summary.png — accuracy ham ko'rinadi
  - Qolgan hamma narsa aynan original
================================================================================
"""

import os
import numpy as np
import json
import random
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_curve, auc
import rasterio

# ==========================================
# KONFIGURATSIYA
# ==========================================
CONFIG = {
    'dataset_dir': r"D:\Hujjatlar\Masters\MDI\Last one\dataset",
    'output_dir': r"D:\Hujjatlar\Masters\MDI\Last one\training_output",
    'checkpoint_dir': r"D:\Hujjatlar\Masters\MDI\Last one\checkpoints",
    'graphs_dir': r"D:\Hujjatlar\Masters\MDI\Last one\graphs",

    'num_bands': 6,
    'num_classes': 3,       # 0=BG, 1=Veg, 2=Urban

    'epochs': 120,
    'batch_size': 4,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'grad_clip': 1.0,

    'use_amp': False,

    'patience': 35,

    'encoder_channels': [48, 96, 192, 384],
    'decoder_channels': [192, 96, 48, 24],
    'dropout_rate': 0.25,

    'seg_loss_weight': 0.4,
    'change_loss_weight': 0.6,
    'focal_gamma': 2.0,

    'aug_multiplier': 4,

    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'seed': 42,
    'num_workers': 0,
    'graph_dpi': 300,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(CONFIG['seed'])


# ==========================================
# NORMALIZATION
# ==========================================

def safe_normalize(img):
    img = np.array(img, dtype=np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    img = np.clip(img, 0, 10000)

    for i in range(img.shape[-1] if img.ndim == 3 else 1):
        if img.ndim == 3:
            band = img[:, :, i]
        else:
            band = img

        if band.max() <= 0:
            continue

        valid = band[band > 0]
        if len(valid) > 100:
            p2 = np.percentile(valid, 2)
            p98 = np.percentile(valid, 98)
        else:
            p2, p98 = 0, band.max()

        if p98 > p2:
            band = (band - p2) / (p98 - p2 + 1e-8)
        else:
            band = band / (band.max() + 1e-8)

        band = np.clip(band, 0, 1)

        if img.ndim == 3:
            img[:, :, i] = band
        else:
            img = band

    return img.astype(np.float32)


# ==========================================
# AUGMENTATION
# ==========================================

def get_train_augmentation():
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30,
                           border_mode=0, p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1),
            A.RandomGamma(gamma_limit=(80, 120), p=1),
        ], p=0.4),
        A.OneOf([
            A.GaussNoise(var_limit=(5, 25), p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
        ], p=0.3),
        ToTensorV2(),
    ], additional_targets={'image2': 'image', 'mask2': 'mask'})


def get_val_augmentation():
    return A.Compose([ToTensorV2()], additional_targets={'image2': 'image', 'mask2': 'mask'})


# ==========================================
# DATASET
# ==========================================

class ChangeDetectionDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None, aug_multiplier=1):
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.aug_multiplier = aug_multiplier if split == 'train' else 1

        self.samples = sorted([f.stem for f in (self.data_dir / 'images_2020').glob("*.tif")])
        self.total_samples = len(self.samples) * self.aug_multiplier

        print(f"  {split}: {len(self.samples)} original -> {self.total_samples} augmented")

    def __len__(self):
        return self.total_samples

    def __getitem__(self, idx):
        sample_idx = idx % len(self.samples)
        name = self.samples[sample_idx]

        try:
            with rasterio.open(self.data_dir / 'images_2020' / f"{name}.tif") as src:
                img1 = src.read().transpose(1, 2, 0)
            with rasterio.open(self.data_dir / 'images_2024' / f"{name}.tif") as src:
                img2 = src.read().transpose(1, 2, 0)

            with rasterio.open(self.data_dir / 'labels_2020' / f"{name}_mask.tif") as src:
                lbl1 = src.read(1)
            with rasterio.open(self.data_dir / 'labels_2024' / f"{name}_mask.tif") as src:
                lbl2 = src.read(1)

            img1 = safe_normalize(img1)
            img2 = safe_normalize(img2)

            lbl1 = np.clip(lbl1, 0, 2).astype(np.int64)
            lbl2 = np.clip(lbl2, 0, 2).astype(np.int64)

            change = (lbl1 != lbl2).astype(np.int64)

            if self.transform:
                transformed = self.transform(image=img1, image2=img2, mask=lbl2, mask2=change)
                img1 = transformed['image'].float()
                img2 = transformed['image2'].float()
                lbl2 = transformed['mask'].long()
                change = transformed['mask2'].long()
            else:
                img1 = torch.from_numpy(img1.transpose(2, 0, 1)).float()
                img2 = torch.from_numpy(img2.transpose(2, 0, 1)).float()
                lbl2 = torch.from_numpy(lbl2).long()
                change = torch.from_numpy(change).long()

            img1 = torch.nan_to_num(img1, nan=0.0)
            img2 = torch.nan_to_num(img2, nan=0.0)

            return {'img1': img1, 'img2': img2, 'lbl': lbl2, 'chg': change, 'name': name}

        except Exception as e:
            print(f"Error loading {name}: {e}")
            h, w = 256, 256
            return {
                'img1': torch.zeros(CONFIG['num_bands'], h, w),
                'img2': torch.zeros(CONFIG['num_bands'], h, w),
                'lbl': torch.zeros(h, w, dtype=torch.long),
                'chg': torch.zeros(h, w, dtype=torch.long),
                'name': name
            }


# ==========================================
# MODEL
# ==========================================

class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, mid, 1),
            nn.ReLU(True), nn.Conv2d(mid, channels, 1))
        self.channel_att_max = nn.Sequential(
            nn.AdaptiveMaxPool2d(1), nn.Conv2d(channels, mid, 1),
            nn.ReLU(True), nn.Conv2d(mid, channels, 1))
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())

    def forward(self, x):
        ca = torch.sigmoid(self.channel_att(x) + self.channel_att_max(x))
        x = x * ca
        avg_out = x.mean(1, keepdim=True)
        max_out = x.max(1, keepdim=True)[0]
        x = x * self.spatial_att(torch.cat([avg_out, max_out], 1))
        return x


class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0, use_cbam=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(True), nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch))
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(True)

    def forward(self, x):
        return self.relu(self.cbam(self.conv(x)) + self.residual(x))


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = ResidualConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        f = self.conv(x)
        return self.pool(f), f


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = ResidualConvBlock(in_ch // 2 + skip_ch, out_ch, dropout)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class SiameseUNetCBAM(nn.Module):
    def __init__(self, in_channels=6, num_classes=3,
                 encoder_channels=[48, 96, 192, 384],
                 decoder_channels=[192, 96, 48, 24], dropout=0.25):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(in_channels)
        self.enc1 = EncoderBlock(in_channels, encoder_channels[0], dropout*0.5)
        self.enc2 = EncoderBlock(encoder_channels[0], encoder_channels[1], dropout*0.5)
        self.enc3 = EncoderBlock(encoder_channels[1], encoder_channels[2], dropout)
        self.enc4 = EncoderBlock(encoder_channels[2], encoder_channels[3], dropout)
        self.bottleneck = ResidualConvBlock(encoder_channels[3], encoder_channels[3]*2, dropout)
        self.diff_attention = nn.Sequential(
            nn.Conv2d(encoder_channels[3]*2, encoder_channels[3]*2, 1),
            nn.BatchNorm2d(encoder_channels[3]*2), nn.ReLU(True),
            CBAM(encoder_channels[3]*2))
        self.dec4 = DecoderBlock(encoder_channels[3]*2, encoder_channels[3]*2, decoder_channels[0], dropout)
        self.dec3 = DecoderBlock(decoder_channels[0], encoder_channels[2]*2, decoder_channels[1], dropout)
        self.dec2 = DecoderBlock(decoder_channels[1], encoder_channels[1]*2, decoder_channels[2], dropout*0.5)
        self.dec1 = DecoderBlock(decoder_channels[2], encoder_channels[0]*2, decoder_channels[3], dropout*0.5)
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[3]), nn.ReLU(True),
            nn.Conv2d(decoder_channels[3], num_classes, 1))
        self.change_head = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[3]), nn.ReLU(True), nn.Dropout2d(dropout*0.5),
            nn.Conv2d(decoder_channels[3], decoder_channels[3]//2, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[3]//2), nn.ReLU(True),
            nn.Conv2d(decoder_channels[3]//2, 2, 1))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def encode(self, x):
        x = self.input_norm(x)
        x, s1 = self.enc1(x); x, s2 = self.enc2(x)
        x, s3 = self.enc3(x); x, s4 = self.enc4(x)
        x = self.bottleneck(x)
        return x, [s1, s2, s3, s4]

    def forward(self, x1, x2):
        f1, sk1 = self.encode(x1)
        f2, sk2 = self.encode(x2)
        diff = self.diff_attention(torch.abs(f1 - f2))
        combined = f1 + f2 + diff
        csk = [torch.cat([a, b], 1) for a, b in zip(sk1, sk2)]
        x = self.dec4(combined, csk[3])
        x = self.dec3(x, csk[2])
        x = self.dec2(x, csk[1])
        x = self.dec1(x, csk[0])
        seg = self.seg_head(x)
        chg = self.change_head(x)
        if seg.shape[2:] != x1.shape[2:]:
            seg = F.interpolate(seg, x1.shape[2:], mode='bilinear', align_corners=False)
            chg = F.interpolate(chg, x1.shape[2:], mode='bilinear', align_corners=False)
        return {'seg': seg, 'chg': chg}


# ==========================================
# LOSS
# ==========================================

class CombinedLoss(nn.Module):
    def __init__(self, num_classes=3, seg_weight=0.4, change_weight=0.6):
        super().__init__()
        self.seg_weight = seg_weight
        self.change_weight = change_weight
        self.register_buffer('seg_weights', torch.tensor([0.3, 1.0, 1.5]))
        self.register_buffer('chg_weights', torch.tensor([1.0, 2.5]))

    def dice_loss(self, inputs, targets, num_classes):
        probs = F.softmax(inputs.float(), dim=1)
        targets_oh = F.one_hot(targets.clamp(0, num_classes-1), num_classes)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()
        dims = (2, 3)
        intersection = (probs * targets_oh).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_oh.sum(dim=dims)
        dice = (2 * intersection + 1.0) / (cardinality + 1.0)
        return 1.0 - dice.mean()

    def forward(self, seg_pred, seg_target, chg_pred, chg_target):
        seg_pred = seg_pred.float()
        chg_pred = chg_pred.float()
        seg_ce = F.cross_entropy(seg_pred, seg_target, weight=self.seg_weights)
        seg_dice = self.dice_loss(seg_pred, seg_target, 3)
        seg_loss = 0.5 * seg_ce + 0.5 * seg_dice
        chg_ce = F.cross_entropy(chg_pred, chg_target, weight=self.chg_weights)
        chg_dice = self.dice_loss(chg_pred, chg_target, 2)
        chg_loss = 0.5 * chg_ce + 0.5 * chg_dice
        total = self.seg_weight * seg_loss + self.change_weight * chg_loss
        return {'total': total, 'seg': seg_loss.item(), 'chg': chg_loss.item()}


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(preds, targets):
    preds = preds.flatten()
    targets = targets.flatten()
    tp = ((preds == 1) & (targets == 1)).sum()
    tn = ((preds == 0) & (targets == 0)).sum()
    fp = ((preds == 1) & (targets == 0)).sum()
    fn = ((preds == 0) & (targets == 1)).sum()
    eps = 1e-8
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    try: kappa = cohen_kappa_score(targets, preds)
    except: kappa = 0.0
    return {'accuracy': float(accuracy), 'precision': float(precision),
            'recall': float(recall), 'f1': float(f1), 'iou': float(iou),
            'kappa': float(kappa)}


def calculate_seg_metrics(preds, targets, num_classes=3):
    preds = preds.flatten(); targets = targets.flatten()
    class_names = ['BG', 'Vegetation', 'Urban']
    results = {}
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum()
        fp = ((preds == c) & (targets != c)).sum()
        fn = ((preds != c) & (targets == c)).sum()
        eps = 1e-8
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        results[class_names[c]] = {'iou': float(iou), 'precision': float(precision),
                                    'recall': float(recall), 'f1': float(f1)}
    ious = [results[k]['iou'] for k in results]
    results['mIoU'] = float(np.mean(ious))
    return results


# ==========================================
# GRAPH FUNCTIONS
# ==========================================

def save_loss_curve(history, save_path, dpi=300):
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history['train_loss']) + 1)
    ax.plot(epochs, history['train_loss'], 'b-', lw=2, label='Train')
    ax.plot(epochs, history['val_loss'], 'r-', lw=2, label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss', fontweight='bold', fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


def save_accuracy_curve(history, save_path, dpi=300):
    """YANGI: Train vs Val Accuracy — loss_curve ga o'xshash, lekin yuqoriga"""
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history['train_accuracy']) + 1)
    ax.plot(epochs, history['train_accuracy'], 'b-', lw=2, label='Train')
    ax.plot(epochs, history['val_accuracy'], 'r-', lw=2, label='Val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
    ax.set_title('Training and Validation Accuracy', fontweight='bold', fontsize=14)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


def save_metrics_curve(history, save_path, dpi=300):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history['val_f1']) + 1)
    for ax, (key, color, title) in zip(axes.flat,
        [('val_f1', '#2ecc71', 'F1 Score'), ('val_iou', '#3498db', 'IoU'),
         ('val_precision', '#9b59b6', 'Precision'), ('val_recall', '#f1c40f', 'Recall')]):
        ax.plot(epochs, history[key], color=color, lw=2)
        ax.set_title(title, fontweight='bold', fontsize=13)
        ax.set_xlabel('Epoch'); ax.set_ylabel(key.split('_')[-1].capitalize())
        ax.grid(True, alpha=0.3); ax.set_ylim([0, 1])
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


def save_confusion_matrix(cm, labels, title, save_path, dpi=300):
    fig, ax = plt.subplots(figsize=(8, 6))
    cm_norm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={'fontsize': 13})
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(title, fontweight='bold', fontsize=14)
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


def save_roc_curve(fpr, tpr, roc_auc, save_path, dpi=300):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, 'darkorange', lw=2.5, label=f'AUC = {roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], 'navy', lw=2, ls='--')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve', fontweight='bold', fontsize=14)
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


def save_training_summary(history, test_metrics, seg_metrics, save_path, dpi=300):
    """YANGILANGAN: Accuracy grafigi ham qo'shilgan"""
    fig = plt.figure(figsize=(18, 14))
    epochs = range(1, len(history['train_loss']) + 1)

    # 1. Loss
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(epochs, history['train_loss'], 'b-', lw=2, label='Train')
    ax1.plot(epochs, history['val_loss'], 'r-', lw=2, label='Val')
    ax1.set_title('Loss', fontweight='bold'); ax1.legend(); ax1.grid(True, alpha=0.3)

    # 2. Accuracy — YANGI
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(epochs, history['train_accuracy'], 'b-', lw=2, label='Train')
    ax2.plot(epochs, history['val_accuracy'], 'r-', lw=2, label='Val')
    ax2.set_title('Accuracy', fontweight='bold'); ax2.legend(); ax2.grid(True, alpha=0.3)

    # 3. F1 & IoU
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(epochs, history['val_f1'], 'g-', lw=2, label='F1')
    ax3.plot(epochs, history['val_iou'], 'c-', lw=2, label='IoU')
    ax3.set_title('F1 & IoU', fontweight='bold'); ax3.legend(); ax3.grid(True, alpha=0.3)

    # 4. Precision & Recall
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(epochs, history['val_precision'], 'm-', lw=2, label='Precision')
    ax4.plot(epochs, history['val_recall'], 'y-', lw=2, label='Recall')
    ax4.set_title('Precision & Recall', fontweight='bold'); ax4.legend(); ax4.grid(True, alpha=0.3)

    # 5. Test results text
    ax5 = fig.add_subplot(2, 3, 5); ax5.axis('off')
    text = "CHANGE DETECTION\n" + "="*30 + "\n"
    for k, v in test_metrics.items():
        if isinstance(v, float): text += f"  {k:12s}: {v:.4f}\n"
    text += "\nSEGMENTATION\n" + "="*30 + "\n"
    for k, v in seg_metrics.items():
        if isinstance(v, dict): text += f"  {k}: IoU={v['iou']:.3f} F1={v['f1']:.3f}\n"
        elif isinstance(v, float): text += f"  {k}: {v:.3f}\n"
    ax5.text(0.05, 0.5, text, fontsize=10, family='monospace', va='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    # 6. Learning Rate
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(epochs, history['lr'], 'purple', lw=2)
    ax6.set_title('Learning Rate', fontweight='bold'); ax6.set_yscale('log'); ax6.grid(True, alpha=0.3)

    plt.suptitle('Training Summary', fontsize=16, fontweight='bold')
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight'); plt.close()


# ==========================================
# TRAINING
# ==========================================

def train():
    print("\n" + "=" * 70)
    print(" " * 10 + "CHANGE DETECTION TRAINING (V2 — ACCURACY TRACKED)")
    print("=" * 70)
    print(f"\n  Device: {CONFIG['device']}")
    print(f"  AMP: {CONFIG['use_amp']}")

    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['graphs_dir'], exist_ok=True)

    # ---- DATA ----
    print("\n" + "-" * 50)
    print("  [1/5] DATA LOADING")
    print("-" * 50)

    train_ds = ChangeDetectionDataset(CONFIG['dataset_dir'], 'train',
                                       get_train_augmentation(), CONFIG['aug_multiplier'])
    val_ds = ChangeDetectionDataset(CONFIG['dataset_dir'], 'val', get_val_augmentation())
    test_ds = ChangeDetectionDataset(CONFIG['dataset_dir'], 'test', get_val_augmentation())

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
                               num_workers=CONFIG['num_workers'], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], num_workers=CONFIG['num_workers'])
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], num_workers=CONFIG['num_workers'])

    # ---- MODEL ----
    print("\n" + "-" * 50)
    print("  [2/5] MODEL SETUP")
    print("-" * 50)

    model = SiameseUNetCBAM(
        in_channels=CONFIG['num_bands'], num_classes=CONFIG['num_classes'],
        encoder_channels=CONFIG['encoder_channels'],
        decoder_channels=CONFIG['decoder_channels'],
        dropout=CONFIG['dropout_rate']
    ).to(CONFIG['device'])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=CONFIG['learning_rate'],
                      weight_decay=CONFIG['weight_decay'])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-6)

    criterion = CombinedLoss(
        num_classes=CONFIG['num_classes'],
        seg_weight=CONFIG['seg_loss_weight'],
        change_weight=CONFIG['change_loss_weight']
    ).to(CONFIG['device'])

    # ---- DEBUG ----
    print("\n  DEBUG: Testing loss on first batch...")
    model.train()
    for batch in train_loader:
        img1 = batch['img1'].to(CONFIG['device'])
        img2 = batch['img2'].to(CONFIG['device'])
        lbl = batch['lbl'].to(CONFIG['device'])
        chg = batch['chg'].to(CONFIG['device'])

        print(f"    img1: {img1.shape}, range=[{img1.min():.3f}, {img1.max():.3f}]")
        print(f"    img2: {img2.shape}, range=[{img2.min():.3f}, {img2.max():.3f}]")
        print(f"    lbl unique: {torch.unique(lbl).tolist()}")
        print(f"    chg unique: {torch.unique(chg).tolist()}")

        outputs = model(img1, img2)
        loss = criterion(outputs['seg'], lbl, outputs['chg'], chg)
        print(f"    LOSS: total={loss['total'].item():.6f}, seg={loss['seg']:.6f}, chg={loss['chg']:.6f}")

        if loss['total'].item() > 0:
            print("    >>> Loss is POSITIVE - training will work!")
        else:
            print("    >>> WARNING: Loss is ZERO - check labels!")
        break

    # ---- TRAINING ----
    print("\n" + "-" * 50)
    print("  [3/5] TRAINING")
    print("-" * 50)

    history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_f1': [], 'val_f1': [],
        'train_iou': [], 'val_iou': [],
        'train_precision': [], 'val_precision': [],
        'train_recall': [], 'val_recall': [],
        'lr': [],
    }

    best_f1 = 0
    patience_counter = 0

    for epoch in range(CONFIG['epochs']):

        # ======== TRAIN ========
        model.train()
        train_loss = 0
        n_batches = 0
        train_preds_list, train_targets_list = [], []

        pbar = tqdm(train_loader, desc=f"  Epoch {epoch+1}/{CONFIG['epochs']}", leave=False)
        for batch in pbar:
            img1 = batch['img1'].to(CONFIG['device'])
            img2 = batch['img2'].to(CONFIG['device'])
            lbl = batch['lbl'].to(CONFIG['device'])
            chg = batch['chg'].to(CONFIG['device'])

            optimizer.zero_grad()

            outputs = model(img1, img2)
            loss = criterion(outputs['seg'], lbl, outputs['chg'], chg)

            loss['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['grad_clip'])
            optimizer.step()

            train_loss += loss['total'].item()
            n_batches += 1

            # YANGI: Train predictionlarni yig'ish
            with torch.no_grad():
                train_preds_list.append(outputs['chg'].argmax(dim=1).cpu().numpy())
                train_targets_list.append(chg.cpu().numpy())

            pbar.set_postfix({'loss': f"{loss['total'].item():.4f}"})

        train_loss /= max(n_batches, 1)

        # YANGI: Train metrikalar
        train_preds_all = np.concatenate(train_preds_list)
        train_targets_all = np.concatenate(train_targets_list)
        train_metrics = calculate_metrics(train_preds_all, train_targets_all)

        # ======== VALIDATION ========
        model.eval()
        val_loss = 0
        val_preds_list, val_targets_list, val_probs_list = [], [], []

        with torch.no_grad():
            for batch in val_loader:
                img1 = batch['img1'].to(CONFIG['device'])
                img2 = batch['img2'].to(CONFIG['device'])
                lbl = batch['lbl'].to(CONFIG['device'])
                chg = batch['chg'].to(CONFIG['device'])

                outputs = model(img1, img2)
                loss = criterion(outputs['seg'], lbl, outputs['chg'], chg)
                val_loss += loss['total'].item()

                val_preds_list.append(outputs['chg'].argmax(dim=1).cpu().numpy())
                val_targets_list.append(chg.cpu().numpy())
                val_probs_list.append(F.softmax(outputs['chg'].float(), dim=1)[:, 1].cpu().numpy())

        val_loss /= max(len(val_loader), 1)

        val_preds_all = np.concatenate(val_preds_list)
        val_targets_all = np.concatenate(val_targets_list)
        val_metrics = calculate_metrics(val_preds_all, val_targets_all)

        current_lr = optimizer.param_groups[0]['lr']

        # History
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        history['train_iou'].append(train_metrics['iou'])
        history['val_iou'].append(val_metrics['iou'])
        history['train_precision'].append(train_metrics['precision'])
        history['val_precision'].append(val_metrics['precision'])
        history['train_recall'].append(train_metrics['recall'])
        history['val_recall'].append(val_metrics['recall'])
        history['lr'].append(current_lr)

        gap = abs(train_metrics['accuracy'] - val_metrics['accuracy']) * 100

        print(f"  Epoch {epoch+1:3d}: TL={train_loss:.4f} VL={val_loss:.4f} | "
              f"T_Acc={train_metrics['accuracy']:.4f} V_Acc={val_metrics['accuracy']:.4f} Gap={gap:.1f}% | "
              f"F1={val_metrics['f1']:.4f} IoU={val_metrics['iou']:.4f} "
              f"P={val_metrics['precision']:.4f} R={val_metrics['recall']:.4f}")

        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1, 'config': CONFIG,
            }, os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth'))
            print(f"    >>> Best model saved! F1={best_f1:.4f}")
        else:
            patience_counter += 1

        scheduler.step()

        if patience_counter >= CONFIG['patience']:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    # ---- TESTING ----
    print("\n" + "-" * 50)
    print("  [4/5] TESTING")
    print("-" * 50)

    ckpt_path = os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth')
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=CONFIG['device'], weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded best model from epoch {checkpoint['epoch']}")

    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    all_seg_preds, all_seg_targets = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="  Testing"):
            img1 = batch['img1'].to(CONFIG['device'])
            img2 = batch['img2'].to(CONFIG['device'])

            outputs = model(img1, img2)

            all_preds.append(outputs['chg'].argmax(dim=1).cpu().numpy())
            all_targets.append(batch['chg'].numpy())
            all_probs.append(F.softmax(outputs['chg'].float(), dim=1)[:, 1].cpu().numpy())
            all_seg_preds.append(outputs['seg'].argmax(dim=1).cpu().numpy())
            all_seg_targets.append(batch['lbl'].numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    all_probs = np.concatenate(all_probs)
    all_seg_preds = np.concatenate(all_seg_preds)
    all_seg_targets = np.concatenate(all_seg_targets)

    test_metrics = calculate_metrics(all_preds, all_targets)
    seg_metrics = calculate_seg_metrics(all_seg_preds, all_seg_targets, CONFIG['num_classes'])

    print("\n" + "=" * 50)
    print("  CHANGE DETECTION TEST RESULTS")
    print("=" * 50)
    for k, v in test_metrics.items():
        if isinstance(v, float): print(f"    {k:15s}: {v:.4f}")

    print("\n  SEGMENTATION TEST RESULTS")
    print("  " + "=" * 40)
    for k, v in seg_metrics.items():
        if isinstance(v, dict):
            print(f"    {k}: IoU={v['iou']:.4f} F1={v['f1']:.4f} P={v['precision']:.4f} R={v['recall']:.4f}")
        else:
            print(f"    {k}: {v:.4f}")

    # ---- GRAPHS ----
    print("\n" + "-" * 50)
    print("  [5/5] SAVING GRAPHS")
    print("-" * 50)

    gdir = CONFIG['graphs_dir']; dpi = CONFIG['graph_dpi']

    save_loss_curve(history, os.path.join(gdir, 'loss_curve.png'), dpi)
    save_accuracy_curve(history, os.path.join(gdir, 'accuracy_curve.png'), dpi)
    save_metrics_curve(history, os.path.join(gdir, 'metrics_curve.png'), dpi)

    cm_chg = confusion_matrix(all_targets.flatten(), all_preds.flatten())
    save_confusion_matrix(cm_chg, ['No Change', 'Change'], 'Change Detection',
                          os.path.join(gdir, 'confusion_matrix_change.png'), dpi)

    cm_seg = confusion_matrix(all_seg_targets.flatten(), all_seg_preds.flatten())
    save_confusion_matrix(cm_seg, ['BG', 'Veg', 'Urban'], 'Segmentation',
                          os.path.join(gdir, 'confusion_matrix_seg.png'), dpi)

    try:
        probs_flat = np.nan_to_num(all_probs.flatten(), nan=0.0)
        fpr, tpr, _ = roc_curve(all_targets.flatten(), probs_flat)
        roc_auc = auc(fpr, tpr)
        save_roc_curve(fpr, tpr, roc_auc, os.path.join(gdir, 'roc_curve.png'), dpi)
    except Exception as e:
        print(f"  ROC curve error: {e}"); roc_auc = 0.0

    save_training_summary(history, test_metrics, seg_metrics,
                          os.path.join(gdir, 'summary.png'), dpi)
    print("  All graphs saved!")

    results = {
        'test_metrics': test_metrics, 'seg_metrics': seg_metrics,
        'best_f1': float(best_f1), 'roc_auc': float(roc_auc),
        'epochs_trained': len(history['train_loss']), 'n_params': n_params,
        'final_train_accuracy': history['train_accuracy'][-1],
        'final_val_accuracy': history['val_accuracy'][-1],
        'accuracy_gap': abs(history['train_accuracy'][-1] - history['val_accuracy'][-1]) * 100,
    }
    with open(os.path.join(CONFIG['output_dir'], 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Epoch metrics ham saqlash
    with open(os.path.join(CONFIG['output_dir'], 'epoch_metrics.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  TRAINING COMPLETE!")
    print(f"  Best F1: {best_f1:.4f}, ROC AUC: {roc_auc:.4f}")
    print(f"  Final Train Acc: {history['train_accuracy'][-1]:.4f}")
    print(f"  Final Val Acc:   {history['val_accuracy'][-1]:.4f}")
    print(f"  Gap: {results['accuracy_gap']:.2f}%")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    train()
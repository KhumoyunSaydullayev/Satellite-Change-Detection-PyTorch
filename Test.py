"""
================================================================================
TEST / INFERENCE - CHANGE DETECTION VA VIZUALIZATSIYA
================================================================================
Ishlatish:
  python Test.py
  yoki
  python Test.py --img1 path/to/2020.tif --img2 path/to/2024.tif

OUTPUT fayllar:
  PNG (vizualizatsiya):
    - rgb_2020.png, rgb_2024.png          (asl RGB tasvirlar)
    - seg_2020.png, seg_2024.png          (segmentatsiya rangli)
    - change_map.png                      (binary o'zgarish)
    - change_types.png                    (o'zgarish turlari rangli)
    - overlay_2020.png, overlay_2024.png  (RGB + overlay)
    - full_results.png                    (hammasi birgalikda)
    - overlay_comparison.png              (taqqoslash)
  TIF (GeoTIFF):
    - seg_2020.tif, seg_2024.tif          (segmentatsiya)
    - change_map.tif                      (binary change)
    - change_types.tif                    (o'zgarish turlari)
  JSON:
    - statistics.json                     (statistika)
================================================================================
"""

import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.windows import Window

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib import gridspec

# ==========================================
# KONFIGURATSIYA
# ==========================================
CONFIG = {
    'checkpoint_path': r"D:\Hujjatlar\Masters\MDI\Last one\checkpoints\best_model.pth",
    'image_2020': r"D:\Hujjatlar\Masters\MDI\Last one\test_input\patch_01536_00128-2020.tif",
    'image_2024': r"D:\Hujjatlar\Masters\MDI\Last one\test_input\patch_01536_00128-2024.tif",
    'output_dir': r"D:\Hujjatlar\Masters\MDI\Last one\test_output",

    'num_bands': 6,
    'num_classes': 3,
    'encoder_channels': [48, 96, 192, 384],
    'decoder_channels': [192, 96, 48, 24],
    'dropout_rate': 0.25,
    'patch_size': 256,
    'overlap': 64,

    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'overlay_alpha': 0.45,
    'graph_dpi': 300,
}

# ==========================================
# NORMALIZATION
# ==========================================
def safe_normalize(img):
    img = np.array(img, dtype=np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    img = np.clip(img, 0, 10000)
    for i in range(img.shape[-1]):
        band = img[:, :, i]
        if band.max() <= 0:
            continue
        valid = band[band > 0]
        if len(valid) > 100:
            p2, p98 = np.percentile(valid, 2), np.percentile(valid, 98)
        else:
            p2, p98 = 0, band.max()
        if p98 > p2:
            band = (band - p2) / (p98 - p2 + 1e-8)
        else:
            band = band / (band.max() + 1e-8)
        img[:, :, i] = np.clip(band, 0, 1)
    return img.astype(np.float32)


def bands_to_rgb(bands_hwc, percentile_stretch=True):
    """6-band tasvirdan RGB yaratish (B4=Red, B3=Green, B2=Blue)"""
    r = bands_hwc[:, :, 2]  # B4
    g = bands_hwc[:, :, 1]  # B3
    b = bands_hwc[:, :, 0]  # B2
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    if percentile_stretch:
        for i in range(3):
            ch = rgb[:, :, i]
            valid = ch[ch > 0]
            if len(valid) > 10:
                lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
                if hi > lo:
                    ch = (ch - lo) / (hi - lo)
            rgb[:, :, i] = ch
    return np.clip(rgb, 0, 1)

# ==========================================
# MODEL (Train.py dan aynan bir xil)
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
        self.spatial_att = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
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
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch))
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
        f = self.conv(x); return self.pool(f), f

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

    def encode(self, x):
        x = self.input_norm(x)
        x, s1 = self.enc1(x); x, s2 = self.enc2(x)
        x, s3 = self.enc3(x); x, s4 = self.enc4(x)
        return self.bottleneck(x), [s1, s2, s3, s4]

    def forward(self, x1, x2):
        f1, sk1 = self.encode(x1); f2, sk2 = self.encode(x2)
        diff = self.diff_attention(torch.abs(f1 - f2))
        combined = f1 + f2 + diff
        csk = [torch.cat([a, b], 1) for a, b in zip(sk1, sk2)]
        x = self.dec4(combined, csk[3]); x = self.dec3(x, csk[2])
        x = self.dec2(x, csk[1]); x = self.dec1(x, csk[0])
        seg = self.seg_head(x); chg = self.change_head(x)
        if seg.shape[2:] != x1.shape[2:]:
            seg = F.interpolate(seg, x1.shape[2:], mode='bilinear', align_corners=False)
            chg = F.interpolate(chg, x1.shape[2:], mode='bilinear', align_corners=False)
        return {'seg': seg, 'chg': chg}

# ==========================================
# INFERENCE
# ==========================================
def sliding_window_inference(model, img1_bands, img2_bands, patch_size, overlap, device):
    H, W, C = img1_bands.shape
    stride = patch_size - overlap
    seg_sum = np.zeros((CONFIG['num_classes'], H, W), dtype=np.float32)
    chg_sum = np.zeros((2, H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    pad_h = max(0, patch_size - H)
    pad_w = max(0, patch_size - W)
    if pad_h > 0 or pad_w > 0:
        img1_bands = np.pad(img1_bands, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        img2_bands = np.pad(img2_bands, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
        seg_sum = np.zeros((CONFIG['num_classes'], H+pad_h, W+pad_w), dtype=np.float32)
        chg_sum = np.zeros((2, H+pad_h, W+pad_w), dtype=np.float32)
        count_map = np.zeros((H+pad_h, W+pad_w), dtype=np.float32)

    pH, pW = img1_bands.shape[:2]
    positions = set()
    for i in range(0, pH - patch_size + 1, stride):
        for j in range(0, pW - patch_size + 1, stride):
            positions.add((i, j))
    if (pH - patch_size) % stride != 0:
        for j in range(0, pW - patch_size + 1, stride):
            positions.add((pH - patch_size, j))
    if (pW - patch_size) % stride != 0:
        for i in range(0, pH - patch_size + 1, stride):
            positions.add((i, pW - patch_size))
    if (pH - patch_size) % stride != 0 and (pW - patch_size) % stride != 0:
        positions.add((pH - patch_size, pW - patch_size))

    print(f"    Patches: {len(positions)}")
    model.eval()
    with torch.no_grad():
        for (i, j) in positions:
            p1 = img1_bands[i:i+patch_size, j:j+patch_size, :]
            p2 = img2_bands[i:i+patch_size, j:j+patch_size, :]
            t1 = torch.from_numpy(p1.transpose(2,0,1)).unsqueeze(0).float().to(device)
            t2 = torch.from_numpy(p2.transpose(2,0,1)).unsqueeze(0).float().to(device)
            t1 = torch.nan_to_num(t1, nan=0.0)
            t2 = torch.nan_to_num(t2, nan=0.0)
            out = model(t1, t2)
            seg_prob = F.softmax(out['seg'].float(), dim=1)[0].cpu().numpy()
            chg_prob = F.softmax(out['chg'].float(), dim=1)[0].cpu().numpy()
            seg_sum[:, i:i+patch_size, j:j+patch_size] += seg_prob
            chg_sum[:, i:i+patch_size, j:j+patch_size] += chg_prob
            count_map[i:i+patch_size, j:j+patch_size] += 1

    count_map = np.maximum(count_map, 1)
    seg_avg = seg_sum / count_map[None, :, :]
    chg_avg = chg_sum / count_map[None, :, :]
    seg_avg = seg_avg[:, :H, :W]
    chg_avg = chg_avg[:, :H, :W]

    return (np.argmax(seg_avg, axis=0).astype(np.uint8),
            np.argmax(chg_avg, axis=0).astype(np.uint8),
            chg_avg[1, :, :])

# ==========================================
# O'ZGARISH TURLARI
# ==========================================
CHANGE_TYPE_COLORS = {
    0: [0, 0, 0, 0],
    1: [255, 0, 0, 180],       # Veg->Urban QIZIL
    2: [0, 180, 0, 180],       # Urban->Veg YASHIL
    3: [255, 200, 0, 160],     # BG->Urban SARIQ
    4: [100, 255, 100, 160],   # BG->Veg OCH YASHIL
    5: [255, 100, 200, 140],   # Veg->BG PUSHTI
    6: [150, 150, 150, 140],   # Urban->BG KULRANG
}
CHANGE_TYPE_NAMES = {
    0: "No Change", 1: "Vegetation  Urban", 2: "Urban  Vegetation",
    3: "Background  Urban", 4: "Background  Vegetation",
    5: "Vegetation  Background", 6: "Urban  Background",
}
SEG_COLORS = {0: [50, 50, 50], 1: [34, 139, 34], 2: [220, 20, 60]}

def compute_change_types(seg_2020, seg_2024, change_map):
    change_type = np.zeros_like(change_map, dtype=np.uint8)
    changed = (change_map == 1)
    change_type[changed & (seg_2020 == 1) & (seg_2024 == 2)] = 1
    change_type[changed & (seg_2020 == 2) & (seg_2024 == 1)] = 2
    change_type[changed & (seg_2020 == 0) & (seg_2024 == 2)] = 3
    change_type[changed & (seg_2020 == 0) & (seg_2024 == 1)] = 4
    change_type[changed & (seg_2020 == 1) & (seg_2024 == 0)] = 5
    change_type[changed & (seg_2020 == 2) & (seg_2024 == 0)] = 6
    return change_type

# ==========================================
# RANGLI TASVIRLAR YARATISH
# ==========================================
def create_seg_image(seg_map):
    H, W = seg_map.shape
    img = np.zeros((H, W, 3), dtype=np.float32)
    for cls, color in SEG_COLORS.items():
        img[seg_map == cls] = np.array(color) / 255.0
    return img

def create_change_map_image(change_type):
    H, W = change_type.shape
    img = np.zeros((H, W, 3), dtype=np.float32)
    for ctype, rgba in CHANGE_TYPE_COLORS.items():
        if ctype == 0: continue
        img[change_type == ctype] = np.array(rgba[:3]) / 255.0
    return img

def create_binary_change_image(change_map):
    H, W = change_map.shape
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[change_map == 0] = np.array([26, 26, 46]) / 255.0   # qora-ko'k
    img[change_map == 1] = np.array([231, 76, 60]) / 255.0   # qizil
    return img

def create_change_overlay(rgb_img, change_type, alpha=0.45):
    H, W, _ = rgb_img.shape
    overlay = np.zeros((H, W, 4), dtype=np.float32)
    for ctype, rgba in CHANGE_TYPE_COLORS.items():
        if ctype == 0: continue
        mask = (change_type == ctype)
        if mask.any():
            overlay[mask] = np.array(rgba) / 255.0
    result = rgb_img.copy()
    for i in range(3):
        mask = overlay[:, :, 3] > 0
        result[:, :, i][mask] = result[:, :, i][mask] * (1-alpha) + overlay[:, :, i][mask] * alpha
    return np.clip(result, 0, 1)

# ==========================================
# ALOHIDA PNG SAQLASH
# ==========================================
def save_image_png(img_array, save_path, dpi=300):
    """Float32 [0,1] yoki uint8 tasvirni PNG sifatida saqlash"""
    fig, ax = plt.subplots(1, 1, figsize=(img_array.shape[1]/100, img_array.shape[0]/100), dpi=dpi)
    ax.imshow(img_array)
    ax.axis('off')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='black')
    plt.close()
    print(f"    Saved: {os.path.basename(save_path)}")

def save_geotiff(data, profile, save_path):
    """Uint8 massivni GeoTIFF sifatida saqlash"""
    p = profile.copy()
    p.update({'count': 1, 'dtype': 'uint8'})
    with rasterio.open(save_path, 'w', **p) as dst:
        dst.write(data, 1)
    print(f"    Saved: {os.path.basename(save_path)}")

# ==========================================
# KATTA VIZUALIZATSIYA FUNKSIYALARI
# ==========================================
def plot_full_results(rgb_2020, rgb_2024, seg_2020, seg_2024,
                      change_map, change_type, change_prob,
                      overlay_2020, overlay_2024, stats, save_path, dpi=300):
    fig = plt.figure(figsize=(24, 20))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.25, wspace=0.15)

    ax1 = fig.add_subplot(gs[0,0]); ax1.imshow(rgb_2020)
    ax1.set_title('2020 - RGB', fontsize=13, fontweight='bold'); ax1.axis('off')
    ax2 = fig.add_subplot(gs[0,1]); ax2.imshow(rgb_2024)
    ax2.set_title('2024 - RGB', fontsize=13, fontweight='bold'); ax2.axis('off')
    ax3 = fig.add_subplot(gs[0,2]); ax3.imshow(create_seg_image(seg_2020))
    ax3.set_title('2020 - Segmentation', fontsize=13, fontweight='bold'); ax3.axis('off')
    ax4 = fig.add_subplot(gs[0,3]); ax4.imshow(create_seg_image(seg_2024))
    ax4.set_title('2024 - Segmentation', fontsize=13, fontweight='bold'); ax4.axis('off')
    seg_patches = [mpatches.Patch(color=np.array(SEG_COLORS[c])/255, label=n)
                   for c, n in [(0,'Background'),(1,'Vegetation'),(2,'Urban')]]
    ax4.legend(handles=seg_patches, loc='lower right', fontsize=8, framealpha=0.8)

    ax5 = fig.add_subplot(gs[1,0]); ax5.imshow(create_binary_change_image(change_map))
    ax5.set_title('Change Map (Binary)', fontsize=13, fontweight='bold'); ax5.axis('off')
    ax6 = fig.add_subplot(gs[1,1]); ax6.imshow(change_prob, cmap='hot', vmin=0, vmax=1)
    ax6.set_title('Change Probability', fontsize=13, fontweight='bold'); ax6.axis('off')
    ax7 = fig.add_subplot(gs[1,2:]); ax7.imshow(create_change_map_image(change_type))
    ax7.set_title('Change Types', fontsize=13, fontweight='bold'); ax7.axis('off')
    type_patches = []
    for ct in [1,2,3,4,5,6]:
        pct = stats.get(f'type_{ct}_pct', 0)
        if pct > 0:
            type_patches.append(mpatches.Patch(
                color=np.array(CHANGE_TYPE_COLORS[ct][:3])/255,
                label=f'{CHANGE_TYPE_NAMES[ct]} ({pct:.1f}%)'))
    if type_patches:
        ax7.legend(handles=type_patches, loc='lower right', fontsize=9, framealpha=0.9)

    ax8 = fig.add_subplot(gs[2,0:2]); ax8.imshow(overlay_2020)
    ax8.set_title('2020 RGB + Change Overlay', fontsize=13, fontweight='bold'); ax8.axis('off')
    ax9 = fig.add_subplot(gs[2,2:4]); ax9.imshow(overlay_2024)
    ax9.set_title('2024 RGB + Change Overlay', fontsize=13, fontweight='bold'); ax9.axis('off')

    fig.suptitle('Land Cover Change Detection: 2020 vs 2024\nTashkent Region',
                 fontsize=18, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white'); plt.close()
    print(f"    Saved: {os.path.basename(save_path)}")


def plot_overlay_comparison(rgb_2020, rgb_2024, overlay_2020, overlay_2024,
                            change_type, stats, save_path, dpi=300):
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(overlay_2020)
    axes[0].set_title('2020 + Detected Changes', fontsize=14, fontweight='bold'); axes[0].axis('off')
    axes[1].imshow(overlay_2024)
    axes[1].set_title('2024 + Detected Changes', fontsize=14, fontweight='bold'); axes[1].axis('off')
    patches = []
    for ct in [1,2,3,4,5,6]:
        pct = stats.get(f'type_{ct}_pct', 0)
        if pct > 0.01:
            patches.append(mpatches.Patch(
                color=np.array(CHANGE_TYPE_COLORS[ct][:3])/255,
                label=f'{CHANGE_TYPE_NAMES[ct]} ({pct:.2f}%)'))
    fig.legend(handles=patches, loc='lower center', ncol=3, fontsize=11,
               framealpha=0.9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Land Cover Change Detection: Tashkent 2020-2024', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white'); plt.close()
    print(f"    Saved: {os.path.basename(save_path)}")


# ==========================================
# STATISTIKA
# ==========================================
def compute_statistics(change_map, change_type, seg_2020, seg_2024):
    total = change_map.size
    stats = {
        'total_pixels': int(total),
        'changed_pixels': int(np.sum(change_map == 1)),
        'unchanged_pixels': int(np.sum(change_map == 0)),
        'change_pct': float(np.sum(change_map == 1) / total * 100),
    }
    for year, seg in [('2020', seg_2020), ('2024', seg_2024)]:
        stats[f'veg_{year}_pct'] = float(np.sum(seg == 1) / total * 100)
        stats[f'urban_{year}_pct'] = float(np.sum(seg == 2) / total * 100)
        stats[f'bg_{year}_pct'] = float(np.sum(seg == 0) / total * 100)
    for ctype in range(7):
        count = np.sum(change_type == ctype)
        stats[f'type_{ctype}_pct'] = float(count / total * 100)
        stats[f'type_{ctype}_pixels'] = int(count)
    stats['veg_delta_pct'] = stats['veg_2024_pct'] - stats['veg_2020_pct']
    stats['urban_delta_pct'] = stats['urban_2024_pct'] - stats['urban_2020_pct']
    return stats


# ==========================================
# MAIN
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='Change Detection Inference')
    parser.add_argument('--img1', type=str, default=CONFIG['image_2020'])
    parser.add_argument('--img2', type=str, default=CONFIG['image_2024'])
    parser.add_argument('--model', type=str, default=CONFIG['checkpoint_path'])
    parser.add_argument('--output', type=str, default=CONFIG['output_dir'])
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print(" " * 10 + "CHANGE DETECTION - INFERENCE & VISUALIZATION")
    print("=" * 70)

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    # 1. MODEL
    print("\n  [1/6] Loading model...")
    device = CONFIG['device']
    model = SiameseUNetCBAM(
        in_channels=CONFIG['num_bands'], num_classes=CONFIG['num_classes'],
        encoder_channels=CONFIG['encoder_channels'],
        decoder_channels=CONFIG['decoder_channels'],
        dropout=CONFIG['dropout_rate']
    ).to(device)

    if not os.path.exists(args.model):
        print(f"  XATO: Model topilmadi: {args.model}"); return

    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  Model loaded (epoch {checkpoint.get('epoch','?')}, F1={checkpoint.get('best_f1',0):.4f})")

    # 2. TASVIRLAR
    print("\n  [2/6] Loading images...")
    if not os.path.exists(args.img1):
        print(f"  XATO: {args.img1} topilmadi"); return
    if not os.path.exists(args.img2):
        print(f"  XATO: {args.img2} topilmadi"); return

    with rasterio.open(args.img1) as src:
        bands_2020 = src.read().transpose(1, 2, 0).astype(np.float32)
        profile = src.profile.copy()
    with rasterio.open(args.img2) as src:
        bands_2024 = src.read().transpose(1, 2, 0).astype(np.float32)

    H, W, C = bands_2020.shape
    print(f"  Image size: {W} x {H}, Bands: {C}")

    rgb_2020 = bands_to_rgb(bands_2020)
    rgb_2024 = bands_to_rgb(bands_2024)
    img1_norm = safe_normalize(bands_2020)
    img2_norm = safe_normalize(bands_2024)

    # 3. INFERENCE
    print("\n  [3/6] Running inference...")
    print("    2020 segmentation (model(img1, img1))...")
    seg_2020, _, _ = sliding_window_inference(
        model, img1_norm, img1_norm, CONFIG['patch_size'], CONFIG['overlap'], device)
    print("    2024 seg + change (model(img1, img2))...")
    seg_2024, change_map, change_prob = sliding_window_inference(
        model, img1_norm, img2_norm, CONFIG['patch_size'], CONFIG['overlap'], device)

    print(f"  Changed pixels: {np.sum(change_map==1)} / {change_map.size} "
          f"({np.sum(change_map==1)/change_map.size*100:.2f}%)")

    # 4. CHANGE TYPES
    print("\n  [4/6] Computing change types...")
    change_type = compute_change_types(seg_2020, seg_2024, change_map)
    stats = compute_statistics(change_map, change_type, seg_2020, seg_2024)

    print(f"\n  === NATIJALAR ===")
    print(f"  2020: Veg={stats['veg_2020_pct']:.1f}% | Urban={stats['urban_2020_pct']:.1f}%")
    print(f"  2024: Veg={stats['veg_2024_pct']:.1f}% |  Urban={stats['urban_2024_pct']:.1f}%")
    print(f"  Delta: Veg={stats['veg_delta_pct']:+.1f}% | Urban={stats['urban_delta_pct']:+.1f}%")
    print(f"  Overall change: {stats['change_pct']:.2f}%")
    for ct in [1,2,3,4,5,6]:
        pct = stats[f'type_{ct}_pct']
        if pct > 0.01:
            print(f"    {CHANGE_TYPE_NAMES[ct]}: {pct:.2f}%")

    # 5. ALOHIDA FAYLLAR SAQLASH
    print("\n  [5/6] Saving individual files...")

    # --- PNG fayllar ---
    dpi = CONFIG['graph_dpi']

    # RGB asl tasvirlar
    save_image_png(rgb_2020, os.path.join(output_dir, 'rgb_2020.png'), dpi)
    save_image_png(rgb_2024, os.path.join(output_dir, 'rgb_2024.png'), dpi)

    # Segmentatsiya (rangli PNG)
    save_image_png(create_seg_image(seg_2020), os.path.join(output_dir, 'seg_2020.png'), dpi)
    save_image_png(create_seg_image(seg_2024), os.path.join(output_dir, 'seg_2024.png'), dpi)

    # Change map (binary - rangli PNG)
    save_image_png(create_binary_change_image(change_map), os.path.join(output_dir, 'change_map.png'), dpi)

    # Change types (rangli PNG)
    save_image_png(create_change_map_image(change_type), os.path.join(output_dir, 'change_types.png'), dpi)

    # Overlay
    overlay_2020 = create_change_overlay(rgb_2020, change_type, CONFIG['overlay_alpha'])
    overlay_2024 = create_change_overlay(rgb_2024, change_type, CONFIG['overlay_alpha'])
    save_image_png(overlay_2020, os.path.join(output_dir, 'overlay_2020.png'), dpi)
    save_image_png(overlay_2024, os.path.join(output_dir, 'overlay_2024.png'), dpi)

    # --- GeoTIFF fayllar ---
    save_geotiff(seg_2020, profile, os.path.join(output_dir, 'seg_2020.tif'))
    save_geotiff(seg_2024, profile, os.path.join(output_dir, 'seg_2024.tif'))
    save_geotiff(change_map, profile, os.path.join(output_dir, 'change_map.tif'))
    save_geotiff(change_type, profile, os.path.join(output_dir, 'change_types.tif'))

    # --- Statistika ---
    with open(os.path.join(output_dir, 'statistics.json'), 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"    Saved: statistics.json")

    # 6. KATTA VIZUALIZATSIYALAR
    print("\n  [6/6] Creating combined visualizations...")
    plot_full_results(rgb_2020, rgb_2024, seg_2020, seg_2024,
                      change_map, change_type, change_prob,
                      overlay_2020, overlay_2024, stats,
                      os.path.join(output_dir, 'full_results.png'), dpi)
    plot_overlay_comparison(rgb_2020, rgb_2024, overlay_2020, overlay_2024,
                            change_type, stats,
                            os.path.join(output_dir, 'overlay_comparison.png'), dpi)

    print(f"\n{'='*70}")
    print(f"  INFERENCE COMPLETE!")
    print(f"{'='*70}")
    print(f"  Output: {output_dir}")
    print(f"\n  PNG fayllar:")
    print(f"    rgb_2020.png, rgb_2024.png         - Asl RGB")
    print(f"    seg_2020.png, seg_2024.png         - Segmentatsiya (rangli)")
    print(f"    change_map.png                     - Binary change (rangli)")
    print(f"    change_types.png                   - O'zgarish turlari (rangli)")
    print(f"    overlay_2020.png, overlay_2024.png - RGB + overlay")
    print(f"    full_results.png                   - Hammasi birgalikda")
    print(f"    overlay_comparison.png             - Taqqoslash")
    print(f"\n  GeoTIFF fayllar:")
    print(f"    seg_2020.tif, seg_2024.tif         - Segmentatsiya")
    print(f"    change_map.tif                     - Binary change")
    print(f"    change_types.tif                   - O'zgarish turlari")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
"""
================================================================================
LABEL - AVTOMATIK YORLIQLASH (MULTI-OTSU ASOSIDA)
================================================================================
MAGISTRATURA DISSERTATSIYA

Sizning ishlagan skriptingiz asosida yaxshilangan versiya:
  - NDVI + NDBI kombinatsiyasi (faqat NDVI emas)
  - Multi-Otsu threshold (ma'lumotdan optimal chegarani topadi)
  - 3 sinf: 0=BG (Background), 1=Vegetation, 2=Urban
  - Suv maskalash (MNDWI)
  - Morphological cleanup
  - 2020 va 2024 barcha patchlarni avtomatik labellash

Ishlatish:
  python Label.py
================================================================================
"""

import os
import numpy as np
import rasterio
from pathlib import Path
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

from skimage.filters import threshold_multiotsu
from scipy import ndimage

# ==========================================
# KONFIGURATSIYA
# ==========================================
CONFIG = {
    # INPUT
    'patches_2020': r"D:\Hujjatlar\Masters\MDI\Last one\2020_patches",
    'patches_2024': r"D:\Hujjatlar\Masters\MDI\Last one\2024_patches",
    
    # OUTPUT
    'labels_2020': r"D:\Hujjatlar\Masters\MDI\Last one\labels\2020",
    'labels_2024': r"D:\Hujjatlar\Masters\MDI\Last one\labels\2024",
    
    # BAND MAPPING (Sentinel-2: B2, B3, B4, B8, B11, B12)
    'blue_idx': 0,    # B2
    'green_idx': 1,   # B3
    'red_idx': 2,     # B4
    'nir_idx': 3,     # B8
    'swir1_idx': 4,   # B11
    'swir2_idx': 5,   # B12
    
    # SCALING
    'scale_factor': 10000.0,
    
    # WATER MASKING
    'water_threshold': 0.15,
    
    # MORPHOLOGY
    'min_region_size': 50,
    'use_cleanup': True,
}


def calculate_indices(bands):
    """bands: (6, H, W) float32, 0-1 oralig'ida"""
    blue = bands[CONFIG['blue_idx']]
    green = bands[CONFIG['green_idx']]
    red = bands[CONFIG['red_idx']]
    nir = bands[CONFIG['nir_idx']]
    swir1 = bands[CONFIG['swir1_idx']]
    swir2 = bands[CONFIG['swir2_idx']]
    
    eps = 1e-8
    ndvi = (nir - red) / (nir + red + eps)
    ndbi = (swir1 - nir) / (swir1 + nir + eps)
    mndwi = (green - swir1) / (green + swir1 + eps)
    
    return {'ndvi': ndvi, 'ndbi': ndbi, 'mndwi': mndwi}


def label_patch(bands):
    """
    Bitta patchni 3 sinfga yorliqlash:
      0 = BG, 1 = Vegetation, 2 = Urban
    
    Yondashuv:
      1) NDVI multi-Otsu -> veg ajratish
      2) Non-veg ichida NDBI multi-Otsu -> urban / bg
      3) O'rta NDVI zonasida NDBI bilan qaror
      4) Suv maskalash + morphological cleanup
    """
    n_bands, H, W = bands.shape
    
    bands_norm = bands.astype(np.float32) / CONFIG['scale_factor']
    bands_norm = np.clip(bands_norm, 0, 1)
    
    indices = calculate_indices(bands_norm)
    ndvi = indices['ndvi']
    ndbi = indices['ndbi']
    mndwi = indices['mndwi']
    
    label = np.zeros((H, W), dtype=np.uint8)
    
    valid_mask = (bands_norm[CONFIG['nir_idx']] > 0.001) & (bands_norm[CONFIG['red_idx']] > 0.001)
    ndvi_valid = ndvi[valid_mask]
    
    if len(ndvi_valid) < 100:
        return label
    
    # STEP 1: NDVI multi-Otsu
    try:
        ndvi_thresholds = threshold_multiotsu(ndvi_valid, classes=3)
        t_veg = ndvi_thresholds[1]
        t_low = ndvi_thresholds[0]
    except ValueError:
        t_veg = 0.3
        t_low = 0.1
    
    veg_mask = (ndvi >= t_veg) & valid_mask
    label[veg_mask] = 1
    
    # STEP 2: Non-veg ichida NDBI multi-Otsu
    non_veg_mask = (~veg_mask) & valid_mask
    ndbi_nonveg = ndbi[non_veg_mask]
    
    if len(ndbi_nonveg) > 100:
        try:
            ndbi_thresholds = threshold_multiotsu(ndbi_nonveg, classes=3)
            t_urban = ndbi_thresholds[0]
        except ValueError:
            t_urban = 0.0
        
        urban_mask = (ndbi >= t_urban) & non_veg_mask
        label[urban_mask] = 2
    else:
        low_mask = (ndvi < t_low) & valid_mask
        urban_mask = low_mask & (ndbi > -0.1)
        label[urban_mask] = 2
    
    # STEP 3: O'rta NDVI zonasi
    mixed_mask = (ndvi >= t_low) & (ndvi < t_veg) & valid_mask & (label == 0)
    if mixed_mask.sum() > 0:
        urban_in_mixed = mixed_mask & (ndbi > 0)
        label[urban_in_mixed] = 2
        veg_in_mixed = mixed_mask & (ndvi > t_low + 0.05) & (ndbi < -0.1)
        label[veg_in_mixed] = 1
    
    # STEP 4: Suv maskalash
    water_mask = (mndwi > CONFIG['water_threshold']) & valid_mask
    label[water_mask] = 0
    
    # STEP 5: Invalid piksellar
    label[~valid_mask] = 0
    
    # STEP 6: Morphological cleanup
    if CONFIG['use_cleanup']:
        label = morphological_cleanup(label, CONFIG['min_region_size'])
    
    return label


def morphological_cleanup(label, min_size=50):
    cleaned = label.copy()
    
    for cls in [1, 2]:
        mask = (cleaned == cls)
        labeled_array, num_features = ndimage.label(mask)
        
        for region_id in range(1, num_features + 1):
            region = (labeled_array == region_id)
            if region.sum() < min_size:
                dilated = ndimage.binary_dilation(region, iterations=2)
                neighbors = dilated & ~region
                
                if neighbors.sum() > 0:
                    neighbor_labels = cleaned[neighbors]
                    neighbor_labels = neighbor_labels[neighbor_labels != cls]
                    if len(neighbor_labels) > 0:
                        values, counts = np.unique(neighbor_labels, return_counts=True)
                        cleaned[region] = values[counts.argmax()]
                    else:
                        cleaned[region] = 0
                else:
                    cleaned[region] = 0
    
    for cls in [1, 2]:
        mask = (cleaned == cls)
        closed = ndimage.binary_closing(mask, iterations=1)
        opened = ndimage.binary_opening(closed, iterations=1)
        new_pixels = opened & (cleaned == 0)
        cleaned[new_pixels] = cls
    
    return cleaned


def label_all_patches(patches_dir, output_dir, year):
    os.makedirs(output_dir, exist_ok=True)
    patches = sorted(Path(patches_dir).glob("*.tif"))
    
    print(f"\n{'='*60}")
    print(f"  LABELING - {year}")
    print(f"{'='*60}")
    print(f"  Patches: {len(patches)}")
    
    stats = {'total': len(patches), 'labeled': 0, 'errors': 0,
             'avg_veg_pct': [], 'avg_urban_pct': [], 'avg_bg_pct': []}
    
    for patch_path in tqdm(patches, desc=f"  {year}"):
        try:
            with rasterio.open(patch_path) as src:
                bands = src.read().astype(np.float32)
                profile = src.profile.copy()
            
            label = label_patch(bands)
            
            total_px = label.size
            stats['avg_veg_pct'].append(np.sum(label == 1) / total_px * 100)
            stats['avg_urban_pct'].append(np.sum(label == 2) / total_px * 100)
            stats['avg_bg_pct'].append(np.sum(label == 0) / total_px * 100)
            
            output_name = patch_path.stem + "_mask.tif"
            mask_profile = profile.copy()
            mask_profile.update({'count': 1, 'dtype': 'uint8'})
            
            with rasterio.open(os.path.join(output_dir, output_name), 'w', **mask_profile) as dst:
                dst.write(label[np.newaxis, :, :])
            
            stats['labeled'] += 1
        except Exception as e:
            print(f"    Xato: {patch_path.name}: {e}")
            stats['errors'] += 1
    
    avg_veg = np.mean(stats['avg_veg_pct']) if stats['avg_veg_pct'] else 0
    avg_urban = np.mean(stats['avg_urban_pct']) if stats['avg_urban_pct'] else 0
    avg_bg = np.mean(stats['avg_bg_pct']) if stats['avg_bg_pct'] else 0
    
    print(f"\n  {year}: BG={avg_bg:.1f}% | Veg={avg_veg:.1f}% | Urban={avg_urban:.1f}%")
    return stats


def main():
    print("\n" + "="*70)
    print(" " * 15 + "AUTOMATIC LABELING (MULTI-OTSU)")
    print("="*70)
    
    stats_2020 = label_all_patches(CONFIG['patches_2020'], CONFIG['labels_2020'], '2020')
    stats_2024 = label_all_patches(CONFIG['patches_2024'], CONFIG['labels_2024'], '2024')
    
    all_stats = {}
    for year, st in [('2020', stats_2020), ('2024', stats_2024)]:
        all_stats[year] = {
            'total': st['total'], 'labeled': st['labeled'],
            'avg_veg': float(np.mean(st['avg_veg_pct'])) if st['avg_veg_pct'] else 0,
            'avg_urban': float(np.mean(st['avg_urban_pct'])) if st['avg_urban_pct'] else 0,
            'avg_bg': float(np.mean(st['avg_bg_pct'])) if st['avg_bg_pct'] else 0,
        }
    
    stats_path = os.path.join(os.path.dirname(CONFIG['labels_2020']), 'label_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(all_stats, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"  LABELING COMPLETE!")
    print(f"{'='*70}")
    print(f"\n  >>> Keyingi qadam: Dataset.py")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
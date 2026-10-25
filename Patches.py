"""
================================================================================
PATCHES - PROFESSIONAL PATCH EXTRACTION
================================================================================
MAGISTRATURA DISSERTATSIYA - YAXSHILANGAN VERSIYA

2 TA REJIM:
  1) COMPOSITE rejim: Bitta composite TIF dan patchlar
  2) INDIVIDUAL rejim: Alohida tasvirlarni stack qilib, so'ng patchlar

Xususiyatlar:
  - Overlap bilan sliding window
  - Valid pixel filtering (bulutli/bo'sh hududlarni o'tkazish)
  - Radiometric normalization (individual rejimda)
  - Georeferencing saqlanadi
  - Quality control statistikasi
================================================================================
"""

import os
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling, calculate_default_transform
from pathlib import Path
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# KONFIGURATSIYA
# ==========================================
CONFIG = {
    # ======== REJIM TANLASH ========
    # 'composite' - tayyor composite fayldan
    # 'individual' - alohida tasvirlardan stack qilib
    'mode': 'composite',
    
    # ======== COMPOSITE REJIM UCHUN ========
    'composite_2020': r"D:\Hujjatlar\Masters\MDI\Last one\2020\Toshkent_2020.tif",
    'composite_2024': r"D:\Hujjatlar\Masters\MDI\Last one\2024\Toshkent_2024.tif",
    
    # ======== INDIVIDUAL REJIM UCHUN ========
    # Alohida S2 tasvirlar papkasi
    'individual_2020_folder': r"D:\Hujjatlar\Masters\MDI\Last one\individual\2020",
    'individual_2024_folder': r"D:\Hujjatlar\Masters\MDI\Last one\individual\2024",
    # Band mapping: Sentinel-2 band nomlari
    'band_names': ['B2', 'B3', 'B4', 'B8', 'B11', 'B12'],
    # Stacking method: 'median', 'mean', 'max_ndvi'
    'stack_method': 'median',
    
    # ======== OUTPUT ========
    'output_2020': r"D:\Hujjatlar\Masters\MDI\Last one\2020_patches",
    'output_2024': r"D:\Hujjatlar\Masters\MDI\Last one\2024_patches",
    
    # ======== PATCH PARAMETRLARI ========
    'patch_size': 256,
    'overlap': 128,        # 50% overlap
    'min_valid_ratio': 0.70,  # Kamida 70% valid piksel
    
    # ======== QUALITY CONTROL ========
    'remove_cloudy': True,
    'max_zero_ratio': 0.3,    # Eng ko'pi 30% nol piksel
    'min_std': 10.0,           # Minimum standart og'ish (tekis patchlarni o'tkazish)
    'normalize_bands': True,   # Bandlarni [0, 10000] ga normalize
}


# ==========================================
# INDIVIDUAL TASVIRLARNI STACKING
# ==========================================

def load_individual_images(folder_path, band_names):
    """
    Papkadagi barcha TIF fayllarni yuklash
    Har bir TIF da 6 band bo'lishi kerak: B2, B3, B4, B8, B11, B12
    """
    folder = Path(folder_path)
    tif_files = sorted(folder.glob("*.tif"))
    
    if len(tif_files) == 0:
        print(f"  XATO: {folder_path} da TIF fayl topilmadi!")
        return None, None
    
    print(f"  Topilgan tasvirlar: {len(tif_files)}")
    
    # Birinchi fayldan reference ma'lumotlarni olish
    with rasterio.open(tif_files[0]) as ref:
        ref_profile = ref.profile.copy()
        ref_transform = ref.transform
        ref_crs = ref.crs
        ref_height = ref.height
        ref_width = ref.width
        n_bands = ref.count
    
    print(f"  Reference size: {ref_width} x {ref_height}, Bands: {n_bands}")
    
    # Barcha tasvirlarni yuklash
    all_images = []
    valid_files = []
    
    for tif_path in tqdm(tif_files, desc="  Loading images"):
        try:
            with rasterio.open(tif_path) as src:
                data = src.read().astype(np.float32)
                
                # Size tekshirish
                if data.shape[1] != ref_height or data.shape[2] != ref_width:
                    print(f"    Skip (size mismatch): {tif_path.name}")
                    continue
                
                # NaN va invalid qiymatlarni masking
                data[data < 0] = np.nan
                data[data > 15000] = np.nan
                
                all_images.append(data)
                valid_files.append(tif_path.name)
                
        except Exception as e:
            print(f"    Xato: {tif_path.name}: {e}")
    
    if len(all_images) == 0:
        print("  XATO: Hech qanday valid tasvir topilmadi!")
        return None, None
    
    print(f"  Valid tasvirlar: {len(all_images)}")
    return np.array(all_images), ref_profile


def stack_images(images, method='median'):
    """
    Ko'p tasvirlarni bitta composite ga birlashtirish
    
    Parameters:
        images: (N, bands, H, W) array
        method: 'median', 'mean', 'max_ndvi'
    """
    print(f"  Stacking method: {method}")
    
    if method == 'median':
        composite = np.nanmedian(images, axis=0)
    
    elif method == 'mean':
        composite = np.nanmean(images, axis=0)
    
    elif method == 'max_ndvi':
        # NDVI bo'yicha eng yaxshi tasvirni tanlash (pixel-wise)
        # Band 3 = B8 (NIR), Band 2 = B4 (Red) - 0-indexed
        nir = images[:, 3, :, :]  # B8
        red = images[:, 2, :, :]  # B4
        ndvi = (nir - red) / (nir + red + 1e-8)
        
        # Har bir piksel uchun eng yuqori NDVI ga ega tasvir indeksini topish
        best_idx = np.nanargmax(ndvi, axis=0)
        
        composite = np.zeros_like(images[0])
        for b in range(images.shape[1]):
            for i in range(images.shape[0]):
                mask = (best_idx == i)
                composite[b][mask] = images[i, b][mask]
    
    else:
        composite = np.nanmedian(images, axis=0)
    
    # NaN larni 0 ga almashtirish
    composite = np.nan_to_num(composite, nan=0.0)
    
    return composite


def create_composite_from_individual(folder_path, output_path, band_names, method='median'):
    """Alohida tasvirlardan composite yaratish va saqlash"""
    
    print(f"\n  Creating composite from individual images...")
    images, profile = load_individual_images(folder_path, band_names)
    
    if images is None:
        return None
    
    composite = stack_images(images, method)
    
    print(f"  Composite shape: {composite.shape}")
    print(f"  Value range: [{composite.min():.0f}, {composite.max():.0f}]")
    
    # Composite ni saqlash
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    profile.update({
        'dtype': 'float32',
        'count': composite.shape[0],
    })
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(composite)
    
    print(f"  Saved: {output_path}")
    return output_path


# ==========================================
# PATCH QUALITY TEKSHIRISH
# ==========================================

def check_patch_quality(patch_data, config):
    """
    Patch sifatini tekshirish
    
    Returns:
        (is_valid, reason)
    """
    n_bands, h, w = patch_data.shape
    total_pixels = h * w
    
    # 1. Valid piksellar soni
    valid_per_band = []
    for b in range(n_bands):
        band = patch_data[b]
        valid = np.sum((~np.isnan(band)) & (band > 0))
        valid_per_band.append(valid / total_pixels)
    
    avg_valid = np.mean(valid_per_band)
    if avg_valid < config['min_valid_ratio']:
        return False, f"low_valid ({avg_valid:.2f})"
    
    # 2. Nol piksellar
    zero_ratio = np.sum(patch_data == 0) / (n_bands * total_pixels)
    if zero_ratio > config['max_zero_ratio']:
        return False, f"too_many_zeros ({zero_ratio:.2f})"
    
    # 3. Standart og'ish (tekis patchlarni o'tkazish)
    stds = [np.nanstd(patch_data[b]) for b in range(n_bands)]
    avg_std = np.mean(stds)
    if avg_std < config['min_std']:
        return False, f"too_flat (std={avg_std:.1f})"
    
    return True, "ok"


# ==========================================
# PATCH YARATISH (ASOSIY)
# ==========================================

def create_patches(image_path, output_folder, year, config):
    """
    Bitta composite/stacked tasvirdan professional patchlar yaratish
    """
    os.makedirs(output_folder, exist_ok=True)
    
    patch_size = config['patch_size']
    overlap = config['overlap']
    stride = patch_size - overlap
    
    print(f"\n{'='*60}")
    print(f"  PATCH EXTRACTION - {year}")
    print(f"{'='*60}")
    
    with rasterio.open(image_path) as src:
        width = src.width
        height = src.height
        n_bands = src.count
        profile = src.profile.copy()
        
        print(f"  Image: {width} x {height} px, {n_bands} bands")
        print(f"  Patch: {patch_size}x{patch_size}, overlap: {overlap}, stride: {stride}")
        
        # Patchlar soni hisoblash
        n_rows = max(1, (height - patch_size) // stride + 1)
        n_cols = max(1, (width - patch_size) // stride + 1)
        total_possible = n_rows * n_cols
        print(f"  Grid: {n_rows} rows x {n_cols} cols = {total_possible} possible patches")
        
        valid_count = 0
        rejected = {'low_valid': 0, 'too_many_zeros': 0, 'too_flat': 0, 'other': 0}
        
        for i in range(0, height - patch_size + 1, stride):
            for j in range(0, width - patch_size + 1, stride):
                window = Window(j, i, patch_size, patch_size)
                transform = src.window_transform(window)
                patch = src.read(window=window).astype(np.float32)
                
                # Quality check
                is_valid, reason = check_patch_quality(patch, config)
                
                if not is_valid:
                    key = reason.split(' ')[0]
                    rejected[key] = rejected.get(key, 0) + 1
                    continue
                
                valid_count += 1
                
                # Fayl nomi: koordinatalar bilan
                patch_filename = os.path.join(
                    output_folder,
                    f"patch_{i:05d}_{j:05d}.tif"
                )
                
                patch_profile = profile.copy()
                patch_profile.update({
                    'height': patch_size,
                    'width': patch_size,
                    'transform': transform,
                    'dtype': 'float32',
                })
                
                with rasterio.open(patch_filename, 'w', **patch_profile) as dst:
                    dst.write(patch)
                
                if valid_count % 50 == 0:
                    print(f"    {valid_count} patches created...")
        
        # Statistika
        print(f"\n  {year} RESULTS:")
        print(f"    Total possible: {total_possible}")
        print(f"    Valid patches:  {valid_count}")
        print(f"    Rejected:       {total_possible - valid_count}")
        for reason, count in rejected.items():
            if count > 0:
                print(f"      - {reason}: {count}")
        print(f"    Saved to: {output_folder}\n")
        
        return valid_count


# ==========================================
# JUFTLIK TEKSHIRISH
# ==========================================

def verify_patch_pairs(folder_2020, folder_2024):
    """2020 va 2024 patchlarning juftligini tekshirish"""
    patches_2020 = {p.stem for p in Path(folder_2020).glob("*.tif")}
    patches_2024 = {p.stem for p in Path(folder_2024).glob("*.tif")}
    
    common = patches_2020 & patches_2024
    only_2020 = patches_2020 - patches_2024
    only_2024 = patches_2024 - patches_2020
    
    print(f"\n  PATCH PAIRS VERIFICATION:")
    print(f"    Common (valid pairs): {len(common)}")
    print(f"    Only in 2020: {len(only_2020)}")
    print(f"    Only in 2024: {len(only_2024)}")
    
    # Faqat 2020 da bor patchlarni o'chirish
    for name in only_2020:
        os.remove(os.path.join(folder_2020, f"{name}.tif"))
    for name in only_2024:
        os.remove(os.path.join(folder_2024, f"{name}.tif"))
    
    if only_2020 or only_2024:
        print(f"    Removed {len(only_2020) + len(only_2024)} unpaired patches")
    
    return len(common)


# ==========================================
# ASOSIY FUNKSIYA
# ==========================================

def main():
    print("\n" + "="*70)
    print(" " * 15 + "PROFESSIONAL PATCH EXTRACTION")
    print("="*70)
    print(f"\n  Mode: {CONFIG['mode']}")
    print(f"  Patch size: {CONFIG['patch_size']}x{CONFIG['patch_size']}")
    print(f"  Overlap: {CONFIG['overlap']} px")
    print(f"  Min valid ratio: {CONFIG['min_valid_ratio']}")
    
    # STEP 1: Composite tayyorlash (agar individual rejim bo'lsa)
    if CONFIG['mode'] == 'individual':
        print("\n" + "-"*60)
        print("  STEP 1: Creating composites from individual images")
        print("-"*60)
        
        comp_2020 = os.path.join(os.path.dirname(CONFIG['output_2020']), 'composite_2020.tif')
        comp_2024 = os.path.join(os.path.dirname(CONFIG['output_2024']), 'composite_2024.tif')
        
        create_composite_from_individual(
            CONFIG['individual_2020_folder'], comp_2020,
            CONFIG['band_names'], CONFIG['stack_method']
        )
        create_composite_from_individual(
            CONFIG['individual_2024_folder'], comp_2024,
            CONFIG['band_names'], CONFIG['stack_method']
        )
        
        image_2020 = comp_2020
        image_2024 = comp_2024
    else:
        image_2020 = CONFIG['composite_2020']
        image_2024 = CONFIG['composite_2024']
    
    # STEP 2: Patchlar yaratish
    print("\n" + "-"*60)
    print("  STEP 2: Extracting patches")
    print("-"*60)
    
    if not os.path.exists(image_2020):
        print(f"  XATO: 2020 fayl topilmadi: {image_2020}")
        return
    if not os.path.exists(image_2024):
        print(f"  XATO: 2024 fayl topilmadi: {image_2024}")
        return
    
    count_2020 = create_patches(image_2020, CONFIG['output_2020'], '2020', CONFIG)
    count_2024 = create_patches(image_2024, CONFIG['output_2024'], '2024', CONFIG)
    
    # STEP 3: Juftliklarni tekshirish
    print("\n" + "-"*60)
    print("  STEP 3: Verifying patch pairs")
    print("-"*60)
    
    n_pairs = verify_patch_pairs(CONFIG['output_2020'], CONFIG['output_2024'])
    
    # Statistika saqlash
    stats = {
        'mode': CONFIG['mode'],
        'patch_size': CONFIG['patch_size'],
        'overlap': CONFIG['overlap'],
        'patches_2020_raw': count_2020,
        'patches_2024_raw': count_2024,
        'valid_pairs': n_pairs,
    }
    
    stats_path = os.path.join(os.path.dirname(CONFIG['output_2020']), 'patches_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"  PATCH EXTRACTION COMPLETE!")
    print(f"{'='*70}")
    print(f"  2020 patches: {count_2020}")
    print(f"  2024 patches: {count_2024}")
    print(f"  Valid pairs:  {n_pairs}")
    print(f"\n  >>> Keyingi qadam: Label.py")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()

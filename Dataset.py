"""
================================================================================
DATASET TAYYORLASH - YAXSHILANGAN VERSIYA
================================================================================
MAGISTRATURA DISSERTATSIYA

dataset/
├── train/
│   ├── images_2020/
│   ├── images_2024/
│   ├── labels_2020/
│   └── labels_2024/
├── val/
│   └── ...
└── test/
    └── ...

Yaxshilanishlar:
  - Stratified split (class taqsimotini saqlab qolish)
  - Quality filtering (nol-only labellarni o'tkazish)
  - Dataset statistikasi va balans tekshirish
  - Reproducibility uchun seed va info saqlash
================================================================================
"""

import os
import shutil
import random
import json
import numpy as np
import rasterio
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
from collections import Counter

# ==========================================
# KONFIGURATSIYA
# ==========================================
CONFIG = {
    # INPUT PATHS
    'patches_2020': r"D:\Hujjatlar\Masters\MDI\Last one\2020_patches",
    'patches_2024': r"D:\Hujjatlar\Masters\MDI\Last one\2024_patches",
    'labels_2020': r"D:\Hujjatlar\Masters\MDI\Last one\labels\2020",
    'labels_2024': r"D:\Hujjatlar\Masters\MDI\Last one\labels\2024",
    
    # OUTPUT PATH
    'dataset_output': r"D:\Hujjatlar\Masters\MDI\Last one\dataset",
    
    # SPLIT RATIOS
    'train_ratio': 0.70,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
    
    # QUALITY FILTERING
    'min_labeled_ratio': 0.10,   # Kamida 10% labeled piksel
    'min_change_ratio': 0.0,     # O'zgarish patch lar minimum (0 = filter yo'q)
    
    # SEED
    'seed': 42,
}


def create_folder_structure(base_path: str) -> Dict:
    """Papka strukturasini yaratish"""
    structure = {}
    
    for split in ['train', 'val', 'test']:
        structure[split] = {}
        for folder in ['images_2020', 'images_2024', 'labels_2020', 'labels_2024']:
            folder_path = os.path.join(base_path, split, folder)
            os.makedirs(folder_path, exist_ok=True)
            structure[split][folder] = folder_path
    
    return structure


def find_valid_pairs(config: Dict) -> Tuple[List[Dict], Dict]:
    """To'liq juftliklar topish va sifat tekshirish"""
    patches_2020 = Path(config['patches_2020'])
    patches_2024 = Path(config['patches_2024'])
    labels_2020 = Path(config['labels_2020'])
    labels_2024 = Path(config['labels_2024'])
    
    patches_2020_files = {p.stem: p for p in patches_2020.glob("*.tif")}
    
    valid_pairs = []
    rejected = {'missing': 0, 'low_label': 0, 'empty': 0}
    
    for patch_name, patch_2020_path in tqdm(patches_2020_files.items(), desc="  Finding pairs"):
        patch_2024_path = patches_2024 / f"{patch_name}.tif"
        label_2020_path = labels_2020 / f"{patch_name}_mask.tif"
        label_2024_path = labels_2024 / f"{patch_name}_mask.tif"
        
        # Barcha fayllar mavjudligini tekshirish
        if not all([patch_2024_path.exists(), label_2020_path.exists(), label_2024_path.exists()]):
            rejected['missing'] += 1
            continue
        
        # Label sifatini tekshirish
        try:
            with rasterio.open(label_2020_path) as src:
                lbl_2020 = src.read(1)
            with rasterio.open(label_2024_path) as src:
                lbl_2024 = src.read(1)
            
            total_pixels = lbl_2020.size
            labeled_2020 = np.sum(lbl_2020 > 0) / total_pixels
            labeled_2024 = np.sum(lbl_2024 > 0) / total_pixels
            
            if labeled_2020 < config['min_labeled_ratio'] or labeled_2024 < config['min_labeled_ratio']:
                rejected['low_label'] += 1
                continue
            
            # O'zgarish bor-yo'qligini aniqlash
            has_change = not np.array_equal(lbl_2020, lbl_2024)
            change_ratio = np.sum(lbl_2020 != lbl_2024) / total_pixels
            
            # Klass taqsimoti
            veg_2020 = np.sum(lbl_2020 == 1) / total_pixels
            urban_2020 = np.sum(lbl_2020 == 2) / total_pixels
            veg_2024 = np.sum(lbl_2024 == 1) / total_pixels
            urban_2024 = np.sum(lbl_2024 == 2) / total_pixels
            
            valid_pairs.append({
                'name': patch_name,
                'image_2020': str(patch_2020_path),
                'image_2024': str(patch_2024_path),
                'label_2020': str(label_2020_path),
                'label_2024': str(label_2024_path),
                'has_change': has_change,
                'change_ratio': float(change_ratio),
                'veg_ratio': float((veg_2020 + veg_2024) / 2),
                'urban_ratio': float((urban_2020 + urban_2024) / 2),
            })
            
        except Exception as e:
            rejected['empty'] += 1
    
    print(f"\n  Valid pairs: {len(valid_pairs)}")
    print(f"  Rejected: {sum(rejected.values())} (missing={rejected['missing']}, "
          f"low_label={rejected['low_label']}, empty={rejected['empty']})")
    
    return valid_pairs, rejected


def stratified_split(pairs: List[Dict], train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Stratified split: o'zgarish bor/yo'q patchlarni proporsional taqsimlash
    """
    random.seed(seed)
    
    # O'zgarish bor va yo'q patchlarni ajratish
    change_pairs = [p for p in pairs if p['has_change']]
    no_change_pairs = [p for p in pairs if not p['has_change']]
    
    random.shuffle(change_pairs)
    random.shuffle(no_change_pairs)
    
    def split_list(lst, train_r, val_r):
        n = len(lst)
        train_end = int(n * train_r)
        val_end = train_end + int(n * val_r)
        return lst[:train_end], lst[train_end:val_end], lst[val_end:]
    
    c_train, c_val, c_test = split_list(change_pairs, train_ratio, val_ratio)
    nc_train, nc_val, nc_test = split_list(no_change_pairs, train_ratio, val_ratio)
    
    train = c_train + nc_train
    val = c_val + nc_val
    test = c_test + nc_test
    
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    
    print(f"\n  Stratified Split:")
    print(f"    Train: {len(train)} (change={len(c_train)}, no_change={len(nc_train)})")
    print(f"    Val:   {len(val)} (change={len(c_val)}, no_change={len(nc_val)})")
    print(f"    Test:  {len(test)} (change={len(c_test)}, no_change={len(nc_test)})")
    
    return train, val, test


def copy_files(pairs: List[Dict], structure: Dict, split_name: str) -> int:
    """Fayllarni nusxalash"""
    copied = 0
    
    for pair in tqdm(pairs, desc=f"  {split_name}"):
        try:
            shutil.copy2(pair['image_2020'], 
                        os.path.join(structure['images_2020'], Path(pair['image_2020']).name))
            shutil.copy2(pair['image_2024'], 
                        os.path.join(structure['images_2024'], Path(pair['image_2024']).name))
            shutil.copy2(pair['label_2020'], 
                        os.path.join(structure['labels_2020'], Path(pair['label_2020']).name))
            shutil.copy2(pair['label_2024'], 
                        os.path.join(structure['labels_2024'], Path(pair['label_2024']).name))
            copied += 1
        except Exception as e:
            print(f"    Xato: {pair['name']}: {e}")
    
    return copied


def compute_dataset_statistics(pairs: List[Dict]):
    """Dataset statistikasi"""
    change_ratios = [p['change_ratio'] for p in pairs]
    veg_ratios = [p['veg_ratio'] for p in pairs]
    urban_ratios = [p['urban_ratio'] for p in pairs]
    
    return {
        'total_samples': len(pairs),
        'with_change': sum(1 for p in pairs if p['has_change']),
        'without_change': sum(1 for p in pairs if not p['has_change']),
        'avg_change_ratio': float(np.mean(change_ratios)),
        'avg_veg_ratio': float(np.mean(veg_ratios)),
        'avg_urban_ratio': float(np.mean(urban_ratios)),
    }


def main():
    print("\n" + "="*60)
    print("  DATASET PREPARATION - IMPROVED VERSION")
    print("="*60)
    
    # 1. Papka struktura
    structure = create_folder_structure(CONFIG['dataset_output'])
    
    # 2. Valid juftliklar
    print("\n  Finding valid pairs...")
    valid_pairs, rejected = find_valid_pairs(CONFIG)
    
    if len(valid_pairs) == 0:
        print("  XATO: Juftlik topilmadi!")
        return
    
    # 3. Stratified split
    train_data, val_data, test_data = stratified_split(
        valid_pairs, CONFIG['train_ratio'], CONFIG['val_ratio'], CONFIG['seed']
    )
    
    # 4. Fayllarni nusxalash
    print("\n  Copying files...")
    copy_files(train_data, structure['train'], 'Train')
    copy_files(val_data, structure['val'], 'Val')
    copy_files(test_data, structure['test'], 'Test')
    
    # 5. Statistika
    train_stats = compute_dataset_statistics(train_data)
    val_stats = compute_dataset_statistics(val_data)
    test_stats = compute_dataset_statistics(test_data)
    
    # 6. Info saqlash
    split_info = {
        'config': {
            'train_ratio': CONFIG['train_ratio'],
            'val_ratio': CONFIG['val_ratio'],
            'test_ratio': CONFIG['test_ratio'],
            'seed': CONFIG['seed'],
        },
        'train': {
            'samples': [p['name'] for p in train_data],
            'statistics': train_stats,
        },
        'val': {
            'samples': [p['name'] for p in val_data],
            'statistics': val_stats,
        },
        'test': {
            'samples': [p['name'] for p in test_data],
            'statistics': test_stats,
        },
        'rejected': rejected,
    }
    
    with open(os.path.join(CONFIG['dataset_output'], 'split_info.json'), 'w') as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"  DATASET READY!")
    print(f"{'='*60}")
    print(f"  Train: {len(train_data)}")
    print(f"  Val:   {len(val_data)}")
    print(f"  Test:  {len(test_data)}")
    print(f"\n  >>> Keyingi qadam: Train.py")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

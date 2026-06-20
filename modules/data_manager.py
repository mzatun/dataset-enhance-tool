"""数据管理器模块

负责原始图像的导入、管理和初步分析，
按子文件夹自动识别类别结构，统计图像分布。
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional


SUPPORTED_FORMATS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')


def scan_image_files(folder_path: str) -> Tuple[List[str], List[str]]:
    """扫描文件夹下所有支持格式的图像文件。

    Args:
        folder_path: 图像文件夹路径。

    Returns:
        (valid_files, invalid_files): 有效图像路径列表、损坏图像路径列表。
    """
    valid_files = []
    invalid_files = []

    folder = Path(folder_path)
    if not folder.exists():
        return valid_files, invalid_files

    for file_path in folder.rglob('*'):
        if file_path.suffix.lower() in SUPPORTED_FORMATS:
            # 验证图像是否可以读取
            try:
                img = cv2.imdecode(np.fromfile(str(file_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    invalid_files.append(str(file_path))
                else:
                    valid_files.append(str(file_path))
            except Exception:
                invalid_files.append(str(file_path))

    return valid_files, invalid_files


def identify_categories(folder_path: str) -> Dict[str, List[str]]:
    """按子文件夹自动识别类别结构（每个子文件夹为一类）。

    Args:
        folder_path: 数据集根目录，其下每个子文件夹代表一个类别。

    Returns:
        类别字典：{类别名称: [图像路径列表]}
    """
    folder = Path(folder_path)
    categories: Dict[str, List[str]] = {}

    # 扫描一级子文件夹作为类别
    for sub_folder in sorted(folder.iterdir()):
        if not sub_folder.is_dir():
            continue
        class_name = sub_folder.name
        image_files, _ = scan_image_files(str(sub_folder))
        if image_files:
            categories[class_name] = image_files

    # 如果没有子文件夹，将整个文件夹作为单一类别
    if not categories:
        image_files, _ = scan_image_files(folder_path)
        if image_files:
            categories['default'] = image_files

    return categories


def count_category_distribution(categories: Dict[str, List[str]]) -> Dict[str, int]:
    """统计每个类别的图像数量。

    Args:
        categories: 类别字典 {类别名称: [图像路径列表]}

    Returns:
        分布统计字典：{类别名称: 图像数量}
    """
    return {name: len(files) for name, files in categories.items()}


def get_dataset_summary(categories: Dict[str, List[str]]) -> Dict:
    """生成数据集总体摘要信息。

    Returns:
        包含 total_categories, total_images, distribution, avg_per_category 的字典。
    """
    distribution = count_category_distribution(categories)
    total_categories = len(categories)
    total_images = sum(distribution.values())
    avg_per_category = total_images / total_categories if total_categories > 0 else 0

    return {
        'total_categories': total_categories,
        'total_images': total_images,
        'distribution': distribution,
        'avg_per_category': avg_per_category,
        'min_category': min(distribution, key=distribution.get) if distribution else None,
        'min_count': min(distribution.values()) if distribution else 0,
        'max_category': max(distribution, key=distribution.get) if distribution else None,
        'max_count': max(distribution.values()) if distribution else 0,
    }

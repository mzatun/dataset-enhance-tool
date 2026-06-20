"""文件操作工具模块"""

import os
import shutil
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np


def copy_image_with_backup(src: str, dst: str) -> str:
    """复制图像文件，目标存在时自动重命名。

    Args:
        src: 源文件路径。
        dst: 目标文件路径。

    Returns:
        实际保存的目标路径（可能因重名被修改）。
    """
    dst_path = Path(dst)
    if dst_path.exists():
        stem = dst_path.stem
        suffix = dst_path.suffix
        counter = 1
        while True:
            new_name = f'{stem}_{counter}{suffix}'
            new_path = dst_path.parent / new_name
            if not new_path.exists():
                dst_path = new_path
                break
            counter += 1

    shutil.copy2(src, str(dst_path))
    return str(dst_path)


def batch_rename_files(file_list: List[str], prefix: str) -> List[str]:
    """批量重命名文件，添加前缀。

    Args:
        file_list: 文件路径列表。
        prefix: 新文件名前缀。

    Returns:
        重命名后的文件路径列表。
    """
    new_paths = []
    for i, file_path in enumerate(file_list):
        path = Path(file_path)
        new_name = f'{prefix}_{i:06d}{path.suffix}'
        new_path = path.parent / new_name
        path.rename(new_path)
        new_paths.append(str(new_path))
    return new_paths


def clean_temp_files(dir_path: str, extensions: Optional[List[str]] = None) -> int:
    """清理目录中的临时文件。

    Args:
        dir_path: 目标目录。
        extensions: 要清理的扩展名列表，None 时清理所有 .tmp 文件。

    Returns:
        清理的文件数量。
    """
    if extensions is None:
        extensions = ['.tmp', '.temp', '~']

    count = 0
    for ext in extensions:
        for file_path in Path(dir_path).rglob(f'*{ext}'):
            try:
                file_path.unlink()
                count += 1
            except Exception:
                pass

    return count


def get_image_info(image_path: str) -> dict:
    """获取图像基本信息。

    Args:
        image_path: 图像文件路径。

    Returns:
        包含 width, height, channels, size_bytes, format 的字典。
    """
    info = {
        'width': 0,
        'height': 0,
        'channels': 0,
        'size_bytes': 0,
        'format': '',
    }

    try:
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            info['height'], info['width'] = img.shape[:2]
            info['channels'] = img.shape[2] if len(img.shape) > 2 else 1
            info['size_bytes'] = os.path.getsize(image_path)
            info['format'] = Path(image_path).suffix.lower()
    except Exception:
        pass

    return info


def find_corresponding_label(image_path: str) -> Optional[str]:
    """查找对应的 YOLO 标注文件。

    Args:
        image_path: 图像文件路径。

    Returns:
        标注文件路径，不存在时返回 None。
    """
    label_path = Path(image_path).with_suffix('.txt')
    return str(label_path) if label_path.exists() else None

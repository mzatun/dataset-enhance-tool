"""通用工具函数模块"""

import os
import re
from pathlib import Path
from typing import List, Optional


SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']


def get_supported_image_formats() -> List[str]:
    """返回支持的图像文件扩展名列表。"""
    return SUPPORTED_IMAGE_FORMATS.copy()


def format_file_size(size_bytes: int) -> str:
    """将字节数格式化为人类可读字符串。

    Args:
        size_bytes: 文件大小（字节）。

    Returns:
        格式化后的字符串，如 '1.5 MB'。
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f'{size_bytes:.2f} {unit}'
        size_bytes /= 1024.0
    return f'{size_bytes:.2f} PB'


def safe_filename(filename: str, replacement: str = '_') -> str:
    """移除文件名中的非法字符。

    Args:
        filename: 原始文件名。
        replacement: 替换字符，默认 '_'。

    Returns:
        安全可用的文件名。
    """
    illegal_chars = r'[<>:"/\\|?*]'
    return re.sub(illegal_chars, replacement, filename)


def ensure_dir(dir_path: str) -> str:
    """确保目录存在，不存在则创建。

    Args:
        dir_path: 目录路径。

    Returns:
        目录路径字符串。
    """
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    return dir_path


def load_config(config_path: Optional[str] = None) -> dict:
    """加载 JSON 配置文件。

    Args:
        config_path: 配置文件路径，None 时使用默认路径。

    Returns:
        配置字典。
    """
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(__file__), '..', 'config', 'default_config.json'
        )
    config_path = os.path.abspath(config_path)

    if not os.path.exists(config_path):
        return _get_default_config()

    with open(config_path, 'r', encoding='utf-8') as f:
        import json
        return json.load(f)


def save_config(config: dict, config_path: Optional[str] = None) -> None:
    """保存配置到 JSON 文件。

    Args:
        config: 配置字典。
        config_path: 配置文件路径，None 时使用默认路径。
    """
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(__file__), '..', 'config', 'default_config.json'
        )
    config_path = os.path.abspath(config_path)

    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w', encoding='utf-8') as f:
        import json
        json.dump(config, f, indent=2, ensure_ascii=False)


def _get_default_config() -> dict:
    """返回默认配置字典。"""
    return {
        'image_formats': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'],
        'default_split_ratio': {'train': 0.7, 'val': 0.2, 'test': 0.1},
        'default_resize': [640, 640],
        'augmentation': {
            'horizontal_flip_p': 0.5,
            'rotate_limit': 15,
            'brightness_limit': 0.2,
            'contrast_limit': 0.2,
            'gaussian_noise_p': 0.3,
            'augment_multiplier': 3,
        },
        'export_formats': ['yolo', 'imagenet'],
        'random_seed': 42,
    }


def count_files_in_dir(dir_path: str, extensions: Optional[List[str]] = None) -> int:
    """统计目录中的文件数量。

    Args:
        dir_path: 目录路径。
        extensions: 扩展名过滤列表，None 时统计所有文件。

    Returns:
        文件数量。
    """
    count = 0
    path = Path(dir_path)
    if not path.exists():
        return 0

    for file_path in path.rglob('*'):
        if file_path.is_file():
            if extensions is None or file_path.suffix.lower() in extensions:
                count += 1
    return count

"""图像预处理模块

对分割后的图像进行标准化预处理
包括 Auto-Orient、Resize、灰度转换、对比度调整等。
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict


class ImagePreprocessor:
    """图像预处理器（面向对象封装）

    用法：
        processor = ImagePreprocessor(
            target_size=(640, 640),
            auto_orient=True,
            convert_grayscale=False,
            contrast_enhance=False,
        )
        processor.process_single(input_path, output_path)
        stats = processor.batch_process(input_dir, output_dir)
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        auto_orient: bool = True,
        convert_grayscale: bool = False,
        contrast_enhance: bool = False,
        contrast_factor: float = 1.2,
    ):
        self.target_size = target_size  # (width, height)
        self.auto_orient = auto_orient
        self.convert_grayscale = convert_grayscale
        self.contrast_enhance = contrast_enhance
        self.contrast_factor = contrast_factor

    def process(
        self,
        input_path: str,
        output_path: Optional[str] = None,
    ) -> bool:
        """对单张图像执行完整预处理流程。

        Args:
            input_path: 输入图像路径。
            output_path: 输出路径，None 时覆盖原文件。

        Returns:
            True 表示成功，False 表示失败。
        """
        if output_path is None:
            output_path = input_path

        if not Path(input_path).exists():
            return False

        try:
            # 1. Auto-Orient（根据 EXIF 调整方向）
            if self.auto_orient:
                _auto_orient_image(input_path, output_path)
                input_path = output_path  # 后续处理使用已校正的图像

            # 2. Resize
            _resize_image(input_path, output_path, self.target_size)

            # 3. 灰度转换
            if self.convert_grayscale:
                _convert_to_grayscale(output_path, output_path)

            # 4. 对比度增强
            if self.contrast_enhance:
                _adjust_contrast(output_path, output_path, self.contrast_factor)

            return True
        except Exception:
            return False

    def batch_process(
        self,
        input_dir: str,
        output_dir: str,
        recursive: bool = True,
        progress_callback=None,
    ) -> Dict:
        """批量预处理图像。

        Args:
            input_dir: 输入目录（含类别子文件夹）。
            output_dir: 输出目录。
            recursive: 是否递归处理子文件夹（默认 True）。
            progress_callback: 进度回调函数 (current, total, message)。

        Returns:
            处理报告字典 {'total': int, 'success': int, 'failed': int, 'details': []}
        """
        return _batch_preprocess(
            input_dir=input_dir,
            output_dir=output_dir,
            options={
                'auto_orient': self.auto_orient,
                'resize': True,
                'resize_size': self.target_size,
                'keep_aspect_ratio': False,
                'grayscale': self.convert_grayscale,
                'contrast': self.contrast_enhance,
                'contrast_factor': self.contrast_factor,
            },
            progress_callback=progress_callback,
        )


# ========== 内部函数（供类方法调用） ==========

def _auto_orient_image(image_path: str, output_path: Optional[str] = None) -> str:
    """根据 EXIF 信息自动调整图像方向。"""
    if output_path is None:
        output_path = image_path

    try:
        from PIL import Image as PILImage, ExifTags
        img = PILImage.open(image_path)
        exif = img._getexif()
        if exif:
            for tag, value in exif.items():
                if ExifTags.TAGS.get(tag) == 'Orientation':
                    if value == 3:
                        img = img.rotate(180, expand=True)
                    elif value == 6:
                        img = img.rotate(270, expand=True)
                    elif value == 8:
                        img = img.rotate(90, expand=True)
                    break
        img.save(output_path)
    except Exception:
        # PIL 失败时降级使用 OpenCV（不处理方向）
        pass

    return output_path


def _resize_image(
    image_path: str,
    output_path: Optional[str] = None,
    target_size: Tuple[int, int] = (640, 640),
    keep_aspect_ratio: bool = False,
) -> str:
    """统一缩放图像至目标尺寸。"""
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        return image_path

    if keep_aspect_ratio:
        h, w = img.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h))

        # Letterbox 填充至目标尺寸
        canvas = np.full((target_h, target_w, 3), 128, dtype=np.uint8)
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        cv2.imwrite(output_path, canvas)
    else:
        resized = cv2.resize(img, target_size)
        cv2.imwrite(output_path, resized)

    return output_path


def _convert_to_grayscale(
    image_path: str,
    output_path: Optional[str] = None,
) -> str:
    """将彩色图像转为灰度图。"""
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        return image_path

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 保存为 3 通道灰度图（保持与彩色图一致的形状）
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(output_path, gray_3ch)

    return output_path


def _adjust_contrast(
    image_path: str,
    output_path: Optional[str] = None,
    factor: float = 1.2,
) -> str:
    """调整图像对比度。"""
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        return image_path

    # 使用 LAB 色彩空间进行对比度调整
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.convertScaleAbs(l, alpha=factor, beta=0)
    merged = cv2.merge([l, a, b])
    result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    cv2.imwrite(output_path, result)

    return output_path


def _center_crop(
    image_path: str,
    output_path: Optional[str] = None,
    crop_size: Optional[Tuple[int, int]] = None,
) -> str:
    """中心裁剪图像。"""
    if output_path is None:
        output_path = image_path

    img = cv2.imread(image_path)
    if img is None:
        return image_path

    h, w = img.shape[:2]
    if crop_size is None:
        size = min(w, h)
        crop_size = (size, size)

    target_w, target_h = crop_size
    x_offset = (w - target_w) // 2
    y_offset = (h - target_h) // 2

    cropped = img[
        max(0, y_offset):min(h, y_offset + target_h),
        max(0, x_offset):min(w, x_offset + target_w),
    ]
    cv2.imwrite(output_path, cropped)

    return output_path


def _batch_preprocess(
    input_dir: str,
    output_dir: str,
    options: dict,
    progress_callback=None,
) -> Dict:
    """批量预处理图像（内部实现）。"""
    from tqdm import tqdm
    from pathlib import Path

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 收集所有图像文件
    image_exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    for ext in image_exts:
        image_files.extend(input_path.rglob(ext))
        image_files.extend(input_path.glob(ext))

    # 去重
    image_files = list(set(image_files))

    total = len(image_files)
    report = {"total": total, "success": 0, "failed": 0, "details": []}

    for i, img_path in enumerate(tqdm(image_files, desc='预处理')):
        if progress_callback:
            progress_callback(i, total, f'处理: {img_path.name}')

        try:
            # 保持类别子文件夹结构
            rel_path = img_path.relative_to(input_path)
            out_path = output_path / rel_path
            out_path.parent.mkdir(parents=True, exist_ok=True)

            current_path = str(img_path)

            # 依次执行启用的预处理选项
            if options.get('auto_orient', True):
                _auto_orient_image(current_path, str(out_path))

            if options.get('resize', True):
                size = options.get('resize_size', (640, 640))
                keep_ratio = options.get('keep_aspect_ratio', False)
                _resize_image(str(out_path), str(out_path), size, keep_ratio)

            if options.get('grayscale', False):
                _convert_to_grayscale(str(out_path), str(out_path))

            if options.get('contrast', False):
                factor = options.get('contrast_factor', 1.2)
                _adjust_contrast(str(out_path), str(out_path), factor)

            if options.get('center_crop', False):
                crop_size = options.get('crop_size', None)
                _center_crop(str(out_path), str(out_path), crop_size)

            report['success'] += 1
            report['details'].append({'file': str(rel_path), 'status': 'success'})
        except Exception as e:
            report['failed'] += 1
            report['details'].append({
                'file': str(img_path.relative_to(input_path)),
                'status': 'failed',
                'error': str(e),
            })

    if progress_callback:
        progress_callback(total, total, '预处理完成')

    return report


# ========== 顶层函数包装（供 main.py GUI 调用） ==========

def batch_preprocess(input_dir: str, output_dir: str, options: Dict, progress_callback=None) -> Dict:
    """批量预处理图像（顶层公开函数，匹配 main.py 调用签名）。"""
    return _batch_preprocess(
        input_dir=input_dir,
        output_dir=output_dir,
        options=options,
        progress_callback=progress_callback,
    )

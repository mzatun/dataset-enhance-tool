"""数据增强模块

基于 Albumentations 构建可配置的数据增强流水线，
支持 YOLO 格式边界框同步增强。
"""

import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any


class DataAugmentor:
    """数据增强器（面向对象封装）

    用法：
        augmentor = DataAugmentor(num_augmented=5, flip_horizontal=True)
        augmentor.load_config('config.json')
        stats = augmentor.augment_batch(input_dir, output_dir)
    """

    def __init__(self,
                 num_augmented: int = 5,
                 flip_horizontal: bool = True,
                 flip_vertical: bool = False,
                 rotation_limit: int = 15,
                 brightness_limit: float = 0.2,
                 contrast_limit: float = 0.2,
                 scale_limit: float = 0.1,
                 use_blur: bool = True,
                 use_noise: bool = True,
                 seed: Optional[int] = None):
        self.num_augmented = num_augmented
        self.flip_horizontal = flip_horizontal
        self.flip_vertical = flip_vertical
        self.rotation_limit = rotation_limit
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.scale_limit = scale_limit
        self.use_blur = use_blur
        self.use_noise = use_noise
        self.seed = seed
        # 内部配置字典（供 _build_augmentation_pipeline 使用）
        self.config = {
            'horizontal_flip_p': 0.5 if flip_horizontal else 0.0,
            'vertical_flip_p': 0.5 if flip_vertical else 0.0,
            'rotate': rotation_limit,
            'rotate_p': 0.5 if rotation_limit > 0 else 0.0,
            'brightness_limit': brightness_limit,
            'contrast_limit': contrast_limit,
            'brightness_contrast_p': 0.5 if (brightness_limit > 0 or contrast_limit > 0) else 0.0,
            'gaussian_noise_p': 0.3 if use_noise else 0.0,
            'blur_p': 0.3 if use_blur else 0.0,
            'gaussian_blur_limit': (3, 7),
            'cutout_p': 0.3,
            'cutout_num_holes': 8,
            'cutout_max_h_size': 0.2,
            'cutout_max_w_size': 0.2,
            'hue_shift_limit': 0.1,
            'sat_shift_limit': 0.1,
            'random_crop_p': 0.3,
            'random_crop_min_max': (0.8, 1.0),
        }

    def load_config(self, config_path: str) -> None:
        """从 JSON 文件加载增强配置。"""
        import json
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)

    def _build_pipeline(self) -> A.Compose:
        """根据当前 config 构建 Albumentations 流水线。"""
        return _build_augmentation_pipeline(self.config)

    def augment_single(self, image_path: str, output_dir: str,
                          label_path: Optional[str] = None,
                          save_labels: bool = False) -> Dict:
        """对单张图像执行多次增强。

        Returns:
            {'input_image': str, 'output_count': int, 'errors': []}
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(image_path)
        if img is None:
            return {'input_image': image_path, 'output_count': 0,
                    'errors': ['图像读取失败']}

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        bboxes, class_labels = [], []
        if label_path and os.path.exists(label_path):
            bboxes, class_labels = _read_yolo_labels(label_path, w, h)

        stats = {'input_image': image_path, 'output_count': 0, 'errors': []}

        for i in range(self.num_augmented):
            try:
                seed = (self.seed + hash(image_path) + i) % (2 ** 32) if self.seed else None
                if seed:
                    import random
                    random.seed(seed)
                    np.random.seed(seed)

                pipeline = self._build_pipeline()
                transformed = pipeline(image=img_rgb, bboxes=bboxes, class_labels=class_labels)
                aug_img = transformed['image']
                aug_bboxes = transformed.get('bboxes', [])
                aug_labels = transformed.get('class_labels', [])

                stem = Path(image_path).stem
                suffix = Path(image_path).suffix
                out_img_path = str(output_path / f"{stem}_aug{i}{suffix}")
                out_lbl_path = str(output_path / f"{stem}_aug{i}.txt")

                aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(out_img_path, aug_img_bgr)

                if save_labels and label_path:
                    _write_yolo_labels(out_lbl_path, aug_bboxes, aug_labels)

                stats['output_count'] += 1
            except Exception as e:
                stats['errors'].append(str(e))

        return stats

    def augment_batch(self, input_dir: str, output_dir: str) -> Dict:
        """批量增强整个目录。

        Returns:
            {'total_images': int, 'total_augmented': int, 'failed': int, 'details': []}
        """
        return _batch_augment(
            input_dir=input_dir,
            output_dir=output_dir,
            config=self.config,
            multiplier=self.num_augmented,
            num_workers=4,
        )


# ========== 内部函数（供类方法调用） ==========

def _build_augmentation_pipeline(config: Dict) -> A.Compose:
    """根据配置构建 Albumentations 增强流水线。

    Args:
        config: 增强配置字典，支持以下键：
            - horizontal_flip_p: 水平翻转概率（默认 0.5）
            - vertical_flip_p: 垂直翻转概率（默认 0.0）
            - rotate_limit: 旋转角度限制（默认 15）
            - rotate_p: 旋转概率（默认 0.5）
            - brightness_limit: 亮度调整范围（默认 0.2）
            - contrast_limit: 对比度调整范围（默认 0.2）
            - brightness_contrast_p: 亮度对比度概率（默认 0.5）
            - gaussian_noise_p: 高斯噪声概率（默认 0.3）
            - gaussian_blur_limit: 高斯模糊核大小范围（默认 (3, 7)）
            - blur_p: 模糊概率（默认 0.3）
            - cutout_p: 随机遮挡概率（默认 0.3）
            - cutout_num_holes: 遮挡块数量（默认 8）
            - cutout_max_h_size: 遮挡块最大高度比例（默认 0.2）
            - cutout_max_w_size: 遮挡块最大宽度比例（默认 0.2）
            - hue_shift_limit: 色调调整范围（默认 0.1）
            - sat_shift_limit: 饱和度调整范围（默认 0.1）
            - random_crop_p: 随机裁剪概率（默认 0.3）
            - random_crop_min_max: 裁剪比例范围（默认 (0.8, 1.0)）

    Returns:
        Albumentations Compose 对象，配置了 BboxParams 支持 YOLO 格式。
    """
    transforms = []

    # 几何变换
    hp = config.get('horizontal_flip_p', 0.5)
    if hp > 0:
        transforms.append(A.HorizontalFlip(p=hp))

    vp = config.get('vertical_flip_p', 0.0)
    if vp > 0:
        transforms.append(A.VerticalFlip(p=vp))

    rotate_limit = config.get('rotate_limit', 15)
    rotate_p = config.get('rotate_p', 0.5)
    if rotate_p > 0 and rotate_limit > 0:
        transforms.append(A.Rotate(limit=rotate_limit, p=rotate_p))

    crop_p = config.get('random_crop_p', 0.3)
    if crop_p > 0:
        min_max = config.get('random_crop_min_max', (0.8, 1.0))
        transforms.append(A.RandomCropFromBorders(
            crop_left=1.0 - min_max[0],
            crop_right=1.0 - min_max[0],
            crop_top=1.0 - min_max[0],
            crop_bottom=1.0 - min_max[0],
            p=crop_p,
        ))

    # 颜色调整
    brightness_limit = config.get('brightness_limit', 0.2)
    contrast_limit = config.get('contrast_limit', 0.2)
    bc_p = config.get('brightness_contrast_p', 0.5)
    if bc_p > 0:
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=brightness_limit,
            contrast_limit=contrast_limit,
            p=bc_p,
        ))

    hue_limit = config.get('hue_shift_limit', 0.1)
    sat_limit = config.get('sat_shift_limit', 0.1)
    if hue_limit > 0 or sat_limit > 0:
        transforms.append(A.HueSaturationValue(
            hue_shift_limit=int(hue_limit * 180),
            sat_shift_limit=int(sat_limit * 255),
            val_shift_limit=0,
            p=0.5,
        ))

    # 噪声与模糊
    gn_p = config.get('gaussian_noise_p', 0.3)
    if gn_p > 0:
        transforms.append(A.GaussNoise(p=gn_p))

    blur_p = config.get('blur_p', 0.3)
    blur_limit = config.get('gaussian_blur_limit', (3, 7))
    if blur_p > 0:
        transforms.append(A.GaussianBlur(blur_limit=blur_limit, p=blur_p))

    # 高级增强：CutOut（随机遮挡）
    # albumentations 2.0+ 使用 range 元组参数，旧参数名已弃用
    cutout_p = config.get('cutout_p', 0.3)
    if cutout_p > 0:
        num_holes = config.get('cutout_num_holes', 8)
        max_h = config.get('cutout_max_h_size', 0.2)
        max_w = config.get('cutout_max_w_size', 0.2)
        transforms.append(A.CoarseDropout(
            num_holes_range=(1, max(num_holes, 1)),
            hole_height_range=(0.02, max_h),
            hole_width_range=(0.02, max_w),
            p=cutout_p,
        ))

    # 配置边界框参数（YOLO 格式）
    bbox_params = A.BboxParams(
        format='yolo',          # cx, cy, w, h（归一化）
        label_fields=['class_labels'],
        min_area=0,
        min_visibility=0.3,  # 遮挡后可见比例低于此值则丢弃
    )

    return A.Compose(transforms, bbox_params=bbox_params)


def _read_yolo_labels(label_path: str, img_w: int, img_h: int) -> Tuple[List[List[float]], List[int]]:
    """读取 YOLO 格式标注文件。

    YOLO 格式：每行 `class_id cx cy w h`（坐标已归一化）。

    Args:
        label_path: 标注文件路径（.txt）。
        img_w: 图像宽度（用于校验，YOLO 格式不需要反归一化）。
        img_h: 图像高度。

    Returns:
        (bboxes, class_labels):
            - bboxes: [[cx, cy, w, h], ...]（归一化坐标）
            - class_labels: [class_id, ...]
    """
    bboxes = []
    class_labels = []

    if not os.path.exists(label_path):
        return bboxes, class_labels

    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                bboxes.append([cx, cy, w, h])
                class_labels.append(class_id)

    return bboxes, class_labels


def _write_yolo_labels(
    label_path: str,
    bboxes: List[List[float]],
    class_labels: List[int],
) -> None:
    """写入 YOLO 格式标注文件。

    Args:
        label_path: 输出标注文件路径（.txt）。
        bboxes: [[cx, cy, w, h], ...]（归一化坐标）。
        class_labels: [class_id, ...]。
    """
    with open(label_path, 'w', encoding='utf-8') as f:
        for bbox, label in zip(bboxes, class_labels):
            cx, cy, w, h = bbox
            f.write(f'{int(label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n')


def _augment_single_image(
    image_path: str,
    label_path: Optional[str],
    pipeline: A.Compose,
    output_img_path: str,
    output_label_path: str,
) -> bool:
    """对单张图像执行一次增强，并同步变换标注。

    Args:
        image_path: 输入图像路径。
        label_path: 输入标注路径（YOLO .txt），无标注时为 None。
        pipeline: Albumentations 增强流水线。
        output_img_path: 输出增强后图像路径。
        output_label_path: 输出增强后标注路径。

    Returns:
        True 表示成功，False 表示失败。
    """
    img = cv2.imread(image_path)
    if img is None:
        return False

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w = img.shape[:2]

    if label_path and os.path.exists(label_path):
        bboxes, class_labels = _read_yolo_labels(label_path, img_w, img_h)
        if bboxes:
            # 应用增强流水线（含边界框同步）
            transformed = pipeline(
                image=img,
                bboxes=bboxes,
                class_labels=class_labels,
            )
            aug_img = transformed['image']
            aug_bboxes = transformed['bboxes']
            aug_labels = transformed['class_labels']

            # 保存增强后的图像
            aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_img_path, aug_img_bgr)

            # 保存增强后的标注
            if aug_bboxes:
                _write_yolo_labels(output_label_path, aug_bboxes, aug_labels)
            else:
                # 所有目标都被裁剪掉了，生成空标注文件
                open(output_label_path, 'w').close()
        else:
            # 有标注文件但为空（无目标）
            transformed = pipeline(image=img)
            aug_img = transformed['image']
            aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_img_path, aug_img_bgr)
            open(output_label_path, 'w').close()
    else:
        # 无标注文件，仅增强图像
        transformed = pipeline(image=img)
        aug_img = transformed['image']
        aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_img_path, aug_img_bgr)
        # 不生成标注文件

    return True


def _batch_augment(
    input_dir: str,
    output_dir: str,
    config: Dict,
    multiplier: int = 3,
    num_workers: int = 4,
    progress_callback=None,
) -> Dict:
    """批量增强数据集。

    Args:
        input_dir: 输入目录（含类别子文件夹，或扁平结构）。
        output_dir: 输出目录。
        config: 增强配置字典（传给 _build_augmentation_pipeline）。
        multiplier: 每张原图生成的增强图像数量（默认 3）。
        num_workers: 并行工作线程数（默认 4）。
        progress_callback: 进度回调函数 (current, total, message)。

    Returns:
        处理报告字典。
    """
    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 收集所有图像文件
    image_exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    for ext in image_exts:
        image_files.extend(input_path.rglob(ext))
        # 也搜索当前目录（非递归）
        image_files.extend(input_path.glob(ext))

    # 去重
    image_files = list(set(image_files))

    total_tasks = len(image_files) * multiplier
    report = {
        'total_images': len(image_files),
        'total_augmented': 0,
        'failed': 0,
        'details': [],
    }

    def process_task(task: Tuple[Path, int]) -> Dict:
        """处理单张图像的单次增强。"""
        img_path, idx = task
        try:
            # 构造输出路径（保持类别子文件夹结构）
            rel_path = img_path.relative_to(input_path)
            stem = img_path.stem
            suffix = img_path.suffix

            out_img_dir = output_path / rel_path.parent
            out_img_dir.mkdir(parents=True, exist_ok=True)

            out_img_path = str(out_img_dir / f'{stem}_aug{idx}{suffix}')
            out_label_path = str(out_img_dir / f'{stem}_aug{idx}.txt')

            # 对应的标注文件路径
            lbl_path = str(img_path.with_suffix('.txt'))

            # 构建增强流水线（每次增强使用不同随机种子）
            seed = (hash(str(img_path)) + idx) % (2 ** 32)
            import random
            random.seed(seed)
            np.random.seed(seed)
            pipeline = _build_augmentation_pipeline(config)

            success = _augment_single_image(
                str(img_path),
                lbl_path if os.path.exists(lbl_path) else None,
                pipeline,
                out_img_path,
                out_label_path,
            )

            if success:
                return {'status': 'success', 'file': str(rel_path), 'aug_idx': idx}
            else:
                return {'status': 'failed', 'file': str(rel_path), 'aug_idx': idx, 'error': '图像读取失败'}
        except Exception as e:
            return {'status': 'failed', 'file': str(img_path.name), 'aug_idx': idx, 'error': str(e)}

    # 构建任务列表
    tasks = []
    for img_path in image_files:
        for idx in range(multiplier):
            tasks.append((img_path, idx))

    # 使用 ThreadPoolExecutor 并行处理
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_task, task): task for task in tasks}

        for i, future in enumerate(tqdm(as_completed(futures), total=total_tasks, desc='增强中')):
            result = future.result()
            report['details'].append(result)

            if result['status'] == 'success':
                report['total_augmented'] += 1
            else:
                report['failed'] += 1

            if progress_callback:
                progress_callback(i + 1, total_tasks, f"增强: {result.get('file', '')}")

    return report


# ========== 顶层函数包装（供 main.py GUI 调用） ==========

def build_augmentation_pipeline(config: Dict) -> A.Compose:
    """构建增强流水线（顶层公开函数，匹配 main.py 调用签名）。"""
    return _build_augmentation_pipeline(config)


def batch_augment(
    input_dir: str,
    output_dir: str,
    config: Dict,
    multiplier: int = 3,
    num_workers: int = 4,
    progress_callback=None,
) -> Dict:
    """批量增强图像（顶层公开函数，匹配 main.py 调用签名）。"""
    return _batch_augment(
        input_dir=input_dir,
        output_dir=output_dir,
        config=config,
        multiplier=multiplier,
        num_workers=num_workers,
        progress_callback=progress_callback,
    )

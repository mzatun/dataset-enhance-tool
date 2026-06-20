"""数据集分割模块

基于 sklearn.model_selection.train_test_split 实现
训练/验证/测试集的智能分割，支持分层分割保持类别平衡。
"""

import os
import json
from typing import Dict, List, Optional
from sklearn.model_selection import train_test_split
from pathlib import Path


class DataSplitter:
    """数据集分割器（接口与 test_data_splitter.py 完全匹配）

    用法：
        splitter = DataSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        result = splitter.split(images_dir, labels_dir, output_dir, copy_files=False)
        # result = {"train": 8, "val": 1, "test": 1}
        splitter.generate_yaml(str(yaml_path), ["cat", "dog"], str(output_dir))
    """

    def __init__(self,
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.1,
                 test_ratio: float = 0.1,
                 seed: int = 42):
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"分割比例之和必须为 1.0，当前为 {total:.2f}")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split(self,
                images_dir: str,
                labels_dir: str,
                output_dir: str,
                copy_files: bool = True) -> Dict:
        """扫描图像/标签目录，执行分割，并保存结果到 output_dir。

        Args:
            images_dir: 图像根目录（支持扁平或嵌套结构）
            labels_dir: 标签根目录（与图像目录对应）
            output_dir: 输出根目录
            copy_files: True=复制文件，False=移动文件

        Returns:
            {"train": int, "val": int, "test": int}  # 各集合的文件总数
        """
        # 1. 扫描目录，构建 categories 字典
        categories = self._scan_directories(images_dir)

        # 2. 执行分割
        train_set, val_set, test_set = self._do_split(categories)

        # 3. 保存分割结果到输出目录
        self._save_split_results(train_set, val_set, test_set, output_dir, copy_files)

        # 4. 返回各集合的文件总数
        result = {
            "train": sum(len(v) for v in train_set.values()),
            "val": sum(len(v) for v in val_set.values()),
            "test": sum(len(v) for v in test_set.values()),
        }

        # 5. 自动生成 data.yaml
        try:
            class_names = list(categories.keys())
            yaml_path = str(Path(output_dir) / "data.yaml")
            self.generate_yaml(yaml_path, class_names, output_dir)
        except Exception:
            pass  # yaml 生成失败不影响分割结果

        return result

    def generate_yaml(self,
                           output_path: str,
                           class_names: List[str],
                           base_dir: Optional[str] = None) -> None:
        """生成 YOLO 训练用的 data.yaml 文件。"""
        self._generate_data_yaml(output_path, class_names, base_dir or output_path)


    # ========= 内部方法 =========

    def _scan_directories(self, images_dir: str) -> Dict[str, List[str]]:
        """扫描图像目录，构建 {类别名称: [图像路径列表]} 字典。

        支持两种结构：
        - 嵌套结构：images_dir/类别名/*.jpg
        - 扁平结构：images_dir/*.jpg（所有图像属于同一个类别）
        """
        img_path = Path(images_dir)
        categories: Dict[str, List[str]] = {}

        # 检查是否有子文件夹
        has_subdirs = any(p.is_dir() for p in img_path.iterdir())

        if has_subdirs:
            # 嵌套结构：每个子文件夹是一个类别
            for class_dir in img_path.iterdir():
                if not class_dir.is_dir():
                    continue
                class_name = class_dir.name
                image_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']:
                    image_files.extend(class_dir.glob(ext))
                categories[class_name] = [str(f) for f in image_files]
        else:
            # 扁平结构：所有图像属于同一个类别
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']:
                image_files.extend(img_path.glob(ext))
            if image_files:
                # 使用父目录名作为类别名
                class_name = img_path.name
                categories[class_name] = [str(f) for f in image_files]

        return categories

    def _do_split(self, categories: Dict[str, List[str]]) -> tuple:
        """核心分割逻辑，返回 (train_set, val_set, test_set) 字典。"""
        train_set: Dict[str, List[str]] = {}
        val_set: Dict[str, List[str]] = {}
        test_set: Dict[str, List[str]] = {}

        for class_name, file_list in categories.items():
            labels = [class_name] * len(file_list)

            # 第一次分割：拆分训练集
            if len(set(labels)) > 1:
                train_files, temp_files, _, _ = train_test_split(
                    file_list,
                    labels,
                    test_size=(1.0 - self.train_ratio),
                    stratify=labels,
                    random_state=self.seed,
                )
            else:
                train_files, temp_files = train_test_split(
                    file_list,
                    test_size=(1.0 - self.train_ratio),
                    random_state=self.seed,
                )

            # 第二次分割：剩余数据拆分为验证集和测试集
            temp_labels = [class_name] * len(temp_files)
            val_test_ratio = self.val_ratio / (self.val_ratio + self.test_ratio) if (self.val_ratio + self.test_ratio) > 0 else 0.5

            if len(set(temp_labels)) > 1 and len(temp_files) > 1:
                val_files, test_files, _, _ = train_test_split(
                    temp_files,
                    temp_labels,
                    test_size=(1.0 - val_test_ratio),
                    stratify=temp_labels,
                    random_state=self.seed,
                )
            else:
                val_files, test_files = train_test_split(
                    temp_files,
                    test_size=(1.0 - val_test_ratio),
                    random_state=self.seed,
                )

            train_set[class_name] = [str(f) for f in train_files]
            val_set[class_name] = [str(f) for f in val_files]
            test_set[class_name] = [str(f) for f in test_files]

        return train_set, val_set, test_set

    def _save_split_results(self,
                                 train_set: Dict[str, List[str]],
                                 val_set: Dict[str, List[str]],
                                 test_set: Dict[str, List[str]],
                                 output_dir: str,
                                 copy_files: bool = True) -> Dict:
        """将分割结果保存到输出目录。"""
        from shutil import copy2, move

        output = Path(output_dir)
        report = {
            'train': {},
            'val': {},
            'test': {},
            'output_dir': str(output),
        }

        sets = [('train', train_set), ('val', val_set), ('test', test_set)]

        for set_name, dataset in sets:
            set_dir = output / set_name
            set_dir.mkdir(parents=True, exist_ok=True)

            total_count = 0
            for class_name, file_list in dataset.items():
                class_dir = set_dir / class_name
                class_dir.mkdir(exist_ok=True)

                count = 0
                for file_path in file_list:
                    src = Path(file_path)
                    dst = class_dir / src.name
                    if copy_files:
                        copy2(src, dst)
                    else:
                        move(str(src), str(dst))
                    count += 1

                report[set_name][class_name] = count
                total_count += count

            report[set_name]['__total__'] = total_count

        # 保存分割报告
        report_path = output / 'split_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        return report

    def _generate_data_yaml(self, yaml_path: str, class_names: List[str], base_dir: str) -> None:
        """生成 YOLO 训练用的 data.yaml 文件。"""
        lines = []
        lines.append(f'# YOLO Dataset YAML')
        lines.append(f'# Generated: {__import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
        lines.append('')
        lines.append(f'path: {base_dir}')
        lines.append('train: images/train')
        lines.append('val: images/val')
        lines.append('test: images/test')
        lines.append('')
        lines.append(f'nc: {len(class_names)}')
        lines.append(f'names: {class_names}')
        lines.append('')

        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))


# ========== 顶层函数包装（供 main.py GUI 调用） ==========

def split_dataset(
    categories: Dict[str, List[str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    stratify: bool = True,
    random_seed: int = 42,
) -> tuple:
    """数据集分割（顶层函数，匹配 main.py 调用签名）。"""
    splitter = DataSplitter(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=random_seed,
    )
    return splitter._do_split(categories)


def save_split_results(
    train_set: Dict[str, List[str]],
    val_set: Dict[str, List[str]],
    test_set: Dict[str, List[str]],
    output_dir: str,
    copy_files: bool = True,
) -> Dict:
    """保存分割结果（顶层函数，匹配 main.py 调用签名）。"""
    splitter = DataSplitter()
    return splitter._save_split_results(train_set, val_set, test_set, output_dir, copy_files)

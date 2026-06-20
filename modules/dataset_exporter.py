"""数据集导出模块

支持 YOLO 格式和 ImageNet 格式导出，
自动生成配置文件和说明文档。
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime


class DatasetExporter:
    """数据集导出器（接口与 test_dataset_exporter.py 完全匹配）"""

    def export_yolo(
        self,
        data_dir: str,
        output_dir: str,
        class_names: List[str],
        validate: bool = False,
    ) -> bool:
        """从 data_dir 读取数据集，导出为 YOLO 格式到 output_dir。

        data_dir 结构（由 DataSplitter 生成）：
            data_dir/
            ├── train/
            │   ├── images/*.jpg
            │   └── labels/*.txt
            ├── val/
            │   ├── images/*.jpg
            │   └── labels/*.txt
            └── test/
                ├── images/*.jpg
                └── labels/*.txt

        output_dir 结构（YOLO 格式）：
            output_dir/
            ├── data.yaml
            ├── train/
            │   ├── images/*.jpg
            │   └── labels/*.txt
            ├── val/
            │   ├── images/*.jpg
            │   └── labels/*.txt
            └── test/
                ├── images/*.jpg
                └── labels/*.txt
        """
        try:
            src = Path(data_dir)
            dst = Path(output_dir)
            dst.mkdir(parents=True, exist_ok=True)

            splits = ["train", "val", "test"]
            for split in splits:
                src_images = src / split / "images"
                src_labels = src / split / "labels"
                dst_images = dst / split / "images"
                dst_labels = dst / split / "labels"

                if not src_images.exists():
                    continue

                dst_images.mkdir(parents=True, exist_ok=True)
                dst_labels.mkdir(parents=True, exist_ok=True)

                for img_file in src_images.iterdir():
                    if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                        continue
                    shutil.copy2(img_file, dst_images / img_file.name)

                    # 复制对应标签
                    lbl_file = src_labels / (img_file.stem + ".txt")
                    if lbl_file.exists():
                        shutil.copy2(lbl_file, dst_labels / lbl_file.name)

            # 生成 data.yaml
            yaml_path = dst / "data.yaml"
            self._generate_data_yaml(str(yaml_path), class_names, output_dir)

            # 可选：校验标签
            if validate:
                for split in splits:
                    lbl_dir = dst / split / "labels"
                    if lbl_dir.exists():
                        result = self._validate_yolo_labels(str(lbl_dir), class_names)
                        if not result["valid"]:
                            return False

            return True
        except Exception:
            return False

    def export_imagenet(
        self,
        data_dir: str,
        output_dir: str,
        class_names: List[str],
    ) -> bool:
        """从 data_dir 读取数据集，导出为 ImageNet 格式到 output_dir。

        output_dir 结构（ImageNet 格式）：
            output_dir/
            ├── train/
            │   ├── cat/*.jpg
            │   └── dog/*.jpg
            └── val/
                ├── cat/*.jpg
                └── dog/*.jpg
        """
        try:
            src = Path(data_dir)
            dst = Path(output_dir)
            dst.mkdir(parents=True, exist_ok=True)

            # 预先为所有 split 和所有 class 创建目录（即使没有该类的图片）
            for split in ["train", "val"]:
                split_dir = dst / split
                split_dir.mkdir(parents=True, exist_ok=True)
                for cls in class_names:
                    (split_dir / cls).mkdir(parents=True, exist_ok=True)

            # 构建 class_name -> index 映射
            class_to_idx = {name: i for i, name in enumerate(class_names)}

            for split in ["train", "val"]:
                src_images = src / split / "images"
                src_labels = src / split / "labels"
                if not src_images.exists():
                    continue

                for img_file in src_images.iterdir():
                    if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                        continue

                    # 尝试从标签文件读取类别
                    class_name = class_names[0] if class_names else "class_0"
                    lbl_file = src_labels / (img_file.stem + ".txt")
                    if lbl_file.exists():
                        try:
                            first_line = lbl_file.read_text(encoding="utf-8").strip().split("\n")[0]
                            class_id = int(first_line.split()[0])
                            if 0 <= class_id < len(class_names):
                                class_name = class_names[class_id]
                        except Exception:
                            pass

                    class_dir = dst / split / class_name
                    shutil.copy2(img_file, class_dir / img_file.name)

            return True
        except Exception:
            return False

    def _validate_yolo_labels(
        self, labels_dir: str, class_names: List[str]
    ) -> Dict:
        """校验 YOLO 格式标签文件的合法性。"""
        return _validate_yolo_labels(labels_dir, class_names)

    def _generate_data_yaml(
        self, output_path: str, class_names: List[str], base_dir: str
    ) -> None:
        """生成 YOLO 训练用的 data.yaml 文件。"""
        return _generate_data_yaml(output_path, class_names, base_dir)

    def package_dataset(self, output_dir: str) -> None:
        """将输出目录打包为 zip 压缩文件。"""
        return _package_dataset(output_dir)


# ========== 内部函数 ==========


def _validate_yolo_labels(
    labels_dir: str,
    class_names: List[str],
) -> Dict:
    """校验 YOLO 格式标签文件的合法性。

    Returns:
        {'valid': bool, 'errors': [str], 'warnings': [str]}
    """
    errors = []
    warnings = []
    valid = True

    labels_path = Path(labels_dir)
    if not labels_path.exists():
        return {"valid": False, "errors": [f"目录不存在: {labels_dir}"], "warnings": []}

    for txt_file in labels_path.glob("*.txt"):
        with open(txt_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                if len(parts) < 5:
                    errors.append(f"{txt_file.name} 第{line_num}行：格式错误（少于5个字段）")
                    valid = False
                    continue

                try:
                    class_id = int(parts[0])
                    if class_id < 0 or class_id >= len(class_names):
                        errors.append(
                            f"{txt_file.name} 第{line_num}行：class_id {class_id} 超出范围 [0, {len(class_names)-1}]"
                        )
                        valid = False
                except ValueError:
                    errors.append(f"{txt_file.name} 第{line_num}行：class_id 不是整数")
                    valid = False

                # 校验坐标范围（应该在 [0, 1]）
                try:
                    coords = list(map(float, parts[1:5]))
                    for coord in coords:
                        if coord < 0 or coord > 1:
                            warnings.append(
                                f"{txt_file.name} 第{line_num}行：坐标 {coord} 超出 [0, 1] 范围"
                            )
                except ValueError:
                    errors.append(f"{txt_file.name} 第{line_num}行：坐标包含非数字")
                    valid = False

    return {"valid": valid, "errors": errors, "warnings": warnings}


def _generate_data_yaml(output_path: str, class_names: List[str], base_dir: str) -> None:
    """生成 YOLO 训练用的 data.yaml 文件。"""
    lines = []
    lines.append("# YOLO Dataset Configuration")
    lines.append(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append(f"path: {Path(base_dir).resolve()}")
    lines.append("train: train/images")
    lines.append("val: val/images")
    lines.append("test: test/images")
    lines.append("")
    lines.append(f"nc: {len(class_names)}")
    lines.append(f"names: {class_names}")
    lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _package_dataset(output_dir: str, output_zip_path: Optional[str] = None) -> str:
    """将输出目录打包为 zip 压缩文件。"""
    output = Path(output_dir)
    if output_zip_path is None:
        output_zip_path = str(output) + ".zip"

    shutil.make_archive(
        base_name=str(Path(output_zip_path).with_suffix("")),
        format="zip",
        root_dir=str(output),
    )

    return output_zip_path


def _generate_readme(
    readme_path: str,
    dataset: Dict,
    class_names: List[str],
    format_name: str,
) -> None:
    """生成数据集说明文档 README.md。"""
    lines = []
    lines.append(f"# Dataset - {format_name} Format")
    lines.append("")
    lines.append(f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append("| Split | Count |")
    lines.append("|-------|-------|")

    total = 0
    for split in ["train", "val", "test"]:
        if split in dataset:
            split_count = sum(len(v) for v in dataset[split].values())
            lines.append(f"| {split.capitalize()} | {split_count} |")
            total += split_count

    lines.append(f"| **Total** | **{total}** |")
    lines.append("")
    lines.append("## Class Names")
    lines.append("")
    for i, name in enumerate(class_names):
        lines.append(f"- `{i}`: {name}")
    lines.append("")

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ========== 顶层函数包装（供 main.py GUI 调用） ==========

def export_yolo_format(
    datasets: Dict, output_dir: str, class_names: List[str], validate: bool = False
) -> Dict:
    """导出 YOLO 格式数据集（顶层公开函数，匹配 main.py 调用签名）。"""
    exporter = DatasetExporter()
    success = exporter.export_yolo(output_dir, output_dir, class_names, validate)
    return {'success': success, 'output_dir': output_dir}


def export_imagenet_format(
    datasets: Dict, output_dir: str, class_names: List[str]
) -> Dict:
    """导出 ImageNet 格式数据集（顶层公开函数，匹配 main.py 调用签名）。"""
    exporter = DatasetExporter()
    success = exporter.export_imagenet(output_dir, output_dir, class_names)
    return {'success': success, 'output_dir': output_dir}


def package_dataset(output_dir: str, output_zip_path: Optional[str] = None) -> str:
    """打包数据集为 ZIP（顶层公开函数，匹配 main.py 调用签名）。"""
    return _package_dataset(output_dir, output_zip_path)

import unittest
import tempfile
import shutil
from pathlib import Path
import yaml

from modules.dataset_exporter import DatasetExporter


class TestDatasetExporter(unittest.TestCase):
    """DatasetExporter 单元测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.output_dir = Path(self.temp_dir) / "output"
        self.output_dir.mkdir()

        # 创建模拟的数据集目录结构
        self.data_dir = Path(self.temp_dir) / "dataset"
        self.data_dir.mkdir()
        for split in ["train", "val", "test"]:
            (self.data_dir / split / "images").mkdir(parents=True)
            (self.data_dir / split / "labels").mkdir(parents=True)

        # 创建模拟图像和标签文件
        for split in ["train", "val", "test"]:
            for i in range(2):
                img_path = self.data_dir / split / "images" / f"img_{i}.jpg"
                img_path.write_text("fake_image")
                lbl_path = self.data_dir / split / "labels" / f"img_{i}.txt"
                lbl_path.write_text("0 0.5 0.5 0.3 0.3\n")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init(self):
        exporter = DatasetExporter()
        self.assertIsNotNone(exporter)

    def test_export_yolo(self):
        exporter = DatasetExporter()
        result = exporter.export_yolo(
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            class_names=["cat", "dog"]
        )
        self.assertTrue(result)
        # 验证输出文件存在
        self.assertTrue((self.output_dir / "data.yaml").exists())
        self.assertTrue((self.output_dir / "train" / "images").exists())
        self.assertTrue((self.output_dir / "val" / "images").exists())

    def test_export_yolo_with_validation(self):
        exporter = DatasetExporter()
        result = exporter.export_yolo(
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            class_names=["cat", "dog"],
            validate=True
        )
        self.assertTrue(result)

    def test_export_imagenet(self):
        exporter = DatasetExporter()
        result = exporter.export_imagenet(
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            class_names=["cat", "dog"]
        )
        self.assertTrue(result)
        # 验证 ImageNet 格式目录结构
        for split in ["train", "val"]:
            self.assertTrue((self.output_dir / split).exists())
            for cls in ["cat", "dog"]:
                self.assertTrue((self.output_dir / split / cls).exists())

    def test_validate_yolo_labels_valid(self):
        exporter = DatasetExporter()
        # 创建有效的 YOLO 标签
        valid_label = "0 0.5 0.5 0.3 0.3\n"
        (self.data_dir / "train" / "labels" / "test.txt").write_text(valid_label)

        result = exporter._validate_yolo_labels(
            labels_dir=str(self.data_dir / "train" / "labels"),
            class_names=["cat", "dog"]
        )
        self.assertTrue(result["valid"])

    def test_validate_yolo_labels_invalid_class_id(self):
        exporter = DatasetExporter()
        # 创建无效的 YOLO 标签（类别 ID 超出范围）
        invalid_label = "5 0.5 0.5 0.3 0.3\n"  # 类别 ID 5 不存在
        (self.data_dir / "train" / "labels" / "test.txt").write_text(invalid_label)

        result = exporter._validate_yolo_labels(
            labels_dir=str(self.data_dir / "train" / "labels"),
            class_names=["cat", "dog"]  # 只有 2 个类别
        )
        self.assertFalse(result["valid"])
        self.assertGreater(len(result["errors"]), 0)

    def test_validate_yolo_labels_invalid_format(self):
        exporter = DatasetExporter()
        # 创建格式错误的 YOLO 标签
        invalid_label = "0 0.5 0.5\n"  # 缺少宽度和高度
        (self.data_dir / "train" / "labels" / "test.txt").write_text(invalid_label)

        result = exporter._validate_yolo_labels(
            labels_dir=str(self.data_dir / "train" / "labels"),
            class_names=["cat", "dog"]
        )
        self.assertFalse(result["valid"])

    def test_generate_data_yaml(self):
        exporter = DatasetExporter()
        yaml_path = self.output_dir / "test.yaml"
        exporter._generate_data_yaml(
            output_path=str(yaml_path),
            class_names=["cat", "dog"],
            base_dir=str(self.output_dir)
        )
        self.assertTrue(yaml_path.exists())
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data["nc"], 2)
        self.assertEqual(data["names"], ["cat", "dog"])

    def test_empty_class_names(self):
        exporter = DatasetExporter()
        result = exporter.export_yolo(
            data_dir=str(self.data_dir),
            output_dir=str(self.output_dir),
            class_names=[]  # 空类别列表
        )
        # 应该仍能导出，但 YAML 中 nc=0
        self.assertTrue(result)
        yaml_path = self.output_dir / "data.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data["nc"], 0)


if __name__ == "__main__":
    unittest.main()

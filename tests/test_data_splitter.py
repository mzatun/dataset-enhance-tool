import unittest
import tempfile
import shutil
import os
import json
import yaml
from pathlib import Path

from modules.data_splitter import DataSplitter


class TestDataSplitter(unittest.TestCase):
    """DataSplitter 单元测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.images_dir = Path(self.temp_dir) / "images"
        self.labels_dir = Path(self.temp_dir) / "labels"
        self.images_dir.mkdir()
        self.labels_dir.mkdir()

        # 创建测试图片和标签文件
        for i in range(10):
            img_name = f"img_{i:03d}.jpg"
            (self.images_dir / img_name).write_bytes(b"fake_image_data")
            lbl_name = f"img_{i:03d}.txt"
            (self.labels_dir / lbl_name).write_text("0 0.5 0.5 0.3 0.3\n")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_default(self):
        splitter = DataSplitter()
        self.assertEqual(splitter.train_ratio, 0.8)
        self.assertEqual(splitter.val_ratio, 0.1)
        self.assertEqual(splitter.test_ratio, 0.1)

    def test_init_custom(self):
        splitter = DataSplitter(train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
        self.assertEqual(splitter.train_ratio, 0.7)

    def test_split_ratios_invalid(self):
        with self.assertRaises(ValueError):
            DataSplitter(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    def test_split_basic(self):
        splitter = DataSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
        result = splitter.split(
            images_dir=str(self.images_dir),
            labels_dir=str(self.labels_dir),
            output_dir=self.temp_dir,
            copy_files=False
        )
        self.assertIn("train", result)
        self.assertIn("val", result)
        self.assertIn("test", result)
        total = result["train"] + result["val"] + result["test"]
        self.assertEqual(total, 10)

    def test_split_seed_reproducible(self):
        splitter1 = DataSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        splitter2 = DataSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        r1 = splitter1.split(str(self.images_dir), str(self.labels_dir), self.temp_dir)
        r2 = splitter2.split(str(self.images_dir), str(self.labels_dir), self.temp_dir)
        self.assertEqual(r1["train"], r2["train"])

    def test_generate_yaml(self):
        splitter = DataSplitter()
        splitter.split(str(self.images_dir), str(self.labels_dir), self.temp_dir)
        yaml_path = Path(self.temp_dir) / "data.yaml"
        self.assertTrue(yaml_path.exists())
        content = yaml_path.read_text(encoding="utf-8")
        self.assertIn("path:", content)
        self.assertIn("train:", content)


if __name__ == "__main__":
    unittest.main()

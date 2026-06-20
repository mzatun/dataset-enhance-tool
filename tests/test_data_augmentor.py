import unittest
import tempfile
import shutil
import numpy as np
import cv2
from pathlib import Path

from modules.data_augmentor import DataAugmentor


class TestDataAugmentor(unittest.TestCase):
    """DataAugmentor 单元测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.temp_dir) / "input"
        self.output_dir = Path(self.temp_dir) / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()

        # 创建测试图像 (640x640 RGB)
        self.test_img_path = self.input_dir / "test.jpg"
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        cv2.imwrite(str(self.test_img_path), img)

        # 创建对应的 YOLO 标签文件
        self.test_lbl_path = self.input_dir / "test.txt"
        self.test_lbl_path.write_text("0 0.5 0.5 0.3 0.3\n")

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_default(self):
        augmentor = DataAugmentor()
        self.assertEqual(augmentor.num_augmented, 5)
        self.assertTrue(augmentor.flip_horizontal)
        self.assertEqual(augmentor.rotation_limit, 15)

    def test_init_custom(self):
        augmentor = DataAugmentor(
            num_augmented=3,
            flip_horizontal=False,
            flip_vertical=True,
            rotation_limit=30,
            brightness_limit=0.3
        )
        self.assertEqual(augmentor.num_augmented, 3)
        self.assertFalse(augmentor.flip_horizontal)
        self.assertTrue(augmentor.flip_vertical)

    def test_build_pipeline(self):
        augmentor = DataAugmentor(
            flip_horizontal=True,
            flip_vertical=False,
            rotation_limit=15,
            brightness_limit=0.2,
            contrast_limit=0.2,
            scale_limit=0.1,
            use_blur=True,
            use_noise=True
        )
        pipeline = augmentor._build_pipeline()
        self.assertIsNotNone(pipeline)
        # 验证 pipeline 可以调用
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        result = pipeline(image=img, class_labels=[])
        self.assertEqual(result["image"].shape, img.shape)

    def test_augment_single_no_labels(self):
        augmentor = DataAugmentor(num_augmented=2)
        stats = augmentor.augment_single(
            image_path=str(self.test_img_path),
            output_dir=str(self.output_dir),
            save_labels=False
        )
        self.assertEqual(stats["input_image"], str(self.test_img_path))
        self.assertEqual(stats["output_count"], 2)
        # 验证输出文件存在
        output_files = list(self.output_dir.glob("*.jpg"))
        self.assertEqual(len(output_files), 2)

    def test_augment_single_with_labels(self):
        augmentor = DataAugmentor(num_augmented=2)
        stats = augmentor.augment_single(
            image_path=str(self.test_img_path),
            output_dir=str(self.output_dir),
            label_path=str(self.test_lbl_path),
            save_labels=True
        )
        self.assertEqual(stats["output_count"], 2)
        # 验证输出的标签文件存在
        output_labels = list(self.output_dir.glob("*.txt"))
        self.assertEqual(len(output_labels), 2)

    def test_augment_batch(self):
        # 清空 setUp 创建的文件，避免干扰
        for f in self.input_dir.glob("*"):
            f.unlink()
        # 创建多个测试图像
        for i in range(3):
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            cv2.imwrite(str(self.input_dir / f"img_{i}.jpg"), img)
            (self.input_dir / f"img_{i}.txt").write_text("0 0.5 0.5 0.3 0.3\n")

        augmentor = DataAugmentor(num_augmented=2)
        stats = augmentor.augment_batch(
            input_dir=str(self.input_dir),
            output_dir=str(self.output_dir)
        )
        self.assertEqual(stats["total_images"], 3)
        self.assertEqual(stats["total_augmented"], 6)  # 3 * 2
        self.assertEqual(stats["failed"], 0)

    def test_augment_pipeline_deterministic(self):
        """测试增强流水线的确定性（固定 seed）"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        cv2.imwrite(str(self.test_img_path), img)

        augmentor1 = DataAugmentor(num_augmented=1, seed=42)
        augmentor2 = DataAugmentor(num_augmented=1, seed=42)

        stats1 = augmentor1.augment_single(
            image_path=str(self.test_img_path),
            output_dir=str(self.output_dir / "out1"),
            save_labels=False
        )
        stats2 = augmentor2.augment_single(
            image_path=str(self.test_img_path),
            output_dir=str(self.output_dir / "out2"),
            save_labels=False
        )
        # 相同 seed 应该产生相同数量的输出
        self.assertEqual(stats1["output_count"], stats2["output_count"])

    def test_invalid_image_path(self):
        augmentor = DataAugmentor()
        stats = augmentor.augment_single(
            image_path="nonexistent.jpg",
            output_dir=str(self.output_dir)
        )
        self.assertEqual(stats["output_count"], 0)
        self.assertTrue(len(stats["errors"]) > 0)


if __name__ == "__main__":
    unittest.main()

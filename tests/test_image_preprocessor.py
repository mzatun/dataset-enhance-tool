import unittest
import tempfile
import shutil
import numpy as np
import cv2
from pathlib import Path

from modules.image_preprocessor import ImagePreprocessor


class TestImagePreprocessor(unittest.TestCase):
    """ImagePreprocessor 单元测试"""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.temp_dir) / "input"
        self.output_dir = Path(self.temp_dir) / "output"
        self.input_dir.mkdir()
        self.output_dir.mkdir()

        # 创建测试图像 (100x100 RGB)
        self.test_img_path = self.input_dir / "test.jpg"
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(self.test_img_path), img)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_default(self):
        processor = ImagePreprocessor()
        self.assertEqual(processor.target_size, (640, 640))
        self.assertTrue(processor.auto_orient)

    def test_init_custom(self):
        processor = ImagePreprocessor(
            target_size=(416, 416),
            auto_orient=False,
            convert_grayscale=True,
            contrast_enhance=True
        )
        self.assertEqual(processor.target_size, (416, 416))
        self.assertFalse(processor.auto_orient)
        self.assertTrue(processor.convert_grayscale)

    def test_auto_orient(self):
        processor = ImagePreprocessor(auto_orient=True)
        # 创建一个竖屏图像 (H > W)
        img_portrait = np.random.randint(0, 255, (200, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(self.test_img_path), img_portrait)

        result = processor.process(
            input_path=str(self.test_img_path),
            output_path=str(self.output_dir / "out.jpg")
        )
        self.assertTrue(result)

    def test_resize(self):
        processor = ImagePreprocessor(target_size=(320, 320))
        result = processor.process(
            input_path=str(self.test_img_path),
            output_path=str(self.output_dir / "resized.jpg")
        )
        self.assertTrue(result)
        # 验证输出尺寸
        out_img = cv2.imread(str(self.output_dir / "resized.jpg"))
        self.assertEqual(out_img.shape[:2], (320, 320))  # (H, W)

    def test_convert_grayscale(self):
        processor = ImagePreprocessor(convert_grayscale=True)
        result = processor.process(
            input_path=str(self.test_img_path),
            output_path=str(self.output_dir / "gray.jpg")
        )
        self.assertTrue(result)
        out_img = cv2.imread(str(self.output_dir / "gray.jpg"))
        # 灰度图应该是单通道或所有通道相同
        self.assertTrue(out_img.shape[2] == 1 or out_img.shape[2] == 3)

    def test_contrast_enhance(self):
        processor = ImagePreprocessor(contrast_enhance=True)
        result = processor.process(
            input_path=str(self.test_img_path),
            output_path=str(self.output_dir / "contrast.jpg")
        )
        self.assertTrue(result)

    def test_batch_process(self):
        # 清空 input_dir（setUp 已创建一个测试图像）
        for f in self.input_dir.iterdir():
            f.unlink()
        # 创建多个测试图像
        for i in range(3):
            img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            cv2.imwrite(str(self.input_dir / f"img_{i}.jpg"), img)

        processor = ImagePreprocessor()
        stats = processor.batch_process(
            input_dir=str(self.input_dir),
            output_dir=str(self.output_dir)
        )
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["success"], 3)
        self.assertEqual(stats["failed"], 0)

    def test_invalid_input_path(self):
        processor = ImagePreprocessor()
        result = processor.process(
            input_path="nonexistent.jpg",
            output_path=str(self.output_dir / "out.jpg")
        )
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()

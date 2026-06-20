"""单元测试：数据管理模块"""

import unittest
import tempfile
import os
import cv2
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_manager import (
    scan_image_files,
    identify_categories,
    count_category_distribution,
    get_dataset_summary,
)


class TestDataManager(unittest.TestCase):

    def setUp(self):
        """创建临时测试目录和图像文件。"""
        self.temp_dir = tempfile.mkdtemp()
        self.cat1_dir = Path(self.temp_dir) / 'cat1'
        self.cat2_dir = Path(self.temp_dir) / 'cat2'
        self.cat1_dir.mkdir()
        self.cat2_dir.mkdir()

        # 创建测试图像（1x1 像素 JPEG）
        _, img_bytes = cv2.imencode('.jpg', np.zeros((1, 1, 3), dtype=np.uint8))
        (self.cat1_dir / 'img1.jpg').write_bytes(img_bytes)
        (self.cat1_dir / 'img2.jpg').write_bytes(img_bytes)
        (self.cat2_dir / 'img3.jpg').write_bytes(img_bytes)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_scan_image_files(self):
        valid, invalid = scan_image_files(self.temp_dir)
        self.assertEqual(len(valid), 3)
        self.assertEqual(len(invalid), 0)

    def test_identify_categories(self):
        categories = identify_categories(self.temp_dir)
        self.assertIn('cat1', categories)
        self.assertIn('cat2', categories)
        self.assertEqual(len(categories['cat1']), 2)
        self.assertEqual(len(categories['cat2']), 1)

    def test_count_category_distribution(self):
        categories = identify_categories(self.temp_dir)
        dist = count_category_distribution(categories)
        self.assertEqual(dist['cat1'], 2)
        self.assertEqual(dist['cat2'], 1)

    def test_get_dataset_summary(self):
        categories = identify_categories(self.temp_dir)
        summary = get_dataset_summary(categories)
        self.assertEqual(summary['total_categories'], 2)
        self.assertEqual(summary['total_images'], 3)
        self.assertAlmostEqual(summary['avg_per_category'], 1.5)


if __name__ == '__main__':
    unittest.main()

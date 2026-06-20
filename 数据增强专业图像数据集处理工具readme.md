# 数据增强专业图像数据集处理工具

> 一站式完成数据集构建，让 YOLO 等模型的训练效果提升 3-10 倍

---

## 🖥️ 功能特性

| 步骤 | 功能 |
|------|------|
| **Step 1 智能图像管理** | 批量导入 JPG/PNG/BMP/TIFF，自动识别类别结构，实时统计分布 |
| **Step 2 科学数据分割** | 分层分割保持类别平衡，支持自定义比例，一键完成划分 |
| **Step 3 专业图像预处理** | Auto-Orient、智能 Resize、灰度转换、对比度调整 |
| **Step 4 强大数据增强引擎** | 几何变换、颜色调整、噪声模糊、CutOut，YOLO 边界框自动同步 |
| **Step 5 多格式智能导出** | 支持 YOLO / ImageNet 格式，自动生成配置文件，一键打包 |

---

## 📦 安装方法（国内镜像加速）

### 方式一：Conda 虚拟环境（推荐）

```bash
# 创建虚拟环境
conda create -n dataset_tool python=3.11 -y
conda activate dataset_tool

# 使用阿里云镜像安装依赖
pip install -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt
```

### 方式二：venv 轻量环境

```bash
# 创建虚拟环境
python -m venv dataset_tool_env

# 激活（Windows）
dataset_tool_env\Scripts\activate

# 激活（macOS / Linux）
source dataset_tool_env/bin/activate

# 使用清华镜像安装依赖
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ -r requirements.txt
```

### 常用国内镜像

| 镜像源 | 地址 |
|--------|------|
| 阿里云 | `https://mirrors.aliyun.com/pypi/simple/` |
| 清华大学 | `https://pypi.tuna.tsinghua.edu.cn/simple/` |
| 豆瓣 | `https://pypi.douban.com/simple/` |
| 中科大 | `https://pypi.mirrors.ustc.edu.cn/simple/` |

---

## 📖 使用方法

```bash
# 激活虚拟环境后
python main.py
```

**操作流程：**
1. **Step 1** — 点击「浏览」选择数据集文件夹，点击「加载图像数据」
2. **Step 2** — 拖动滑块设置分割比例，点击「执行数据集分割」
3. **Step 3** — 勾选预处理选项，点击「执行预处理」
4. **Step 4** — 勾选增强选项，设置增强倍数，点击「执行批量增强」
5. **Step 5** — 选择导出格式，设置输出路径，点击「创建数据集」

---

## 🐖 项目结构

```
dataset_enhance_tool/
├── main.py                      # 主程序入口（Tkinter 界面）
├── requirements.txt              # 依赖列表（国内镜像安装）
├── README.md                   # 本文件
├── config/
│   └── default_config.json   # 默认配置文件
├── modules/
│   ├── __init__.py
│   ├── data_manager.py        # 源图像管理模块
│   ├── data_splitter.py       # 训练/验证/测试集分割模块
│   ├── image_preprocessor.py  # 图像预处理模块
│   ├── data_augmentor.py     # 数据增强模块
│   └── dataset_exporter.py   # 多格式导出模块
├── utils/
│   ├── __init__.py
│   ├── common.py              # 通用工具函数
│   ├── preview.py             # 处理效果预览工具
│   └── file_utils.py         # 文件操作工具函数
├── tests/                      # 单元测试
└── output/                     # 默认输出目录（gitignore）
```

---

## 🔧 技术栈

| 技术 | 版本 | 用途 |
|------|------|------|
| Python | 3.9+ | 主开发语言 |
| Tkinter | 标准库 | GUI 图形界面 |
| OpenCV | 4.6.0+ | 图像读写与基础处理 |
| Albumentations | 1.3.0+ | 专业数据增强流水线 |
| NumPy | 1.23.4+ | 图像数据底层运算 |
| Pillow | 9.3.0+ | 多格式图像读写 |
| scikit-learn | 1.0+ | 分层数据集分割 |
| tqdm | 4.64.1+ | 批量处理进度条 |

---

## ⚙️ 核心算法说明

### YOLO 边界框同步增强

使用 Albumentations 的 `BboxParams` 实现增强时边界框自动变换：

```python
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
], bbox_params=A.BboxParams(
    format='yolo',          # cx, cy, w, h（归一化）
    label_fields=['class_labels']
))
```

### 分层数据分割

基于 `sklearn.model_selection.train_test_split`，通过 `stratify` 参数保持类别分布一致：

```python
train_files, temp_files, train_labels, temp_labels = train_test_split(
    file_list, label_list,
    test_size=(1 - train_ratio),
    stratify=label_list,   # 分层分割
    random_state=seed,       # 可复现
)
```

---

## 📀 常见问题

| 错误信息 | 解决方法 |
|---------|---------|
| `ModuleNotFoundError: No module named 'cv2'` | `pip install opencv-python==4.6.0.66` |
| `ModuleNotFoundError: No module named 'albumentations'` | `pip install albumentations==1.3.0` |
| 界面卡顿无响应 | 耗时操作已移至子线程，若仍卡顿请减少并行线程数 |
| 增强后标注文件为空 | 目标被裁剪掉导致，可降低裁剪比例或增大 `min_visibility` |

---

## 📄 许可证

MIT License

---

*由 WorkBuddy 协助开发，基于微信公众号推文复现重构。*

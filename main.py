"""数据集增强工具 - 主程序入口

Tkinter 分步导航界面：
  Step 1: 智能图像管理
  Step 2: 科学数据分割
  Step 3: 专业图像预处理
  Step 4: 强大数据增强
  Step 5: 多格式智能导出
"""

import os
import sys
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
from typing import Dict, List, Optional, Any
from PIL import Image as PILImage, ImageTk

# 添加项目根目录到 sys.path
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_manager import (
    scan_image_files,
    identify_categories,
    count_category_distribution,
    get_dataset_summary,
)
from modules.data_splitter import split_dataset, save_split_results
from modules.image_preprocessor import batch_preprocess
from modules.data_augmentor import build_augmentation_pipeline, batch_augment
from modules.dataset_exporter import export_yolo_format, export_imagenet_format, package_dataset
from utils.common import load_config, save_config, format_file_size
from utils.preview import resize_for_display, create_preview_window


class DatasetEnhanceApp:
    """主应用类，管理 Tkinter 界面和全局状态。"""

    STEP_NAMES = ['智能图像管理', '科学数据分割', '专业图像预处理', '强大数据增强', '多格式智能导出']
    STEP_KEYS = ['manage', 'split', 'preprocess', 'augment', 'export']

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('数据增强专业图像数据集处理工具  v1.0')
        self.root.geometry('1100x700')
        self.root.minsize(900, 600)

        # 全局状态
        self.config = load_config()
        self.current_step = 0
        self.dataset_path: Optional[str] = None
        self.categories: Dict[str, List[str]] = {}
        self.split_result: Dict = {}
        self.preprocessed_path: Optional[str] = None
        self.augmented_path: Optional[str] = None

        self._build_ui()
        self._show_step(0)

    # ─────────────────────────────────────────────────────
    # UI 构建
    # ─────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        """构建主界面布局。"""
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg='#2B579A', height=50)
        title_frame.pack(fill='x')
        title_frame.pack_propagate(False)

        tk.Label(
            title_frame, text='📊 数据增强专业图像数据集处理工具',
            bg='#2B579A', fg='white', font=('微软雅黑', 14, 'bold'),
        ).pack(side='left', padx=20, pady=10)

        # 主体区域
        body = tk.Frame(self.root)
        body.pack(fill='both', expand=True)

        # 左侧导航栏
        nav = tk.Frame(body, width=180, bg='#F0F0F0', relief='raised', bd=1)
        nav.pack(side='left', fill='y')
        nav.pack_propagate(False)

        self.step_buttons: List[tk.Button] = []
        for i, (key, name) in enumerate(zip(self.STEP_KEYS, self.STEP_NAMES)):
            btn = tk.Button(
                nav, text=f'Step {i+1}: {name}',
                anchor='w', padx=10, pady=8,
                bg='#F0F0F0', fg='#333', font=('微软雅黑', 9),
                relief='flat', cursor='hand2',
                command=lambda idx=i: self._show_step(idx),
            )
            btn.pack(fill='x', padx=5, pady=2)
            self.step_buttons.append(btn)

        # 导航说明
        tk.Label(nav, text='─' * 20, bg='#F0F0F0', fg='#CCC').pack(fill='x', padx=5, pady=(10, 0))
        tk.Label(nav, text='点击步骤跳转\n配置可随时修改', bg='#F0F0F0', fg='#888', font=('微软雅黑', 8), justify='left').pack(padx=10, pady=5)

        # 右侧内容区
        self.content = tk.Frame(body, bg='white')
        self.content.pack(side='right', fill='both', expand=True)

        # 底部状态栏
        self.status_bar = tk.Label(
            self.root, text='就绪', bd=1, relief='sunken', anchor='w',
            font=('微软雅黑', 8), bg='#F0F0F0',
        )
        self.status_bar.pack(side='bottom', fill='x')

    def _set_status(self, text: str) -> None:
        """更新状态栏。"""
        self.status_bar.config(text=text)
        self.root.update_idletasks()

    def _highlight_step(self, idx: int) -> None:
        """高亮当前步骤按钮。"""
        colors = ['#F0F0F0'] * len(self.step_buttons)
        colors[idx] = '#D6EAF8'
        fg_colors = ['#333'] * len(self.step_buttons)
        fg_colors[idx] = '#1A5FAA'
        for i, btn in enumerate(self.step_buttons):
            btn.config(bg=colors[i], fg=fg_colors[i])

    def _clear_content(self) -> None:
        """清空右侧内容区。"""
        for widget in self.content.winfo_children():
            widget.destroy()

    def _show_step(self, idx: int) -> None:
        """切换到指定步骤的界面。"""
        self.current_step = idx
        self._highlight_step(idx)
        self._clear_content()

        if idx == 0:
            self._build_step1()
        elif idx == 1:
            self._build_step2()
        elif idx == 2:
            self._build_step3()
        elif idx == 3:
            self._build_step4()
        elif idx == 4:
            self._build_step5()

    # ─────────────────────────────────────────────────────
    # Step 1: 智能图像管理
    # ─────────────────────────────────────────────────────

    def _build_step1(self) -> None:
        """构建 Step 1 界面。"""
        f = self.content
        tk.Label(f, text='Step 1: 智能图像管理', font=('微软雅黑', 14, 'bold'), bg='white', fg='#2B579A').pack(anchor='w', padx=20, pady=(20, 10))

        # 路径选择
        path_frame = tk.Frame(f, bg='white')
        path_frame.pack(fill='x', padx=20, pady=5)

        tk.Label(path_frame, text='数据集路径：', bg='white', font=('微软雅黑', 9)).pack(side='left')
        self.var_path = tk.StringVar()
        tk.Entry(path_frame, textvariable=self.var_path, width=60, font=('微软雅黑', 9)).pack(side='left', padx=(0, 10))
        tk.Button(path_frame, text='浏览...', command=self._step1_browse, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left')

        # 加载按钮
        tk.Button(f, text='📂 加载图像数据', command=self._step1_load, bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'), padx=30, pady=6, cursor='hand2').pack(padx=20, pady=10, anchor='w')

        # 统计信息展示
        self.step1_info = scrolledtext.ScrolledText(f, height=25, font=('Consolas', 9), bg='#F8F8F8', relief='solid', bd=1)
        self.step1_info.pack(fill='both', expand=True, padx=20, pady=10)

        if self.categories:
            self._step1_show_summary()

    def _step1_browse(self) -> None:
        path = filedialog.askdirectory(title='选择数据集文件夹')
        if path:
            self.var_path.set(path)

    def _step1_load(self) -> None:
        path = self.var_path.get().strip()
        if not path or not os.path.isdir(path):
            messagebox.showerror('错误', '请选择有效的数据集文件夹！')
            return

        self._set_status('正在扫描图像文件...')
        self.dataset_path = path
        self.categories = identify_categories(path)

        if not self.categories:
            messagebox.showwarning('警告', '未找到图像文件！\n请确保文件夹下包含图像，或按类别分子文件夹存放。')
            self._set_status('就绪')
            return

        self._step1_show_summary()
        self._set_status(f'已加载 {sum(len(v) for v in self.categories.values())} 张图像，共 {len(self.categories)} 个类别')

    def _step1_show_summary(self) -> None:
        self.step1_info.delete('1.0', 'end')
        summary = get_dataset_summary(self.categories)
        lines = []
        lines.append('=' * 50)
        lines.append(f'  数据集摘要')
        lines.append('=' * 50)
        lines.append(f'  总类别数：{summary["total_categories"]}')
        lines.append(f'  总图像数：{summary["total_images"]}')
        lines.append(f'  平均每类：{summary["avg_per_category"]:.1f} 张')
        lines.append(f'  最少类别：{summary["min_category"]} ({summary["min_count"]} 张)')
        lines.append(f'  最多类别：{summary["max_category"]} ({summary["max_count"]} 张)')
        lines.append('')
        lines.append('-' * 50)
        lines.append('  类别分布：')
        lines.append('-' * 50)
        for name, count in sorted(summary['distribution'].items(), key=lambda x: -x[1]):
            bar = '█' * min(count // max(1, summary['max_count'] // 20), 20)
            lines.append(f'  {name:<20s} {count:>6d} {bar}')
        lines.append('')
        lines.append('💡 提示：建议类别分布不均衡时，在 Step 4 使用数据增强平衡数据。')
        self.step1_info.insert('1.0', '\n'.join(lines))

    # ─────────────────────────────────────────────────────
    # Step 2: 科学数据分割
    # ─────────────────────────────────────────────────────

    def _build_step2(self) -> None:
        f = self.content
        tk.Label(f, text='Step 2: 科学数据分割', font=('微软雅黑', 14, 'bold'), bg='white', fg='#2B579A').pack(anchor='w', padx=20, pady=(20, 10))

        if not self.categories:
            tk.Label(f, text='⚠️ 请先在 Step 1 加载图像数据！', bg='white', fg='#E65100', font=('微软雅黑', 10)).pack(anchor='w', padx=20, pady=20)
            tk.Button(f, text='← 返回 Step 1', command=lambda: self._show_step(0), bg='#757575', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(anchor='w', padx=20, pady=5)
            return

        # 分割比例
        ratio_frame = tk.LabelFrame(f, text=' 分割比例 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        ratio_frame.pack(fill='x', padx=20, pady=10)

        self.var_train = tk.DoubleVar(value=self.config.get('default_split_ratio', {}).get('train', 0.7) * 100)
        self.var_val = tk.DoubleVar(value=self.config.get('default_split_ratio', {}).get('val', 0.2) * 100)
        self.var_test = tk.DoubleVar(value=self.config.get('default_split_ratio', {}).get('test', 0.1) * 100)

        tk.Label(ratio_frame, text='训练集 (%)：', bg='white').grid(row=0, column=0, sticky='w', padx=10, pady=5)
        tk.Scale(ratio_frame, from_=10, to=90, variable=self.var_train, orient='horizontal', length=200).grid(row=0, column=1, padx=5)
        tk.Label(ratio_frame, textvariable=self.var_train).grid(row=0, column=2)

        tk.Label(ratio_frame, text='验证集 (%)：', bg='white').grid(row=1, column=0, sticky='w', padx=10, pady=5)
        tk.Scale(ratio_frame, from_=5, to=50, variable=self.var_val, orient='horizontal', length=200).grid(row=1, column=1, padx=5)
        tk.Label(ratio_frame, textvariable=self.var_val).grid(row=1, column=2)

        tk.Label(ratio_frame, text='测试集 (%)：', bg='white').grid(row=2, column=0, sticky='w', padx=10, pady=5)
        tk.Scale(ratio_frame, from_=5, to=50, variable=self.var_test, orient='horizontal', length=200).grid(row=2, column=1, padx=5)
        tk.Label(ratio_frame, textvariable=self.var_test).grid(row=2, column=2)

        # 选项
        opt_frame = tk.LabelFrame(f, text=' 分割选项 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        opt_frame.pack(fill='x', padx=20, pady=10)

        self.var_stratify = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_frame, text='分层分割（保持类别分布平衡，推荐）', variable=self.var_stratify, bg='white').pack(anchor='w', padx=10, pady=5)

        tk.Label(opt_frame, text='随机种子（用于复现）：', bg='white').pack(anchor='w', padx=10, pady=(5, 0))
        self.var_seed = tk.StringVar(value=str(self.config.get('random_seed', 42)))
        tk.Entry(opt_frame, textvariable=self.var_seed, width=15).pack(anchor='w', padx=10, pady=(0, 5))

        # 输出路径
        out_frame = tk.LabelFrame(f, text=' 输出目录 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        out_frame.pack(fill='x', padx=20, pady=10)

        self.var_split_output = tk.StringVar(value=os.path.join(self.dataset_path or '', 'split_output') if self.dataset_path else '')
        tk.Entry(out_frame, textvariable=self.var_split_output, width=60).pack(side='left', padx=10, pady=5)
        tk.Button(out_frame, text='浏览...', command=self._step2_browse_output, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left', padx=5, pady=5)

        # 执行按钮
        tk.Button(f, text='✂️ 执行数据集分割', command=self._step2_run, bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'), padx=30, pady=6, cursor='hand2').pack(padx=20, pady=15, anchor='w')

        # 结果展示
        self.step2_info = scrolledtext.ScrolledText(f, height=10, font=('Consolas', 9), bg='#F8F8F8', relief='solid', bd=1)
        self.step2_info.pack(fill='both', expand=True, padx=20, pady=10)

    def _step2_browse_output(self) -> None:
        path = filedialog.askdirectory(title='选择输出目录')
        if path:
            self.var_split_output.set(path)

    def _step2_run(self) -> None:
        try:
            train_r = self.var_train.get() / 100.0
            val_r = self.var_val.get() / 100.0
            test_r = self.var_test.get() / 100.0
        except Exception:
            messagebox.showerror('错误', '比例必须是数字！')
            return

        total = train_r + val_r + test_r
        if abs(total - 1.0) > 0.02:
            messagebox.showerror('错误', f'分割比例之和必须为 100%（当前 {total*100:.1f}%）！')
            return

        output_dir = self.var_split_output.get().strip()
        if not output_dir:
            messagebox.showerror('错误', '请选择输出目录！')
            return

        try:
            seed = int(self.var_seed.get())
        except ValueError:
            seed = 42

        self._set_status('正在执行数据集分割...')

        try:
            train_set, val_set, test_set = split_dataset(
                self.categories,
                train_ratio=train_r,
                val_ratio=val_r,
                test_ratio=test_r,
                stratify=self.var_stratify.get(),
                random_seed=seed,
            )

            report = save_split_results(train_set, val_set, test_set, output_dir)

            self.split_result = {
                'train': train_set, 'val': val_set, 'test': test_set,
                'output_dir': output_dir, 'report': report,
            }

            self.step2_info.delete('1.0', 'end')
            lines = ['数据集分割完成！\n', '─' * 50]
            for split in ['train', 'val', 'test']:
                lines.append(f'  {split.upper():>6s}集：{report[split].get("__total__", 0)} 张')
                for cls, cnt in report[split].items():
                    if cls != '__total__':
                        lines.append(f'    {cls}: {cnt} 张')
            lines.append('─' * 50)
            lines.append(f'\n  输出目录：{output_dir}')
            self.step2_info.insert('1.0', '\n'.join(lines))
            self._set_status(f'分割完成：训练集 {report["train"].get("__total__", 0)} 张')

        except Exception as e:
            messagebox.showerror('分割失败', str(e))
            self._set_status('分割失败')

    # ─────────────────────────────────────────────────────
    # Step 3: 专业图像预处理
    # ─────────────────────────────────────────────────────

    def _build_step3(self) -> None:
        f = self.content
        tk.Label(f, text='Step 3: 专业图像预处理', font=('微软雅黑', 14, 'bold'), bg='white', fg='#2B579A').pack(anchor='w', padx=20, pady=(20, 10))

        if not self.split_result and not self.categories:
            tk.Label(f, text='⚠️ 请先在 Step 1 或 Step 2 准备数据！', bg='white', fg='#E65100', font=('微软雅黑', 10)).pack(anchor='w', padx=20, pady=20)
            return

        # 输入路径
        in_frame = tk.Frame(f, bg='white')
        in_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(in_frame, text='输入路径（留空使用分割结果）：', bg='white').pack(side='left')
        self.var_preprocess_input = tk.StringVar(value=self.split_result.get('output_dir', self.dataset_path or ''))
        tk.Entry(in_frame, textvariable=self.var_preprocess_input, width=50).pack(side='left', padx=5)
        tk.Button(in_frame, text='浏览', command=self._step3_browse_input, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left')

        # 输出路径
        out_frame = tk.Frame(f, bg='white')
        out_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(out_frame, text='输出路径：', bg='white').pack(side='left')
        self.var_preprocess_output = tk.StringVar(value=os.path.join(self.split_result.get('output_dir', self.dataset_path or ''), 'preprocessed') if (self.split_result or self.dataset_path) else '')
        tk.Entry(out_frame, textvariable=self.var_preprocess_output, width=50).pack(side='left', padx=5)
        tk.Button(out_frame, text='浏览', command=self._step3_browse_output, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left')

        # 预处理选项
        opt_frame = tk.LabelFrame(f, text=' 预处理选项 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        opt_frame.pack(fill='x', padx=20, pady=10)

        self.var_auto_orient = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_frame, text='Auto-Orient（自动根据 EXIF 调整方向）', variable=self.var_auto_orient, bg='white').pack(anchor='w', padx=10, pady=2)

        self.var_resize = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_frame, text='智能 Resize（统一尺寸）', variable=self.var_resize, bg='white').pack(anchor='w', padx=10, pady=2)
        size_frame = tk.Frame(opt_frame, bg='white')
        size_frame.pack(anchor='w', padx=30)
        tk.Label(size_frame, text='目标尺寸：').pack(side='left')
        self.var_resize_w = tk.StringVar(value='640')
        self.var_resize_h = tk.StringVar(value='640')
        tk.Entry(size_frame, textvariable=self.var_resize_w, width=6).pack(side='left')
        tk.Label(size_frame, text=' × ').pack(side='left')
        tk.Entry(size_frame, textvariable=self.var_resize_h, width=6).pack(side='left')

        self.var_keep_ratio = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame, text='保持宽高比（Letterbox 填充）', variable=self.var_keep_ratio, bg='white').pack(anchor='w', padx=10, pady=2)

        self.var_grayscale = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame, text='灰度转换（转为黑白图像）', variable=self.var_grayscale, bg='white').pack(anchor='w', padx=10, pady=2)

        self.var_contrast = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame, text='对比度调整', variable=self.var_contrast, bg='white').pack(anchor='w', padx=10, pady=2)

        # 执行按钮
        tk.Button(f, text='🎨 执行预处理', command=self._step3_run, bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'), padx=30, pady=6, cursor='hand2').pack(padx=20, pady=15, anchor='w')

        # 结果
        self.step3_info = scrolledtext.ScrolledText(f, height=12, font=('Consolas', 9), bg='#F8F8F8', relief='solid', bd=1)
        self.step3_info.pack(fill='both', expand=True, padx=20, pady=10)

    def _step3_browse_input(self) -> None:
        path = filedialog.askdirectory(title='选择输入文件夹')
        if path:
            self.var_preprocess_input.set(path)

    def _step3_browse_output(self) -> None:
        path = filedialog.askdirectory(title='选择输出文件夹')
        if path:
            self.var_preprocess_output.set(path)

    def _step3_run(self) -> None:
        input_dir = self.var_preprocess_input.get().strip()
        output_dir = self.var_preprocess_output.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror('错误', '请输入有效的输入路径！')
            return
        if not output_dir:
            messagebox.showerror('错误', '请选择输出路径！')
            return

        options = {
            'auto_orient': self.var_auto_orient.get(),
            'resize': self.var_resize.get(),
            'resize_size': (int(self.var_resize_w.get() or 640), int(self.var_resize_h.get() or 640)),
            'keep_aspect_ratio': self.var_keep_ratio.get(),
            'grayscale': self.var_grayscale.get(),
            'contrast': self.var_contrast.get(),
        }

        self._set_status('正在执行图像预处理...')

        def progress(current, total, msg):
            self._set_status(f'预处理中：{current}/{total} - {msg}')

        try:
            report = batch_preprocess(input_dir, output_dir, options, progress_callback=progress)
            self.preprocessed_path = output_dir

            self.step3_info.delete('1.0', 'end')
            lines = ['预处理完成！\n', '─' * 50]
            lines.append(f'  成功处理：{report["success"]} 张')
            lines.append(f'  处理失败：{report["failed"]} 张')
            lines.append(f'  跳过：{report["skipped"]} 张')
            lines.append(f'\n  输出目录：{output_dir}')
            lines.append('─' * 50)
            self.step3_info.insert('1.0', '\n'.join(lines))
            self._set_status(f'预处理完成：{report["success"]} 张成功')

        except Exception as e:
            messagebox.showerror('预处理失败', str(e))
            self._set_status('预处理失败')

    # ─────────────────────────────────────────────────────
    # Step 4: 强大数据增强
    # ─────────────────────────────────────────────────────

    def _build_step4(self) -> None:
        f = self.content
        tk.Label(f, text='Step 4: 强大数据增强', font=('微软雅黑', 14, 'bold'), bg='white', fg='#2B579A').pack(anchor='w', padx=20, pady=(20, 10))

        input_path = self.preprocessed_path or self.split_result.get('output_dir', self.dataset_path or '')
        if not input_path or not os.path.isdir(input_path):
            tk.Label(f, text='⚠️ 请先在 Step 3 完成预处理，或直接指定输入路径！', bg='white', fg='#E65100', font=('微软雅黑', 10)).pack(anchor='w', padx=20, pady=20)
            return

        # 输入/输出路径
        path_frame = tk.Frame(f, bg='white')
        path_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(path_frame, text='输入路径：', bg='white').grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.var_aug_input = tk.StringVar(value=input_path)
        tk.Entry(path_frame, textvariable=self.var_aug_input, width=50).grid(row=0, column=1, padx=5, pady=2)
        tk.Button(path_frame, text='浏览', command=self._step4_browse_input, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').grid(row=0, column=2, padx=5, pady=2)

        tk.Label(path_frame, text='输出路径：', bg='white').grid(row=1, column=0, sticky='w', padx=5, pady=2)
        self.var_aug_output = tk.StringVar(value=os.path.join(input_path, 'augmented'))
        tk.Entry(path_frame, textvariable=self.var_aug_output, width=50).grid(row=1, column=1, padx=5, pady=2)
        tk.Button(path_frame, text='浏览', command=self._step4_browse_output, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').grid(row=1, column=2, padx=5, pady=2)

        # 增强倍数
        mult_frame = tk.Frame(f, bg='white')
        mult_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(mult_frame, text='增强倍数（每张原图生成 N 张）：', bg='white').pack(side='left')
        self.var_multiplier = tk.StringVar(value='3')
        tk.Spinbox(mult_frame, from_=1, to=20, textvariable=self.var_multiplier, width=5).pack(side='left', padx=5)
        tk.Label(mult_frame, text='（建议 3-5 倍，数据量提升 3-5 倍）', bg='white', fg='#888', font=('微软雅黑', 8)).pack(side='left', padx=5)

        # 增强选项
        aug_frame = tk.LabelFrame(f, text=' 增强选项 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        aug_frame.pack(fill='x', padx=20, pady=10)

        col_opts = ['几何变换', '颜色调整', '噪声与模糊', '高级增强']
        self.var_aug_geom = tk.BooleanVar(value=True)
        self.var_aug_color = tk.BooleanVar(value=True)
        self.var_aug_noise = tk.BooleanVar(value=True)
        self.var_aug_advanced = tk.BooleanVar(value=False)
        for i, (txt, var) in enumerate(zip(col_opts, [self.var_aug_geom, self.var_aug_color, self.var_aug_noise, self.var_aug_advanced])):
            tk.Checkbutton(aug_frame, text=txt, variable=var, bg='white').grid(row=0, column=i, sticky='w', padx=15, pady=5)

        # 执行按钮
        tk.Button(f, text='🚀 执行批量增强', command=self._step4_run, bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'), padx=30, pady=6, cursor='hand2').pack(padx=20, pady=15, anchor='w')

        # 结果
        self.step4_info = scrolledtext.ScrolledText(f, height=12, font=('Consolas', 9), bg='#F8F8F8', relief='solid', bd=1)
        self.step4_info.pack(fill='both', expand=True, padx=20, pady=10)

    def _step4_browse_input(self) -> None:
        path = filedialog.askdirectory(title='选择输入文件夹')
        if path:
            self.var_aug_input.set(path)

    def _step4_browse_output(self) -> None:
        path = filedialog.askdirectory(title='选择输出文件夹')
        if path:
            self.var_aug_output.set(path)

    def _step4_run(self) -> None:
        input_dir = self.var_aug_input.get().strip()
        output_dir = self.var_aug_output.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror('错误', '请输入有效的输入路径！')
            return

        try:
            multiplier = int(self.var_multiplier.get())
        except ValueError:
            multiplier = 3

        # 构建增强配置
        config = self.config.get('augmentation', {})
        if not self.var_aug_geom.get():
            config['horizontal_flip_p'] = 0.0
            config['rotate_p'] = 0.0
        if not self.var_aug_color.get():
            config['brightness_contrast_p'] = 0.0
        if not self.var_aug_noise.get():
            config['gaussian_noise_p'] = 0.0
            config['blur_p'] = 0.0
        if not self.var_aug_advanced.get():
            config['cutout_p'] = 0.0

        self._set_status(f'正在执行数据增强（{multiplier} 倍）...')

        def progress(current, total, msg):
            self._set_status(f'增强中：{current}/{total} - {msg}')

        try:
            report = batch_augment(
                input_dir, output_dir, config,
                multiplier=multiplier,
                num_workers=4,
                progress_callback=progress,
            )
            self.augmented_path = output_dir

            self.step4_info.delete('1.0', 'end')
            lines = ['数据增强完成！\n', '─' * 50]
            lines.append(f'  原始图像：{report["total_images"]} 张')
            lines.append(f'  增强后图像：{report["total_augmented"]} 张（{multiplier} 倍）')
            lines.append(f'  失败：{report["total_failed"]} 张')
            lines.append(f'\n  输出目录：{output_dir}')
            lines.append('─' * 50)
            lines.append('\n💡 提示：增强后的标注文件（.txt）已自动同步更新。')
            self.step4_info.insert('1.0', '\n'.join(lines))
            self._set_status(f'增强完成：{report["total_augmented"]} 张图像')

        except Exception as e:
            messagebox.showerror('增强失败', str(e))
            self._set_status('增强失败')

    # ─────────────────────────────────────────────────────
    # Step 5: 多格式智能导出
    # ─────────────────────────────────────────────────────

    def _build_step5(self) -> None:
        f = self.content
        tk.Label(f, text='Step 5: 多格式智能导出', font=('微软雅黑', 14, 'bold'), bg='white', fg='#2B579A').pack(anchor='w', padx=20, pady=(20, 10))

        input_path = self.augmented_path or self.preprocessed_path or self.split_result.get('output_dir', self.dataset_path or '')
        if not input_path or not os.path.isdir(input_path):
            tk.Label(f, text='⚠️ 请先完成 Step 4 数据增强，或直接指定输入路径！', bg='white', fg='#E65100', font=('微软雅黑', 10)).pack(anchor='w', padx=20, pady=20)
            return

        # 输入路径
        in_frame = tk.Frame(f, bg='white')
        in_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(in_frame, text='输入路径（增强后数据）：', bg='white').pack(side='left')
        self.var_export_input = tk.StringVar(value=input_path)
        tk.Entry(in_frame, textvariable=self.var_export_input, width=50).pack(side='left', padx=5)
        tk.Button(in_frame, text='浏览', command=self._step5_browse_input, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left')

        # 导出格式
        fmt_frame = tk.LabelFrame(f, text=' 导出格式 ', bg='white', font=('微软雅黑', 9, 'bold'), fg='#2B579A')
        fmt_frame.pack(fill='x', padx=20, pady=10)

        self.var_export_yolo = tk.BooleanVar(value=True)
        self.var_export_imagenet = tk.BooleanVar(value=False)
        tk.Checkbutton(fmt_frame, text='YOLO 格式（目标检测专用）', variable=self.var_export_yolo, bg='white', font=('微软雅黑', 9)).pack(anchor='w', padx=10, pady=3)
        tk.Checkbutton(fmt_frame, text='ImageNet 格式（图像分类专用）', variable=self.var_export_imagenet, bg='white', font=('微软雅黑', 9)).pack(anchor='w', padx=10, pady=3)

        # 输出路径
        out_frame = tk.Frame(f, bg='white')
        out_frame.pack(fill='x', padx=20, pady=5)
        tk.Label(out_frame, text='输出路径：', bg='white').pack(side='left')
        default_out = os.path.join(os.path.dirname(input_path), 'dataset_export')
        self.var_export_output = tk.StringVar(value=default_out)
        tk.Entry(out_frame, textvariable=self.var_export_output, width=50).pack(side='left', padx=5)
        tk.Button(out_frame, text='浏览', command=self._step5_browse_output, bg='#2B579A', fg='white', font=('微软雅黑', 9), cursor='hand2').pack(side='left')

        # 打包选项
        self.var_package_zip = tk.BooleanVar(value=True)
        tk.Checkbutton(f, text='📦 导出完成后自动打包为 ZIP 文件', variable=self.var_package_zip, bg='white', font=('微软雅黑', 9)).pack(anchor='w', padx=20, pady=5)

        # 执行按钮
        tk.Button(f, text='📤 创建数据集', command=self._step5_run, bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'), padx=30, pady=6, cursor='hand2').pack(padx=20, pady=15, anchor='w')

        # 结果
        self.step5_info = scrolledtext.ScrolledText(f, height=12, font=('Consolas', 9), bg='#F8F8F8', relief='solid', bd=1)
        self.step5_info.pack(fill='both', expand=True, padx=20, pady=10)

    def _step5_browse_input(self) -> None:
        path = filedialog.askdirectory(title='选择输入文件夹')
        if path:
            self.var_export_input.set(path)

    def _step5_browse_output(self) -> None:
        path = filedialog.askdirectory(title='选择输出文件夹')
        if path:
            self.var_export_output.set(path)

    def _step5_run(self) -> None:
        input_dir = self.var_export_input.get().strip()
        output_dir = self.var_export_output.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror('错误', '请输入有效的输入路径！')
            return
        if not output_dir:
            messagebox.showerror('错误', '请选择输出路径！')
            return

        if not self.var_export_yolo.get() and not self.var_export_imagenet.get():
            messagebox.showerror('错误', '请至少选择一种导出格式！')
            return

        # 收集类别名称
        class_names = list(self.categories.keys()) if self.categories else ['default']

        self._set_status('正在导出数据集...')

        try:
            results = []

            if self.var_export_yolo.get():
                yolo_dir = os.path.join(output_dir, 'dataset_yolo')
                report = export_yolo_format(
                    {'train': self._get_current_dataset(input_dir)},
                    yolo_dir, class_names,
                )
                results.append(f'YOLO 格式：{yolo_dir}')

            if self.var_export_imagenet.get():
                imagenet_dir = os.path.join(output_dir, 'dataset_imagenet')
                report = export_imagenet_format(
                    {'train': self._get_current_dataset(input_dir)},
                    imagenet_dir, class_names,
                )
                results.append(f'ImageNet 格式：{imagenet_dir}')

            # 打包
            zip_path = None
            if self.var_package_zip.get():
                zip_path = package_dataset(output_dir)
                results.append(f'ZIP 压缩包：{zip_path}')

            self.step5_info.delete('1.0', 'end')
            lines = ['数据集导出完成！\n', '─' * 50]
            lines.extend([f'  {r}' for r in results])
            lines.append('─' * 50)
            lines.append('\n✅ 数据集可直接用于模型训练！')
            self.step5_info.insert('1.0', '\n'.join(lines))
            self._set_status('导出完成')

        except Exception as e:
            messagebox.showerror('导出失败', str(e))
            self._set_status('导出失败')

    def _get_current_dataset(self, input_dir: str) -> Dict[str, Dict[str, List[str]]]:
        """从输入目录构建数据集字典（用于导出）。"""
        from pathlib import Path
        input_path = Path(input_dir)
        dataset = {'train': {}}

        if (input_path / 'images' / 'train').exists():
            # 已经是 YOLO 格式
            yolo_images = input_path / 'images' / 'train'
            if yolo_images.exists():
                for ext in ['*.jpg', '*.png', '*.jpeg']:
                    for f in yolo_images.glob(ext):
                        cls = f.parent.name if f.parent.name in self.categories else 'default'
                        if cls not in dataset['train']:
                            dataset['train'][cls] = []
                        dataset['train'][cls].append(str(f))
        else:
            # 扁平或类别子文件夹结构
            for ext in ['*.jpg', '*.png', '*.jpeg', '*.bmp']:
                for f in input_path.rglob(ext):
                    rel = f.relative_to(input_path)
                    parts = rel.parts
                    cls = parts[0] if len(parts) > 1 else 'default'
                    if cls not in dataset['train']:
                        dataset['train'][cls] = []
                    dataset['train'][cls].append(str(f))

        return dataset


# ─────────────────────────────────────────────────────
# 程序入口
# ─────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app = DatasetEnhanceApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()

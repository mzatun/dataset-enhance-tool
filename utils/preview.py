"""图像预览工具模块

在 Tkinter Canvas 上显示原图与处理后图像的对比预览。
"""

import tkinter as tk
from PIL import Image as PILImage, ImageTk
from typing import Optional, Tuple
import cv2
import numpy as np


def resize_for_display(
    image: np.ndarray,
    max_size: int = 400,
) -> PILImage.Image:
    """将 OpenCV 图像缩放至适合界面显示的尺寸。

    Args:
        image: OpenCV 格式图像（BGR）。
        max_size: 最大边长（宽或高），默认 400。

    Returns:
        PIL Image 对象（RGB）。
    """
    h, w = image.shape[:2]
    scale = min(max_size / w, max_size / h, 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return PILImage.fromarray(rgb)


def display_image_on_canvas(
    canvas: tk.Canvas,
    image: np.ndarray,
    max_size: int = 400,
) -> None:
    """在 Tkinter Canvas 上显示图像。

    Args:
        canvas: Tkinter Canvas 控件。
        image: OpenCV 格式图像（BGR）。
        max_size: 最大显示尺寸。
    """
    pil_img = resize_for_display(image, max_size)
    tk_img = ImageTk.PhotoImage(pil_img)

    canvas.delete('all')
    canvas.image = tk_img  # 保持引用，防止 GC
    canvas.create_image(
        canvas.winfo_width() // 2,
        canvas.winfo_height() // 2,
        image=tk_img,
        anchor='center',
    )


def preview_image_comparison(
    original_path: str,
    processed_path: str,
    max_size: int = 400,
) -> Tuple[PILImage.Image, PILImage.Image]:
    """读取原图和处理后图像，返回用于预览的 PIL Image。

    Args:
        original_path: 原图路径。
        processed_path: 处理后图像路径。
        max_size: 最大显示尺寸。

    Returns:
        (original_pil, processed_pil) 元组。
    """
    orig = cv2.imread(original_path)
    proc = cv2.imread(processed_path)

    orig_pil = resize_for_display(orig, max_size) if orig is not None else None
    proc_pil = resize_for_display(proc, max_size) if proc is not None else None

    return orig_pil, proc_pil


def create_preview_window(
    parent: tk.Widget,
    original_path: str,
    processed_path: Optional[str] = None,
    title: str = "预览",
) -> tk.Toplevel:
    """创建图像预览弹窗，支持原图/处理后对比。

    Args:
        parent: 父窗口控件。
        original_path: 原图路径。
        processed_path: 处理后图像路径，None 时不显示对比。
        title: 窗口标题。

    Returns:
        Toplevel 窗口对象。
    """
    win = tk.Toplevel(parent)
    win.title(title)
    win.geometry("900x500")

    frame_orig = tk.Frame(win)
    frame_orig.pack(side='left', fill='both', expand=True, padx=10, pady=10)

    tk.Label(frame_orig, text="原图", font=('Arial', 10, 'bold')).pack()

    canvas_orig = tk.Canvas(frame_orig, bg='gray90')
    canvas_orig.pack(fill='both', expand=True)

    orig = cv2.imread(original_path)
    if orig is not None:
        display_image_on_canvas(canvas_orig, orig)

    if processed_path:
        frame_proc = tk.Frame(win)
        frame_proc.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        tk.Label(frame_proc, text="处理后", font=('Arial', 10, 'bold')).pack()

        canvas_proc = tk.Canvas(frame_proc, bg='gray90')
        canvas_proc.pack(fill='both', expand=True)

        proc = cv2.imread(processed_path)
        if proc is not None:
            display_image_on_canvas(canvas_proc, proc)

    return win

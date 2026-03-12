# -*- coding: utf-8 -*-
import os

import tkinter as tk
from tkinter import simpledialog, messagebox, scrolledtext, ttk
from PIL import ImageGrab, Image, ImageEnhance
import numpy as np
import time
import threading
from typing import Tuple, Optional
import requests
import json
import logging

class ScreenTranslator:
    def __init__(self):
        self.reader = None
        self.api_key = None
        
        self.selection_start = None
        self.selection_end = None
        self.selection_window = None
        self.canvas = None
        
        self.monitoring = False
        self.monitor_thread = None
        self.current_region = None
        
        self.floating_window = None
        self.floating_label = None
        self.last_translated_text = ""
        
        self.translation_history = []
        
        self.config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
        self.config = self.load_config()
        
        self.root = None
        
        self._setup_logging()
        print("屏幕翻译程序 v3.2 - EasyOCR+AI校正版")

    def _setup_logging(self):
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f'translator_{time.strftime("%Y%m%d")}.log')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_config(self) -> dict:
        default_config = {
            'api_key': '',
            'target_lang': 'zh-CN',
            'last_region': None,
            'floating_opacity': 0.95,
            'font_size': 14,
            'show_original': False,
            'monitor_interval': 3,
            'ocr_correct': True,
        }
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    return {**default_config, **json.load(f)}
            except:
                pass
        return default_config

    def save_config(self):
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)

    def load_api_key(self):
        self.api_key = self.config.get('api_key', '')
        if not self.api_key:
            key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'api_key.json')
            if os.path.exists(key_file):
                try:
                    with open(key_file, 'r', encoding='utf-8') as f:
                        self.api_key = json.load(f).get('api_key', '')
                        self.config['api_key'] = self.api_key
                        self.save_config()
                except:
                    pass

    def init_ocr(self):
        if self.reader is not None:
            return True
        
        try:
            import easyocr
            self.reader = easyocr.Reader(['ja', 'en'], gpu=False)
            self.logger.info("[OK] EasyOCR引擎已就绪")
            return True
        except Exception as e:
            self.logger.error(f"[X] EasyOCR加载失败: {e}")
            return False

    def preprocess_image(self, image: Image.Image) -> Image.Image:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(self.config.get('contrast', 1.5))
        
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(self.config.get('sharpness', 2.0))
        
        return image

    def correct_ocr_errors(self, text: str) -> str:
        if not text or len(text) < 3:
            return text
        
        if not self.config.get('ocr_correct', True):
            return text
        
        if not self.api_key:
            return text
        
        url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        prompt = f"""以下文本是通过OCR从游戏截图识别出的日文文本，可能存在识别错误。

请帮我识别并校正可能存在的OCR识别错误：
- 相似的汉字误识别（如：壁→蟹、僕→儀等の）
- 假名混淆（如：は→ば、る→ろ等）
- 文字缺失或多余

原文（OCR识别）：
{text}

请只返回校正后的日文文本，不要添加任何解释。如果原文本看起来正确，也直接返回原文。

校正后的日文文本："""
        
        try:
            data = {
                "model": "glm-4-flash",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 2000
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=15)
            response.raise_for_status()
            result = response.json()
            
            if 'choices' in result and len(result['choices']) > 0:
                corrected = result['choices'][0]['message']['content'].strip()
                if corrected and len(corrected) > 0:
                    self.logger.info(f"OCR校正完成")
                    return corrected
        except Exception as e:
            self.logger.warning(f"OCR校正失败: {e}")
        
        return text

    def extract_text(self, image: Image.Image) -> str:
        processed_image = self.preprocess_image(image)
        
        if not self.init_ocr():
            return ""
        
        try:
            image_np = np.array(processed_image)
            
            results = self.reader.readtext(
                image_np, 
                paragraph=True, 
                width_ths=0.7,
                link_threshold=0.4
            )
            
            text_lines = []
            for result in results:
                try:
                    if len(result) >= 2:
                        text = result[1] if len(result) > 1 else result[0]
                        confidence = result[2] if len(result) > 2 else 1.0
                        if confidence > 0.3:
                            text_lines.append(text)
                except:
                    continue
            
            text = '\n'.join(text_lines)
            
            if text:
                corrected = self.correct_ocr_errors(text)
                return corrected
            
            return text
        except Exception as e:
            self.logger.error(f"OCR识别错误: {e}")
            return ""

    def translate_text(self, text: str, target_lang: str = 'zh-CN') -> str:
        if not text.strip():
            return ""
        
        if not self.api_key:
            return "[错误] 请先配置API密钥"
        
        url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        prompt = f"""请将以下日文文本翻译成流畅的中文。只输出中文译文，不要添加任何解释。

原文：
{text}

译文："""
        
        try:
            data = {
                "model": "glm-4-flash",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 2000
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=15)
            response.raise_for_status()
            result = response.json()
            
            if 'choices' in result and len(result['choices']) > 0:
                return result['choices'][0]['message']['content'].strip()
            return "[错误] 翻译失败"
        except requests.exceptions.Timeout:
            return "[错误] 翻译超时"
        except Exception as e:
            return f"[错误] 翻译失败：{str(e)}"

    def capture_screen_region(self, region: Tuple[int, int, int, int]) -> Image.Image:
        left, top, right, bottom = region
        return ImageGrab.grab(bbox=(left, top, right, bottom))

    def add_to_history(self, original: str, translated: str):
        entry = {
            'original': original,
            'translated': translated,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        self.translation_history.append(entry)
        
        if len(self.translation_history) > 50:
            self.translation_history.pop(0)

    def select_region(self) -> Optional[Tuple[int, int, int, int]]:
        self.selection_start = None
        self.selection_end = None
        
        root = tk.Tk()
        root.attributes('-fullscreen', True)
        root.attributes('-alpha', 0.4)
        root.configure(bg='black')
        root.title("选择翻译区域 - 拖拽选择，ESC取消")
        
        self.canvas = tk.Canvas(root, cursor="crosshair", bg='black')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        screen_w = root.winfo_screenwidth()
        self.canvas.create_text(
            screen_w // 2, 50,
            text="拖拽选择要翻译的区域 | 按 ESC 取消",
            fill="white", font=("Microsoft YaHei", 18)
        )
        
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        
        root.bind('<Escape>', lambda e: root.destroy())
        
        self.selection_window = root
        root.mainloop()
        
        if self.selection_start and self.selection_end:
            left = min(self.selection_start[0], self.selection_end[0])
            top = min(self.selection_start[1], self.selection_end[1])
            right = max(self.selection_start[0], self.selection_end[0])
            bottom = max(self.selection_start[1], self.selection_end[1])
            
            if right - left < 10 or bottom - top < 10:
                return None
            
            self.config['last_region'] = (left, top, right, bottom)
            self.save_config()
            return (left, top, right, bottom)
        
        return None

    def on_mouse_down(self, event):
        self.selection_start = (event.x, event.y)
        self.canvas.delete("selection")

    def on_mouse_drag(self, event):
        if self.selection_start:
            self.canvas.delete("selection")
            self.canvas.create_rectangle(
                self.selection_start[0], self.selection_start[1],
                event.x, event.y,
                outline="#00FF00", width=3, tags="selection"
            )

    def on_mouse_up(self, event):
        self.selection_end = (event.x, event.y)
        self.selection_window.destroy()

    def create_floating_window(self):
        if self.floating_window:
            self.floating_window.destroy()
        
        self.floating_window = tk.Toplevel(self.root)
        self.floating_window.attributes('-topmost', True)
        self.floating_window.attributes('-alpha', self.config.get('floating_opacity', 0.95))
        self.floating_window.overrideredirect(True)
        self.floating_window.configure(bg='#1e1e1e')
        
        screen_width = self.floating_window.winfo_screenwidth()
        self.floating_window.geometry(f'420x140+{screen_width-440}+100')
        
        title_bar = tk.Frame(self.floating_window, bg='#2d2d2d', height=28)
        title_bar.pack(fill=tk.X)
        title_bar.pack_propagate(False)
        
        tk.Label(title_bar, text='翻译结果', bg='#2d2d2d', fg='#ffffff',
                font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=12, pady=4)
        
        def hide_it():
            self.floating_window.withdraw()
        
        close_btn = tk.Button(title_bar, text='✕', bg='#2d2d2d', fg='#888888',
                             relief=tk.FLAT, font=('Arial', 10), width=3, command=hide_it,
                             activebackground='#3d3d3d', activeforeground='#ffffff')
        close_btn.pack(side=tk.RIGHT, padx=8, pady=2)
        
        self.floating_label = tk.Label(
            self.floating_window,
            text='按 F9 开始翻译',
            bg='#1e1e1e',
            fg='#4ade80',
            font=('Microsoft YaHei', self.config.get('font_size', 14)),
            wraplength=400,
            justify=tk.LEFT,
            anchor='nw',
            padx=12,
            pady=8
        )
        self.floating_label.pack(fill=tk.BOTH, expand=True)
        
        self.floating_window.bind('<Button-1>', self.start_drag)
        self.floating_window.bind('<B1-Motion>', self.do_drag)
        self.drag_data = {'x': 0, 'y': 0}

    def start_drag(self, event):
        self.drag_data['x'] = event.x
        self.drag_data['y'] = event.y

    def do_drag(self, event):
        deltax = event.x - self.drag_data['x']
        deltay = event.y - self.drag_data['y']
        x = self.floating_window.winfo_x() + deltax
        y = self.floating_window.winfo_y() + deltay
        self.floating_window.geometry(f'+{x}+{y}')

    def update_floating_text(self, text: str):
        if not self.floating_window:
            self.create_floating_window()
        
        self.last_translated_text = text
        self.floating_label.configure(text=text, fg='#ffffff',
                                     font=('Microsoft YaHei', self.config.get('font_size', 14), 'bold'))
        self.floating_window.deiconify()

    def do_translate(self, region: Tuple[int, int, int, int]):
        if not self.api_key:
            self.show_api_config()
            return
        
        target_lang = self.config.get('target_lang', 'zh-CN')
        self.update_floating_text("正在识别...")
        
        image = self.capture_screen_region(region)
        extracted_text = self.extract_text(image)
        
        if not extracted_text.strip():
            self.update_floating_text("[未识别到文字]")
            return
        
        self.update_floating_text("正在翻译...")
        translated = self.translate_text(extracted_text, target_lang)
        
        self.update_floating_text(translated)
        self.add_to_history(extracted_text, translated)
        
        print(f"识别: {extracted_text[:30]}...")
        print(f"翻译: {translated[:30]}...")

    def start_translation(self):
        region = self.config.get('last_region')
        
        if not region:
            region = self.select_region()
        else:
            if not messagebox.askyesno("翻译", "使用上次选择的区域吗？"):
                region = self.select_region()
        
        if region:
            self.current_region = region
            self.do_translate(region)

    def monitor_region(self, region: Tuple[int, int, int, int], target_lang: str):
        last_text = ""
        cooldown_seconds = 3
        
        while self.monitoring:
            try:
                image = self.capture_screen_region(region)
                extracted_text = self.extract_text(image)
                current_time = time.time()
                
                if extracted_text and extracted_text != last_text:
                    if self._text_changed_significantly(last_text, extracted_text):
                        if not hasattr(self, '_last_update_time') or current_time - self._last_update_time > cooldown_seconds:
                            translated = self.translate_text(extracted_text, target_lang)
                            self.update_floating_text(translated)
                            self.add_to_history(extracted_text, translated)
                            last_text = extracted_text
                            self._last_update_time = current_time
                            print(f"检测到新文本: {extracted_text[:30]}...")
                    else:
                        last_text = extracted_text
                
            except Exception as e:
                print(f"监控错误: {e}")
            
            time.sleep(self.config.get('monitor_interval', 3))

    def _text_changed_significantly(self, old_text: str, new_text: str) -> bool:
        if not old_text or not new_text:
            return bool(new_text)
        
        old_len = len(old_text)
        new_len = len(new_text)
        
        if abs(old_len - new_len) > max(old_len, new_len) * 0.2:
            return True
        
        old_set = set(old_text)
        new_set = set(new_text)
        common = len(old_set & new_set)
        total = len(old_set | new_set)
        
        similarity = common / total if total > 0 else 0
        return similarity < 0.8

    def start_monitoring(self):
        if self.monitoring:
            return
        
        if not self.api_key:
            self.show_api_config()
            return
        
        region = self.config.get('last_region')
        if not region:
            region = self.select_region()
        
        if not region:
            return
        
        self.current_region = region
        self.monitoring = True
        target_lang = self.config.get('target_lang', 'zh-CN')
        
        if not self.floating_window:
            self.create_floating_window()
        
        self.update_floating_text("[监控模式已启动]")
        
        self.monitor_thread = threading.Thread(
            target=self.monitor_region,
            args=(region, target_lang),
            daemon=True
        )
        self.monitor_thread.start()
        
        messagebox.showinfo("监控模式", "监控已启动！\n\n检测到文字变化会自动翻译")

    def stop_monitoring(self):
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2)
        self.update_floating_text("[监控已停止]")

    def show_api_config(self):
        config_window = tk.Toplevel(self.root)
        config_window.title("API配置")
        config_window.geometry("420x380")
        config_window.attributes('-topmost', True)
        config_window.configure(bg='#2d2d2d')
        config_window.transient(self.root)
        config_window.grab_set()
        
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel', background='#2d2d2d', foreground='#ffffff', font=('Microsoft YaHei', 10))
        style.configure('TButton', font=('Microsoft YaHei', 10), padding=8)
        style.configure('TCheckbutton', background='#2d2d2d', foreground='#ffffff', font=('Microsoft YaHei', 10))
        
        tk.Label(config_window, text="API配置", font=("Microsoft YaHei", 16, "bold"), 
                bg='#2d2d2d', fg='#ffffff').pack(pady=(20, 15))
        
        frame = tk.Frame(config_window, bg='#2d2d2d')
        frame.pack(fill=tk.X, padx=30)
        
        tk.Label(frame, text="API密钥:", bg='#2d2d2d', fg='#b0b0b0', 
                font=('Microsoft YaHei', 9)).pack(anchor="w", pady=(5, 0))
        api_key_entry = tk.Entry(frame, width=40, show="*", font=('Microsoft YaHei', 10))
        if self.api_key:
            api_key_entry.insert(0, self.api_key)
        api_key_entry.pack(pady=5, ipady=5)
        
        tk.Label(frame, text="目标语言:", bg='#2d2d2d', fg='#b0b0b0',
                font=('Microsoft YaHei', 9)).pack(anchor="w", pady=(10, 0))
        lang_entry = tk.Entry(frame, width=20, font=('Microsoft YaHei', 10))
        lang_entry.insert(0, self.config.get('target_lang', 'zh-CN'))
        lang_entry.pack(pady=5, ipady=5)
        
        ocr_correct_var = tk.BooleanVar(value=self.config.get('ocr_correct', True))
        tk.Checkbutton(frame, text="启用OCR AI校正（自动修正识别错误）", 
                      variable=ocr_correct_var, bg='#2d2d2d', fg='#ffffff',
                      selectcolor='#4ade80', activebackground='#2d2d2d',
                      font=('Microsoft YaHei', 10)).pack(anchor="w", pady=10)
        
        tk.Label(config_window, text="获取API密钥: https://open.bigmodel.cn/",
                font=("Microsoft YaHei", 9), fg='#888888', bg='#2d2d2d').pack(pady=15)
        
        def save():
            new_key = api_key_entry.get().strip()
            if new_key:
                self.api_key = new_key
                self.config['api_key'] = new_key
                self.config['target_lang'] = lang_entry.get().strip()
                self.config['ocr_correct'] = ocr_correct_var.get()
                self.save_config()
                self.update_status_display()
                messagebox.showinfo("成功", "配置已保存！")
                config_window.destroy()
            else:
                messagebox.showwarning("警告", "请输入API密钥")
        
        btn_frame = tk.Frame(config_window, bg='#2d2d2d')
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="保存配置", command=save, 
                 width=12, height=1, bg='#4ade80', fg='#1a1a1a', 
                 font=("Microsoft YaHei", 11, "bold"), relief=tk.FLAT).pack()

    def show_history(self):
        history_window = tk.Toplevel(self.root)
        history_window.title("翻译历史")
        history_window.geometry("550x450")
        history_window.configure(bg='#2d2d2d')
        history_window.transient(self.root)
        history_window.grab_set()
        
        tk.Label(history_window, text="翻译历史", font=("Microsoft YaHei", 16, "bold"), 
                bg='#2d2d2d', fg='#ffffff').pack(pady=15)
        
        text_frame = tk.Frame(history_window, bg='#2d2d2d')
        text_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 15))
        
        text_area = scrolledtext.ScrolledText(
            text_frame, 
            width=65, 
            height=18, 
            wrap=tk.WORD,
            bg='#1e1e1e',
            fg='#ffffff',
            font=('Microsoft YaHei', 10),
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        text_area.pack(fill=tk.BOTH, expand=True)
        
        for item in reversed(self.translation_history[-15:]):
            text_area.insert(tk.END, f"\n{'='*40}\n")
            text_area.insert(tk.END, f"时间: {item['timestamp']}\n", ('time',))
            text_area.insert(tk.END, f"原文: {item['original']}\n", ('original',))
            text_area.insert(tk.END, f"译文: {item['translated']}\n", ('translated',))
        
        text_area.tag_config('time', foreground='#888888')
        text_area.tag_config('original', foreground='#b0b0b0')
        text_area.tag_config('translated', foreground='#4ade80')
        
        text_area.config(state=tk.DISABLED)

    def register_hotkey(self):
        try:
            import keyboard
            hotkey = 'f9'
            try:
                keyboard.remove_hotkey(hotkey)
            except:
                pass
            keyboard.add_hotkey(hotkey, self.start_translation)
            print(f"[OK] 快捷键已注册: {hotkey}")
        except Exception as e:
            print(f"[X] 快捷键注册失败: {e}")

    def update_status_display(self):
        api_status = "已配置" if self.api_key else "未配置"
        api_color = '#4ade80' if self.api_key else '#f87171'
        self.api_status_label.config(text=f"API状态: {api_status}", fg=api_color)
        
        ocr_status = "开启" if self.config.get('ocr_correct', True) else "关闭"
        self.ocr_status_label.config(text=f"OCR校正: {ocr_status}")

    def on_close(self):
        self.root.destroy()

    def interactive_mode(self):
        self.load_api_key()
        
        self.root = tk.Tk()
        self.root.title("屏幕翻译程序 v3.2")
        self.root.geometry("400x520")
        self.root.resizable(False, False)
        self.root.configure(bg='#2d2d2d')
        
        self.register_hotkey()
        self.create_floating_window()
        
        tk.Label(self.root, text="📺 屏幕翻译", font=("Microsoft YaHei", 20, "bold"), 
                bg='#2d2d2d', fg='#ffffff').pack(pady=(25, 5))
        tk.Label(self.root, text="EasyOCR + AI智能校正", font=("Microsoft YaHei", 10), 
                bg='#2d2d2d', fg='#888888').pack(pady=(0, 20))
        
        status_frame = tk.Frame(self.root, bg='#1e1e1e', padx=20, pady=15)
        status_frame.pack(fill=tk.X, padx=25, pady=5)
        
        self.api_status_label = tk.Label(status_frame, text="", font=("Microsoft YaHei", 11), 
                                        bg='#1e1e1e', fg='#4ade80')
        self.api_status_label.pack(anchor="w", pady=3)
        
        tk.Label(status_frame, text="快捷键: F9", font=("Microsoft YaHei", 11), 
                bg='#1e1e1e', fg='#ffffff').pack(anchor="w", pady=3)
        
        self.ocr_status_label = tk.Label(status_frame, text="", font=("Microsoft YaHei", 11), 
                                        bg='#1e1e1e', fg='#4ade80')
        self.ocr_status_label.pack(anchor="w", pady=3)
        
        self.update_status_display()
        
        btn_frame = tk.Frame(self.root, bg='#2d2d2d')
        btn_frame.pack(pady=20, fill=tk.X, padx=25)
        
        btn_config = {'width': 18, 'height': 2, 'font': ("Microsoft YaHei", 11), 'relief': tk.FLAT}
        
        tk.Button(btn_frame, text="🔍 开始翻译 (F9)", command=self.start_translation,
                 bg='#3b82f6', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        tk.Button(btn_frame, text="👁️ 开始监控", command=self.start_monitoring,
                 bg='#f59e0b', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        tk.Button(btn_frame, text="⏹️ 停止监控", command=self.stop_monitoring,
                 bg='#ef4444', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        tk.Button(btn_frame, text="⚙️ API配置", command=self.show_api_config,
                 bg='#6b7280', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        tk.Button(btn_frame, text="📜 翻译历史", command=self.show_history,
                 bg='#8b5cf6', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        def toggle_floating():
            if self.floating_window:
                if self.floating_window.winfo_viewable():
                    self.floating_window.withdraw()
                else:
                    self.floating_window.deiconify()
        
        tk.Button(btn_frame, text="🪟 显示/隐藏悬浮窗", command=toggle_floating,
                 bg='#64748b', fg='white', cursor='hand2', **btn_config).pack(pady=6)
        
        if not self.api_key:
            tk.Label(self.root, text="⚠️ 请先配置API密钥", fg='#f87171', 
                    bg='#2d2d2d', font=("Microsoft YaHei", 11, "bold")).pack(pady=10)
        
        tk.Label(self.root, text="v3.2 - EasyOCR+AI校正版", font=("Microsoft YaHei", 8), 
                bg='#2d2d2d', fg='#555555').pack(side=tk.BOTTOM, pady=15)
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()


def main():
    translator = ScreenTranslator()
    translator.interactive_mode()


if __name__ == "__main__":
    main()

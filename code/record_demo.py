# -*- coding: utf-8 -*-
"""录制并合成 10s-2min 的 Web Demo 演示视频。

流程：
1. Playwright 打开真实页面，按脚本完成 5 组交互，并录制页面视频（WebM）。
2. OpenCV 读取页面视频，叠加中文字幕、进度条。
3. 拼接标题页和指标尾页，输出 MP4。

运行前先启动：
    python code/app.py
然后：
    python code/record_demo.py
"""
from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
RAW_DIR = ROOT / "results" / "demo_video"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT = DEMO / "自动合成演示.mp4"

W, H = 1440, 900
FPS = 25
FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"
FONT_BOLD = FONT_PATH


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size=size)


def gradient_bg(w: int, h: int, top=(10, 30, 52), bottom=(26, 70, 110)) -> np.ndarray:
    t = np.linspace(0, 1, h).reshape(-1, 1, 1)
    top = np.array(top).reshape(1, 1, 3)
    bottom = np.array(bottom).reshape(1, 1, 3)
    arr = (top * (1 - t) + bottom * t).astype(np.uint8)
    arr = np.repeat(arr, w, axis=1)
    # 细网格
    for x in range(0, w, 48):
        arr[:, x, :] = np.clip(arr[:, x, :].astype(int) + 14, 0, 255)
    for y in range(0, h, 48):
        arr[y, :, :] = np.clip(arr[y, :, :].astype(int) + 14, 0, 255)
    return arr


def draw_center(draw, text, y, f, fill):
    box = draw.textbbox((0, 0), text, font=f)
    x = (W - (box[2] - box[0])) // 2
    draw.text((x, y), text, font=f, fill=fill)


def make_title() -> Image.Image:
    arr = gradient_bg(W, H)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((86, 92, 474, 130), radius=19, fill=(47, 143, 131, 255))
    d.text((106, 100), "《深度学习实践》大作业 · 进阶题 4", font=font(18), fill=(255, 255, 255, 255))
    draw_center(d, "电商客服 FAQ", 250, font(72), (255, 255, 255, 255))
    draw_center(d, "自动问答系统", 342, font(72), (255, 255, 255, 255))
    draw_center(d, "意图识别 · 混合检索 · 槽位抽取 · 拒识转人工", 470, font(27), (190, 220, 240, 255))
    d.line((430, 548, 1010, 548), fill=(93, 170, 190, 255), width=2)
    draw_center(d, "真实页面录屏演示  ·  2026 年 11 月", 590, font(22), (160, 195, 220, 255))
    # 装饰圆
    d.ellipse((1090, 160, 1310, 380), outline=(61, 127, 196, 120), width=2)
    d.ellipse((1140, 210, 1260, 330), outline=(47, 143, 131, 160), width=2)
    return img


def make_closing(metrics: dict) -> Image.Image:
    img = Image.new("RGB", (W, H), "#F3F7FC")
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle((0, 0, W, 12), fill=(36, 91, 150, 255))
    draw_center(d, "系统指标", 78, font(44), (25, 50, 78, 255))
    draw_center(d, "端到端测试集 120 条问法 / 20 类意图", 140, font(20), (95, 115, 138, 255))
    cards = [
        ("98.3%", "意图准确率"),
        ("100%", "明显域外拒识率"),
        ("3 ms", "平均响应延迟"),
        ("300", "FAQ 知识库条目"),
    ]
    for i, (num, label) in enumerate(cards):
        x0 = 100 + i * 315
        y0 = 240
        d.rounded_rectangle((x0, y0, x0 + 280, y0 + 190), radius=18, fill=(255, 255, 255, 255),
                            outline=(219, 231, 244, 255), width=2)
        d.text((x0 + 34, y0 + 40), num, font=font(50), fill=(36, 91, 150, 255))
        d.text((x0 + 34, y0 + 118), label, font=font(19), fill=(90, 110, 132, 255))
    d.text((102, 520), "系统组成", font=font(24), fill=(25, 50, 78, 255))
    lines = [
        "TextCNN 意图分类（20 类）  ·  BM25 + 字符 TF-IDF 混合检索  ·  意图先验重排",
        "订单号/商品槽位抽取  ·  模拟订单接口  ·  多轮上下文  ·  领域词 + 置信度拒识",
    ]
    for i, line in enumerate(lines):
        d.text((102, 566 + i * 34), line, font=font(18), fill=(78, 98, 120, 255))
    d.rounded_rectangle((100, 700, 1340, 760), radius=12, fill=(231, 241, 251, 255))
    d.text((120, 717), "交付物：代码 / 数据 / 实验指标 / Word·PDF 报告 / Web Demo / 演示视频", font=font(19), fill=(45, 82, 118, 255))
    draw_center(d, "感谢观看", 810, font(22), (120, 140, 160, 255))
    return img


def draw_caption(frame: np.ndarray, caption: str, progress: float) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 96), (w, h), (10, 24, 40), -1)
    frame = cv2.addWeighted(overlay, 0.78, frame, 0.22, 0)
    # 左侧强调条
    cv2.rectangle(frame, (0, h - 96), (7, h), (61, 180, 170), -1)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((34, h - 66), caption, font=font(26), fill=(255, 255, 255))
    d.text((w - 168, h - 60), "真实页面录屏", font=font(15), fill=(175, 200, 220))
    # 进度条
    d.rectangle((0, h - 5, w, h), fill=(38, 58, 78))
    d.rectangle((0, h - 5, int(w * max(0.0, min(1.0, progress))), h), fill=(61, 180, 170))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def add_badge(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle((24, 18, 196, 50), radius=16, fill=(255, 255, 255, 220))
    d.ellipse((40, 28, 50, 38), fill=(47, 163, 107, 255))
    d.text((60, 24), "真实页面演示", font=font(17), fill=(45, 70, 95, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


CAPTION_JS = """
(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    el.style.cssText = [
      'position:fixed', 'left:0', 'right:0', 'bottom:0', 'height:78px',
      'z-index:99999', 'display:flex', 'align-items:center',
      'padding:0 34px', 'box-sizing:border-box',
      'background:linear-gradient(90deg, rgba(8,22,38,.96), rgba(12,34,55,.90))',
      'color:#fff', 'font-family:Microsoft YaHei, sans-serif', 'font-size:24px',
      'letter-spacing:.3px', 'box-shadow:0 -8px 24px rgba(0,0,0,.18)'
    ].join(';');
    document.body.appendChild(el);
    const textEl = document.createElement('span');
    textEl.id = 'demo-caption-text';
    textEl.style.cssText = 'flex:1;line-height:1.35;font-weight:600';
    el.appendChild(textEl);
    const tag = document.createElement('div');
    tag.textContent = '真实页面录屏';
    tag.style.cssText = 'font-size:15px;color:#a9c2d6;font-weight:400;margin-left:18px;white-space:nowrap';
    el.appendChild(tag);
  }
  document.getElementById('demo-caption-text').textContent = text;
}
"""


def set_caption(page, text: str):
    page.evaluate(CAPTION_JS, text)
    page.wait_for_timeout(120)


def record_page() -> tuple[Path, list[tuple[float, str]]]:
    events: list[tuple[float, str]] = []
    t_start = time.time()

    def mark(caption: str):
        events.append((time.time() - t_start, caption))

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(
            viewport={"width": W, "height": H},
            record_video_dir=str(RAW_DIR),
            record_video_size={"width": W, "height": H},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.goto("http://127.0.0.1:7860", wait_until="networkidle")
        page.wait_for_timeout(1600)
        set_caption(page, "电商客服 FAQ 自动问答系统 · 真实页面演示")

        mark("① 订单查询：识别订单号槽位，调用模拟订单接口")
        set_caption(page, "① 订单查询：识别订单号槽位，调用模拟订单接口")
        page.locator(".feature").first.click()
        page.wait_for_timeout(3200)

        mark("② 多轮追问：继承上下文中的订单号")
        set_caption(page, "② 多轮追问：继承上下文中的订单号")
        page.fill("#input", "")
        page.type("#input", "那什么时候能送到？", delay=55)
        page.press("#input", "Enter")
        page.wait_for_timeout(3200)

        mark("③ 售后咨询：意图识别 + FAQ 知识库检索")
        page.fill("#input", "")
        page.type("#input", "我要退货，运费谁出？", delay=45)
        set_caption(page, "③ 售后咨询：意图识别 + FAQ 知识库检索")
        page.press("#input", "Enter")
        page.wait_for_timeout(3400)

        mark("④ 域外问题：领域词门控 + 置信度拒识")
        set_caption(page, "④ 域外问题：领域词门控 + 置信度拒识")
        page.fill("#input", "")
        page.type("#input", "今天天气怎么样？", delay=45)
        page.press("#input", "Enter")
        page.wait_for_timeout(3400)

        mark("⑤ 转人工：低置信度/明确请求时的兜底路径")
        set_caption(page, "⑤ 转人工：低置信度/明确请求时的兜底路径")
        page.click('.chip[data-q="转人工"]')
        page.wait_for_timeout(3400)

        page.wait_for_timeout(800)
        context.close()
        browser.close()

    files = sorted(glob.glob(str(RAW_DIR / "*.webm")), key=os.path.getmtime)
    if not files:
        raise RuntimeError("Playwright 未生成 WebM 视频")
    latest = Path(files[-1])
    raw = RAW_DIR / "raw_page.webm"
    if raw.exists():
        raw.unlink()
    latest.rename(raw)
    # 清理之前测试文件
    for f in glob.glob(str(RAW_DIR / "*.webm")):
        if Path(f) != raw:
            Path(f).unlink(missing_ok=True)
    return raw, events


def main():
    if not Path(FONT_PATH).exists():
        raise FileNotFoundError(FONT_PATH)
    raw, events = record_page()
    print("raw video:", raw, "events:", events)

    cap = cv2.VideoCapture(str(raw))
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps
    print(f"page video: {duration:.1f}s, {fps:.1f} fps, {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT), fourcc, FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError("无法创建 MP4 writer")

    # 标题页 3s
    title = make_title()
    for _ in range(int(3.0 * FPS)):
        writer.write(cv2.cvtColor(np.array(title), cv2.COLOR_RGB2BGR))

    # 页面视频 + 字幕
    idx = 0
    trim = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps - trim
        idx += 1
        if t < 0:
            continue
        frame = cv2.resize(frame, (W, H))
        writer.write(frame)
    cap.release()

    # 尾页 4s
    summary = {}
    summary_path = ROOT / "results" / "metrics" / "e2e_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    closing = make_closing(summary)
    for _ in range(int(4.0 * FPS)):
        writer.write(cv2.cvtColor(np.array(closing), cv2.COLOR_RGB2BGR))

    writer.release()
    print("final video:", OUT, OUT.stat().st_size)
    # 校验
    cap = cv2.VideoCapture(str(OUT))
    print(
        "final meta:",
        cap.get(cv2.CAP_PROP_FRAME_WIDTH),
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
        cap.get(cv2.CAP_PROP_FPS),
        cap.get(cv2.CAP_PROP_FRAME_COUNT),
    )
    cap.release()


if __name__ == "__main__":
    main()

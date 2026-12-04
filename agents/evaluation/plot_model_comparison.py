"""Create a transparent model-metrics comparison figure from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "data" / "reports" / "multi_agent_model_evaluation.json"
OUTPUT = ROOT / "data" / "reports" / "model_comparison_metrics.png"


def font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS-Bold.ttf" if bold else "/System/Library/Fonts/SFNS.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def label_lines(value: str) -> list[str]:
    words = value.replace(" - ", "\n").split()
    lines: list[str] = []
    current = ""
    for word in words:
        if "\n" in word:
            if current:
                lines.append(current)
            lines.append(word.replace("\n", ""))
            current = ""
        elif len(current) + len(word) + 1 <= 20:
            current = f"{current} {word}".strip()
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    models = [item for item in report["models"] if not item["model"].startswith("Macro")]
    image = Image.new("RGB", (1800, 850), "#f7f9fc")
    draw = ImageDraw.Draw(image)
    title, heading, body, small = font(38, True), font(24, True), font(18), font(15)

    draw.text((70, 45), "Multi-Agent Model Comparison", fill="#0f172a", font=title)
    draw.text((70, 100), "Recorded evaluation artifacts; missing metrics are intentionally not fabricated", fill="#64748b", font=body)

    left, top, right, bottom = 70, 170, 1120, 780
    draw.rounded_rectangle((left, top, right, bottom), radius=16, fill="#ffffff", outline="#dbe3ee", width=2)
    draw.text((left + 30, top + 25), "Comparable classification metrics", fill="#0f172a", font=heading)
    draw.text((left + 30, top + 63), "Accuracy and macro F1; 0-1 scale", fill="#64748b", font=small)
    chart_left, chart_top = left + 90, top + 125
    chart_right, chart_bottom = right - 35, bottom - 90
    for tick in range(0, 11, 2):
        y = chart_bottom - (chart_bottom - chart_top) * tick / 10
        draw.line((chart_left, y, chart_right, y), fill="#e5eaf1", width=2)
        draw.text((chart_left - 42, y - 9), f"{tick / 10:.1f}", fill="#64748b", font=small)

    width = (chart_right - chart_left) / max(len(models), 1)
    for index, item in enumerate(models):
        center = chart_left + width * (index + 0.5)
        for offset, key, color in [(-18, "accuracy", "#2563eb"), (18, "macro_f1", "#0f9d8a")]:
            value = item.get(key)
            if value is None:
                draw.text((center + offset - 22, chart_bottom - 42), "N/A", fill="#b45309", font=small)
                continue
            bar_height = (chart_bottom - chart_top) * float(value)
            draw.rounded_rectangle((center + offset - 13, chart_bottom - bar_height, center + offset + 13, chart_bottom), radius=5, fill=color)
            draw.text((center + offset - 18, chart_bottom - bar_height - 25), f"{value:.3f}", fill="#334155", font=small)
        for line_index, line in enumerate(label_lines(item["model"])[:3]):
            draw.text((center - 65, chart_bottom + 18 + line_index * 18), line, fill="#334155", font=small)

    draw.rectangle((right - 260, top + 64, right - 246, top + 78), fill="#2563eb")
    draw.text((right - 238, top + 62), "Accuracy", fill="#334155", font=small)
    draw.rectangle((right - 140, top + 64, right - 126, top + 78), fill="#0f9d8a")
    draw.text((right - 118, top + 62), "Macro F1", fill="#334155", font=small)

    left2, top2, right2, bottom2 = 1170, 170, 1730, 780
    draw.rounded_rectangle((left2, top2, right2, bottom2), radius=16, fill="#ffffff", outline="#dbe3ee", width=2)
    draw.text((left2 + 30, top2 + 25), "Supporting metrics", fill="#0f172a", font=heading)
    draw.text((left2 + 30, top2 + 63), "Scales differ by metric", fill="#64748b", font=small)
    auxiliary = [("FinBERT eval loss", 0.9678, "#7c3aed"), ("Qwen JSON parse", 1.0, "#2563eb"), ("Rule score MAE", 2.245, "#d97706")]
    max_value = max(value for _, value, _ in auxiliary)
    for index, (name, value, color) in enumerate(auxiliary):
        y = top2 + 135 + index * 83
        draw.text((left2 + 30, y), name, fill="#334155", font=body)
        draw.rounded_rectangle((left2 + 30, y + 32, right2 - 40, y + 53), radius=8, fill="#e5eaf1")
        bar_right = left2 + 30 + (right2 - left2 - 70) * value / max_value
        draw.rounded_rectangle((left2 + 30, y + 32, bar_right, y + 53), radius=8, fill=color)
        draw.text((right2 - 95, y), f"{value:.3f}", fill="#0f172a", font=body)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT, dpi=(180, 180))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()

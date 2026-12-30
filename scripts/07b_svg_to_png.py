"""Convert Ultralytics SVG metric plots in submission/evaluation/plots/ into crisp PNG photos using Edge headless."""

import re
import shutil
import subprocess
from pathlib import Path
from PIL import Image

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PLOTS_DIR = Path(r"c:\WildLife\submission\evaluation\plots")
OUT_DIR = Path(r"c:\WildLife\submission\evaluation\curves_png")
TMP_HTML_DIR = Path(r"c:\WildLife\runs\_svg_render_tmp")


def get_svg_size(svg_text: str) -> tuple[int, int]:
    m_vb = re.search(r'viewBox="0\s+0\s+([0-9.]+)\s+([0-9.]+)"', svg_text)
    if m_vb:
        return int(float(m_vb.group(1)) + 1), int(float(m_vb.group(2)) + 1)
    m_w = re.search(r'width="([0-9.]+)', svg_text)
    m_h = re.search(r'height="([0-9.]+)', svg_text)
    w = int(float(m_w.group(1))) if m_w else 1200
    h = int(float(m_h.group(1))) if m_h else 800
    return w, h


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_HTML_DIR.mkdir(parents=True, exist_ok=True)

    for svg_path in sorted(PLOTS_DIR.glob("*.svg")):
        svg_text = svg_path.read_text(encoding="utf-8")
        w, h = get_svg_size(svg_text)
        html_path = TMP_HTML_DIR / f"{svg_path.stem}.html"
        html_path.write_text(
            f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;overflow:hidden;">'
            f'<img src="{svg_path.resolve().as_uri()}" width="{w}" height="{h}" style="display:block;"/>'
            f"</body></html>",
            encoding="utf-8",
        )
        raw_png = TMP_HTML_DIR / f"{svg_path.stem}_raw.png"
        out_png = OUT_DIR / f"{svg_path.stem}.png"
        subprocess.run(
            [
                EDGE,
                "--headless=new",
                "--disable-gpu",
                f"--screenshot={raw_png}",
                f"--window-size={w + 40},{h + 40}",
                "--force-device-scale-factor=1",
                html_path.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        im = Image.open(raw_png).crop((0, 0, w, h))
        im.save(out_png)
        print(f"Rendered {out_png.name} ({w}x{h})")

    # Cleanup temp dirs
    for d in [TMP_HTML_DIR, Path(r"c:\WildLife\runs\_png_render_tmp"), Path(r"c:\WildLife\runs\_png_val"), Path(r"c:\WildLife\runs\_png_test")]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()

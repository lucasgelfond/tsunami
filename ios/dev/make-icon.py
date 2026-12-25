#!/usr/bin/env python3
"""Generate Tsunami's unified B1 Tapered Wall dot-matrix wave assets and iOS AppIcon PNGs.

Specs:
- 15x10 strict orthogonal dot matrix (pitch = 64 px, uniform dot radius = 21.5 px)
- Natural tapered breaking wave: surging base tapering cleanly into a crisp curling lip
- Strictly centered on (512, 512) at 1024x1024
- iOS Light palette:  #FFFFFF background, #232325 uniform ink
- iOS Dark palette:   #1C1C1E background, #F2F2F7 uniform ink
- iOS Tinted palette: #000000 background, #FFFFFF uniform ink
- Repo / Web tile:    #1D4ED8 background, #FFFFFF uniform ink
"""
from pathlib import Path
from PIL import Image, ImageDraw

IOS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = IOS_DIR.parent
APPICON_DIR = IOS_DIR / "client/Tsunami/Assets.xcassets/AppIcon.appiconset"
SITE_ICON = IOS_DIR / "site/public/icon.png"
ASSETS_DIR = REPO_ROOT / "web/demo/assets"

PITCH = 64.0
RADIUS = 21.5

WAVE_GRID = [
    ".......####....",
    ".....#######...",
    "....####..###..",
    "...####....##..",
    "...###....##...",
    "..####.........",
    ".######........",
    "#########...##.",
    "##############.",
    ".############..",
]


def raw_wave_dots():
    dots = []
    for ri, row in enumerate(WAVE_GRID):
        for ci, ch in enumerate(row):
            if ch == "#":
                dots.append((ci * PITCH, ri * PITCH, RADIUS))
    return dots


def render_icon(bg, fg, size=1024, pad=0.14, rounded_radius=0):
    ss = 4
    s = size * ss
    mode = "RGBA" if rounded_radius else "RGB"
    img = Image.new(mode, (s, s), (0, 0, 0, 0) if rounded_radius else bg)
    draw = ImageDraw.Draw(img)
    if rounded_radius:
        draw.rounded_rectangle([0, 0, s - 1, s - 1], radius=rounded_radius * ss, fill=bg)
    dots = raw_wave_dots()
    min_x = min(x - r for x, y, r in dots)
    max_x = max(x + r for x, y, r in dots)
    min_y = min(y - r for x, y, r in dots)
    max_y = max(y + r for x, y, r in dots)
    cw, ch = max_x - min_x, max_y - min_y
    scale = min(s * (1.0 - 2.0 * pad) / cw, s * (1.0 - 2.0 * pad) / ch)
    ox = s / 2.0 - (min_x + max_x) / 2.0 * scale
    oy = s / 2.0 - (min_y + max_y) / 2.0 * scale
    for x, y, r in dots:
        sx = ox + x * scale
        sy = oy + y * scale
        sr = r * scale
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=fg)
    return img.resize((size, size), Image.LANCZOS)


def normalized_128_dots(dots, pad=0.10):
    min_x = min(x - r for x, y, r in dots)
    max_x = max(x + r for x, y, r in dots)
    min_y = min(y - r for x, y, r in dots)
    max_y = max(y + r for x, y, r in dots)
    cw, ch = max_x - min_x, max_y - min_y
    scale = min(128.0 * (1.0 - 2.0 * pad) / cw, 128.0 * (1.0 - 2.0 * pad) / ch)
    ox = 64.0 - (min_x + max_x) / 2.0 * scale
    oy = 64.0 - (min_y + max_y) / 2.0 * scale
    return [(ox + x * scale, oy + y * scale, r * scale) for x, y, r in dots]


def svg_circles(dots, indent="    ", scale=1.0, tx=0.0, ty=0.0):
    return "\n".join(
        f'{indent}<circle cx="{x * scale + tx:.2f}" cy="{y * scale + ty:.2f}" r="{r * scale:.2f}"/>'
        for x, y, r in dots
    )


def write_repo_svgs(dots):
    centered = normalized_128_dots(dots, pad=0.07)

    dark_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" role="img" aria-label="Tsunami">\n'
        '  <g fill="#ffffff">\n'
        f'{svg_circles(centered)}\n'
        '  </g>\n'
        '</svg>\n'
    )
    light_svg = dark_svg.replace('fill="#ffffff"', 'fill="#09090b"')
    (ASSETS_DIR / "icon-dark.svg").write_text(dark_svg)
    (ASSETS_DIR / "icon-light.svg").write_text(light_svg)

    tile_dots = normalized_128_dots(dots, pad=0.14)
    tile_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" role="img" aria-label="Tsunami">\n'
        '  <rect width="128" height="128" rx="28" fill="#1d4ed8"/>\n'
        '  <g fill="#ffffff">\n'
        f'{svg_circles(tile_dots)}\n'
        '  </g>\n'
        '</svg>\n'
    )
    (ASSETS_DIR / "icon-tile.svg").write_text(tile_svg)

    hero_path = ASSETS_DIR / "hero-banner.svg"
    if hero_path.exists():
        old = hero_path.read_text()
        wordmark_start = old.find('  <g fill="#ffffff">')
        if wordmark_start != -1:
            wordmark_block = old[wordmark_start:]
            hero_svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 476.2 136.0" width="476" height="136" role="img" aria-label="tsunami">\n'
                '  <rect width="476.2" height="136.0" rx="26" fill="#1d4ed8"/>\n'
                '  <g transform="translate(42.0 28.0) scale(0.625000)" fill="#ffffff">\n'
                f'{svg_circles(centered)}\n'
                '  </g>\n'
                f'{wordmark_block}'
            )
            hero_path.write_text(hero_svg)

    min_x = min(x - r for x, y, r in dots) - 8
    max_x = max(x + r for x, y, r in dots) + 8
    min_y = min(y - r for x, y, r in dots) - 8
    max_y = max(y + r for x, y, r in dots) + 8
    compact = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.1f}"/>' for x, y, r in dots)
    return f'<svg class="cup" role="img" aria-label="Tsunami" width="144" height="98" viewBox="{min_x:.0f} {min_y:.0f} {max_x - min_x:.0f} {max_y - min_y:.0f}" fill="#FFFFFF">{compact}</svg>'


def main():
    dots = raw_wave_dots()
    light = render_icon((0xFF, 0xFF, 0xFF), (0x23, 0x23, 0x25), 1024)
    dark = render_icon((0x1C, 0x1C, 0x1E), (0xF2, 0xF2, 0xF7), 1024)
    tinted = render_icon((0x00, 0x00, 0x00), (0xFF, 0xFF, 0xFF), 1024)

    light.save(APPICON_DIR / "AppIcon-1024.png", optimize=True)
    dark.save(APPICON_DIR / "AppIcon-Dark-1024.png", optimize=True)
    tinted.save(APPICON_DIR / "AppIcon-Tinted-1024.png", optimize=True)
    light.save(SITE_ICON, optimize=True)

    tile_png = render_icon((0x1D, 0x4E, 0xD8, 0xFF), (0xFF, 0xFF, 0xFF, 0xFF), 1024, pad=0.14, rounded_radius=224)
    tile_png.save(ASSETS_DIR / "icon-tile.png", optimize=True)

    inline_svg = write_repo_svgs(dots)
    print("Generated B1 Tapered Wall icons and SVGs.")
    print("SITE_INLINE_SVG:", inline_svg)


if __name__ == "__main__":
    main()

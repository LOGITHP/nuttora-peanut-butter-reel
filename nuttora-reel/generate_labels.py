import os, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = r'c:\Users\logit\Downloads\Dhana\nuttora-reel'
FONTS = os.path.join(ROOT, 'assets', 'fonts')
OUT = os.path.join(ROOT, 'assets', 'labels')
os.makedirs(OUT, exist_ok=True)

def load_font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size)

def draw_tracked_text(draw, xy, text, font, fill, tracking=0, align='center'):
    # Measure exact glyph widths with kerning via textlength
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * max(0, len(text) - 1)
    x, y = xy
    if align == 'center':
        x -= total / 2.0
    elif align == 'right':
        x -= total
    cur = x
    for ch, w in zip(text, widths):
        draw.text((cur, y), ch, font=font, fill=fill)
        cur += w + tracking
    return total

def draw_botanical_mark(draw, cx, cy, scale, color):
    # Minimal symmetrical peanut-leaf botanical emblem matching artisanal Nuttora aesthetic
    # Central stem
    draw.line([(cx, cy - 30*scale), (cx, cy + 30*scale)], fill=color, width=max(2, int(3*scale)))
    # Two soft curved leaf pairs + tiny peanut curve silhouette
    for side in (-1, 1):
        pts = [
            (cx, cy + 16*scale),
            (cx + side*18*scale, cy + 8*scale),
            (cx + side*30*scale, cy - 8*scale),
            (cx + side*22*scale, cy - 18*scale),
            (cx + side*8*scale, cy - 10*scale),
            (cx, cy + 2*scale),
        ]
        draw.polygon(pts, fill=color)
        # lower small leaf
        pts2 = [
            (cx, cy + 24*scale),
            (cx + side*15*scale, cy + 20*scale),
            (cx + side*22*scale, cy + 11*scale),
            (cx + side*11*scale, cy + 12*scale),
            (cx, cy + 18*scale),
        ]
        draw.polygon(pts2, fill=color)
    # Center dot
    r = 4.5 * scale
    draw.ellipse([cx - r, cy - 34*scale - r, cx + r, cy - 34*scale + r], fill=color)

def make_paper_texture(w, h, base_rgb=(245, 238, 223), seed=42):
    rng = np.random.default_rng(seed)
    arr = np.ones((h, w, 3), dtype=np.float32) * np.array(base_rgb, dtype=np.float32)
    # Fine cotton fiber noise
    fine = rng.normal(0, 3.2, (h, w, 1)).astype(np.float32)
    # Subtle soft tonal patches
    low = rng.normal(0, 4.0, (h // 32, w // 32, 1)).astype(np.float32)
    low_img = Image.fromarray(np.clip(low[..., 0] + 128, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    low_arr = (np.asarray(low_img, dtype=np.float32)[..., None] - 128.0) * 0.65
    arr = np.clip(arr + fine + low_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, 'RGB')

VARIANTS = [
    {
        'slug': 'classic_creamy',
        'title': 'Classic Creamy',
        'sub': 'PEANUT BUTTER',
        'accent': (184, 107, 36),       # #b86b24 roasted peanut amber
        'band': (47, 74, 58),           # #2f4a3a Nuttora forest green
        'tag': 'SMALL-BATCH ROASTED  •  NO PALM OIL',
        'net': '350 g  |  CONCEPT EDITION',
    },
    {
        'slug': 'dark_crunch',
        'title': 'Dark Crunch',
        'sub': 'PEANUT BUTTER',
        'accent': (92, 52, 34),         # deep roasted cacao brown
        'band': (47, 74, 58),
        'tag': 'DARK COCOA & CRUNCH  •  NO PALM OIL',
        'net': '350 g  |  CONCEPT EDITION',
    },
    {
        'slug': 'jaggery_gold',
        'title': 'Jaggery Gold',
        'sub': 'PEANUT BUTTER',
        'accent': (158, 102, 24),       # golden palm-free jaggery amber
        'band': (47, 74, 58),
        'tag': 'NATURALLY SWEETENED  •  NO PALM OIL',
        'net': '350 g  |  CONCEPT EDITION',
    },
]

def build_label_wrap(variant, W=2048, H=1024):
    # Full wrap-around label: front design centered at x = W/2 (visible ~620..1428),
    # clean subtle side panels for realistic 3D cylinder wrap.
    img = make_paper_texture(W, H, (246, 239, 224), seed=101 + len(variant['slug']))
    draw = ImageDraw.Draw(img)

    ink = (23, 21, 18)        # #171512
    muted = (92, 86, 76)
    green = variant['band']   # #2f4a3a
    accent = variant['accent']
    cream = (253, 251, 246)   # #fdfbf6

    # Top and bottom crisp brand trim stripes
    draw.rectangle([0, 0, W, 34], fill=green)
    draw.rectangle([0, H - 34, W, H], fill=green)
    draw.rectangle([0, 48, W, 54], fill=accent)
    draw.rectangle([0, H - 54, W, H - 48], fill=accent)

    # Outer fine editorial hairline frame around front face (calibrated for 360° cylinder front arc!)
    fx0, fx1 = 650, W - 650
    draw.rectangle([fx0, 100, fx1, H - 100], outline=(202, 191, 170), width=4)

    cx = W // 2

    # Tiny top botanical emblem
    draw_botanical_mark(draw, cx, 178, 1.30, green)

    # Real Nuttora wordmark — Fraunces 600, tracked cleanly inside visible cylinder face
    f_brand = load_font('Fraunces-normal-600.ttf', 102)
    draw_tracked_text(draw, (cx, 246), 'NUTTORA', f_brand, ink, tracking=14, align='center')

    # Thin divider with center amber diamond
    y_div = 388
    draw.line([(cx - 245, y_div), (cx - 22, y_div)], fill=(185, 173, 152), width=3)
    draw.line([(cx + 22, y_div), (cx + 245, y_div)], fill=(185, 173, 152), width=3)
    draw.polygon([(cx, y_div - 10), (cx + 10, y_div), (cx, y_div + 10), (cx - 10, y_div)], fill=accent)

    # Product name & variant title
    f_sub = load_font('Inter-normal-600.ttf', 32)
    draw_tracked_text(draw, (cx, 424), variant['sub'], f_sub, green, tracking=11, align='center')

    f_var = load_font('Fraunces-italic-500.ttf', 72)
    draw_tracked_text(draw, (cx, 488), variant['title'], f_var, accent, tracking=0, align='center')

    # Highlight green pill banner inside front panel (print-style band)
    bw, bh = 590, 62
    bx0, by0 = cx - bw // 2, 624
    draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=8, fill=green)
    f_tag = load_font('Inter-normal-600.ttf', 20)
    draw_tracked_text(draw, (cx, by0 + 20), variant['tag'], f_tag, cream, tracking=2, align='center')

    # Net weight + concept mark
    f_net = load_font('Inter-normal-500.ttf', 26)
    draw_tracked_text(draw, (cx, 734), variant['net'], f_net, ink, tracking=3, align='center')

    # Small trust line matching nuttora ethos
    f_ethos = load_font('Inter-normal-400.ttf', 20)
    draw_tracked_text(draw, (cx, 792), 'Premium by Nature  •  Single-Origin Pitch', f_ethos, muted, tracking=1, align='center')

    # Subtle side panels (for 3D wrap realism)
    f_side_h = load_font('Inter-normal-600.ttf', 26)
    f_side_b = load_font('Inter-normal-400.ttf', 21)
    # Left panel: Story
    lx = 110
    draw.text((lx, 200), 'OUR PROMISE', font=f_side_h, fill=green)
    draw.line([(lx, 244), (lx + 240, 244)], fill=accent, width=3)
    for i, ln in enumerate([
        'Crafted in small batches',
        'with slow-roasted peanuts.',
        'Zero palm oil.',
        'Zero artificial flavours.',
        'Concept expansion pitch',
        'for Nuttora.',
    ]):
        draw.text((lx, 272 + i * 44), ln, font=f_side_b, fill=ink)
    draw.text((lx, 740), 'NUTTORA.COM', font=f_side_h, fill=muted)

    # Right panel: Indicative Facts (marked Concept!)
    rx = W - 455
    draw.text((rx, 200), 'CONCEPT SPEC', font=f_side_h, fill=green)
    draw.line([(rx, 244), (rx + 280, 244)], fill=accent, width=3)
    rows = [
        ('Net Weight', '350 g'),
        ('Jar Type', 'Clear Glass'),
        ('Cap Finish', 'Matte Forest'),
        ('Label Stock', 'Cotton Paper'),
        ('Palm Oil', '0% Added'),
        ('Status', 'Concept Only'),
    ]
    for i, (k, v) in enumerate(rows):
        yy = 276 + i * 54
        draw.text((rx, yy), k, font=f_side_b, fill=muted)
        vw = draw.textlength(v, font=f_side_h)
        draw.text((rx + 315 - vw, yy - 3), v, font=f_side_h, fill=ink)
        draw.line([(rx, yy + 38), (rx + 315, yy + 38)], fill=(214, 204, 186), width=2)

    out_wrap = os.path.join(OUT, f'{variant["slug"]}_wrap.png')
    img.save(out_wrap, 'PNG')

    # Also save tight front-only crop (for video jar tracking — fits exact aspect of blank label on video!)
    front = img.crop((545, 0, W - 545, H))
    out_front = os.path.join(OUT, f'{variant["slug"]}_front.png')
    front.save(out_front, 'PNG')
    print('SAVED:', variant['slug'], img.size, front.size)

if __name__ == '__main__':
    for v in VARIANTS:
        build_label_wrap(v)

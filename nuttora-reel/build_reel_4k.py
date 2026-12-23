import os, json, math, subprocess
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

ROOT = r'c:\Users\logit\Downloads\Dhana\nuttora-reel'
SRC_AI = r'C:\Users\logit\Downloads\Dhana\AI clips'
BRANDED = os.path.join(ROOT, 'assets', 'clips_branded')
RENDERS = os.path.join(ROOT, 'assets', 'renders')
FONTS = os.path.join(ROOT, 'assets', 'fonts')
AUDIO = os.path.join(ROOT, 'assets', 'audio', 'audio_master_48s.wav')
VO_SCHED = os.path.join(ROOT, 'assets', 'audio', 'vo_schedule.json')
OUT_MP4 = r'c:\Users\logit\Downloads\Dhana\nuttora_peanut_butter_4k_reel.mp4'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# True 4K vertical reel (9:16)
W, H = 2160, 3840
FPS = 30
TOTAL_DUR = 48.0
TOTAL_FRAMES = int(round(TOTAL_DUR * FPS))  # 1440 frames

# Exact nuttora.com palette (BGR for OpenCV, RGB for Pillow)
C_INK    = (23, 21, 18)      # #171512
C_GREEN  = (47, 74, 58)      # #2f4a3a
C_IVORY  = (253, 251, 246)   # #fdfbf6
C_CREAM  = (247, 241, 228)   # #f7f1e4
C_AMBER  = (184, 107, 36)    # #b86b24
C_MUTED  = (107, 107, 99)    # #6b6b63
C_RULE   = (204, 194, 174)

# Cache fonts at crisp native 4K sizes
_font_cache = {}
def font(name, size):
    k = (name, size)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(os.path.join(FONTS, name), size)
    return _font_cache[k]

def ease_out_cubic(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3

def ease_out_quart(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 4

def ease_in_out_cubic(x):
    x = max(0.0, min(1.0, x))
    return 4*x*x*x if x < 0.5 else 1 - ((-2*x + 2)**3) / 2

def ease_out_back(x, s=1.15):
    x = max(0.0, min(1.0, x))
    c3 = s + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + s * ((x - 1.0) ** 2)

def prog(t, t0, dur):
    return max(0.0, min(1.0, (t - t0) / max(1e-5, dur)))

def tracked_width(draw, text, fnt, tracking):
    return sum(draw.textlength(ch, font=fnt) for ch in text) + tracking * max(0, len(text) - 1)

def draw_tracked(draw, xy, text, fnt, fill, tracking=0, align='center'):
    tw = tracked_width(draw, text, fnt, tracking)
    x, y = xy
    if align == 'center':
        x -= tw / 2.0
    elif align == 'right':
        x -= tw
    cur = x
    for ch in text:
        draw.text((cur, y), ch, font=fnt, fill=fill)
        cur += draw.textlength(ch, font=fnt) + tracking
    return tw

def draw_botanical(draw, cx, cy, scale, color):
    draw.line([(cx, cy - 30*scale), (cx, cy + 30*scale)], fill=color, width=max(2, int(3.5*scale)))
    for side in (-1, 1):
        draw.polygon([
            (cx, cy + 16*scale), (cx + side*18*scale, cy + 8*scale),
            (cx + side*30*scale, cy - 8*scale), (cx + side*22*scale, cy - 18*scale),
            (cx + side*8*scale, cy - 10*scale), (cx, cy + 2*scale),
        ], fill=color)
        draw.polygon([
            (cx, cy + 24*scale), (cx + side*15*scale, cy + 20*scale),
            (cx + side*22*scale, cy + 11*scale), (cx + side*11*scale, cy + 12*scale),
            (cx, cy + 18*scale),
        ], fill=color)
    r = 4.6 * scale
    draw.ellipse([cx - r, cy - 34*scale - r, cx + r, cy - 34*scale + r], fill=color)

def rgba(rgb, a):
    return (rgb[0], rgb[1], rgb[2], int(max(0, min(255, round(a * 255)))))

class VideoClip:
    def __init__(self, path):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        assert self.cap.isOpened(), f'Cannot open {path}'
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.dur = self.n / self.fps
        self.frames = []
        while True:
            ok, fr = self.cap.read()
            if not ok:
                break
            # Store RGB directly at source 1080x1920 to keep RAM lean (~1 GB total? Better: lazy read!)
            self.frames.append(fr)
        self.cap.release()
        print(f'  Clip loaded: {os.path.basename(path)} ({len(self.frames)}f @ {self.fps:.2f}fps, {self.dur:.2f}s)', flush=True)

    def get_4k_rgb(self, src_t):
        # Nearest/smooth frame lookup, clamped safely
        fi = int(round(max(0.0, min(self.dur - 1e-4, src_t)) * self.fps))
        fi = max(0, min(len(self.frames) - 1, fi))
        bgr = self.frames[fi]
        # Clean Lanczos 2x upscale to true 4K 2160x3840 (exact 9:16, ZERO cropping!)
        up = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LANCZOS4)
        return cv2.cvtColor(up, cv2.COLOR_BGR2RGB)

class Seq3D:
    def __init__(self, mode, fps=30):
        self.dir = os.path.join(RENDERS, mode)
        self.files = sorted([f for f in os.listdir(self.dir) if f.endswith('.jpg')])
        assert self.files, f'No rendered frames in {self.dir}'
        self.fps = fps
        self.cache = {}
        print(f'  3D seq ready: {mode} ({len(self.files)} frames)', flush=True)

    def get_4k_rgb(self, local_t):
        fi = int(round(max(0.0, local_t) * self.fps))
        fi = max(0, min(len(self.files) - 1, fi))
        fp = os.path.join(self.dir, self.files[fi])
        bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
        up = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LANCZOS4)
        return cv2.cvtColor(up, cv2.COLOR_BGR2RGB)

# Precompute subtle 4K vertical top & bottom editorial scrim masks (for razor-sharp text contrast over video!)
def make_top_scrim(height_px=980, max_alpha=0.52, rgb=(23, 21, 18)):
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, height_px)[:, None]
    alphas = ((1.0 - ys) ** 1.6) * max_alpha * 255.0
    arr[:height_px, :, 0] = rgb[0]
    arr[:height_px, :, 1] = rgb[1]
    arr[:height_px, :, 2] = rgb[2]
    arr[:height_px, :, 3] = np.clip(alphas, 0, 255).astype(np.uint8)
    return arr

def make_bot_scrim(height_px=1120, max_alpha=0.62, rgb=(23, 21, 18)):
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, height_px)[:, None]
    alphas = (ys ** 1.45) * max_alpha * 255.0
    arr[H - height_px:, :, 0] = rgb[0]
    arr[H - height_px:, :, 1] = rgb[1]
    arr[H - height_px:, :, 2] = rgb[2]
    arr[H - height_px:, :, 3] = np.clip(alphas, 0, 255).astype(np.uint8)
    return arr

TOP_SCRIM = Image.fromarray(make_top_scrim(1020, 0.56), 'RGBA')
BOT_SCRIM = Image.fromarray(make_bot_scrim(1180, 0.60), 'RGBA')
LIGHT_BOT_SCRIM = Image.fromarray(make_bot_scrim(1080, 0.80, C_CREAM), 'RGBA')

# Subtle 2% satin paper grain layer for 3D graphic backgrounds (deterministic seed!)
rng = np.random.default_rng(2026)
GRAIN_SMALL = rng.normal(0, 4.0, (H // 4, W // 4, 1)).astype(np.float32)
GRAIN_4K = cv2.resize(GRAIN_SMALL, (W, H), interpolation=cv2.INTER_NEAREST)[..., None]

# Load VO schedule for clean burned-in subtitles inside Reels safe zone (y ~ 2280..2460 px at 4K)
with open(VO_SCHED) as f:
    VO_LINES = json.load(f)['lines']

# Exploded 3D anchors (in 1080x1920 -> scale x2 for 2160x3840!)
with open(os.path.join(RENDERS, 'exploded_anchors.json')) as f:
    EXPLODED_ANCHORS = json.load(f)

def draw_eyebrow_and_title(draw, eyebrow, title, t_local, y_top=430, dark_text=True, title_size=148, title_font='Fraunces-normal-600.ttf', accent_rule=True, extra_sub=None):
    alpha_e = ease_out_cubic(prog(t_local, 0.08, 0.42))
    alpha_t = ease_out_quart(prog(t_local, 0.18, 0.50))
    dy_e = int((1.0 - alpha_e) * 28)
    dy_t = int((1.0 - alpha_t) * 44)
    col_e = C_GREEN if dark_text else (224, 192, 138)
    col_t = C_INK if dark_text else C_IVORY
    col_s = C_MUTED if dark_text else (238, 231, 217)

    fe = font('Inter-normal-600.ttf', 42)
    draw_tracked(draw, (W//2, y_top + dy_e), eyebrow.upper(), fe, rgba(col_e, alpha_e), tracking=12)

    if accent_rule:
        rw = int(160 * ease_out_cubic(prog(t_local, 0.16, 0.45)))
        if rw > 4:
            draw.line([(W//2 - rw//2, y_top + 74), (W//2 + rw//2, y_top + 74)], fill=rgba(C_AMBER, alpha_e), width=5)

    ft = font(title_font, title_size)
    draw_tracked(draw, (W//2, y_top + 102 + dy_t), title, ft, rgba(col_t, alpha_t), tracking=-2)

    if extra_sub:
        alpha_s = ease_out_cubic(prog(t_local, 0.36, 0.48))
        fs = font('Inter-normal-500.ttf', 52)
        draw_tracked(draw, (W//2, y_top + 102 + title_size + 36 + int((1 - alpha_s)*22)), extra_sub, fs, rgba(col_s, alpha_s), tracking=1)

def draw_caption_bar(overlay, t_global, dark_bg=True, center_y=2475):
    """Crisp editorial subtitles (default y=2475 inside Reels safe band; lower under 3D plinths when specified)."""
    active = None
    for ln in VO_LINES:
        if ln['start'] - 0.05 <= t_global <= ln['end'] + 0.18:
            active = ln
            break
    if not active:
        return
    # Skip subtitle on Beat 10 end card (text already monumental on screen) and Beat 9 price punch
    if t_global >= 44.0 or (36.2 <= t_global < 41.2):
        return
    txt = active['text']
    # Fade in/out gently
    fin = ease_out_cubic(prog(t_global, active['start'] - 0.05, 0.22))
    fout = 1.0 - ease_out_cubic(prog(t_global, active['end'] - 0.08, 0.26))
    a = min(fin, fout)
    if a <= 0.02:
        return
    d = ImageDraw.Draw(overlay)
    fc = font('Inter-normal-500.ttf', 56)
    # Wrap cleanly if wider than 1540 px
    max_w = 1540
    words = txt.split()
    lines = []
    cur = ''
    for w_ in words:
        cand = (cur + ' ' + w_).strip()
        if d.textlength(cand, font=fc) <= max_w:
            cur = cand
        else:
            if cur: lines.append(cur)
            cur = w_
    if cur: lines.append(cur)
    line_h = 74
    block_h = len(lines) * line_h
    cy = center_y - block_h // 2
    # Subtle soft pill backing for readability on bright & busy frames
    widest = max(d.textlength(ln, font=fc) for ln in lines)
    pad_x, pad_y = 48, 28
    bg_col = (23, 21, 18) if dark_bg else (253, 251, 246)
    txt_col = C_IVORY if dark_bg else C_INK
    d.rounded_rectangle(
        [W//2 - widest/2 - pad_x, cy - pad_y, W//2 + widest/2 + pad_x, cy + block_h + pad_y - 12],
        radius=24, fill=rgba(bg_col, a * (0.62 if dark_bg else 0.78))
    )
    for i, ln in enumerate(lines):
        draw_tracked(d, (W//2, cy + i * line_h), ln, fc, rgba(txt_col, a), tracking=0)

def make_end_card_base():
    img = Image.new('RGB', (W, H), C_GREEN)
    arr = np.asarray(img, dtype=np.float32)
    # Subtle radial warmth lift around center
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.sqrt(((xx - W/2)/(W*0.75))**2 + ((yy - H*0.44)/(H*0.50))**2)
    lift = np.clip(1.0 - dist, 0, 1) * 14.0
    arr[..., 0] = np.clip(arr[..., 0] + lift * 0.8 + GRAIN_4K[..., 0] * 0.55, 0, 255)
    arr[..., 1] = np.clip(arr[..., 1] + lift * 1.0 + GRAIN_4K[..., 0] * 0.55, 0, 255)
    arr[..., 2] = np.clip(arr[..., 2] + lift * 0.7 + GRAIN_4K[..., 0] * 0.55, 0, 255)
    return arr.astype(np.uint8)

def render_beat(beat_id, t_global, clips, seqs, end_base):
    """Return RGB uint8 numpy array (H, W, 3) for the given beat at global time t_global."""
    if beat_id == 1:
        # 0.00 - 3.50s: Hook macro swirl -> lid twist -> smiling host holding branded jar!
        tl = t_global - 0.0
        rgb = clips['hook'].get_4k_rgb(tl * (3.95 / 3.50))
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        # Subtle warm center dim during stamp (0..1.7s) so ivory wordmark reads like cinema!
        dim_a = (1.0 - ease_out_cubic(prog(tl, 1.45, 0.55))) * 0.34
        if dim_a > 0.01:
            dim = Image.new('RGBA', (W, H), rgba(C_INK, dim_a))
            ov = Image.alpha_composite(ov, dim)
        d = ImageDraw.Draw(ov)
        # Logo stamp animation (0.0 -> 1.85s)
        vis = (1.0 - ease_out_cubic(prog(tl, 1.45, 0.42)))
        if vis > 0.01:
            enter = ease_out_quart(prog(tl, 0.0, 0.58))
            trk = int(74 - 40 * enter)  # tracking locks tight!
            y_mark = H // 2 - 260 + int((1.0 - enter) * 32)
            draw_botanical(d, W // 2, y_mark, 3.2 * (0.86 + 0.14 * enter), rgba(C_CREAM, vis))
            f_wm = font('Fraunces-normal-600.ttf', 228)
            draw_tracked(d, (W // 2, H // 2 - 90 + int((1.0 - enter) * 28)), 'NUTTORA', f_wm, rgba(C_IVORY, vis), tracking=trk)
            rw = int(420 * ease_out_cubic(prog(tl, 0.25, 0.45)))
            if rw > 4:
                d.line([(W//2 - rw//2, H//2 + 190), (W//2 + rw//2, H//2 + 190)], fill=rgba(C_AMBER, vis), width=7)
            f_sub = font('Inter-normal-600.ttf', 48)
            draw_tracked(d, (W // 2, H // 2 + 230), 'PEANUT BUTTER', f_sub, rgba(C_CREAM, vis * 0.92), tracking=16)
        draw_caption_bar(ov, t_global, dark_bg=True)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 2:
        # 3.50 - 7.50s: Product's 3D view (Three.js studio turntable!)
        tl = t_global - 3.50
        rgb = seqs['turntable'].get_4k_rgb(tl)
        rgb = np.clip(rgb.astype(np.float32) + GRAIN_4K * 0.45, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, '360° Product View', 'Crafted to stand out.', tl, y_top=430, dark_text=True, title_size=132,
                               extra_sub='350 g clear glass  ·  Matte forest lid')
        draw_caption_bar(ov, t_global, dark_bg=False, center_y=3340)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 3:
        # 7.50 - 13.00s: In-depth exploded packaging design with EXACT 3D projected callouts!
        tl = t_global - 7.50
        rgb = seqs['exploded'].get_4k_rgb(tl)
        rgb = np.clip(rgb.astype(np.float32) + GRAIN_4K * 0.45, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, 'In-Depth Design', 'Built in every layer.', tl, y_top=260, dark_text=True, title_size=122)

        fi = str(max(0, min(164, int(round(tl * 30)))))
        anc = EXPLODED_ANCHORS.get(fi, EXPLODED_ANCHORS[sorted(EXPLODED_ANCHORS.keys())[-1]])
        # Scale 1080x1920 anchor -> 2160x3840 exact x2!
        callouts = [
            ('lid',   0.65, 1620, 'MATTE FOREST LID',     'Knurled metal · embossed seal', 'right'),
            ('seal',  1.45,  540, 'FRESHNESS SEAL',       'Tamper-evident foil barrier',   'left'),
            ('label', 2.40, 1640, 'COTTON-PAPER LABEL',   'Tactile matte · Fraunces type', 'right'),
            ('glass', 3.15,  520, 'CLEAR GLASS JAR',      'Heavy base · 350 g recyclable', 'left'),
        ]
        f_ch = font('Inter-normal-600.ttf', 38)
        f_cb = font('Inter-normal-400.ttf', 34)
        for key, t_in, label_x, head, body, side in callouts:
            a = ease_out_cubic(prog(tl, t_in, 0.45))
            if a <= 0.02 or key not in anc:
                continue
            ax = anc[key]['x'] * 2.0
            ay = anc[key]['y'] * 2.0
            # Shift label dot to right edge of floating cylinder so leader line never crosses NUTTORA wordmark!
            if key == 'label':
                ax = min(W - 350, ax + 505)
                tx, ty = 1560, min(2140, ay - 260)
            elif key == 'glass':
                tx, ty = 600, min(2140, ay - 360)
            elif key == 'lid':
                tx, ty = 1480, max(880, ay + 10)
            else:  # seal
                tx, ty = 640, max(1240, ay - 20)
            # Anchor dot + leader line animating from anchor to text!
            r = 12
            d.ellipse([ax - r, ay - r, ax + r, ay + r], fill=rgba(C_AMBER, a))
            d.ellipse([ax - 22, ay - 22, ax + 22, ay + 22], outline=rgba(C_AMBER, a * 0.55), width=4)
            ex = ax + (tx - ax) * a
            ey = ay + (ty - ay) * a
            d.line([(ax, ay), (ex, ey)], fill=rgba(C_GREEN, a), width=5)
            # Small horizontal underline under label
            box_w = 500
            if side == 'right':
                lx0 = tx + 18
                lx1 = min(W - 100, lx0 + box_w)
                d.line([(ex, ey), (lx1, ey)], fill=rgba(C_GREEN, a * 0.75), width=3)
                d.text((lx0, ey - 54), head, font=f_ch, fill=rgba(C_INK, a))
                d.text((lx0, ey + 14), body, font=f_cb, fill=rgba(C_MUTED, a))
            else:
                lx1 = tx - 18
                lx0 = max(100, lx1 - box_w)
                d.line([(lx0, ey), (ex, ey)], fill=rgba(C_GREEN, a * 0.75), width=3)
                hw = d.textlength(head, font=f_ch)
                bw = d.textlength(body, font=f_cb)
                d.text((lx1 - hw, ey - 54), head, font=f_ch, fill=rgba(C_INK, a))
                d.text((lx1 - bw, ey + 14), body, font=f_cb, fill=rgba(C_MUTED, a))

        draw_caption_bar(ov, t_global, dark_bg=False, center_y=3430)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 4:
        # 13.00 - 17.50s: Overall product view — host holds branded jar!
        tl = t_global - 13.00
        rgb = clips['host_jar'].get_4k_rgb(tl * (4.90 / 4.50))
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.alpha_composite(Image.new('RGBA', (W, H), (0, 0, 0, 0)), TOP_SCRIM)
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, 'Overall View', 'Made for real mornings.', tl, y_top=360, dark_text=False, title_size=126)
        draw_caption_bar(ov, t_global, dark_bg=True)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 5:
        # 17.50 - 21.50s: Product Description 1 — slow-mo roasted peanuts tumbling into bowl! (trim 1.25s..5.0s)
        tl = t_global - 17.50
        src_t = 1.25 + tl * (3.70 / 4.00)
        rgb = clips['peanuts'].get_4k_rgb(src_t)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.alpha_composite(Image.new('RGBA', (W, H), (0, 0, 0, 0)), TOP_SCRIM)
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, 'Pure Ingredients', 'Small-batch roasted.', tl, y_top=400, dark_text=False, title_size=136,
                               extra_sub='Zero palm oil  ·  Zero artificial flavours')
        draw_caption_bar(ov, t_global, dark_bg=True)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 6:
        # 21.50 - 26.30s: Product Description 2 — glossy spoon lift & sourdough spread with branded jar!
        tl = t_global - 21.50
        src_t = 0.20 + tl * (4.75 / 4.80)
        rgb = clips['spread'].get_4k_rgb(src_t)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.alpha_composite(Image.new('RGBA', (W, H), (0, 0, 0, 0)), TOP_SCRIM)
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, 'Texture & Balance', 'Silky, never heavy.', tl, y_top=380, dark_text=False, title_size=136,
                               extra_sub='Naturally sweetened  ·  Effortless spread')
        draw_caption_bar(ov, t_global, dark_bg=True)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 7:
        # 26.30 - 30.80s: Product Description 3 — overhead 3 ceramic bowls swirled left -> center -> right!
        tl = t_global - 26.30
        src_t = 0.35 + tl * (4.45 / 4.50)
        rgb = clips['bowls'].get_4k_rgb(src_t)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.alpha_composite(Image.new('RGBA', (W, H), (0, 0, 0, 0)), Image.fromarray(make_top_scrim(860, 0.42, C_CREAM), 'RGBA'))
        d = ImageDraw.Draw(ov)
        draw_eyebrow_and_title(d, 'Three Signature Flavours', 'Pick your swirl.', tl, y_top=390, dark_text=True, title_size=132)
        # Dynamic left/center/right chips aligned underneath each bowl!
        # In 4e13438f, bowls sit horizontally across the middle (~y=1920..2200 at 4K)
        chips = [
            (360,  'Classic\nCreamy', 0.45, 1.75, C_AMBER),
            (1080, 'Dark\nCrunch',    1.65, 2.95, (92, 52, 34)),
            (1800, 'Jaggery\nGold',   2.85, 4.50, (158, 102, 24)),
        ]
        f_vl = font('Fraunces-normal-600.ttf', 54)
        for cx, label, t0, t1, dot_col in chips:
            on = 1.0 if (t0 <= tl <= t1 + 1.8) else 0.38
            pop = ease_out_back(prog(tl, t0, 0.38)) if tl >= t0 else 0.0
            scale_y = int((1.0 - min(1.0, pop)) * 22)
            cy = 2230 + scale_y
            bg_a = 0.90 if (t0 <= tl <= t1) else 0.58
            d.rounded_rectangle([cx - 210, cy - 18, cx + 210, cy + 168], radius=22,
                                fill=rgba(C_IVORY if bg_a > 0.7 else C_CREAM, bg_a * on),
                                outline=rgba(dot_col, 0.95 if (t0 <= tl <= t1) else 0.35), width=6)
            d.ellipse([cx - 18, cy - 36, cx + 18, cy], fill=rgba(dot_col, min(1.0, on + 0.2)))
            lines = label.split('\n')
            for i, ln in enumerate(lines):
                draw_tracked(d, (cx, cy + 16 + i * 64), ln, f_vl, rgba(C_INK, min(1.0, on + 0.15)), tracking=0)
        draw_caption_bar(ov, t_global, dark_bg=False)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 8:
        # 30.80 - 36.20s: Full 3-jar studio lineup + monumental NUTTORA Peanut Butter reveal!
        tl = t_global - 30.80
        rgb = seqs['lineup'].get_4k_rgb(tl)
        rgb = np.clip(rgb.astype(np.float32) + GRAIN_4K * 0.45, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        a0 = ease_out_cubic(prog(tl, 0.08, 0.45))
        a1 = ease_out_quart(prog(tl, 0.28, 0.55))
        a2 = ease_out_quart(prog(tl, 0.58, 0.55))
        draw_tracked(d, (W//2, 430 + int((1-a0)*24)), 'THREE SPREADS  ·  ONE HONEST NAME',
                     font('Inter-normal-600.ttf', 42), rgba(C_GREEN, a0), tracking=12)
        draw_tracked(d, (W//2, 515 + int((1-a1)*42)), 'NUTTORA',
                     font('Fraunces-normal-600.ttf', 206), rgba(C_INK, a1), tracking=int(26 + (1-a1)*20))
        draw_tracked(d, (W//2, 745 + int((1-a2)*36)), 'Peanut Butter',
                     font('Fraunces-italic-500.ttf', 152), rgba(C_AMBER, a2), tracking=-2)

        # Clean variant names centered directly above each jar lid (zero overlap with jars or captions!)
        a3 = ease_out_cubic(prog(tl, 0.95, 0.45))
        f_vn = font('Inter-normal-600.ttf', 38)
        for vx, vn in [(430, 'DARK CRUNCH'), (1080, 'CLASSIC CREAMY'), (1730, 'JAGGERY GOLD')]:
            draw_tracked(d, (vx, 1270 + int((1-a3)*20)), vn, f_vn, rgba(C_GREEN, a3), tracking=5)
            d.line([(vx - 110, 1326), (vx + 110, 1326)], fill=rgba(C_AMBER, a3 * 0.8), width=4)

        draw_caption_bar(ov, t_global, dark_bg=False, center_y=3200)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    elif beat_id == 9:
        # 36.20 - 41.20s: Launch & Launching Price — ₹299 / 350 g Concept Pitch!
        tl = t_global - 36.20
        rgb = seqs['launch_hero'].get_4k_rgb(tl)
        rgb = np.clip(rgb.astype(np.float32) + GRAIN_4K * 0.45, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, 'RGB').convert('RGBA')
        ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        a_badge = ease_out_cubic(prog(tl, 0.08, 0.42))
        a_price = ease_out_back(prog(tl, 0.48, 0.58), s=1.05)
        a_op    = ease_out_quart(prog(tl, 0.42, 0.35))
        a_sub   = ease_out_cubic(prog(tl, 0.90, 0.45))

        # Green ribbon badge
        bw, bh = 740, 96
        by = 440 + int((1 - a_badge) * -28)
        d.rounded_rectangle([W//2 - bw//2, by, W//2 + bw//2, by + bh], radius=16, fill=rgba(C_GREEN, a_badge))
        draw_tracked(d, (W//2, by + 26), 'LAUNCH OFFER', font('Inter-normal-600.ttf', 40), rgba(C_IVORY, a_badge), tracking=16)

        # Monumental ₹299 reveal
        f_p = font('Fraunces-normal-600.ttf', int(320 * (0.86 + 0.14 * a_price)))
        # Measure vertically centered at y=690
        draw_tracked(d, (W//2, 620 + int((1 - a_op) * 50)), '₹299', f_p, rgba(C_INK, a_op), tracking=-6)

        # Amber divider + weight + crisp slogan tag
        rw = int(680 * ease_out_cubic(prog(tl, 0.72, 0.45)))
        if rw > 4:
            d.line([(W//2 - rw//2, 995), (W//2 + rw//2, 995)], fill=rgba(C_AMBER, a_sub), width=7)

        draw_tracked(d, (W//2, 1035), '350 g JAR   ·   LAUNCHING PRICE',
                     font('Inter-normal-600.ttf', 46), rgba(C_GREEN, a_sub), tracking=8)
        draw_tracked(d, (W//2, 1120), 'Purely Roasted. Honestly Spread.',
                     font('Fraunces-italic-500.ttf', 48), rgba(C_MUTED, a_sub), tracking=0)
        return np.asarray(Image.alpha_composite(img, ov).convert('RGB'))

    else:
        # 41.20 - 48.00s: Beat 10 Conclusion — smiling host + branded jar (41.2..44.3) -> #2f4a3a end card (44.3..48.0)!
        tl = t_global - 41.20
        host_end = 3.10
        blend = ease_in_out_cubic(prog(tl, host_end - 0.50, 0.55))

        if blend < 0.999:
            rgb_h = clips['signoff'].get_4k_rgb(1.40 + tl * (3.50 / 3.15))
            img_h = Image.fromarray(rgb_h, 'RGB').convert('RGBA')
            ov_h = Image.alpha_composite(Image.new('RGBA', (W, H), (0, 0, 0, 0)), TOP_SCRIM)
            dh = ImageDraw.Draw(ov_h)
            draw_eyebrow_and_title(dh, 'Purely Roasted', 'Honestly Spread.', tl, y_top=380, dark_text=False, title_size=142, extra_sub='Nuttora Peanut Butter')
            draw_caption_bar(ov_h, t_global, dark_bg=True)
            arr_h = np.asarray(Image.alpha_composite(img_h, ov_h).convert('RGB'), dtype=np.float32)
        else:
            arr_h = None

        if blend > 0.001:
            ec = Image.fromarray(end_base.copy(), 'RGB').convert('RGBA')
            de = ImageDraw.Draw(ec)
            te = max(0.0, tl - (host_end - 0.35))
            a1 = ease_out_cubic(prog(te, 0.10, 0.55))
            a2 = ease_out_quart(prog(te, 0.25, 0.65))
            a3 = ease_out_cubic(prog(te, 0.55, 0.60))

            cy = H // 2 - 220
            draw_botanical(de, W // 2, cy - 170, 3.8 * (0.90 + 0.10 * a1), rgba(C_CREAM, a1))
            draw_tracked(de, (W // 2, cy + int((1 - a2) * 32)), 'NUTTORA',
                         font('Fraunces-normal-600.ttf', 228), rgba(C_IVORY, a2), tracking=int(28 + (1 - a2) * 26))
            draw_tracked(de, (W // 2, cy + 270 + int((1 - a2) * 24)), 'Peanut Butter',
                         font('Fraunces-italic-500.ttf', 124), rgba((224, 178, 108), a2), tracking=0)
            rw = int(420 * ease_out_cubic(prog(te, 0.45, 0.55)))
            if rw > 4:
                de.line([(W//2 - rw//2, cy + 455), (W//2 + rw//2, cy + 455)], fill=rgba(C_AMBER, a3), width=6)
            draw_tracked(de, (W // 2, cy + 510), 'Purely Roasted. Honestly Spread.',
                         font('Fraunces-italic-500.ttf', 62), rgba(C_CREAM, a3), tracking=1)
            draw_tracked(de, (W // 2, cy + 635), 'nuttora.com   ·   ₹299 / 350 g',
                         font('Inter-normal-600.ttf', 44), rgba((216, 204, 180), a3), tracking=6)
            arr_e = np.asarray(ec.convert('RGB'), dtype=np.float32)
        else:
            arr_e = None

        if arr_h is None:
            return arr_e.astype(np.uint8)
        if arr_e is None:
            return arr_h.astype(np.uint8)
        return np.clip(arr_h * (1.0 - blend) + arr_e * blend, 0, 255).astype(np.uint8)

BEATS = [
    (1,  0.00,  3.50),
    (2,  3.50,  7.50),
    (3,  7.50, 13.00),
    (4, 13.00, 17.50),
    (5, 17.50, 21.50),
    (6, 21.50, 26.30),
    (7, 26.30, 30.80),
    (8, 30.80, 36.20),
    (9, 36.20, 41.20),
    (10, 41.20, 48.00),
]
XDISS = 0.28

def get_frame(t, clips, seqs, end_base):
    # Find active beat + optional clean cross-dissolve from previous beat
    for i, (bid, t0, t1) in enumerate(BEATS):
        if t0 <= t < t1 or (i == len(BEATS) - 1 and t >= t0):
            cur = render_beat(bid, t, clips, seqs, end_base)
            if i > 0 and (t - t0) < XDISS:
                prev_bid = BEATS[i - 1][0]
                prev = render_beat(prev_bid, t, clips, seqs, end_base)
                a = ease_in_out_cubic((t - t0) / XDISS)
                return np.clip(prev.astype(np.float32)*(1 - a) + cur.astype(np.float32)*a, 0, 255).astype(np.uint8)
            return cur
    return render_beat(10, t, clips, seqs, end_base)

def main():
    print('Loading clips & 3D renders...', flush=True)
    clips = {
        'hook':     VideoClip(os.path.join(BRANDED, '01_hook_branded.mp4')),
        'host_jar': VideoClip(os.path.join(BRANDED, '04_host_jar_branded.mp4')),
        'peanuts':  VideoClip(os.path.join(SRC_AI,  'Golden_peanuts_tumbling_into_bowl_dead1185_1080p.mp4')),
        'spread':   VideoClip(os.path.join(BRANDED, '06_spread_branded.mp4')),
        'bowls':    VideoClip(os.path.join(SRC_AI,  'Peanut_butter_bowls_food_commercial_4e13438f_1080p.mp4')),
        'signoff':  VideoClip(os.path.join(BRANDED, '10_signoff_branded.mp4')),
    }
    seqs = {
        'turntable':   Seq3D('turntable'),
        'exploded':    Seq3D('exploded'),
        'lineup':      Seq3D('lineup'),
        'launch_hero': Seq3D('launch_hero'),
    }
    end_base = make_end_card_base()

    print(f'Encoding 4K 2160x3840 @ {FPS}fps ({TOTAL_FRAMES} frames) -> {OUT_MP4}', flush=True)
    cmd = [
        FFMPEG, '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{W}x{H}', '-pix_fmt', 'rgb24', '-r', str(FPS),
        '-i', '-',
        '-i', AUDIO,
        '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '17',
        '-profile:v', 'high', '-level:v', '5.2',
        '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-c:a', 'aac', '-b:a', '256k', '-ar', '48000',
        '-shortest', '-movflags', '+faststart',
        OUT_MP4
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    # Save QA contact-sheet frames across all 10 beats!
    qa_times = [0.8, 2.5, 5.5, 11.0, 15.2, 19.5, 24.0, 28.5, 33.8, 38.6, 42.8, 46.2]
    qa_set = {int(round(qt * FPS)): qt for qt in qa_times}
    qa_imgs = []

    for fi in range(TOTAL_FRAMES):
        t = fi / float(FPS)
        rgb = get_frame(t, clips, seqs, end_base)
        proc.stdin.write(rgb.tobytes())
        if fi in qa_set:
            small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (360, 640), interpolation=cv2.INTER_AREA)
            cv2.putText(small, f't={qa_set[fi]:.1f}s', (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            qa_imgs.append(small)
        if fi % 90 == 0 or fi == TOTAL_FRAMES - 1:
            print(f'  frame {fi+1}/{TOTAL_FRAMES} ({t:.1f}s)', flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', 'ignore')
    proc.wait()
    assert proc.returncode == 0, f'FFmpeg error:\n{err[-1200:]}'

    # Save 4x3 12-frame QA contact sheet!
    rows = [np.hstack(qa_imgs[i:i+4]) for i in range(0, len(qa_imgs), 4)]
    sheet = np.vstack(rows)
    qa_path = os.path.join(ROOT, 'assets', 'debug', 'final_4k_contact_sheet.jpg')
    cv2.imwrite(qa_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f'SUCCESS -> {OUT_MP4} ({os.path.getsize(OUT_MP4)/1024/1024:.2f} MB)', flush=True)
    print(f'QA SHEET -> {qa_path}', flush=True)

if __name__ == '__main__':
    main()

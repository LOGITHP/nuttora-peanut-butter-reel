import os, subprocess, math
import cv2, numpy as np
from scipy.interpolate import PchipInterpolator
import imageio_ffmpeg

ROOT = r'c:\Users\logit\Downloads\Dhana\nuttora-reel'
SRC_DIR = r'C:\Users\logit\Downloads\Dhana\AI clips'
OUT_DIR = os.path.join(ROOT, 'assets', 'clips_branded')
DBG_DIR = os.path.join(ROOT, 'assets', 'debug')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DBG_DIR, exist_ok=True)

WRAP_PATH = os.path.join(ROOT, 'assets', 'labels', 'classic_creamy_wrap.png')
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Visible cylindrical arc half-angle (matches standard telephoto jar close-up perspective)
THETA_MAX_DEG = 75.0


def load_label():
    """Slice pure front panel + generous cream wings (no side text) and compute paper baseline BGR."""
    img = cv2.imread(WRAP_PATH, cv2.IMREAD_COLOR)
    assert img is not None, f'Missing {WRAP_PATH}'
    h, w = img.shape[:2]
    # Left side panel ink ends at x=380; right side panel ink starts at x=1593.
    # Center front panel hairline box is ~650..1398; NUTTORA wordmark ink is 722..1327.
    # Extend clean cream wings seamlessly (keeping exact top/bottom green+amber stripes)
    # so the unrolled typography preserves natural, un-stretched proportions while keeping
    # generous cream margins around the front box and NUTTORA dead-center!
    core = img[:, 430:1618].copy()  # 1188 x 1024 (100% pure cream outside front box)
    # Mirror-sample 130px pure cream bands from inner wings (x=430..560 and 1488..1618)
    wing_l = img[:, 430:560][:, ::-1].copy()
    wing_r = img[:, 1488:1618][:, ::-1].copy()
    full = np.hstack([wing_l, core, wing_r])  # 1448 x 1024 (ratio 1.414)
    # Measure exact clean paper base BGR from blank cream margin
    paper_patch = core[120:900, 10:150]
    paper_bgr = np.median(paper_patch.reshape(-1, 3), axis=0).astype(np.float32)
    return full, paper_bgr


def build_interpolator(kfs):
    """Build smooth, zero-overshoot PCHIP interpolators for (TL, TR, BR, BL, bow_top, bow_bot)."""
    fs = np.array([k[0] for k in kfs], dtype=np.float64)
    pts = np.array([k[1] for k in kfs], dtype=np.float64)  # (K, 4, 2)
    bt = np.array([k[2] for k in kfs], dtype=np.float64)
    bb = np.array([k[3] for k in kfs], dtype=np.float64)

    if len(kfs) == 1:
        def eval_const(fi):
            return pts[0].astype(np.float32), float(bt[0]), float(bb[0])
        return eval_const

    if len(kfs) == 2:
        def eval_lin(fi):
            t = np.clip((fi - fs[0]) / max(1e-6, fs[1] - fs[0]), 0.0, 1.0)
            c = ((1.0 - t) * pts[0] + t * pts[1]).astype(np.float32)
            return c, float((1.0 - t) * bt[0] + t * bt[1]), float((1.0 - t) * bb[0] + t * bb[1])
        return eval_lin

    p_pts = [[PchipInterpolator(fs, pts[:, i, j]) for j in range(2)] for i in range(4)]
    p_bt = PchipInterpolator(fs, bt)
    p_bb = PchipInterpolator(fs, bb)

    def eval_kf(fi):
        f_cl = float(np.clip(fi, fs[0], fs[-1]))
        c = np.array([[p_pts[i][0](f_cl), p_pts[i][1](f_cl)] for i in range(4)], dtype=np.float32)
        return c, float(p_bt(f_cl)), float(p_bb(f_cl))

    return eval_kf


def compute_occluder_mask_uv(orig_uv_bgr, un_grid, vn_grid, clip_mode='default'):
    """
    Occlusion-only mask in unwarped cylinder UV space (1.0 = visible label, 0.0 = occluder).
    Assumes the ENTIRE projected curved cylinder quad is cream label paper — including
    heavily shaded right-side paper (L=109..145, a=135..138, b=154..160, Cr=148..151) —
    and ONLY punches out genuine foreground occluders (fingers/hands/nails, leaning green lid,
    or stray 1-2px peanut butter fringe at the extreme top/bottom boundary).
    """
    lab = cv2.cvtColor(orig_uv_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    yc = cv2.cvtColor(orig_uv_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    Cr = yc[..., 1]
    b_minus_a = b - a

    # 1) Warm skin / fingers / sunlit fingernails (never triggers on shaded cream where a<=138, b-a>=18, Cr<=151)
    skin = (
        ((a >= 139.5) & (Cr >= 152.5))
        | ((a >= 138.8) & (b_minus_a < 16.2))
        | (a >= 141.2)
    )

    # 2) Dark shadowed creases/knuckles & dark metallic forest-green lid
    dark = (L < 90.0) | ((L < 104.0) & (a < 133.5))
    green_lid = (a < 123.8) | (b < 137.0)

    occ = skin | dark | green_lid

    if clip_mode == 'spread_lid':
        # 825b9517: leaning metallic green lid hugs left edge, fingers hug right edge
        # Also catch glossy neutral/cool rim reflections on the leaning lid (u < 0.14)
        lid_rim = (un_grid < 0.13) & ((b < 144.0) | (Cr < 138.0) | (L < 102.0) | (a < 127.0))
        occ = occ | lid_rim

    # 3) Tiny outer top/bottom PB rim safety check (only outer 5% band, avoids touching center!)
    edge_band = (vn_grid < 0.045) | (vn_grid > 0.955)
    pb_rim = edge_band & (a >= 138.2) & (b >= 159.0) & (Cr >= 152.0)
    occ = occ | pb_rim

    # Note: pixels outside camera frame (pure black padding when jar pans off left on 825b9517)
    # are naturally handled by dark mask, and we'll clip to image bounds anyway.

    occ_u8 = occ.astype(np.uint8) * 255
    # Clean tiny isolated 1-2px sensor speckles without eating thin finger gaps
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    occ_u8 = cv2.morphologyEx(occ_u8, cv2.MORPH_OPEN, k3)
    occ_u8 = cv2.morphologyEx(occ_u8, cv2.MORPH_CLOSE, k3)

    # Keep only occluder blobs that are non-trivial (>= 12 px) so JPEG noise never punches pinholes
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(occ_u8, 8)
    clean_occ = np.zeros_like(occ_u8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            clean_occ[lbl == i] = 255

    # Only keep occluders near edges / skin / lid if tiny; large ones kept anywhere
    vis_mask = (clean_occ == 0).astype(np.float32)
    return vis_mask


def estimate_jar_lighting_uv(orig_uv_bgr, vis_mask):
    """
    Estimate the smooth blank-cream-paper lighting field P_jar(u, v) in cylinder UV space
    using ONLY unoccluded clean cream pixels. Extrapolates smoothly across finger-occluded
    edges (e.g. 825b9517 right side) so there are ZERO blotchy seams anywhere on the label.
    """
    uh, uw = vis_mask.shape
    # Slightly erode visible mask when sampling color so finger boundary bounce/blur never bleeds in
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    safe = (cv2.erode((vis_mask > 0.5).astype(np.uint8), k_er) > 0)

    # Also filter out any borderline dark/red pixels from the lighting estimate itself
    lab = cv2.cvtColor(orig_uv_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    safe &= (lab[..., 0] > 98.0) & (lab[..., 1] < 138.8) & (lab[..., 2] > 139.0)

    img_f = orig_uv_bgr.astype(np.float32)

    # Step 1: Robust 1D horizontal gradient G(u) from per-column medians of safe cream pixels
    col_valid = np.zeros(uw, dtype=bool)
    col_bgr = np.zeros((uw, 3), dtype=np.float32)
    for x in range(uw):
        m = safe[:, x]
        if np.sum(m) >= max(8, int(0.16 * uh)):
            col_bgr[x] = np.median(img_f[m, x], axis=0)
            col_valid[x] = True

    xs = np.arange(uw, dtype=np.float32)
    if np.sum(col_valid) >= 6:
        vx = xs[col_valid]
        for ch in range(3):
            # Extrapolate occluded far-right/left columns with gentle clamped linear trend
            vals = col_bgr[col_valid, ch]
            interp = np.interp(xs, vx, vals)
            col_bgr[:, ch] = interp
        # Smooth horizontally (cylinder shading is physically smooth)
        col_bgr = cv2.GaussianBlur(col_bgr[None, :, :], (0, 0), sigmaX=max(4.0, uw * 0.045), sigmaY=0.5)[0]
    else:
        col_bgr[:] = np.array([150.0, 185.0, 205.0], dtype=np.float32)

    base_field = np.tile(col_bgr[None, :, :], (uh, 1, 1))

    # Step 2: Add low-frequency 2D residual (captures subtle top-to-bottom table bounce / overhead light)
    resid = (img_f - base_field) * safe[..., None].astype(np.float32)
    w_f = safe.astype(np.float32)
    sx, sy = max(6.0, uw * 0.09), max(6.0, uh * 0.16)
    num_r = cv2.GaussianBlur(resid, (0, 0), sigmaX=sx, sigmaY=sy)
    den_r = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sx, sigmaY=sy)[..., None]
    smooth_r = np.where(den_r > 0.08, num_r / np.maximum(0.08, den_r), 0.0)
    # Clamp residual so a tiny missed edge never creates a local dark patch
    smooth_r = np.clip(smooth_r, -28.0, 28.0)

    return np.clip(base_field + smooth_r, 42.0, 252.0)


def render_cylinder_frame(frame_bgr, corners, bow_top, bow_bot, label_bgr, paper_bgr,
                          clip_mode='default', blur_sigma=0.50):
    """
    Exact curved-cylinder forward/inverse composite:
    1) Inverse-map frame region into cylinder UV space (exact inverse of cosine cylinder arc!).
    2) Compute occlusion-only mask & seamless illumination field in UV space.
    3) Light the crisp label texture with exact jar luminance & warm-to-cool horizontal falloff.
    4) Remap lit label + feathered occlusion alpha cleanly back onto the 1080x1920 frame.
    """
    H, W = frame_bgr.shape[:2]
    tl, tr, br, bl = corners.astype(np.float32)

    w_px = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    h_px = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    if w_px < 20 or h_px < 20:
        return frame_bgr

    # Unit down axis matching jar roll angle
    down_vec = 0.5 * ((bl - tl) + (br - tr))
    n_down = down_vec / max(1e-5, np.linalg.norm(down_vec))

    # Cylinder UV grid resolution (~1.4x screen px for razor-sharp resampling)
    uw = max(160, int(round(w_px * 1.4)))
    vh = max(120, int(round(h_px * 1.4)))

    # 1) Build forward map from cylinder UV (u, v) in [0..1] -> frame (x, y)
    # Exact parallel cylinder geometry with curved top/bottom cosine arcs:
    tmax = math.radians(THETA_MAX_DEG)
    sin_tmax = math.sin(tmax)
    cos_tmax = math.cos(tmax)
    us = np.linspace(0.0, 1.0, uw, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, vh, dtype=np.float32)
    th = np.arcsin(np.clip((2.0 * us - 1.0) * sin_tmax, -1.0, 1.0))
    basis = ((np.cos(th) - cos_tmax) / (1.0 - cos_tmax)).astype(np.float32)  # 0 at edges, 1 at center

    # Top and bottom 3D-projected curves in frame space
    top_xy = (1.0 - us[:, None]) * tl[None, :] + us[:, None] * tr[None, :] + (basis * bow_top * w_px)[:, None] * n_down[None, :]
    bot_xy = (1.0 - us[:, None]) * bl[None, :] + us[:, None] * br[None, :] + (basis * bow_bot * w_px)[:, None] * n_down[None, :]

    # UV -> frame coords (vh, uw, 2)
    fwd_xy = (1.0 - vs[:, None, None]) * top_xy[None, :, :] + vs[:, None, None] * bot_xy[None, :, :]
    fwd_x = fwd_xy[..., 0].astype(np.float32)
    fwd_y = fwd_xy[..., 1].astype(np.float32)

    # Sample original frame into cylinder UV space (for occlusion + exact lighting!)
    orig_uv = cv2.remap(frame_bgr, fwd_x, fwd_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    in_frame = (fwd_x >= 0) & (fwd_x <= W - 1) & (fwd_y >= 0) & (fwd_y <= H - 1)

    un_grid = np.tile(us[None, :], (vh, 1))
    vn_grid = np.tile(vs[:, None], (1, uw))

    vis_uv = compute_occluder_mask_uv(orig_uv, un_grid, vn_grid, clip_mode=clip_mode)
    vis_uv *= in_frame.astype(np.float32)

    # Compute smooth real blank-paper lighting field in UV space
    jar_light_uv = estimate_jar_lighting_uv(orig_uv, vis_uv)

    # 2) Sample label texture with true cylindrical angle foreshortening (linear in theta!)
    lh, lw = label_bgr.shape[:2]
    u_tex = (th / tmax) * 0.5 + 0.5  # maps [-tmax, +tmax] linearly onto [0, 1] of label slice
    v_tex = vs  # crisp edge-to-edge top/bottom green+amber stripes
    lx = np.tile((u_tex * (lw - 1))[None, :], (vh, 1)).astype(np.float32)
    ly = np.tile((v_tex * (lh - 1))[:, None], (1, uw)).astype(np.float32)
    lbl_uv = cv2.remap(label_bgr, lx, ly, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # Optional subtle optical softness matching camera lens / motion blur
    if blur_sigma > 0.05:
        lbl_uv = cv2.GaussianBlur(lbl_uv, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # Photorealistic lighting multiply + gentle ambient ink scatter so dark ink sits *in* the cotton paper
    gain = jar_light_uv / np.maximum(30.0, paper_bgr[None, None, :])
    lit_uv = lbl_uv * gain
    # Tiny 3.0% ambient scatter lift only on dark inks (preserves crisp contrast + sunlight realism!)
    lit_uv = lit_uv * 0.97 + jar_light_uv * 0.03
    lit_uv = np.clip(lit_uv, 0.0, 255.0)

    # 3) Build exact inverse mapping inside bounding box on frame (pixel-exact anti-aliased edges!)
    all_x = np.concatenate([top_xy[:, 0], bot_xy[:, 0]])
    all_y = np.concatenate([top_xy[:, 1], bot_xy[:, 1]])
    px0 = max(0, int(np.floor(all_x.min())) - 4)
    py0 = max(0, int(np.floor(all_y.min())) - 4)
    px1 = min(W, int(np.ceil(all_x.max())) + 4)
    py1 = min(H, int(np.ceil(all_y.max())) + 4)
    pw, ph = px1 - px0, py1 - py0
    if pw <= 4 or ph <= 4:
        return frame_bgr

    # Exact local axis basis: map frame (x, y) -> cylinder (s_horiz, s_vert) via affine quad inverse,
    # then solve u from s_horiz & v from curved top/bottom arcs!
    # Wait: even simpler & exact for non-parallel tilted perspective quads:
    # Compute base homography from unit square -> [tl, tr, br, bl] (gives exact (u, v_flat)),
    # then evaluate exact cosine bow offset at u to solve v_true!
    src_q = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    dst_q = np.array([tl - [px0, py0], tr - [px0, py0], br - [px0, py0], bl - [px0, py0]], dtype=np.float32)
    H_inv = cv2.getPerspectiveTransform(dst_q, src_q)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    den = H_inv[2, 0] * xx + H_inv[2, 1] * yy + H_inv[2, 2]
    u_px = (H_inv[0, 0] * xx + H_inv[0, 1] * yy + H_inv[0, 2]) / np.maximum(1e-5, den)
    v_flat = (H_inv[1, 0] * xx + H_inv[1, 1] * yy + H_inv[1, 2]) / np.maximum(1e-5, den)

    # Compute exact curved bow shift in normalized v at each pixel's u:
    u_cl = np.clip(u_px, 0.0, 1.0)
    th_px = np.arcsin(np.clip((2.0 * u_cl - 1.0) * sin_tmax, -1.0, 1.0))
    b_px = (np.cos(th_px) - cos_tmax) / (1.0 - cos_tmax)
    # Local vertical height along column u (in pixels)
    col_h = h_px
    dv_top = b_px * (bow_top * w_px / max(1.0, col_h))
    dv_bot = b_px * (bow_bot * w_px / max(1.0, col_h))
    v_px = (v_flat - dv_top) / np.maximum(1e-4, 1.0 + dv_bot - dv_top)

    map_u = (u_px * (uw - 1)).astype(np.float32)
    map_v = (v_px * (vh - 1)).astype(np.float32)

    warped_lbl = cv2.remap(lit_uv, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_vis = cv2.remap(vis_uv, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Crisp anti-aliased quad coverage (1.5px feather on top/bottom/sides)
    u_edge = np.minimum(u_px * w_px, (1.0 - u_px) * w_px)
    v_edge = np.minimum(v_px * h_px, (1.0 - v_px) * h_px)
    quad_cov = np.clip(np.minimum(u_edge, v_edge) / 1.5, 0.0, 1.0).astype(np.float32)

    # Soften occlusion boundary gently (~1.5px) for photographic integration around fingers & lid
    alpha = warped_vis * quad_cov
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=0.85, sigmaY=0.85)[..., None]

    # Match tiny subtle film grain so label never looks unnaturally plastic vs 1080p AI video
    out = frame_bgr.copy()
    orig_crop = frame_bgr[py0:py1, px0:px1].astype(np.float32)
    blended = warped_lbl * alpha + orig_crop * (1.0 - alpha)
    out[py0:py1, px0:px1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out


def make_zoom_qa_sheet(tag, out_frames, eval_fn, f_range, qa_specs, out_name):
    """Build tight high-res zoomed close-up QA sheet showing jar edges, fingers, and letters."""
    tiles = []
    cols = 4 if len(qa_specs) >= 4 else len(qa_specs)
    for fi, x0, y0, x1, y1, note in qa_specs:
        fr = out_frames[fi]
        H, W = fr.shape[:2]
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        crop = fr[y0c:y1c, x0c:x1c].copy()
        crop = cv2.resize(crop, (560, 560), interpolation=cv2.INTER_CUBIC)
        lbl = f'{tag} f={fi} ({note})' if note else f'{tag} f={fi}'
        cv2.putText(crop, lbl, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        cv2.putText(crop, lbl, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 180), 2)
        tiles.append(crop)
    rows = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    path = os.path.join(DBG_DIR, out_name)
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f'[{tag}] QA sheet -> {path}')


def process_clip(tag, src_name, dst_name, kfs, f_start, f_end, clip_mode='default',
                 blur_fn=None, qa_specs=()):
    src_path = os.path.join(SRC_DIR, src_name)
    dst_path = os.path.join(OUT_DIR, dst_name)
    label_bgr, paper_bgr = load_label()

    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    print(f'[{tag}] loaded {len(frames)} frames ({W}x{H} @ {fps:.2f}) | active [{f_start}..{f_end}]')

    eval_kf = build_interpolator(kfs)

    cmd = [
        FFMPEG, '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{W}x{H}', '-pix_fmt', 'bgr24', '-r', f'{fps:.3f}',
        '-i', '-',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '16',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        dst_path
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    qa_frames = {}
    qa_idxs = {q[0] for q in qa_specs}

    for fi, fr in enumerate(frames):
        if f_start <= fi <= f_end:
            corners, bt, bb = eval_kf(fi)
            sigma = blur_fn(fi) if blur_fn else 0.50
            out_fr = render_cylinder_frame(
                fr, corners, bt, bb, label_bgr, paper_bgr,
                clip_mode=clip_mode, blur_sigma=sigma
            )
        else:
            out_fr = fr
        proc.stdin.write(out_fr.tobytes())
        if fi in qa_idxs:
            qa_frames[fi] = out_fr

    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', 'ignore')
    proc.wait()
    assert proc.returncode == 0, f'FFmpeg failed for {tag}: {err[-500:]}'
    print(f'[{tag}] DONE -> {dst_path} ({os.path.getsize(dst_path)/1024/1024:.2f} MB)')

    if qa_specs:
        make_zoom_qa_sheet(tag, qa_frames, eval_kf, (f_start, f_end), qa_specs, f'v2_branded_{tag}.jpg')


if __name__ == '__main__':
    # -------------------------------------------------------------------------
    # 1) 749bb2b2: Hook macro swirl (f=0..28 UNTOUCHED!) -> lid close-up -> host smiling (f=29..95)
    # -------------------------------------------------------------------------
    kf_749 = [
        (29, [[216, 1270], [860, 1310], [860, 1640], [216, 1590]],  0.145, 0.200),
        (30, [[224, 1268], [856, 1298], [856, 1625], [224, 1585]],  0.140, 0.195),
        (34, [[262, 1266], [806, 1286], [806, 1580], [262, 1558]],  0.132, 0.175),
        (38, [[296, 1284], [776, 1298], [776, 1582], [296, 1566]],  0.125, 0.165),
        (42, [[313, 1314], [757, 1324], [757, 1594], [313, 1582]],  0.118, 0.155),
        (48, [[323, 1388], [722, 1395], [722, 1648], [323, 1640]],  0.105, 0.138),
        (56, [[295, 1340], [659, 1341], [659, 1578], [295, 1578]],  0.080, 0.108),
        (62, [[228, 1172], [562, 1122], [592, 1322], [265, 1392]],  0.025, 0.052),
        (66, [[208, 1072], [537, 1000], [591, 1244], [265, 1318]],  0.005, 0.040),
        (70, [[200, 1044], [524,  967], [572, 1194], [252, 1274]], -0.020, 0.028),
        (74, [[188, 1044], [514,  974], [555, 1204], [234, 1276]], -0.022, 0.028),
        (78, [[188, 1068], [502, 1000], [536, 1240], [224, 1308]], -0.020, 0.025),
        (82, [[190, 1092], [510, 1048], [528, 1292], [209, 1340]], -0.018, 0.022),
        (86, [[182, 1140], [496, 1104], [505, 1348], [194, 1384]], -0.016, 0.032),
        (90, [[182, 1146], [494, 1118], [498, 1364], [190, 1392]], -0.016, 0.032),
        (95, [[175, 1164], [488, 1132], [488, 1376], [182, 1408]], -0.018, 0.034),
    ]
    process_clip(
        '749bb2b2', 'Peanut_butter_swirling_in_jar_749bb2b2_1080p.mp4', '01_hook_branded.mp4',
        kfs=kf_749, f_start=29, f_end=95,
        blur_fn=lambda fi: 1.1 if 58 <= fi <= 66 else 0.50,
        qa_specs=[
            (20, 120, 960, 920, 1760, 'raw swirl'),
            (30, 160, 1120, 910, 1870, 'lid down'),
            (38, 220, 1150, 840, 1770, 'twist'),
            (48, 250, 1220, 800, 1770, 'hero close'),
            (56, 220, 1200, 740, 1720, 'pull back'),
            (66, 140, 920, 640, 1420, 'lift tilt'),
            (74, 130, 920, 620, 1410, 'hold tilt'),
            (92, 120, 1020, 560, 1460, 'smile hold'),
        ]
    )

    # -------------------------------------------------------------------------
    # 2) 12990c23: Host picks up jar & presents dead-center
    # -------------------------------------------------------------------------
    kf_129 = [
        (0,   [[359, 1406], [619, 1412], [619, 1636], [359, 1630]],  0.055, 0.072),
        (12,  [[354, 1420], [620, 1426], [620, 1652], [354, 1646]],  0.055, 0.072),
        (20,  [[356, 1440], [623, 1446], [623, 1672], [356, 1666]],  0.050, 0.068),
        (26,  [[360, 1465], [626, 1471], [626, 1696], [360, 1690]],  0.048, 0.064),
        (32,  [[340, 1412], [588, 1365], [608, 1576], [360, 1624]],  0.030, 0.055),
        (36,  [[282, 1280], [518, 1212], [562, 1408], [330, 1480]],  0.015, 0.042),
        (40,  [[245, 1188], [465, 1068], [555, 1252], [340, 1372]], -0.005, 0.032),
        (44,  [[282, 1062], [502,  982], [575, 1172], [365, 1265]], -0.012, 0.028),
        (48,  [[300, 1025], [530,  955], [594, 1146], [370, 1222]], -0.014, 0.028),
        (52,  [[330, 1005], [562,  954], [608, 1148], [384, 1204]], -0.014, 0.030),
        (56,  [[372, 1008], [618,  962], [644, 1158], [398, 1208]], -0.014, 0.030),
        (62,  [[384,  984], [638,  960], [646, 1174], [392, 1198]], -0.014, 0.032),
        (68,  [[403,  975], [670,  979], [670, 1184], [403, 1180]], -0.012, 0.034),
        (76,  [[398, 1004], [673, 1020], [673, 1228], [398, 1216]], -0.014, 0.038),
        (84,  [[405, 1068], [683, 1078], [683, 1284], [405, 1280]], -0.012, 0.044),
        (92,  [[393, 1088], [675, 1088], [675, 1302], [393, 1304]], -0.008, 0.044),
        (104, [[385, 1104], [677, 1102], [677, 1326], [385, 1328]],  0.008, 0.042),
        (119, [[386, 1122], [683, 1120], [683, 1348], [386, 1350]],  0.016, 0.046),
    ]
    process_clip(
        '12990c23', 'Woman_holding_peanut_butter_jar_12990c23_1080p.mp4', '04_host_jar_branded.mp4',
        kfs=kf_129, f_start=0, f_end=119,
        blur_fn=lambda fi: 1.4 if 34 <= fi <= 50 else (0.8 if 51 <= fi <= 56 else 0.50),
        qa_specs=[
            (0,   290, 1320, 690, 1720, 'table'),
            (20,  290, 1360, 690, 1760, 'grip'),
            (30,  290, 1330, 690, 1730, 'lift'),
            (44,  280,  940, 690, 1350, 'swing'),
            (60,  310,  900, 710, 1300, 'settle'),
            (76,  330,  940, 730, 1340, 'present'),
            (92,  325,  990, 735, 1400, 'hold'),
            (118, 325, 1020, 735, 1430, 'end'),
        ]
    )

    # -------------------------------------------------------------------------
    # 3) 825b9517: Host spreads toast — jar at bottom-left, pans off left at f=62!
    # -------------------------------------------------------------------------
    kf_825 = [
        (0,  [[280, 1404], [581, 1414], [581, 1634], [280, 1624]], 0.052, 0.078),
        (15, [[280, 1400], [580, 1410], [580, 1630], [280, 1620]], 0.052, 0.076),
        (30, [[273, 1392], [575, 1402], [575, 1622], [273, 1612]], 0.052, 0.076),
        (42, [[276, 1398], [578, 1408], [578, 1628], [276, 1618]], 0.052, 0.076),
        (48, [[261, 1412], [563, 1422], [563, 1642], [261, 1632]], 0.046, 0.078),
        (52, [[200, 1424], [510, 1434], [510, 1654], [200, 1644]], 0.040, 0.082),
        (54, [[154, 1426], [469, 1438], [469, 1658], [154, 1646]], 0.038, 0.086),
        (56, [[ 93, 1422], [416, 1438], [416, 1658], [ 93, 1642]], 0.032, 0.090),
        (58, [[ 27, 1408], [361, 1430], [361, 1650], [ 27, 1628]], 0.026, 0.094),
        (60, [[-34, 1408], [304, 1424], [304, 1644], [-34, 1618]], 0.032, 0.096),
        (62, [[-98, 1398], [244, 1414], [244, 1636], [-98, 1606]], 0.028, 0.098),
    ]
    process_clip(
        '825b9517', 'Woman_spreading_peanut_butter_toast_825b9517_1080p.mp4', '06_spread_branded.mp4',
        kfs=kf_825, f_start=0, f_end=62, clip_mode='spread_lid',
        blur_fn=lambda fi: 1.6 if fi >= 55 else (0.9 if fi >= 51 else 0.50),
        qa_specs=[
            (0,  180, 1330, 640, 1730, 'start'),
            (15, 180, 1330, 640, 1730, 'fingers'),
            (30, 180, 1330, 640, 1730, 'scoop'),
            (40, 180, 1330, 640, 1730, 'drizzle'),
            (48, 180, 1340, 620, 1740, 'hand off'),
            (55,  30, 1340, 490, 1740, 'pan'),
            (60,   0, 1340, 400, 1720, 'exit'),
            (66,   0, 1340, 420, 1740, 'untracked'),
        ]
    )

    # -------------------------------------------------------------------------
    # 4) 5978591e: Host smiling beside rock-solid stationary jar on right side
    # -------------------------------------------------------------------------
    kf_597 = [
        (0,   [[748, 1492], [1000, 1500], [1000, 1668], [748, 1655]], 0.055, 0.092),
        (119, [[748, 1492], [1000, 1500], [1000, 1668], [748, 1655]], 0.055, 0.092),
    ]
    process_clip(
        '5978591e', 'Woman_smiling_beside_peanut_jar_5978591e_1080p.mp4', '10_signoff_branded.mp4',
        kfs=kf_597, f_start=0, f_end=119,
        blur_fn=lambda fi: 0.45,
        qa_specs=[
            (0,   700, 1400, 1060, 1760, 'start'),
            (40,  700, 1400, 1060, 1760, 'mid1'),
            (80,  700, 1400, 1060, 1760, 'mid2'),
            (118, 700, 1400, 1060, 1760, 'end'),
        ]
    )

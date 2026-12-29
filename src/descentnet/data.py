"""data.py - dataset loaders, DNDataset, video-aware split, setup().
   Loaders of the four releases, the training-time augmentation and the two splits."""
import os, random
from collections import defaultdict
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from descentnet import config as C
from descentnet.utils import subset as _subset, set_global_seed

# ---- image and label helpers ----
import json, math
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse as MEllipse
import SimpleITK as sitk

PIXEL_MM_DEFAULT = 0.5  # mm per pixel (approximate for 256px fetal US images)

def get_pixel_size(sample, default=PIXEL_MM_DEFAULT):
    """
    Return pixel size in mm for a sample.
    Uses true MHA spacing where available (PSFHS),
    otherwise returns the fallback default.
    """
    meta = sample.get('metadata', {})
    ps   = meta.get('pixel_size') if meta else None
    if ps is not None and ps > 0:
        return float(ps)
    return default


# Image I/O 
def load_image(path):
    try:
        img = Image.open(path).convert('L')
        return np.array(img), True
    except Exception:
        return None, False


def normalize_image(img):
    img = img.astype(np.float32)
    return img / 255.0


def resize_image(img, target_size=(256, 256)):
    return np.array(Image.fromarray(img).resize(target_size))


def compute_ellipse_features(a, b, pixel_size):
    """
    Compute clinical biometry from ellipse axes.
    a = semi-major axis (pixels), b = semi-minor axis (pixels)
    pixel_size = mm per pixel - use get_pixel_size(sample), not PIXEL_MM_DEFAULT directly.
    """
    BPD       = 2 * b * pixel_size
    OFD       = 2 * a * pixel_size
    hc_pixels = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
    HC        = hc_pixels * pixel_size
    return HC, BPD, OFD


def safe_read_csv(path, **kwargs):
    """Try multiple encodings; never crash on UTF-8 decode errors."""
    for enc in ('utf-8-sig', 'utf-8', 'latin-1', 'cp1252'):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Cannot decode {path} with any known encoding")


def iugc_release_aop(folder):
    """{image name without extension: AoP in degrees} from aop_results.csv, the file in which IUGC 2025 gives the angles of
    its validation and test images. The training file holds them in its own column. Empty if there is no such file."""
    path = os.path.join(folder, 'aop_results.csv')
    if not os.path.isfile(path):
        return {}
    df = safe_read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return {os.path.splitext(str(n).strip())[0]: float(a) for n, a in zip(df['filename'], df['aop'])}


# ---- resizing and augmentation ----
TARGET = 256

# The shape of a frame (Finding 3). Nearly all images were squeezed into a square, by their release or by the resize below.
# DN_SHAPE trains and scores a network on frames in their true shape instead. It is off by default, and every image is then
# resized to a square, as in all other runs of the paper.
#   DN_SHAPE=crop   the width of a squeezed frame is restored and the central square of the frame is kept. The anatomy then
#                   has the scale of the official test images of IUGC 2025, which are square in their true shape and stay
#                   as they are
#   DN_SHAPE=pad    the width is restored and the whole frame is drawn on a black square, so every frame, the test images
#                   included, covers 203 of the 256 rows
WIDTH = 1295 / 1026          # true width of a frame over its height, the size of the JNU-IFM frames (audit/image_shape.py)
PAD_ROWS = 203               # 256 / WIDTH, the height at which a whole frame fits the square


def frame_shape():
    """'' (a square, the default), 'crop' or 'pad', from DN_SHAPE"""
    v = os.environ.get('DN_SHAPE', '').strip().lower()
    if v not in ('', 'crop', 'pad'):
        raise ValueError(f"DN_SHAPE must be empty, 'crop' or 'pad', not {v!r}")
    return v


def true_width(sample):
    """True width of the frame over its height. The official test images of IUGC 2025 and batch 4 of its validation images
    are squares in their true shape (1). Every other image is a frame of 1295 x 1026 pixels or one squeezed to a square."""
    if sample.get('dataset') == 'IUGC2024':
        folder, name = str(sample['image_path']).replace('\\', '/').split('/')[-2:]
        folder = folder.lower()
        if folder.startswith('test') or (folder.startswith('val') and name.startswith('4_')):
            return 1.0
    return WIDTH


def _pad_columns(width):
    return min(TARGET, int(round(PAD_ROWS * width)))


def canvas_map(width, shape):
    """(ax, bx, ay, by): the point (x, y) of the frame on the 256 x 256 grid lies at (ax x + bx, ay y + by) on the canvas"""
    if shape == 'crop':
        return width, 127.5 * (1.0 - width), 1.0, 0.0
    if shape == 'pad':
        ax, ay = _pad_columns(width) / TARGET, PAD_ROWS / TARGET
        left, top = (TARGET - _pad_columns(width)) // 2, (TARGET - PAD_ROWS) // 2
        return ax, left + 0.5 * ax - 0.5, ay, top + 0.5 * ay - 0.5
    return 1.0, 0.0, 1.0, 0.0


def draw_frame(img, width, shape, resample):
    """A PIL image drawn on the 256 x 256 canvas in the given shape. The margins of 'pad' take the darkest value of the image"""
    if shape == 'crop':
        w, h = img.size
        return img.resize((TARGET, TARGET), resample, box=(w / 2 - w / width / 2, 0, w / 2 + w / width / 2, h))
    if shape == 'pad':
        canvas = Image.new('L', (TARGET, TARGET), img.getextrema()[0])
        canvas.paste(img.resize((_pad_columns(width), PAD_ROWS), resample),
                     ((TARGET - _pad_columns(width)) // 2, (TARGET - PAD_ROWS) // 2))
        return canvas
    return img.resize((TARGET, TARGET), resample)

def _read_mha_as_array(path: str) -> np.ndarray:
    itk_img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(itk_img).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    elif arr.ndim > 3:
        arr = arr[0, arr.shape[1] // 2]
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)
    return arr


def _aug_scale_range():
    """(low, high) zoom range from DN_AUG_SCALE ('0.8,1.25'), or None when scale augmentation is off"""
    v = os.environ.get('DN_AUG_SCALE', '').strip()
    if not v:
        return None
    lo, hi = (float(t) for t in v.split(','))
    return lo, hi


def _scale_img_mask_lmk(img, mask, lmk, scale):
    """Zoom image, mask and landmarks by `scale` about the image centre (scale > 1 enlarges), filling the border
    with zeros as the zoom test of the paper does. Points that leave the frame are dropped by the caller."""
    M = cv2.getRotationMatrix2D((TARGET / 2.0 - 0.5, TARGET / 2.0 - 0.5), 0.0, scale)
    img_s = cv2.warpAffine(img, M, (TARGET, TARGET), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask_s = cv2.warpAffine(mask, M, (TARGET, TARGET), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lmk_s = None
    if lmk is not None:
        ones = np.ones((lmk.shape[0], 1), dtype=np.float32)
        lmk_s = (M @ np.hstack([lmk, ones]).T).T.astype(np.float32)
    return img_s, mask_s, lmk_s


def _rotate_img_mask_lmk(img, mask, lmk, angle_deg):
    """Rotate image, mask, and landmarks by angle_deg around image centre."""
    cx, cy = TARGET / 2.0, TARGET / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    img_r  = cv2.warpAffine(img,  M, (TARGET, TARGET),
                             flags=cv2.INTER_LINEAR,  borderMode=cv2.BORDER_REFLECT_101)
    mask_r = cv2.warpAffine(mask, M, (TARGET, TARGET),
                             flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    lmk_r  = None
    if lmk is not None:
        ones   = np.ones((lmk.shape[0], 1), dtype=np.float32)
        lmk_h  = np.hstack([lmk, ones])
        lmk_r  = (M @ lmk_h.T).T
        lmk_r  = np.clip(lmk_r, 0, TARGET - 1)
    return img_r, mask_r, lmk_r


def _elastic_transform(img, mask, alpha=34.0, sigma=4.0, seed=None):
    """Elastic deformation - simulates tissue deformation in ultrasound."""
    rng = np.random.RandomState(seed)
    dx  = rng.randn(*img.shape).astype(np.float32) * alpha
    dy  = rng.randn(*img.shape).astype(np.float32) * alpha
    from scipy.ndimage import gaussian_filter
    dx = gaussian_filter(dx, sigma)
    dy = gaussian_filter(dy, sigma)
    x, y = np.meshgrid(np.arange(TARGET), np.arange(TARGET))
    mx = np.clip(x + dx, 0, TARGET - 1).astype(np.float32)
    my = np.clip(y + dy, 0, TARGET - 1).astype(np.float32)
    img_e  = cv2.remap(img,  mx, my, cv2.INTER_LINEAR,  borderMode=cv2.BORDER_REFLECT_101)
    mask_e = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    return img_e, mask_e


def _coarse_dropout(img, n_holes=3, max_h=32, max_w=32):
    """Zero out rectangular patches - mimics ultrasound shadowing."""
    img = img.copy()
    for _ in range(n_holes):
        h = random.randint(8, max_h)
        w = random.randint(8, max_w)
        y = random.randint(0, TARGET - h)
        x = random.randint(0, TARGET - w)
        img[y:y+h, x:x+w] = 0.0
    return img


def _is_valid_coord(v):
    """Check a single landmark coordinate [x, y] is usable.
    Catches None, NaN, and out-of-range values (which cause MSE spikes).
    """
    if v is None or len(v) < 2:
        return False
    try:
        x, y = float(v[0]), float(v[1])
    except (TypeError, ValueError):
        return False
    if math.isnan(x) or math.isnan(y):
        return False
    # Landmark must be within the image with a small margin
    margin = 1.0
    return (margin <= x < TARGET - margin) and (margin <= y < TARGET - margin)


def extract_ellipse_from_mask(mask):
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None, False
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        return None, False
    ellipse = cv2.fitEllipse(cnt)
    (x, y), (MA, ma), angle = ellipse
    a = max(MA, ma) / 2
    b = min(MA, ma) / 2
    return {"center_x": x, "center_y": y, "a": a, "b": b, "theta": angle}, True


def load_mha(path):
    """
    Load an MHA file and return (array, spacing_mm, success).
    spacing_mm is a float (x-spacing = pixel size in mm) or None.
    For 2D PSFHS MHA files, spacing[0] is the in-plane pixel size in mm.
    """
    import SimpleITK as sitk
    try:
        img    = sitk.ReadImage(path)
        array  = sitk.GetArrayFromImage(img)
        if len(array.shape) == 3:
            array = array[0]
        raw_spacing = img.GetSpacing()          # (x_mm, y_mm, [z_mm])
        # Validate: spacing must be positive and reasonable (0.01-10 mm)
        if (raw_spacing and len(raw_spacing) >= 2
                and raw_spacing[0] > 0.01
                and raw_spacing[0] < 10.0):
            spacing_mm = float(raw_spacing[0])
        else:
            spacing_mm = None                   # fallback in caller via get_pixel_size()
        return array, spacing_mm, True
    except Exception:
        return None, None, False

MASK_COLORS = {
    1: [0.2, 0.6, 1.0],
    2: [1.0, 0.3, 0.3],
    7: [0.2, 0.6, 1.0],
    8: [1.0, 0.3, 0.3],
}
LANDMARK_STYLES = {
    "PS1": ("lime",   "D"),
    "PS2": ("cyan",   "D"),
    "FH1": ("yellow", "^"),
    "FH2": ("orange", "v"),
}
 
 
def _draw_mask(ax, mask):
    PREFERRED = {1: [0.2, 0.6, 1.0], 2: [1.0, 0.3, 0.3],
                 7: [0.2, 0.6, 1.0], 8: [1.0, 0.3, 0.3]}
    FALLBACK = [[0.2, 0.6, 1.0], [1.0, 0.3, 0.3]]
    unique_fg = sorted(int(v) for v in np.unique(mask) if v > 0)
    if not unique_fg:
        return
    # derived overlay shape from mask to avoid mismatch if TARGET changes.
    overlay = np.zeros((*mask.shape[:2], 4), dtype=np.float32)
    for i, pv in enumerate(unique_fg):
        color = PREFERRED.get(pv, FALLBACK[i % len(FALLBACK)])
        region = mask == pv
        if region.any():
            overlay[region, :3] = color
            overlay[region, 3] = 0.75
    ax.imshow(overlay)
 
 
def _draw_ellipse_and_axes(ax, ellipse, alpha=1.0):
    cx, cy = ellipse['center_x'], ellipse['center_y']
    a, b   = ellipse['a'], ellipse['b']
    theta  = ellipse['theta']
    theta_rad = np.deg2rad(theta)
    patch = MEllipse(xy=(cx, cy), width=2 * a, height=2 * b, angle=theta,
                     fill=False, edgecolor='lime', linewidth=2, alpha=alpha)
    ax.add_patch(patch)
    ax.plot([cx - a * np.cos(theta_rad), cx + a * np.cos(theta_rad)],
            [cy - a * np.sin(theta_rad), cy + a * np.sin(theta_rad)],
            'o-', color='orange', markersize=5, linewidth=1.5, label='OFD', alpha=alpha)
    ax.plot([cx + b * np.sin(theta_rad), cx - b * np.sin(theta_rad)],
            [cy - b * np.cos(theta_rad), cy + b * np.cos(theta_rad)],
            'o-', color='magenta', markersize=5, linewidth=1.5, label='BPD', alpha=alpha)
 
 
def _draw_landmarks(ax, landmarks):
    for lname, lcoord in landmarks.items():
        if lcoord is None or len(lcoord) < 2 or lcoord[0] is None:
            continue
        x, y = float(lcoord[0]), float(lcoord[1])
        color, marker = LANDMARK_STYLES.get(lname, ('white', 'o'))
        ax.plot(x, y, marker, color=color, markersize=9,
                markeredgecolor='black', markeredgewidth=1.2)
        ax.text(x + 5, y - 5, lname, color=color, fontsize=7, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', fc='black', alpha=0.5, ec='none'))
 
 
def visualize_samples(samples, dataset_name, n=3, seed=42):
    np.random.seed(seed)
    if not samples:
        print(f"No samples to visualize for {dataset_name}.")
        return
    indices = np.random.choice(len(samples), min(n, len(samples)), replace=False)
    chosen  = [samples[i] for i in indices]
    nrows   = len(chosen)
    fig, axes = plt.subplots(nrows, 3, figsize=(13, 4.2 * nrows), facecolor='#1a1a2e')
    if nrows == 1:
        axes = [axes]
    col_titles = ['Original', 'Ground Truth', 'Overlay']
    for row_idx, sample in enumerate(chosen):
        ax_img, ax_gt, ax_ov = axes[row_idx]
        for ax, ct in zip([ax_img, ax_gt, ax_ov], col_titles):
            ax.set_facecolor('#1a1a2e')
            ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
            for spine in ax.spines.values():
                spine.set_edgecolor('#444466')
        sid      = str(sample.get('id', '?'))[:18]
        img_path = sample.get('image_path')
        img      = None
        if img_path and os.path.exists(img_path):
            if img_path.endswith('.mha'):
                raw_arr, _, ok = load_mha(img_path)
                if ok and raw_arr is not None:
                    raw_f = raw_arr.astype(np.float32)
                    raw_u8 = ((raw_f - raw_f.min()) / (raw_f.max() - raw_f.min() + 1e-8) * 255).astype(np.uint8)
                    img = resize_image(raw_u8, (256, 256))
            else:
                raw, ok = load_image(img_path)
                if ok:
                    img = resize_image(raw, (256, 256))
        if img is None:
            for ax in [ax_img, ax_gt, ax_ov]:
                ax.text(0.5, 0.5, 'image not found', color='gray',
                        ha='center', va='center', transform=ax.transAxes)
            continue
        mask  = None
        mpath = sample.get('segmentation_path')
        if mpath and os.path.exists(mpath):
            if mpath.endswith('.mha'):
                raw_m_arr, _, ok_m = load_mha(mpath)
                if ok_m and raw_m_arr is not None:
                    mask = np.array(Image.fromarray(raw_m_arr.astype(np.uint8)).resize(
                        (256, 256), resample=Image.NEAREST))
            else:
                raw_m, ok_m = load_image(mpath)
                if ok_m:
                    mask = np.array(Image.fromarray(raw_m).resize((256, 256), resample=Image.NEAREST))
        landmarks = sample.get('landmarks', {})
        ellipse   = sample.get('ellipse')
        ax_img.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax_img.set_title(f'{dataset_name}\n#{sid}', color='white', fontsize=8, pad=4)
        ax_img.set_xlabel('Original', color='#aaaacc', fontsize=8)
        ax_gt.imshow(img, cmap='gray', vmin=0, vmax=255, alpha=0.25)
        gt_content = False
        if mask is not None:
            _draw_mask(ax_gt, mask)
            gt_content = True
            handles = [mpatches.Patch(color=[0.2, 0.6, 1.0], label='PS'),
                       mpatches.Patch(color=[1.0, 0.3, 0.3], label='FH')]
            ax_gt.legend(handles=handles, fontsize=7, loc='lower right',
                         facecolor='#1a1a2e', labelcolor='white', edgecolor='#444466')
        if ellipse is not None:
            _draw_ellipse_and_axes(ax_gt, ellipse)
            ax_gt.legend(fontsize=7, loc='upper right',
                         facecolor='#1a1a2e', labelcolor='white', edgecolor='#444466')
            gt_content = True
        if landmarks:
            _draw_landmarks(ax_gt, landmarks)
            gt_content = True
        if not gt_content:
            ax_gt.text(0.5, 0.5, 'unlabeled', color='gray',
                       ha='center', va='center', transform=ax_gt.transAxes, fontsize=10)
        ax_gt.set_xlabel('Ground Truth', color='#aaaacc', fontsize=8)
        ax_ov.imshow(img, cmap='gray', vmin=0, vmax=255)
        if mask is not None:
            _draw_mask(ax_ov, mask)
        if ellipse is not None:
            _draw_ellipse_and_axes(ax_ov, ellipse, alpha=0.9)
        if landmarks:
            _draw_landmarks(ax_ov, landmarks)
        ax_ov.set_xlabel('Overlay', color='#aaaacc', fontsize=8)
    fig.suptitle(f'{dataset_name}  -  Sample Visualizations',
                 color='white', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.show()

def find_psfhs_root(root_path):
    while True:
        contents = os.listdir(root_path)
        if 'image_mha' in contents and 'label_mha' in contents:
            return root_path
        if len(contents) == 1:
            root_path = os.path.join(root_path, contents[0])
        else:
            break
    raise ValueError(f'Could not find PSFHS data folders under {root_path}')

import os
import zipfile

def find_psfhs_root(root_path):
    # Auto-extract if a zip file is passed
    if root_path.endswith('.zip'):
        extract_dir = root_path.replace('.zip', '')
        if os.path.exists(extract_dir):
            print(f"Found already-extracted folder: {extract_dir}")
        elif os.path.exists(root_path):
            print(f"Extracting {root_path} → {extract_dir}")
            with zipfile.ZipFile(root_path, 'r') as z:
                z.extractall(extract_dir)
        else:
            raise FileNotFoundError(
                f"Neither the zip '{root_path}' nor the extracted folder '{extract_dir}' were found."
            )
        root_path = extract_dir

    # Walk into single-child folders, extracting nested ZIPs along the way
    while True:
        contents = os.listdir(root_path)

        if 'image_mha' in contents and 'label_mha' in contents:
            return root_path

        # Extract any nested ZIPs found in current folder
        nested_zips = [c for c in contents if c.endswith('.zip')]
        for nz in nested_zips:
            nz_path     = os.path.join(root_path, nz)
            nz_out      = nz_path.replace('.zip', '')
            if not os.path.exists(nz_out):
                print(f"Extracting nested zip: {nz_path} → {nz_out}")
                with zipfile.ZipFile(nz_path, 'r') as z:
                    z.extractall(nz_out)

        # Descend into subdirectories only
        subdirs = [c for c in os.listdir(root_path)   # re-list after extraction
                   if os.path.isdir(os.path.join(root_path, c))]

        if len(subdirs) == 1:
            root_path = os.path.join(root_path, subdirs[0])
        else:
            break

    raise ValueError(f'Could not find PSFHS data folders under {root_path}')


 
class PSFHSDataset:
    def __init__(self, root_path, target_size=(256, 256)):
        self.root        = find_psfhs_root(root_path)
        self.target_size = target_size
        self.img_dir     = os.path.join(self.root, 'image_mha')
        self.mask_dir    = os.path.join(self.root, 'label_mha')
 
    def load(self):
        samples = []
        for filename in sorted(os.listdir(self.img_dir)):
            if not filename.endswith('.mha'):
                continue
            img_path  = os.path.join(self.img_dir,  filename)
            mask_path = os.path.join(self.mask_dir, filename)
            img, spacing, valid_img = load_mha(img_path)
            if not valid_img:
                print('Invalid image:', img_path); continue
            mask, _, valid_mask = load_mha(mask_path)
            if not valid_mask:
                print('Invalid mask:', mask_path); continue
            img = img.astype(np.float32)  # keep cast for validity check below
            sample = {
                'id':                filename.replace('.mha', ''),
                'image_path':        img_path,
                'segmentation_path': mask_path,
                'dataset':           'PSFHS',
                'ellipse':           None,
                'biometry':          None,
                'landmarks':         {},
                'metadata':          {'pixel_size': float(spacing) if spacing is not None else None},
                'task':    {'has_segmentation': True, 'has_landmarks': False},
                'quality': {'valid_image': bool(valid_img), 'valid_mask': bool(valid_mask)},
            }
            samples.append(sample)
        print('==== PSFHS ====')
        print(f'Loaded: {len(samples)} samples')
        return samples
 


import os
import zipfile

def find_jnuifm_root(root_path):
    if root_path.endswith('.zip'):
        extract_dir = root_path.replace('.zip', '')
        if os.path.exists(extract_dir):
            print(f"Found already-extracted folder: {extract_dir}")
        elif os.path.exists(root_path):
            print(f"Extracting {root_path} → {extract_dir}")
            with zipfile.ZipFile(root_path, 'r') as z:
                z.extractall(extract_dir)
        else:
            raise FileNotFoundError(
                f"Neither the zip '{root_path}' nor the extracted folder '{extract_dir}' were found."
            )
        root_path = extract_dir

    while True:
        contents = os.listdir(root_path)
        if 'image' in contents and 'enhance_mask' in contents and 'frame_label.csv' in contents:
            return root_path
        nested_zips = [c for c in contents if c.endswith('.zip')]
        for nz in nested_zips:
            nz_path = os.path.join(root_path, nz)
            nz_out  = nz_path.replace('.zip', '')
            if not os.path.exists(nz_out):
                print(f"Extracting nested zip: {nz_path} → {nz_out}")
                with zipfile.ZipFile(nz_path, 'r') as z:
                    z.extractall(nz_out)
        subdirs = [c for c in os.listdir(root_path)
                   if os.path.isdir(os.path.join(root_path, c))]
        if len(subdirs) == 1:
            root_path = os.path.join(root_path, subdirs[0])
        else:
            break
    raise ValueError(f'Could not find JNU-IFM data folders under {root_path}')


class JNUIFMDataset:
    LABEL_MAP    = {3: 'None', 4: 'Only SP', 5: 'Only Head', 6: 'SP Head'}
    VALID_LABELS = [5, 6]

    def __init__(self, root_path, target_size=(256, 256)):
        self.root        = find_jnuifm_root(root_path)
        self.target_size = target_size
        self.img_dir     = os.path.join(self.root, 'image')
        self.mask_dir    = os.path.join(self.root, 'enhance_mask')
        self.label_file  = os.path.join(self.root, 'frame_label.csv')

    def get_patient_split(self, val_ratio=0.2, seed=42):
        df = safe_read_csv(self.label_file)
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        valid_df     = df[df['frame_label'].isin(self.VALID_LABELS)]
        all_patients = list(valid_df['video_name'].unique())
        rng = np.random.default_rng(seed)
        rng.shuffle(all_patients)
        n_val          = max(1, int(len(all_patients) * val_ratio))
        val_patients   = set(all_patients[:n_val])
        train_patients = set(all_patients[n_val:])
        print(f'JNU-IFM patient split: {len(train_patients)} train, {len(val_patients)} val')
        return train_patients, val_patients

    def load(self, patient_ids=None):
        df = safe_read_csv(self.label_file)
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        samples = []
        total = filtered = missing_img = missing_mask = skipped_patient = loaded = 0
        for _, row in df.iterrows():
            total      += 1
            frame_id   = int(row['frame_id'])
            label      = int(row['frame_label'])
            video_name = str(row['video_name'])
            if label not in self.VALID_LABELS:
                filtered += 1; continue
            if patient_ids is not None and video_name not in patient_ids:
                skipped_patient += 1; continue
            img_name  = f'{video_name}_{frame_id}.png'
            mask_name = f'{video_name}_{frame_id}_mask.png'
            img_path  = os.path.join(self.img_dir,  img_name)
            mask_path = os.path.join(self.mask_dir, mask_name)
            if not os.path.exists(img_path):
                missing_img += 1; continue
            if not os.path.exists(mask_path):
                missing_mask += 1; continue
            img,  valid_img  = load_image(img_path)
            mask, valid_mask = load_image(mask_path)
            if not valid_img or not valid_mask:
                continue
            h, w = img.shape
            sample = {
                'id':                f'{video_name}_{frame_id}',
                'image_path':        img_path,
                'segmentation_path': mask_path,
                'dataset':           'JNU-IFM',
                'ellipse':           None,
                'biometry':          None,
                'landmarks':         {},
                'class_label':       self.LABEL_MAP[label],
                'patient_id':        video_name,
                'metadata': {
                    'pixel_size':     None,      # JNU-IFM PNGs carry no spacing metadata
                    'original_shape': (h, w),    # get_pixel_size() will use PIXEL_MM_DEFAULT
                },
                'task': {
                    'has_segmentation':   True,
                    'has_landmarks':      False,
                    'has_classification': True,
                },
                'quality': {'valid_image': bool(valid_img), 'valid_mask': bool(valid_mask)},
            }
            samples.append(sample)
            loaded += 1
        print('==== JNU-IFM ====')
        print(f'Total rows:           {total}')
        print(f'Filtered (class):     {filtered}')
        if patient_ids is not None:
            print(f'Skipped (patient split): {skipped_patient}')
        print(f'Missing images:       {missing_img}')
        print(f'Missing masks:        {missing_mask}')
        print(f'Loaded samples:       {loaded}')
        return samples


import os
import zipfile

def find_iugc_root(root_path):
    # Auto-extract if a zip file is passed
    if root_path.endswith('.zip'):
        extract_dir = root_path.replace('.zip', '')
        if os.path.exists(extract_dir):
            print(f"Found already-extracted folder: {extract_dir}")
        elif os.path.exists(root_path):
            print(f"Extracting {root_path} → {extract_dir}")
            with zipfile.ZipFile(root_path, 'r') as z:
                z.extractall(extract_dir)
        else:
            raise FileNotFoundError(
                f"Neither the zip '{root_path}' nor the extracted folder '{extract_dir}' were found."
            )
        root_path = extract_dir

    # Walk into single-child folders, extracting nested ZIPs along the way
    while True:
        contents = os.listdir(root_path)

        # Check for expected IUGC structure
        lower_contents = [c.lower() for c in contents]
        if any(d in lower_contents for d in ['training', 'train', 'validation', 'val', 'testing', 'test', 'dataset']):
            return root_path

        # Extract any nested ZIPs found in current folder
        nested_zips = [c for c in contents if c.endswith('.zip')]
        for nz in nested_zips:
            nz_path = os.path.join(root_path, nz)
            nz_out  = nz_path.replace('.zip', '')
            if not os.path.exists(nz_out):
                print(f"Extracting nested zip: {nz_path} → {nz_out}")
                with zipfile.ZipFile(nz_path, 'r') as z:
                    z.extractall(nz_out)

        # Descend into subdirectories only (re-list after extraction)
        subdirs = [c for c in os.listdir(root_path)
                   if os.path.isdir(os.path.join(root_path, c))]

        if len(subdirs) == 1:
            root_path = os.path.join(root_path, subdirs[0])
        else:
            break

    raise ValueError(f'Could not find IUGC data folders under {root_path}')


class IUGC2024Dataset:
    KAGGLE_PATH  = '/kaggle/input/datasets/aspirexxx/iugc-ultrasound-dataset-miccai-2025'
    LOCAL_PATH   = '../data/IUGC_Ultrasound_Dataset.zip'
    NATIVE_SIZE  = 512
    IMG_EXTS     = ('.png', '.jpg', '.jpeg')

    _COL_NAME = ['image_name', 'filename', 'name', 'file', 'img_name', 'id', 'image']
    _COL_PS1X = ['ps1_x', 'ps1x', 'x_ps1', 'ps1_x_512', 'ps1x_512']
    _COL_PS1Y = ['ps1_y', 'ps1y', 'y_ps1', 'ps1_y_512', 'ps1y_512']
    _COL_PS2X = ['ps2_x', 'ps2x', 'x_ps2', 'ps2_x_512', 'ps2x_512']
    _COL_PS2Y = ['ps2_y', 'ps2y', 'y_ps2', 'ps2_y_512', 'ps2y_512']
    _COL_FH1X = ['fh1_x', 'fh1x', 'x_fh1', 'fh1_x_512', 'fh1x_512']
    _COL_FH1Y = ['fh1_y', 'fh1y', 'y_fh1', 'fh1_y_512', 'fh1y_512']
    _COL_AOP  = ['aop', 'angle_of_progression', 'aop_deg', 'aop_gt', 'aop_label']
    _COL_TANG = ['aop tangency', 'aop_tangency', 'tangency', 'tangent_point', 'fh2', 'fh_2']

    def __init__(self, root_path=None, target_size=(256, 256)):
        base       = find_iugc_root(root_path or self.LOCAL_PATH)
        ds_sub     = os.path.join(base, 'Dataset')
        self.base  = ds_sub if os.path.isdir(ds_sub) else base
        self.target_size = target_size
        self.sx = target_size[0] / self.NATIVE_SIZE
        self.sy = target_size[1] / self.NATIVE_SIZE

    def _fc(self, cols, cands):
        lmap = {c.lower().strip(): c for c in cols}
        for c in cands:
            if c.lower() in lmap:
                return lmap[c.lower()]
        return None

    def _fc_regex(self, cols, pattern):
        import re as _re
        for c in cols:
            if _re.search(pattern, c.lower()):
                return c
        return None

    def _autodetect_landmark_cols(self, cols):
        import re as _re
        result = {}
        for slot, patterns in [
            ('ps1x', [r'ps.?1.?x', r'x.?ps.?1', r'^x1$', r'lm.?1.?x']),
            ('ps1y', [r'ps.?1.?y', r'y.?ps.?1', r'^y1$', r'lm.?1.?y']),
            ('ps2x', [r'ps.?2.?x', r'x.?ps.?2', r'^x2$', r'lm.?2.?x']),
            ('ps2y', [r'ps.?2.?y', r'y.?ps.?2', r'^y2$', r'lm.?2.?y']),
            ('fh1x', [r'fh.?1.?x', r'x.?fh.?1', r'^x3$', r'lm.?3.?x']),
            ('fh1y', [r'fh.?1.?y', r'y.?fh.?1', r'^y3$', r'lm.?3.?y']),
        ]:
            for pat in patterns:
                for c in cols:
                    if _re.search(pat, c.lower()):
                        result[slot] = c; break
                if slot in result:
                    break
        return result

    def _find_dir(self, parent, variants):
        if not os.path.isdir(parent):
            return None
        entries = {e.lower(): e for e in os.listdir(parent)}
        for v in variants:
            key = v.lower()
            if key in entries:
                p = os.path.join(parent, entries[key])
                if os.path.isdir(p):
                    return p
        return None

    def _find_csv(self, directory):
        if not directory or not os.path.isdir(directory):
            return None
        kws   = ['label', 'landmark', 'annot', 'coord', 'ground', 'train', 'read']
        files = sorted(os.listdir(directory))
        for f in files:
            fl = f.lower()
            if fl.endswith('.csv') and any(k in fl for k in kws):
                return os.path.join(directory, f)
        for f in files:
            if f.lower().endswith('.csv'):
                return os.path.join(directory, f)
        return None

    def _parse_csv(self, csv_path):
        if not csv_path or not os.path.exists(csv_path):
            return {}
        df = safe_read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        col_name = self._fc(df.columns, self._COL_NAME)
        if col_name is None:
            first_col = df.columns[0]
            if df[first_col].astype(str).str.match(r'.*\.(jpg|png|jpeg)', na=False).any():
                col_name = first_col
            else:
                print(f'  IUGC CSV: cannot find image-name col. Cols: {list(df.columns)[:10]}')
                return {}

        def sv(row, col, scale=1.0):
            if col is None: return None
            v = row.get(col)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return None
            try:
                return float(v) * scale
            except (ValueError, TypeError):
                return None

        col_ps1x = self._fc(df.columns, self._COL_PS1X)
        col_ps1y = self._fc(df.columns, self._COL_PS1Y)
        col_ps2x = self._fc(df.columns, self._COL_PS2X)
        col_ps2y = self._fc(df.columns, self._COL_PS2Y)
        col_fh1x = self._fc(df.columns, self._COL_FH1X)
        col_fh1y = self._fc(df.columns, self._COL_FH1Y)
        col_aop  = self._fc(df.columns, self._COL_AOP)

        if col_ps1x is None or col_ps1y is None:
            auto = self._autodetect_landmark_cols(df.columns)
            if auto:
                col_ps1x = col_ps1x or auto.get('ps1x')
                col_ps1y = col_ps1y or auto.get('ps1y')
                col_ps2x = col_ps2x or auto.get('ps2x')
                col_ps2y = col_ps2y or auto.get('ps2y')
                col_fh1x = col_fh1x or auto.get('fh1x')
                col_fh1y = col_fh1y or auto.get('fh1y')

        col_ps1_c  = self._fc(df.columns, ['ps1'])
        col_ps2_c  = self._fc(df.columns, ['ps2'])
        col_fh1_c  = self._fc(df.columns, ['fh1'])
        col_tang_c = self._fc(df.columns, self._COL_TANG)

        print(f'  IUGC CSV: {os.path.basename(csv_path)} ({len(df)} rows)')
        print(f'    all cols: {list(df.columns)}')
        print(f'    split cols : ps1x={col_ps1x} ps1y={col_ps1y} ps2x={col_ps2x} '
              f'ps2y={col_ps2y} fh1x={col_fh1x} fh1y={col_fh1y}')
        print(f'    combined   : ps1={col_ps1_c} ps2={col_ps2_c} fh1={col_fh1_c} aop={col_aop}')

        result = {}
        for _, row in df.iterrows():
            fname = str(row[col_name]).strip()
            if not any(fname.lower().endswith(e) for e in self.IMG_EXTS):
                fname += '.jpg'

            def _lm(cx, cy, cc):
                if cx and cy:
                    _x = sv(row, cx, self.sx)
                    _y = sv(row, cy, self.sy)
                    return [_x, _y] if (_x is not None and _y is not None) else None
                if cc:
                    return self._parse_coord(row.get(cc), self.sx, self.sy)
                return None

            result[fname] = {
                'PS1': _lm(col_ps1x, col_ps1y, col_ps1_c),
                'PS2': _lm(col_ps2x, col_ps2y, col_ps2_c),
                'FH1': _lm(col_fh1x, col_fh1y, col_fh1_c),
                # The validation and test files name the head point 'AOP Tangency', the training
                # file names it 'FH1'. It is the same anatomical point, the AoP tangent point.
                # _load_dir puts both into FH2.
                'FH2': self._parse_coord(row.get(col_tang_c), self.sx, self.sy)
                       if col_tang_c else None,
                'AoP': sv(row, col_aop),
            }
        return result

    def _parse_coord(self, val, sx=1.0, sy=1.0):
        import ast as _ast
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        try:
            parsed = _ast.literal_eval(str(val).strip())
            if isinstance(parsed, (tuple, list)) and len(parsed) >= 2:
                return [float(parsed[0]) * sx, float(parsed[1]) * sy]
        except Exception:
            pass
        s = str(val).strip().strip('()[]').replace(',', ' ')
        parts = [p for p in s.split() if p]
        if len(parts) >= 2:
            try:
                return [float(parts[0]) * sx, float(parts[1]) * sy]
            except ValueError:
                pass
        return None

    def _load_dir(self, img_dir, ann, tag):
        if not os.path.isdir(img_dir):
            print(f'  IUGC: dir not found: {img_dir}')
            return []
        samples = []
        missing = 0
        for fname in sorted(os.listdir(img_dir)):
            if not any(fname.lower().endswith(e) for e in self.IMG_EXTS):
                continue
            img_path = os.path.join(img_dir, fname)
            img, ok  = load_image(img_path)
            if not ok:
                missing += 1; continue
            h, w = img.shape
            a    = ann.get(fname, {})
            # harmonise IUGC with MF-Video and with the AoP formula (vertex = PS2,
            # tangent point = FH2), verified against the datasets' own ground-truth AoP:
            #  - IUGC lists the two symphysis end points in the opposite order -> swap them
            #  - IUGC has one head point, the AoP tangent point; the CSVs call it 'fh1'
            #    (training part) or 'aop tangency' (validation and test part) -> always store it as FH2
            #    (MF-Video: FH1 = head-symphysis-distance point, FH2 = AoP tangent point)
            ps1  = a.get('PS2'); ps2 = a.get('PS1')
            fh1  = None
            fh2  = a.get('FH2') if a.get('FH2') is not None else a.get('FH1')
            if C.LANDMARK_ORDER == 'shipped':     # Finding 2 only: the columns as the files give them
                ps1, ps2, fh1, fh2 = a.get('PS1'), a.get('PS2'), a.get('FH1'), a.get('FH2')
            aop  = a.get('AoP')
            has_lmk = any(p is not None for p in [ps1, ps2, fh1, fh2])
            samples.append({
                'id':                os.path.splitext(fname)[0],
                'image_path':        img_path,
                'segmentation_path': None,
                'dataset':           'IUGC2024',
                'ellipse':           None,
                'biometry':          {'AoP': aop} if aop is not None else None,
                'landmarks':         {'PS1': ps1, 'PS2': ps2, 'FH1': fh1, 'FH2': fh2},
                'metadata':          {'pixel_size': None, 'original_shape': (h, w)},
                'task': {
                    'has_segmentation':   False,
                    'has_landmarks':      has_lmk,
                    'has_classification': False,
                },
                'quality': {'valid_image': True, 'valid_mask': False, 'is_labeled': has_lmk},
            })
        n_lmk = sum(1 for s in samples if s['task']['has_landmarks'])
        print(f'  {tag:<30}  images: {len(samples):>5}  with_lm: {n_lmk:>5}  unreadable: {missing}')
        return samples

    def load(self):
        print(f'==== IUGC 2025 ====')
        print(f'  base: {self.base}')
        if not os.path.isdir(self.base):
            print(f'  ERROR: base not found; check the IUGC path in configs/config.yaml')
            return []
        all_samples = []
        train_dir = self._find_dir(self.base, ['Training', 'Train', 'training', 'train'])
        if train_dir:
            labeled_dir = self._find_dir(train_dir, ['Labeled cases', 'labeled_cases', 'Labeled', 'labeled'])
            csv_path    = self._find_csv(train_dir) or \
                          (self._find_csv(labeled_dir) if labeled_dir else None)
            ann = self._parse_csv(csv_path) if csv_path else {}
            if labeled_dir:
                all_samples.extend(self._load_dir(labeled_dir, ann, 'Training/Labeled cases'))
        val_dir = self._find_dir(self.base, ['Validation', 'Val', 'val', 'validation'])
        if val_dir:
            val_csv = self._find_csv(val_dir)
            val_ann = self._parse_csv(val_csv) if val_csv else {}
            all_samples.extend(self._load_dir(val_dir, val_ann, 'Validation'))
        test_dir = self._find_dir(self.base, ['Testing', 'Test', 'test', 'testing'])
        if test_dir:
            # Testing images are read without their labels, as in the paper's runs, unless test_labels is set
            # (the benchmark split, which tests on them)
            test_ann = {}
            if getattr(self, 'test_labels', False):
                test_csv = self._find_csv(test_dir)
                test_ann = self._parse_csv(test_csv) if test_csv else {}
            all_samples.extend(self._load_dir(test_dir, test_ann, 'Testing'))
        n_lmk = sum(1 for s in all_samples if s['task']['has_landmarks'])
        print(f'  ─' * 58)
        print(f'  TOTAL: {len(all_samples)}  |  with landmarks: {n_lmk}')
        return all_samples


def find_mfvideo_root(root_path):
    # Auto-extract if a zip file is passed
    if root_path.endswith('.zip'):
        extract_dir = root_path.replace('.zip', '')
        if os.path.exists(extract_dir):
            print(f"Found already-extracted folder: {extract_dir}")
        elif os.path.exists(root_path):
            print(f"Extracting {root_path} → {extract_dir}")
            with zipfile.ZipFile(root_path, 'r') as z:
                z.extractall(extract_dir)
        else:
            raise FileNotFoundError(
                f"Neither the zip '{root_path}' nor the extracted folder '{extract_dir}' were found."
            )
        root_path = extract_dir

    # Walk into single-child folders, extracting nested ZIPs along the way
    while True:
        contents = os.listdir(root_path)
        lower_contents = [c.lower() for c in contents]

        # Check for expected MF-Video structure using substring match
        # (handles timestamp-suffixed dirs like 'train-20251119T060603Z-1-001')
        SPLIT_KEYWORDS = ['train', 'val', 'test', 'videos', 'seg', 'dataset']
        if any(
            any(kw in d for kw in SPLIT_KEYWORDS)
            for d in lower_contents
        ):
            return root_path

        # Extract any nested ZIPs found in current folder
        nested_zips = [c for c in contents if c.endswith('.zip')]
        for nz in nested_zips:
            nz_path = os.path.join(root_path, nz)
            nz_out  = nz_path.replace('.zip', '')
            if not os.path.exists(nz_out):
                print(f"Extracting nested zip: {nz_path} → {nz_out}")
                with zipfile.ZipFile(nz_path, 'r') as z:
                    z.extractall(nz_out)

        # Descend into subdirectories only (re-list after extraction)
        subdirs = [c for c in os.listdir(root_path)
                   if os.path.isdir(os.path.join(root_path, c))]

        if len(subdirs) == 1:
            root_path = os.path.join(root_path, subdirs[0])
        else:
            break

    raise ValueError(f'Could not find MF-Video data folders under {root_path}')

class MFVideoDataset:
    VIDEO_EXTS  = ('.mp4', '.avi', '.mov', '.mkv', '.wmv')
    IMG_EXTS    = ('.png', '.jpg', '.jpeg')
    MAX_FRAMES  = 50
    NATIVE_RES  = 512
 
    _COL_NAME = ['frame_name', 'filename', 'name', 'image_name', 'img_name', 'frame', 'file']
    _COL_STD  = ['standard', 'std', 'class', 'label', 'is_standard', 'std_class']
    _COL_AOP  = ['aop', 'angle_of_progression', 'aop_gt', 'aop_label']
    _COL_HSD  = ['hsd', 'head_symphysis_distance', 'hsd_gt']
    _COL_PS1X = ['ps1_x', 'ps1x', 'x_ps1']; _COL_PS1Y = ['ps1_y', 'ps1y', 'y_ps1']
    _COL_PS2X = ['ps2_x', 'ps2x', 'x_ps2']; _COL_PS2Y = ['ps2_y', 'ps2y', 'y_ps2']
    _COL_FH1X = ['fh1_x', 'fh1x', 'x_fh1']; _COL_FH1Y = ['fh1_y', 'fh1y', 'y_fh1']
    _COL_FH2X = ['fh2_x', 'fh2x', 'x_fh2']; _COL_FH2Y = ['fh2_y', 'fh2y', 'y_fh2']
    _COL_LFI  = ['labeled_frame_index', 'labeled_frame_idx', 'frame_index', 'frame_idx']
 
    def __init__(self, root_path, target_size=(256, 256), ssim_threshold=0.90):
        self.root           = root_path
        self.target_size    = target_size
        self.ssim_threshold = ssim_threshold
        self.seg_dir        = os.path.join(root_path, 'seg')
        self.videos_dir     = os.path.join(root_path, 'videos')
        self.cls_dir        = os.path.join(root_path, 'cls')
        self.info_csv       = self._find_info_csv()
        self.lm_sx          = target_size[0] / self.NATIVE_RES
        self.lm_sy          = target_size[1] / self.NATIVE_RES
        split_tag           = os.path.basename(root_path)
        # frames are cut from the videos once and kept in cache/ of this repository, where the audit reads them too
        cache_base          = os.environ.get('DN_CACHE') or ('/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.join(C._REPO, 'cache'))
        self.cache_dir      = os.path.join(cache_base, f'mfv_frames_{split_tag}')
 
    def _find_info_csv(self):
        try:
            for f in sorted(os.listdir(self.root)):
                if f.endswith('_info.csv') or f == 'info.csv':
                    return os.path.join(self.root, f)
        except OSError:
            pass
        return None
 
    @staticmethod
    def _fc(df_cols, cands):
        lmap = {c.lower().strip(): c for c in df_cols}
        for c in cands:
            if c.lower() in lmap:
                return lmap[c.lower()]
        return None
 
    def _is_train_format(self):
        if not os.path.isdir(self.seg_dir):
            return False
        try:
            for d in os.listdir(self.seg_dir):
                full = os.path.join(self.seg_dir, d)
                if os.path.isdir(full) and os.path.isdir(os.path.join(full, 'mask')):
                    return True
        except OSError:
            pass
        return False
 
    def _get_train_frames_from_seg(self):
        entries, vstems = [], []
        try:
            seg_items = sorted(os.listdir(self.seg_dir))
        except OSError:
            return entries, vstems
        for vstem in seg_items:
            vstem_path = os.path.join(self.seg_dir, vstem)
            if not os.path.isdir(vstem_path):
                continue
            mask_dir = os.path.join(vstem_path, 'mask')
            if not os.path.isdir(mask_dir):
                continue
            vstems.append(vstem)
            for mf in sorted(os.listdir(mask_dir)):
                fi = self._parse_fi_from_mask(mf, vstem)
                if fi is not None:
                    entries.append((vstem, fi, os.path.join(mask_dir, mf)))
        return entries, vstems
 
    @staticmethod
    def _parse_fi_from_mask(mask_fname, vstem):
        stem   = os.path.splitext(mask_fname)[0]
        prefix = vstem + '_'
        if stem.startswith(prefix):
            rest  = stem[len(prefix):]
            parts = rest.split('_')
            for p in parts:
                try:
                    v = int(p)
                    if v != 6 or len(parts) == 1:
                        return v
                except ValueError:
                    continue
        for part in stem.split('_'):
            try:
                v = int(part)
                if v != 6:
                    return v
            except ValueError:
                continue
        return None
 
    @staticmethod
    def _vid_norm_keys(vstem):
        import re as _re
        keys = [vstem]
        ascii_suffix = ''
        for ch in vstem:
            if ord(ch) < 128:
                ascii_suffix += ch
            else:
                ascii_suffix = ''
        if ascii_suffix and ascii_suffix != vstem:
            keys.append(ascii_suffix)
            vstem = ascii_suffix
        stripped = _re.sub(r'(\d{8})T(\d{6})', r'\1\2', vstem)
        if stripped != vstem:
            keys.append(stripped)
        return keys
 
    def _build_seg_to_vid_map(self, seg_vstems, vid_by_stem_raw):
        import unicodedata
        aug = {}
        for vs, vp in vid_by_stem_raw.items():
            aug[vs] = vp
            for nk in self._vid_norm_keys(vs):
                aug.setdefault(nk, vp)
            for form in ('NFC', 'NFD', 'NFKC', 'NFKD'):
                aug.setdefault(unicodedata.normalize(form, vs), vp)
        result    = {}
        unmatched = []
        for vstem in seg_vstems:
            hit = aug.get(vstem)
            if hit is None:
                for nk in self._vid_norm_keys(vstem):
                    hit = aug.get(nk)
                    if hit: break
            if hit is None:
                for form in ('NFC', 'NFD', 'NFKC', 'NFKD'):
                    hit = aug.get(unicodedata.normalize(form, vstem))
                    if hit: break
            if hit:
                result[vstem] = hit; continue
            import re as _re
            vstem_t = _re.sub(r'(\d{8})T(\d{6})', r'\1\2', vstem)
            if vstem_t != vstem:
                hit = aug.get(vstem_t)
                if hit:
                    result[vstem] = hit; continue
            unmatched.append(vstem)
        if unmatched:
            import re as _re
            still_unmatched = []
            used = set(result.values())
            for vstem in unmatched:
                vstem_t = _re.sub(r'(\d{8})T(\d{6})', r'\1\2', vstem)
                hit = None
                for vs, vp in vid_by_stem_raw.items():
                    if vp in used: continue
                    ascii_vs = ''
                    for ch in vs:
                        if ord(ch) < 128: ascii_vs += ch
                        else: ascii_vs = ''
                    vs_t = _re.sub(r'(\d{8})T(\d{6})', r'\1\2', ascii_vs or vs)
                    if (vstem in vs or vstem in ascii_vs
                            or vstem_t in vs or vstem_t in ascii_vs
                            or vstem_t == vs_t):
                        hit = vp; break
                if hit:
                    result[vstem] = hit; used.add(hit)
                else:
                    still_unmatched.append(vstem)
            unmatched = still_unmatched
        if unmatched:
            used_vids  = set(result.values())
            spare_vids = sorted(v for v in vid_by_stem_raw.values() if v not in used_vids)
            if len(unmatched) == len(spare_vids):
                for vstem, vid in zip(sorted(unmatched), spare_vids):
                    result[vstem] = vid
                print(f'  positional fallback matched {len(unmatched)} video(s)')
            else:
                print(f'  WARNING: {len(unmatched)} seg stems unmatched after all passes')
        return result
 
    def _load_landmark_json(self):
        if not os.path.isdir(self.seg_dir):
            return {}
        for fname in ['landmark.json', 'landmarks.json']:
            p = os.path.join(self.seg_dir, fname)
            if os.path.exists(p):
                try:
                    with open(p, encoding='utf-8') as f:
                        return json.load(f)
                except Exception:
                    pass
        return {}
 
    def _parse_lm_entry(self, entry):
        def _pt(raw):
            if not raw or len(raw) < 2:
                return None
            try:
                return [float(raw[1]) * self.lm_sx, float(raw[0]) * self.lm_sy]
            except Exception:
                return None
        ps_pts = entry.get('ps_points', [])
        ps1 = _pt(ps_pts[0]) if len(ps_pts) > 0 else None
        ps2 = _pt(ps_pts[1]) if len(ps_pts) > 1 else None
        fh1 = _pt(entry.get('hsd_point'))
        fh2 = _pt(entry.get('aop_tangency'))
        return ps1, ps2, fh1, fh2, entry.get('aop'), entry.get('hsd')
 
    def _lm_lookup(self, lm_data, vstem, fi, is_val_test):
        if not lm_data:
            return None
        if is_val_test:
            candidates = [
                f'{vstem}.png', f'{vstem}_6.png',
                f'{vstem}.avi', f'{vstem}.mp4', f'{vstem}.mkv',
                vstem,
            ]
            if fi is not None:
                candidates += [f'{vstem}_{fi}_6.png', f'{vstem}_{fi}.png']
        else:
            candidates = []
            if fi is not None:
                candidates += [
                    f'{vstem}_{fi}_6.png', f'{vstem}_{fi}.png',
                    f'{vstem}_{fi:06d}.png', f'{vstem}_{fi:06d}_6.png',
                ]
            candidates += [f'{vstem}.png', vstem]
        for k in candidates:
            entry = lm_data.get(k)
            if entry:
                return entry
        prefix = vstem + '_'
        for k, entry in lm_data.items():
            if k.startswith(prefix):
                return entry
        return None
 
    def _parse_info_csv(self):
        if not self.info_csv or not os.path.exists(self.info_csv):
            return {}
        df = safe_read_csv(self.info_csv)
        df.columns = [c.strip().lower() for c in df.columns]
        col_name = self._fc(df.columns, self._COL_NAME)
        if col_name is None:
            return {}
 
        def sv(row, col, scale=1.0):
            if col is None: return None
            v = row.get(col)
            return float(v) * scale if v is not None and pd.notna(v) else None
 
        is_val_test = self._fc(df.columns, ['sp_count', 'nsp_count']) is not None
        col_lfi  = self._fc(df.columns, self._COL_LFI)
        col_std  = self._fc(df.columns, self._COL_STD)
        col_aop  = self._fc(df.columns, self._COL_AOP)
        col_hsd  = self._fc(df.columns, self._COL_HSD)
        col_ps1x = self._fc(df.columns, self._COL_PS1X)
        col_ps1y = self._fc(df.columns, self._COL_PS1Y)
        col_ps2x = self._fc(df.columns, self._COL_PS2X)
        col_ps2y = self._fc(df.columns, self._COL_PS2Y)
        col_fh1x = self._fc(df.columns, self._COL_FH1X)
        col_fh1y = self._fc(df.columns, self._COL_FH1Y)
        col_fh2x = self._fc(df.columns, self._COL_FH2X)
        col_fh2y = self._fc(df.columns, self._COL_FH2Y)
        result = {}
        for _, row in df.iterrows():
            raw   = str(row[col_name]).strip()
            fbase, fext = os.path.splitext(raw)
            is_vid = fext.lower() in self.VIDEO_EXTS
            fi = None
            if is_vid and col_lfi is not None:
                lfi_raw = row.get(col_lfi)
                if lfi_raw is not None and pd.notna(lfi_raw):
                    try:
                        s = str(lfi_raw)
                        parts = [int(x.strip()) for x in s.replace(',', ' ').split()
                                 if x.strip().lstrip('-').isdigit()]
                        fi = parts[0] if parts else None
                    except Exception:
                        pass
            ps1 = [sv(row, col_ps1x), sv(row, col_ps1y)]
            ps2 = [sv(row, col_ps2x), sv(row, col_ps2y)]
            fh1 = [sv(row, col_fh1x), sv(row, col_fh1y)]
            fh2 = [sv(row, col_fh2x), sv(row, col_fh2y)]
            key = (fbase + '.png' if is_val_test
                   else f'{fbase}_{fi:06d}.png' if fi is not None
                   else fbase + '.png')
            result[key] = {
                'video_stem':  fbase,
                'is_val_test': is_val_test,
                'frame_idx':   fi,
                'std_class':   int(sv(row, col_std)) if sv(row, col_std) is not None else None,
                'AoP': sv(row, col_aop), 'HSD': sv(row, col_hsd),
                'PS1': ps1 if None not in ps1 else None,
                'PS2': ps2 if None not in ps2 else None,
                'FH1': fh1 if None not in fh1 else None,
                'FH2': fh2 if None not in fh2 else None,
            }
        return result
 
    def _parse_cls_csv(self):
        for fname in ['class_label.csv', 'cls_label.csv']:
            p = os.path.join(self.cls_dir, fname)
            if os.path.exists(p):
                df = safe_read_csv(p)
                df.columns = [c.strip().lower() for c in df.columns]
                cn = self._fc(df.columns, self._COL_NAME)
                cs = self._fc(df.columns, self._COL_STD)
                if cn is None: return {}
                r = {}
                for _, row in df.iterrows():
                    fn = str(row[cn]).strip()
                    try:
                        r[fn] = int(row[cs]) if cs and pd.notna(row.get(cs)) else None
                    except Exception:
                        r[fn] = None
                return r
        return {}
 
    def _extract_frame_by_index(self, video_path, frame_idx, out_path):
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            cv2.imwrite(out_path, gray)
            return True
        try:
            import subprocess, shutil
            if shutil.which('ffmpeg') is None: return False
            cap2 = cv2.VideoCapture(video_path)
            fps  = cap2.get(cv2.CAP_PROP_FPS) or 25.0; cap2.release()
            ts   = frame_idx / max(fps, 1.0)
            r    = subprocess.run(
                ['ffmpeg', '-y', '-loglevel', 'error',
                 '-ss', f'{ts:.6f}', '-i', video_path,
                 '-vframes', '1', '-pix_fmt', 'gray', out_path],
                capture_output=True, timeout=30)
            return r.returncode == 0 and os.path.exists(out_path)
        except Exception:
            return False
 
    def _prefetch(self, tasks):
        """Cut the frames that are not in the cache yet with DN_EXTRACT_THREADS threads (default 1: nothing is done
        here and the loading loop cuts them one by one, as before). Each frame comes from the same call with the same
        arguments as in that loop, so the files are the same; OpenCV releases the interpreter lock while it decodes."""
        n = int(os.environ.get('DN_EXTRACT_THREADS', '1') or 1)
        todo = list({t[2]: t for t in tasks if not os.path.exists(t[2])}.values())
        if n <= 1 or not todo:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda t: self._extract_frame_by_index(*t), todo))
        print(f'  cut {len(todo)} frames with {n} threads')

    def _vt_source(self, frame_stem, ann, vid_by_stem):
        """(video path, frame index) of a validation or test frame, or (None, None) when its video is missing"""
        vstem    = ann.get('video_stem') or frame_stem
        fi       = ann.get('frame_idx')
        vid_path = vid_by_stem.get(vstem)
        if vid_path is None:
            vid_path, fi = self._parse_frame_stem(frame_stem, vid_by_stem)
        if vid_path is None and frame_stem in vid_by_stem:
            vid_path = vid_by_stem[frame_stem]
        if vid_path is None:
            return None, None
        if fi is None:
            cap = cv2.VideoCapture(vid_path)
            fi  = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
            cap.release()
        return vid_path, fi

    def _parse_frame_stem(self, frame_stem, vid_by_stem):
        for n in range(1, frame_stem.count('_') + 1):
            parts = frame_stem.rsplit('_', n)
            try:
                fi    = int(parts[-1])
                vstem = '_'.join(parts[:-n])
                if vstem in vid_by_stem:
                    return vid_by_stem[vstem], fi
            except (ValueError, IndexError):
                continue
        return None, None
 
    def load(self):
        split = os.path.basename(self.root)
        print(f'====== MF-Video [{split}] ======')
        if not os.path.isdir(self.root):
            print(f'  ERROR: root not found: {self.root}'); return []
        os.makedirs(self.cache_dir, exist_ok=True)
        lm_data    = self._load_landmark_json()
        cls_labels = self._parse_cls_csv()
        vid_by_stem = {}
        if os.path.isdir(self.videos_dir):
            for vf in os.listdir(self.videos_dir):
                if any(vf.lower().endswith(e) for e in self.VIDEO_EXTS):
                    vid_by_stem[os.path.splitext(vf)[0]] = os.path.join(self.videos_dir, vf)
        print(f'  videos/: {len(vid_by_stem)}  |  lm JSON: {len(lm_data)} entries')
        if self._is_train_format():
            return self._load_train(vid_by_stem, lm_data, cls_labels)
        else:
            return self._load_val_test(vid_by_stem, lm_data, cls_labels)
 
    def _load_train(self, vid_by_stem, lm_data, cls_labels):
        seg_entries, seg_vstems = self._get_train_frames_from_seg()
        stem_to_vid = self._build_seg_to_vid_map(seg_vstems, vid_by_stem)
        print(f'  seg tree: {len(seg_vstems)} subjects, {len(seg_entries)} labeled frames')
        print(f'  video map: {len(stem_to_vid)}/{len(seg_vstems)} matched')
        self._prefetch([(stem_to_vid[v], fi, os.path.join(self.cache_dir, f'{v}_{fi:06d}.png'))
                        for v, fi, _ in seg_entries if stem_to_vid.get(v) is not None])
        samples = []
        n_ok = n_fail = 0
        for vstem, fi, mask_path in seg_entries:
            cache_fname = f'{vstem}_{fi:06d}.png'
            cache_path  = os.path.join(self.cache_dir, cache_fname)
            if not os.path.exists(cache_path):
                vid_path = stem_to_vid.get(vstem)
                if vid_path is None:
                    n_fail += 1; continue
                if not self._extract_frame_by_index(vid_path, fi, cache_path):
                    n_fail += 1; continue
            img, ok = load_image(cache_path)
            if not ok:
                n_fail += 1; continue
            n_ok += 1
            valid_mask = False
            if os.path.exists(mask_path):
                _, valid_mask = load_image(mask_path)
            lm_entry = self._lm_lookup(lm_data, vstem, fi, is_val_test=False)
            if lm_entry:
                ps1, ps2, fh1, fh2, aop_v, hsd_v = self._parse_lm_entry(lm_entry)
            else:
                ps1 = ps2 = fh1 = fh2 = aop_v = hsd_v = None
            std = cls_labels.get(cache_fname) or cls_labels.get(vstem)
            has_lmk = any(p is not None for p in [ps1, ps2, fh1, fh2])
            h, w = img.shape
            samples.append(self._make_sample(
                cache_fname, cache_path, mask_path, valid_mask,
                ps1, ps2, fh1, fh2, aop_v, hsd_v, std, has_lmk, h, w))
        n_seg = sum(s['task']['has_segmentation'] for s in samples)
        n_lm  = sum(s['task']['has_landmarks']    for s in samples)
        print(f'  extracted: {n_ok}  failed: {n_fail}')
        print(f'  loaded: {len(samples)}  |  seg: {n_seg}  |  landmarks: {n_lm}')
        return samples
 
    def _load_val_test(self, vid_by_stem, lm_data, cls_labels):
        info = self._parse_info_csv()
        print(f'  info CSV: {os.path.basename(self.info_csv) if self.info_csv else "None"} ({len(info)} rows)')
        _tasks = []
        for _fname, _ann in info.items():
            _cp = os.path.join(self.cache_dir, _fname)
            if not os.path.exists(_cp):
                _vp, _fi = self._vt_source(os.path.splitext(_fname)[0], _ann, vid_by_stem)
                if _vp is not None:
                    _tasks.append((_vp, _fi, _cp))
        self._prefetch(_tasks)
        samples = []
        n_ok = n_fail = 0
        for fname, ann in info.items():
            frame_stem = os.path.splitext(fname)[0]
            cache_path = os.path.join(self.cache_dir, fname)
            if not os.path.exists(cache_path):
                vid_path, fi = self._vt_source(frame_stem, ann, vid_by_stem)   # the same code as before
                if vid_path is None:
                    n_fail += 1; continue
                if not self._extract_frame_by_index(vid_path, fi, cache_path):
                    n_fail += 1; continue
            img, ok = load_image(cache_path)
            if not ok:
                n_fail += 1; continue
            n_ok += 1
            mask_path  = None
            valid_mask = False
            if os.path.isdir(self.seg_dir):
                vstem = ann.get('video_stem') or frame_stem
                for ext in self.IMG_EXTS:
                    p = os.path.join(self.seg_dir, vstem + ext)
                    if os.path.exists(p):
                        _, valid_mask = load_image(p); mask_path = p; break
                if mask_path is None:
                    p = os.path.join(self.seg_dir, fname)
                    if os.path.exists(p):
                        _, valid_mask = load_image(p); mask_path = p
                if mask_path is None:
                    prefix = vstem + '_'
                    try:
                        for seg_f in sorted(os.listdir(self.seg_dir)):
                            if seg_f.startswith(prefix) and any(
                                    seg_f.lower().endswith(e) for e in self.IMG_EXTS):
                                p = os.path.join(self.seg_dir, seg_f)
                                _, valid_mask = load_image(p)
                                mask_path = p; break
                    except OSError:
                        pass
            vstem    = ann.get('video_stem') or frame_stem
            fi       = ann.get('frame_idx')
            lm_entry = self._lm_lookup(lm_data, vstem, fi,
                                        is_val_test=ann.get('is_val_test', True))
            if lm_entry:
                ps1, ps2, fh1, fh2, aop_v, hsd_v = self._parse_lm_entry(lm_entry)
            else:
                ps1 = ann.get('PS1'); ps2 = ann.get('PS2')
                fh1 = ann.get('FH1'); fh2 = ann.get('FH2')
                aop_v = ann.get('AoP'); hsd_v = ann.get('HSD')
            std     = (ann.get('std_class') or cls_labels.get(fname)
                       or cls_labels.get(frame_stem))
            has_lmk = any(p is not None for p in [ps1, ps2, fh1, fh2])
            h, w = img.shape
            samples.append(self._make_sample(
                frame_stem, cache_path, mask_path, valid_mask,
                ps1, ps2, fh1, fh2, aop_v, hsd_v, std, has_lmk, h, w))
        n_seg = sum(s['task']['has_segmentation'] for s in samples)
        n_lm  = sum(s['task']['has_landmarks']    for s in samples)
        print(f'  extracted: {n_ok}  failed: {n_fail}')
        print(f'  loaded: {len(samples)}  |  seg: {n_seg}  |  landmarks: {n_lm}')
        return samples
 
    def _make_sample(self, sid, img_path, mask_path, valid_mask,
                     ps1, ps2, fh1, fh2, aop, hsd, std, has_lmk, h, w):
        return {
            'id':                sid,
            'image_path':        img_path,
            'segmentation_path': mask_path,
            'dataset':           'MF-Video',
            'ellipse':           None,
            'biometry':          {'AoP': aop, 'HSD': hsd},
            'landmarks':         {'PS1': ps1, 'PS2': ps2, 'FH1': fh1, 'FH2': fh2},
            'std_class':         std,
            'metadata':          {'pixel_size': None, 'original_shape': (h, w)},
            'task': {
                'has_segmentation':   mask_path is not None,
                'has_landmarks':      has_lmk,
                'has_classification': std is not None,
            },
            'quality': {'valid_image': True, 'valid_mask': valid_mask},
        }
 
 
def _find_split_dirs(base, keyword):
    hits = []
    try:
        entries = sorted(os.listdir(base))
    except (FileNotFoundError, OSError):
        return hits
    for name in entries:
        full = os.path.join(base, name)
        if not os.path.isdir(full): continue
        if name.lower() == keyword.lower():
            hits.append(full)
        elif keyword.lower() in name.lower():
            inner = os.path.join(full, keyword)
            hits.append(inner if os.path.isdir(inner) else full)
    return hits
 
MF_VIDEO_BASE = '../data/MF_Video.zip'


mfvideo_samples = []

 

def validate_dataset(samples):
    stats = {
        'total':               len(samples),
        'invalid_hc':          0,
        'invalid_annotations': 0,
        'invalid_masks':       0,
        'has_true_pixel_size': 0,   # samples with real MHA spacing
        'missing_pixel_size':  0,   # samples using PIXEL_MM_DEFAULT fallback
    }
    for s in samples:
        quality = s.get('quality', {})
        task    = s.get('task', {})
        meta    = s.get('metadata', {})

        if task.get('has_landmarks', False):
            if not quality.get('valid_hc',         True): stats['invalid_hc'] += 1
            if not quality.get('valid_annotation', True): stats['invalid_annotations'] += 1
        if task.get('has_segmentation', False):
            if not quality.get('valid_mask', True):       stats['invalid_masks'] += 1

        # pixel_size tracking
        ps = meta.get('pixel_size') if meta else None
        if ps is not None and ps > 0:
            stats['has_true_pixel_size'] += 1
        else:
            stats['missing_pixel_size'] += 1

    return stats


class UnifiedDataset:
    def __init__(self):
        self.datasets = []

    def add_dataset(self, loader):
        self.datasets.append(loader)

    def load_all(self):
        all_samples = []
        for ds in self.datasets:
            all_samples.extend(ds.load())
        return all_samples

    # new method - call after load_all() to audit spacing coverage -
    def pixel_size_summary(self, samples):
        """
        Print per-dataset pixel_size coverage.
        Samples with pixel_size=None will use PIXEL_MM_DEFAULT (0.5mm) in eval.
        PSFHS should show true spacing; all others will show None/fallback.
        """
        from collections import defaultdict
        by_ds = defaultdict(list)
        for s in samples:
            meta = s.get('metadata', {})
            ps   = meta.get('pixel_size') if meta else None
            by_ds[s.get('dataset', 'unknown')].append(ps)
        print('\n- Pixel Spacing Coverage -')
        for ds_name, values in sorted(by_ds.items()):
            known   = [v for v in values if v is not None and v > 0]
            missing = len(values) - len(known)
            if known:
                print(f'  {ds_name:<12}  N={len(values)}  '
                      f'true_spacing: {len(known)} '
                      f'(mean={np.mean(known):.3f}mm, '
                      f'range=[{min(known):.3f}, {max(known):.3f}])  '
                      f'fallback: {missing}')
            else:
                print(f'  {ds_name:<12}  N={len(values)}  '
                      f'true_spacing: 0  fallback (0.5mm): {missing}')
        print('--')

DOMAIN_MAP = {'PSFHS': 0, 'JNU-IFM': 0, 'MF-Video': 1, 'IUGC2024': 2}
 
 
 
 


# ---- DNDataset ----
class DNDataset(Dataset):
    """
    Unified loader for PSFHS + JNU-IFM + IUGC2024 + MF-Video.

    Augmentation pipeline (train only):
      1. Horizontal flip          (p=0.5)  - x-coords reflected, landmark identity preserved
      2. Rotation ±15°            (p=0.5)  - landmark-safe via affine transform
      3. Elastic deformation      (p=0.3)  - seg-only (lmk coords not corrected)
      4. Gamma / brightness jitter(p=0.5)
      5. Gaussian noise           (p=0.3)
      6. Coarse dropout           (p=0.2)  - seg-only, mimics ultrasound shadow

    Note on landmark flip: PS1/PS2 are the upper and the lower end of the pubic
    symphysis (not left/right symmetric), and FH1/FH2 are head points defined by
    their anatomical role (not spatial side). Horizontal flip reflects x-coordinates
    but does NOT swap landmark identities. This is consistent with TTA.
    """
    AUGMENT_P = 0.5

    def __init__(self, samples, augment=True, shape=None):
        self.samples = samples
        self.augment = augment
        self.shape = frame_shape() if shape is None else shape     # '' (a square), 'crop' or 'pad', see DN_SHAPE above

    def __len__(self): return len(self.samples)

    def _load_img(self, path, width=1.0):
        ext = os.path.splitext(str(path))[1].lower()
        if ext in ('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd'):
            arr = _read_mha_as_array(path)
            img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
        else:
            img = Image.open(path).convert('L')
        img = draw_frame(img, width, self.shape, Image.BILINEAR)
        return np.array(img, dtype=np.float32) / 255.0

    def _load_mask(self, path, width=1.0):
        if not path: return np.zeros((TARGET, TARGET), dtype=np.float32)
        ext = os.path.splitext(str(path))[1].lower()
        if ext in ('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd'):
            arr  = _read_mha_as_array(path)
            mask = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
        else:
            mask = Image.open(path).convert('L')
        mask = draw_frame(mask, width, self.shape, Image.NEAREST)
        m = np.array(mask, dtype=np.float32)
        return (m > 0).astype(np.float32)

        #DescentNet outputs a binary segmentation of the combined pubic-symphysis/fetal-head region, 
        #the merger is intentional. But if you ever want class-conditional evaluation, 
        #this pipeline silently merges both classes.
    
    def _aug(self, img, mask, lmk_tp):
        has_lmk = lmk_tp is not None

        # 1. Horizontal flip - reflect x only, NO identity swap for this anatomy
        if random.random() < self.AUGMENT_P:
            img  = img[:, ::-1].copy()
            mask = mask[:, ::-1].copy()
            if has_lmk:
                lmk_tp = lmk_tp.copy()
                lmk_tp[:, 0] = TARGET - 1 - lmk_tp[:, 0]   # reflect x-axis

        # 2. Rotation ±15° (landmark-safe via affine)
        if random.random() < self.AUGMENT_P:
            angle = random.uniform(-15.0, 15.0)
            img, mask, lmk_tp = _rotate_img_mask_lmk(img, mask, lmk_tp, angle)

        # 2b. Zoom 0.8 to 1.25 about the centre, only for A4 with scale augmentation (DN_AUG_SCALE)
        _sr = _aug_scale_range()
        if _sr is not None and random.random() < self.AUGMENT_P:
            scale = math.exp(random.uniform(math.log(_sr[0]), math.log(_sr[1])))
            img, mask, lmk_tp = _scale_img_mask_lmk(img, mask, lmk_tp, scale)

        # 3. Elastic deformation - seg-only (lmk coords not corrected by flow field)
        if random.random() < 0.3 and not has_lmk:
            img, mask = _elastic_transform(img, mask)

        # 4. Gamma / brightness jitter
        if random.random() < self.AUGMENT_P:
            gamma = random.uniform(0.75, 1.33)
            img   = np.clip(img ** gamma, 0, 1)
            img   = np.clip(img + random.uniform(-0.08, 0.08), 0, 1)

        # 5. Gaussian noise
        if random.random() < 0.3:
            noise = np.random.randn(*img.shape).astype(np.float32) * random.uniform(0.01, 0.04)
            img   = np.clip(img + noise, 0, 1)

        # 6. Coarse dropout - seg-only
        if random.random() < 0.2 and not has_lmk:
            img = _coarse_dropout(img)

        return img, mask, lmk_tp

    def __getitem__(self, idx):
        s   = self.samples[idx]
        dom = s.get('domain', 0)

        width    = true_width(s) if self.shape else 1.0
        img      = self._load_img(s['image_path'], width)
        seg_path = s.get('segmentation_path') or s.get('mask_path')
        mask     = self._load_mask(seg_path, width)
        lmks     = s.get('landmarks', {})
        has_seg  = bool(s['task'].get('has_segmentation'))

        lmk_tp_arr   = np.zeros((4, 2), dtype=np.float32)
        lmk_tp_valid = np.zeros(4,      dtype=np.float32)
        has_lmk_tp   = False

        if s['task'].get('has_landmarks'):
            for i, key in enumerate(['PS1', 'PS2', 'FH1', 'FH2']):
                v = lmks.get(key)
                # validate both coordinates - catches None y, NaN, and out-of-bounds
                if _is_valid_coord(v):
                    lmk_tp_arr[i]   = [float(v[0]), float(v[1])]
                    lmk_tp_valid[i] = 1.0
            has_lmk_tp = bool(lmk_tp_valid.any())

        if self.shape and has_lmk_tp:            # the points move with the frame, and a point that is cut off does not count
            ax, bx, ay, by = canvas_map(width, self.shape)
            for i in range(4):
                if lmk_tp_valid[i] > 0:
                    x, y = ax * lmk_tp_arr[i, 0] + bx, ay * lmk_tp_arr[i, 1] + by
                    inside = 1.0 <= x < TARGET - 1 and 1.0 <= y < TARGET - 1
                    lmk_tp_arr[i] = [x, y] if inside else [0.0, 0.0]
                    lmk_tp_valid[i] = float(inside)
            has_lmk_tp = bool(lmk_tp_valid.any())

        if self.augment:
            img, mask, lt = self._aug(img, mask, lmk_tp_arr if has_lmk_tp else None)
            if has_lmk_tp and lt is not None:
                lmk_tp_arr = lt
                # Re-validate after augmentation (rotation may push coords OOB)
                for i in range(4):
                    if lmk_tp_valid[i] > 0:
                        x, y = lmk_tp_arr[i]
                        if not (1.0 <= x < TARGET - 1 and 1.0 <= y < TARGET - 1):
                            lmk_tp_valid[i] = 0.0
                has_lmk_tp = bool(lmk_tp_valid.any())

        pixel_size = get_pixel_size(s)
        
        return {
            'image':        torch.tensor(img,          dtype=torch.float32).unsqueeze(0),
            'mask':         torch.tensor(mask,         dtype=torch.float32).unsqueeze(0),
            'lmk_tp':       torch.tensor(lmk_tp_arr,  dtype=torch.float32),
            'lmk_tp_valid': torch.tensor(lmk_tp_valid,dtype=torch.float32),
            'has_seg':      torch.tensor(float(has_seg)),
            'has_lmk_tp':   torch.tensor(float(has_lmk_tp)),
            'domain':       torch.tensor(dom, dtype=torch.long),
            'pixel_size': torch.tensor(pixel_size, dtype=torch.float32)
        }


# ===================== pipeline (load + split + loaders) =====================
def load_all_datasets(paths, benchmark=False):
    """Load the four releases. With benchmark=True every JNU-IFM recording is loaded (the paper's runs used 80% of
    the recordings) and the IUGC 2025 Testing images come with their labels, as the benchmark split needs."""
    PSFHS_PATH   = paths['PSFHS']
    JNU_PATH     = paths['JNU']
    IUGC_PATH    = paths['IUGC']
    MF_VIDEO_ZIP = paths['MFVIDEO']

    # Resolve MF-Video base (extract ZIP if needed)
    try:
        MF_VIDEO_BASE = find_mfvideo_root(MF_VIDEO_ZIP)
    except (FileNotFoundError, ValueError) as e:
        print(f'MF-Video base not resolved: {e}')
        MF_VIDEO_BASE = None

    # Dataset instances 
    psfhs_ds = PSFHSDataset(PSFHS_PATH)

    jnu_loader_full = JNUIFMDataset(JNU_PATH)
    jnu_train_pts = None if benchmark else jnu_loader_full.get_patient_split(val_ratio=0.2)[0]

 
    class _JNUWrapper:
        def __init__(self, loader, patient_ids):
            self._l, self._ids = loader, patient_ids
        def load(self):
            return self._l.load(patient_ids=self._ids)
 
 
    class _IUGCWrapper:
        def load(self):
            ds = IUGC2024Dataset(IUGC_PATH)
            ds.test_labels = benchmark
            return ds.load()
 
 
    class _MFVideoWrapper:
        def load(self):
            if not MF_VIDEO_BASE or not os.path.isdir(MF_VIDEO_BASE):
                print('MF-Video: MF_VIDEO_BASE not found - skipping.')
                return []
            out = []
            for kw in ['train', 'val', 'test']:
                for d in _find_split_dirs(MF_VIDEO_BASE, kw):
                    out.extend(MFVideoDataset(d).load())
            if not out:
                out.extend(MFVideoDataset(MF_VIDEO_BASE).load())
            return out
 
 
    unified = UnifiedDataset()
    for ds in [psfhs_ds, _JNUWrapper(jnu_loader_full, jnu_train_pts),
               _IUGCWrapper(), _MFVideoWrapper()]:
        unified.add_dataset(ds)
 
    data = unified.load_all()

    # ---- assemble all_samples and their domain labels ----
    all_samples = data
    for s in all_samples:
        s['domain'] = C.DOMAIN_MAP.get(s['dataset'], 0)
    for name in ['PSFHS', 'JNU-IFM', 'IUGC2024', 'MF-Video']:
        n = sum(1 for s in all_samples if s['dataset'] == name)
        print(f'  {name}: {n} samples')
    return all_samples


def _video_id(sample):
    if sample.get('dataset') == 'MF-Video':
        return 'mfv__' + os.path.basename(os.path.dirname(str(sample['image_path'])))
    if sample.get('dataset') == 'JNU-IFM':
        return 'jnu__' + str(sample.get('patient_id', sample.get('id', str(sample['image_path']))))
    _fallback = str(sample.get('image_path', str(hash(str(sample.get('id', ''))))))
    return f"__single__{_fallback}"


def _subset(samples, n, seed=42):
    if n is None or len(samples) <= n:
        return samples
    g = random.Random(seed); idx = list(range(len(samples))); g.shuffle(idx)
    return [samples[i] for i in sorted(idx[:n])]


def make_split(all_samples, seed=42, smoke=False, smoke_train=64, smoke_eval=32):
    """The split of the paper's runs: groups (a video, a recording or a single image) drawn at random,
    80% of the groups to train, 10% to validation and 10% to test."""
    groups = defaultdict(list)
    for s in all_samples:
        groups[_video_id(s)].append(s)
    group_keys = sorted(groups.keys())
    random.seed(seed)
    random.shuffle(group_keys)
    N = len(group_keys); n_tr = int(0.8 * N); n_va = int(0.1 * N)
    tr_keys = group_keys[:n_tr]; va_keys = group_keys[n_tr:n_tr + n_va]; te_keys = group_keys[n_tr + n_va:]
    tr = [s for k in tr_keys for s in groups[k]]
    va = [s for k in va_keys for s in groups[k]]
    te = [s for k in te_keys for s in groups[k]]
    random.shuffle(tr); random.shuffle(va); random.shuffle(te)
    if smoke:
        tr = _subset(tr, smoke_train, seed); va = _subset(va, smoke_eval, seed); te = _subset(te, smoke_eval, seed)
        print(f'[SMOKE] split capped -> tr={len(tr)} va={len(va)} te={len(te)}')
    return tr, va, te



# training images the benchmark split loads from each release (benchmark_split.csv, train, after the JNU-IFM classes
# that every run skips): PSFHS 958, MF-Video 2,070 + 167 + 33, IUGC 2025 labelled 300 + 45, JNU-IFM 6,735 - 3,573
BENCHMARK_TRAIN_PER_RELEASE = {'PSFHS': 958, 'MF-Video': 2270, 'IUGC2024 labelled': 345, 'JNU-IFM': 3162,
                               'IUGC2024 unlabelled': 0}
MATCH_SEED = 0


def _release_of(s):
    ds = s.get('dataset', '?')
    if ds == 'IUGC2024':
        return 'IUGC2024 labelled' if s.get('task', {}).get('has_landmarks') else 'IUGC2024 unlabelled'
    return ds


def match_benchmark_size(tr, caps=None, seed=MATCH_SEED):
    """keep at most as many training images per release as the benchmark split trains on, drawn at random with a
    fixed seed (the same images for every training seed), in their original order"""
    caps = BENCHMARK_TRAIN_PER_RELEASE if caps is None else caps
    by = defaultdict(list)
    for i, s in enumerate(tr):
        by[_release_of(s)].append(i)
    rng = random.Random(seed)
    keep, lines = set(), []
    for rel in sorted(by):
        idx = sorted(by[rel], key=lambda i: str(tr[i].get('image_path', i)))
        cap = caps.get(rel, len(idx))
        pick = idx if len(idx) <= cap else rng.sample(idx, cap)
        keep.update(pick)
        lines.append(f'{rel} {len(pick)}/{len(idx)}')
    out = [s for i, s in enumerate(tr) if i in keep]
    print('  same-size control: training images cut to the benchmark split per release: ' + ', '.join(lines)
          + f' (train={len(out)})')
    return out


def make_loaders(tr, va, te, batch, num_workers=int(os.environ.get('DN_WORKERS', 4))):
    kw = dict(batch_size=batch, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    tr_ld = DataLoader(DNDataset(tr, augment=True),  shuffle=True,  drop_last=True,  **kw)
    va_ld = DataLoader(DNDataset(va, augment=False), shuffle=False, drop_last=False, **kw)
    te_ld = DataLoader(DNDataset(te, augment=False), shuffle=False, drop_last=False, **kw)
    return tr_ld, va_ld, te_ld


# ===================== setup() =====================
# ===================== the de-duplicated benchmark split =====================
_BENCHMARK_RELEASE = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC 2025': 'IUGC2024'}


def benchmark_key(dataset, path):
    """(dataset, file name without extension): names the same image in the split file and in the loaded samples"""
    return dataset, os.path.splitext(os.path.basename(str(path).replace('\\', '/')))[0]


def read_benchmark_split(split_file):
    """{benchmark_key: 'train' | 'val' | 'test'} for the images this loader reads, and the number of JNU-IFM frames
    in the file whose class the loader skips (frames without the head in view)"""
    import csv as _csv
    if not os.path.isfile(split_file):
        raise FileNotFoundError(f'benchmark split not found: {split_file}')
    want, skipped = {}, 0
    with open(split_file, newline='', encoding='utf-8') as f:
        for r in _csv.DictReader(f):
            ds = _BENCHMARK_RELEASE[r['release']]
            lab = r.get('jnu_frame_label') or ''
            if ds == 'JNU-IFM' and lab and int(float(lab)) not in JNUIFMDataset.VALID_LABELS:
                skipped += 1
                continue
            want[benchmark_key(ds, r['image'])] = r['split']
    return want, skipped


def benchmark_split(all_samples, split_file):
    """train, val and test lists of the de-duplicated benchmark (release/split/benchmark_split.csv)"""
    want, skipped = read_benchmark_split(split_file)
    parts = {'train': [], 'val': [], 'test': []}
    found, extra = set(), 0
    for s in all_samples:
        k = benchmark_key(s['dataset'], s['image_path'])
        if k not in want or k in found:
            extra += 1
            continue
        found.add(k)
        parts[want[k]].append(s)
    print(f'  benchmark split: train={len(parts["train"])} val={len(parts["val"])} test={len(parts["test"])} '
          f'({extra} loaded images are not in the benchmark, {skipped} JNU-IFM frames of skipped classes)')
    missing = len(want) - len(found)
    if missing:
        print(f'  WARNING: {missing} benchmark images were not loaded; check the dataset paths in configs/config.yaml')
    return parts['train'], parts['val'], parts['test']


def setup(seed=42, smoke=False):
    set_global_seed(seed)
    if C.CFG.get('SPLIT') == 'benchmark':
        all_samples = load_all_datasets(C.PATHS, benchmark=True)
        tr, va, te = benchmark_split(all_samples, C.BENCHMARK_SPLIT_FILE)
        if smoke:
            tr, va, te = _subset(tr, 64, seed), _subset(va, 32, seed), _subset(te, 32, seed)
            print(f'[SMOKE] split capped -> tr={len(tr)} va={len(va)} te={len(te)}')
        return dict(all_samples=all_samples, tr=tr, va=va, te=te, seed=seed, smoke=smoke)
    all_samples = load_all_datasets(C.PATHS)
    split_seed = C.CFG.get('SPLIT_SEED')
    split_seed = seed if split_seed is None else int(split_seed)
    print(f"  split seed = {split_seed} (training seed = {seed})")
    tr, va, te = make_split(all_samples, seed=split_seed, smoke=smoke)
    if split_seed != seed:
        set_global_seed(seed)   # make_split re-seeded the RNGs; restore the training seed
    if os.environ.get('DN_TRAIN_MATCH', '').lower() == 'benchmark':
        tr = match_benchmark_size(tr)
    left_out = os.environ.get('DN_LEAVE_OUT', '').strip()      # one release is kept out of training and validation (Finding 1)
    if left_out:
        kept = [[s for s in part if s['dataset'] != left_out] for part in (tr, va)]
        if len(kept[0]) == len(tr):
            raise ValueError(f'DN_LEAVE_OUT={left_out!r}: no training image has this name')
        print(f'  {left_out} left out: {len(tr) - len(kept[0])} training and {len(va) - len(kept[1])} validation images')
        tr, va = kept
    print(f"  split: train={len(tr)} val={len(va)} test={len(te)}")
    return dict(all_samples=all_samples, tr=tr, va=va, te=te, seed=seed, smoke=smoke)

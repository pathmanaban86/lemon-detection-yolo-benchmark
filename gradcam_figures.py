
import os, glob, json
import numpy as np, cv2, torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO

# ---------------- paths (edit here only) ----------------
DRIVE  = "/content/drive/MyDrive"
CLEAN  = os.path.join(DRIVE, "LEMON DATA_CLEAN")
LOCAL  = "/content/lemon_local"
BENCH  = os.path.join(DRIVE, "LEMON_BENCH")
NEWDIR = os.path.join(CLEAN, "New test")
INITW  = os.path.join(DRIVE, "LEMON DATA")          # where yolo11s/m/l, yolo12n .pt live
OUT    = os.path.join(BENCH, "gradcam"); os.makedirs(OUT, exist_ok=True)

DATA_ROOT = LOCAL if os.path.isdir(os.path.join(LOCAL, "test", "images")) else CLEAN
TEST_IMG  = os.path.join(DATA_ROOT, "test", "images")
TEST_LBL  = os.path.join(DATA_ROOT, "test", "labels")

MODELS = ["YOLOv5nu", "YOLOv8n", "YOLOv11n", "YOLOv11s", "YOLOv11m", "YOLOv11l", "YOLOv12n"]
SEED, IMGSZ, CONF, ALPHA = 2, 640, 0.25, 0.45
FIG8_IMG = "IMG-20230502-WA0043_jpg.rf.a590cbd870efcb5f57e0e9cac3e2f6d9.jpg"   # test image with GT
S5_IMG   = None   # None = same rule as the old S5 (1-3 GT boxes, not mosaic-like)
S8_IMG   = "20250523_064404.jpg"   # external image, no labels
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------- 0. provenance check of the initial weights ----------------
def check_init_weights():
    """Official COCO checkpoints have nc=80 and were trained on coco.yaml.
    If any file shows nc=1 / a lemon data.yaml, it was NOT a COCO initialisation."""
    print("Initial-weight provenance:")
    for f in ["yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo12n.pt"]:
        p = os.path.join(INITW, f)
        if not os.path.exists(p):
            print(f"  {f:11}: not found"); continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = ck.get("model") or ck.get("ema")
        nc = getattr(m, "yaml", {}).get("nc", "?") if m is not None else "?"
        ta = ck.get("train_args") or {}
        flag = "" if nc == 80 else "   <-- NOT a COCO checkpoint, check!"
        print(f"  {f:11}: nc={nc} data={ta.get('data')} date={ck.get('date')}{flag}")


# ---------------- helpers ----------------
# explicit seed-2 checkpoints (as supplied)
WEIGHTS = {m: os.path.join(BENCH, m, "seed2", "stage2", "weights", "best.pt") for m in MODELS}

def best_pt(m, seed=SEED):
    p = WEIGHTS.get(m)
    if p and os.path.exists(p): return p
    c = glob.glob(os.path.join(BENCH, m, f"seed{seed}", "stage2", "*", "weights", "best.pt"))
    c += glob.glob(os.path.join(BENCH, m, f"seed{seed}", "stage2", "weights", "best.pt"))
    return c[0] if c else None

def letterbox(im, new=IMGSZ, color=(114, 114, 114)):
    h, w = im.shape[:2]; r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = (new - nh) // 2, (new - nw) // 2
    out = np.full((new, new, 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (top, left, nh, nw)

def load_gt(img_path):
    stem = os.path.splitext(os.path.basename(img_path))[0]
    f = os.path.join(TEST_LBL, stem + ".txt")
    if not os.path.exists(f): return []
    return [tuple(map(float, l.split()[1:5])) for l in open(f) if l.strip()]

def test_images():
    return sorted(f for f in glob.glob(os.path.join(TEST_IMG, "*")) if f.lower().endswith(IMG_EXT))

def pick_fig8():
    for p in test_images():
        if 6 <= len(load_gt(p)) <= 15: return p
    return test_images()[0]

def pick_s5(exclude=None):
    for p in test_images():
        gt = load_gt(p)
        if p == exclude or not (1 <= len(gt) <= 3): continue
        if len({(cx < 0.5, cy < 0.5) for cx, cy, _, _ in gt}) > 2: continue
        return p
    return test_images()[1]


# ---------------- Grad-CAM ----------------
class YoloGradCAM:
    def __init__(self, weights):
        self.net = YOLO(weights).model.float().to(DEV).eval()
        for p in self.net.parameters(): p.requires_grad_(True)
        det = self.net.model[-1]
        self.layer_ids = list(det.f) if isinstance(det.f, (list, tuple)) else [det.f]
        self.acts, self.grads, self.handles = {}, {}, []
        for i in self.layer_ids:
            self.handles.append(self.net.model[i].register_forward_hook(self._fwd(i)))

    def _fwd(self, i):
        def hook(mod, inp, out):
            self.acts[i] = out
            out.register_hook(lambda g, i=i: self.grads.__setitem__(i, g))
        return hook

    def __call__(self, img_rgb):
        x = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEV)
        self.acts.clear(); self.grads.clear(); self.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = self.net(x)
            y = out[0] if isinstance(out, (list, tuple)) else out     # (1, 4+nc, N)
            scores = y[0, 4]                                          # nc = 1 (lemon)
            sel = scores >= CONF
            n_sel = int(sel.sum())
            target = scores[sel].sum() if n_sel else scores.topk(10).values.sum()
            target.backward()
        cam = torch.zeros(IMGSZ, IMGSZ, device=DEV)
        for i in self.layer_ids:
            A, G = self.acts[i].detach(), self.grads[i]
            w = G.mean(dim=(2, 3), keepdim=True)
            c = F.relu((w * A).sum(1, keepdim=True))
            cam += F.interpolate(c, size=(IMGSZ, IMGSZ), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        if cam.max() <= 0: print("    warning: all-zero CAM")
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
        shapes = {i: tuple(self.acts[i].shape[2:]) for i in self.layer_ids}
        return cam, dict(layers=self.layer_ids, feature_hw=shapes,
                         n_target=n_sel if n_sel else 10,
                         target_rule="score>=CONF" if n_sel else "top-10 (none >= CONF)")

    def close(self):
        for h in self.handles: h.remove()


def detect(weights, img_rgb):
    r = YOLO(weights).predict(img_rgb[:, :, ::-1].copy(), imgsz=IMGSZ, conf=CONF,
                              device=0 if DEV == "cuda" else "cpu", verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy()


# ---------------- figure ----------------
def make_figure(img_path, fname, with_gt=True):
    raw = cv2.imread(img_path)[:, :, ::-1]
    base, (top, left, nh, nw) = letterbox(raw)
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.6)); axes = axes.ravel()
    axes[0].imshow(base)
    axes[0].set_title("Image with annotation" if with_gt else "Input image", fontsize=9)
    if with_gt:
        for cx, cy, bw, bh in load_gt(img_path):
            axes[0].add_patch(Rectangle((left + (cx - bw / 2) * nw, top + (cy - bh / 2) * nh),
                                        bw * nw, bh * nh, fill=False, ec="lime", lw=1.2))
    log = dict(image=os.path.basename(img_path), conf=CONF, alpha=ALPHA, seed=SEED,
               imgsz=IMGSZ, n_gt=len(load_gt(img_path)) if with_gt else None, models={})
    for ax, m in zip(axes[1:], MODELS):
        w = best_pt(m); ax.imshow(base)
        if not w:
            ax.set_title(f"{m} (no ckpt)", fontsize=9); continue
        g = YoloGradCAM(w); cam, info = g(base); g.close(); del g
        boxes = detect(w, base)
        ax.imshow(cam, cmap="jet", alpha=ALPHA)
        for x1, y1, x2, y2 in boxes:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", lw=0.8))
        ax.set_title(f"{m} ({len(boxes)} det.)", fontsize=9)
        info.update(n_det=int(len(boxes)), weights=w.replace(DRIVE + "/", ""))
        log["models"][m] = info
        print(f"    {m:9} layers={info['layers']} target={info['target_rule']} "
              f"n_target={info['n_target']} det={len(boxes)}")
        if DEV == "cuda": torch.cuda.empty_cache()
    for ax in axes: ax.axis("off")
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{fname}.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    json.dump(log, open(os.path.join(OUT, f"{fname}.json"), "w"), indent=2)
    print(f"[{fname}] {os.path.basename(img_path)} -> {OUT}")


# ---------------- run ----------------
if __name__ == "__main__":
    check_init_weights()
    print("\nCheckpoints:")
    for m in MODELS:
        p = best_pt(m); print(f"  {m:9}: {'OK  ' if p else 'MISSING'} {p or ''}")
    f8 = os.path.join(TEST_IMG, FIG8_IMG)
    print(f"  Fig 8    : {'OK' if os.path.exists(f8) else 'MISSING'} {f8} | GT boxes = {len(load_gt(f8))}")
    s8_path = os.path.join(NEWDIR, S8_IMG)
    print(f"  S8 image : {'OK' if os.path.exists(s8_path) else 'MISSING'} {s8_path}")
    if not os.path.isdir(TEST_IMG):
        raise SystemExit(f"Test images not found at {TEST_IMG}")
    fig8 = os.path.join(TEST_IMG, FIG8_IMG) if FIG8_IMG else pick_fig8()
    s5   = os.path.join(TEST_IMG, S5_IMG) if S5_IMG else pick_s5(exclude=fig8)
    print("\nFigure 8:"); make_figure(fig8, "figure8_gradcam")
    print("\nFigure S5:"); make_figure(s5, "figureS5_gradcam")
    new = sorted(f for f in glob.glob(os.path.join(NEWDIR, "*")) if f.lower().endswith(IMG_EXT))
    if new:
        s8 = os.path.join(NEWDIR, S8_IMG) if S8_IMG else new[0]
        print("\nFigure S8:"); make_figure(s8, "figureS8_gradcam", with_gt=False)
    else:
        print(f"\n[S8] no images in {NEWDIR}")


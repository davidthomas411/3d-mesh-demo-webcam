"""Re-pose the CT & PET volumes so the shoulder girdle and upper arms sit in the MHR/SKEL rest pose.

tools/build_ct_volume.py un-poses only the spine chain and head as a 1D function of height,
leaving the CT shoulders (clavicle, scapula, trapezius/deltoid) and hanging scanner arms in their
supine scan posture while tools/seat_limbs_on_mhr.py moved the mesh bones onto MHR's relaxed
shoulder-elbow axis. This tool rebuilds ct_volume.{json,bin} and ct_pet.{json,bin} from the raw
CT/PET + segmentations using a smooth 3D partition-of-unity warp that keeps the midline spine,
ribcage, lungs, abdomen, pelvis, and head on the SKEL-aligned spine map while depressing the
lateral shoulder girdle onto the seated clavicle/scapula and swinging the upper arms onto the
seated MHR humeri (and cleanly removing hanging flank forearms/hands).

Usage:
  python tools/repose_ct_shoulders.py SUBJECT_DIR CT_SUBJECT_PREFIX SEATED_ATLAS_PREFIX OUT_CT
      --fitted FITTED_PREFIX --skel SKEL_PREFIX --pet-out OUT_PET [--pet SUV_NII] [--extra-seg-dir DIR]
"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from anatomy import atlas_build as ab  # noqa: E402
from anatomy.runtime import Atlas  # noqa: E402
from tools.build_ct_volume import simulated_suv, skel_spine_targets  # noqa: E402


BONE_PREFIXES = (
    "hip_left", "hip_right", "sacrum", "skull", "rib_",
    "clavicula_", "scapula_", "humerus_", "femur_", "vertebrae_",
)
RESEATED = ("humerus_", "scapula_", "clavicula_", "femur_")
BAD = ("brain",)
GIRDLE_BONES = (
    "clavicula_left", "clavicula_right",
    "scapula_left", "scapula_right",
    "humerus_left", "humerus_right",
)


def umeyama(src, dst, scale=None):
    """dst ~ k R src + t (row vectors: dst = k src @ R.T + t)."""
    sc, dc = src.mean(0), dst.mean(0)
    Uu, sv, Vt = np.linalg.svd((dst - dc).T @ (src - sc))
    Dd = np.diag([1.0, 1.0, np.sign(np.linalg.det(Uu @ Vt))])
    R = Uu @ Dd @ Vt
    kk = float((sv * np.diag(Dd)).sum() / ((src - sc) ** 2).sum()) if scale is None else scale
    return kk, R, dc - kk * sc @ R.T


def pair_bones_only(ct, masks, ct_by):
    """Generate/extract CT meshes only for the bones required by the registration map."""
    vol = {n: int(m.sum()) for n, (m, _) in masks.items()}
    wts = {n: max(v, 1) ** (2 / 3) for n, v in vol.items()}
    tot = sum(wts.values())
    X, Y, G, names_all = [], [], [], []
    ct_verts = {}
    used = 0
    for name in sorted(masks):
        if name not in ct_by:
            continue
        used += 1
        if not name.startswith(BONE_PREFIXES):
            continue
        target_v = max(120, int(140000 * wts[name] / tot))
        mesh = ab.mask_to_mesh(masks[name], ct.affine, target_v)
        if mesh is None or len(mesh[0]) != len(ct_by[name]["pos"]):
            raise SystemExit(
                f"bone mesh mismatch for {name}: got {0 if mesh is None else len(mesh[0])}, "
                f"expected {len(ct_by[name]['pos'])}"
            )
        x, y = mesh[0], ct_by[name]["pos"]
        ct_verts[name] = x
        step = max(1, len(x) // 600)
        X.append(x[::step])
        Y.append(y[::step])
        G.append(np.full(len(x[::step]), ct_by[name]["group"]))
        names_all.append(np.full(len(x[::step]), name))
    X = np.vstack(X)
    Y = np.vstack(Y)
    G = np.concatenate(G)
    names_all = np.concatenate(names_all)
    fit = np.array([not str(n).startswith(RESEATED + BAD) for n in names_all])
    return X, Y, G, names_all, fit, ct_verts, used


def fit_spine_map(ct_subject, ct_by, fitted_prefix, skel_prefix, X, Y, G, names_all, fit, ct_verts, A, b):
    """Exact same SKEL-registered spine-chain map (k_body, girth, squeeze, levels, Ms) as build_ct_volume.py."""
    chain = ct_subject.meta.get("chain", [])
    lv = ct_subject.meta["spine_levels"]
    names_fit = names_all

    def pairs_of(names, Ysrc=None):
        m = np.isin(names_fit, names)
        return (Y if Ysrc is None else Ysrc)[m], X[m]

    trunk = np.isin(G, ["spine", "ribcage", "pelvis_leg"]) & fit
    k_body, _, _ = umeyama(Y[trunk], X[trunk])

    pelvis_shift = np.zeros(3)
    skel_width = None
    Y_reg = Y.copy()
    if skel_prefix:
        tgt = skel_spine_targets(skel_prefix)
        for n in chain:
            if n in tgt:
                d = tgt[n] - np.asarray(ct_by[n]["pos"]).mean(0)
                Y_reg[names_fit == n] += d
        pel = [n for n in ("hip_left", "hip_right", "sacrum") if n in ct_by]
        pelvis_shift = tgt["pelvis"] - np.vstack([ct_by[n]["pos"] for n in pel]).mean(0)
        for n in pel + ["vertebrae_S1"]:
            Y_reg[names_fit == n] += pelvis_shift
        skel_width = tgt["skull_width"]

    chain_y = [float(Y_reg[names_fit == n][:, 1].mean()) for n in chain]
    levels = np.array([float(lv["pelvis"]) + float(pelvis_shift[1])] + chain_y + [chain_y[-1] - 0.045])
    if np.any(np.diff(levels) >= 0):
        raise SystemExit("chain levels are not strictly ascending in height after registration")

    fa = Atlas(fitted_prefix) if fitted_prefix else None
    fby = {st["name"]: st for st in fa.structures} if fa else {}

    ribs = [n for n in ct_verts if n.startswith("rib_")]
    girth = np.ones(2)
    if fby and ribs and all(n in fby for n in ribs):
        ct_ext = np.ptp(np.vstack([ct_verts[n] for n in ribs]), 0)[[0, 2]] / k_body
        fit_ext = np.ptp(np.vstack([fby[n]["pos"] for n in ribs]), 0)[[0, 2]]
        girth = np.clip(fit_ext / ct_ext, 0.75, 1.15)

    cy = np.array(chain_y)[::-1]
    cxz = np.array([Y_reg[names_fit == n][:, [0, 2]].mean(0) for n in chain])[::-1]
    idx = {n: i for i, n in enumerate(chain)}
    taper_y = [chain_y[idx["vertebrae_C4"]], chain_y[idx["vertebrae_T1"]], chain_y[idx["vertebrae_L5"]], levels[0]]

    def squeeze(pts):
        w = np.interp(pts[:, 1], taper_y, [0.0, 1.0, 1.0, 0.0])[:, None]
        f = 1.0 + w * (1.0 / girth[None] - 1.0)
        c = np.stack([np.interp(pts[:, 1], cy, cxz[:, 0]), np.interp(pts[:, 1], cy, cxz[:, 1])], 1)
        out = pts.copy()
        out[:, [0, 2]] = c + (pts[:, [0, 2]] - c) * f
        return out

    frames = []
    ys, xs = pairs_of(["hip_left", "hip_right", "sacrum", "vertebrae_S1"], Y_reg)
    frames.append(umeyama(squeeze(ys), xs, k_body))
    for i, n in enumerate(chain):
        ys, xs = pairs_of(chain[max(0, i - 1):i + 2], Y_reg)
        frames.append(umeyama(squeeze(ys), xs, k_body))

    Yhead = None
    if fby:
        Yhead = Y_reg.copy()
        m = names_fit == "skull"
        Yhead[m] = fby["skull"]["pos"][::max(1, len(fby["skull"]["pos"]) // 600)]
        if skel_width is not None:
            k_fit = umeyama(Yhead[m], X[m])[0]
            k_des = float(np.ptp(ct_verts["skull"][:, 0])) / skel_width
            # Anchor near the inferior skull base / C1 junction so scaling never lifts the cranium off the neck
            base_pt = Yhead[m][Yhead[m][:, 1] > np.percentile(Yhead[m][:, 1], 80)].mean(0)
            Yhead[m] = base_pt + (Yhead[m] - base_pt) * float(np.clip(k_fit / k_des, 1.00, 1.25))
    ys, xs = pairs_of(["skull"], Y_reg if Yhead is None else Yhead)
    frames.append(umeyama(ys, xs))
    Ms = np.array([np.vstack([kk * R.T, t]) for kk, R, t in frames])

    def to_ct_spine(pts):
        yv = pts[:, 1]
        hi = np.clip(np.searchsorted(-levels, -yv, side="left"), 1, len(levels) - 1)
        lo = hi - 1
        t = np.clip((levels[lo] - yv) / np.maximum(levels[lo] - levels[hi], 1e-6), 0, 1)
        ph = np.hstack([squeeze(pts), np.ones((len(pts), 1))])
        m_blend = (1.0 - t)[:, None, None] * Ms[lo] + t[:, None, None] * Ms[hi]
        return np.einsum("na,nab->nb", ph, m_blend)

    return Y_reg, levels, to_ct_spine, girth, k_body


def build_trunk_arm_volumes(hu_raw, suv_raw, body, masks, ct, ct_verts, A, b, extra_seg_dir):
    """Separate raw CT/PET into clean trunk (no hanging flank arms/hands) and clean upper arms (no rib bleed or forearms)."""
    shape = hu_raw.shape
    ds = (shape[0] // 2, shape[1] // 2, shape[2] // 2)
    step = 2

    def place(mask, lo, out):
        sl = tuple(slice(l, l + n) for l, n in zip(lo, mask.shape))
        out[sl] |= mask

    seed_trunk = np.zeros(shape, dtype=bool)
    seed_hum = np.zeros(shape, dtype=bool)
    for name, (m, lo) in masks.items():
        if name.startswith("humerus_"):
            place(m, lo, seed_hum)
        elif not name.startswith(("clavicula_", "scapula_")):
            place(m, lo, seed_trunk)

    seed_forearm = np.zeros(shape, dtype=bool)
    if extra_seg_dir and os.path.isdir(extra_seg_dir):
        import nibabel as nib
        for fn in glob.glob(os.path.join(extra_seg_dir, "*.nii*")):
            arr = np.asarray(nib.load(fn).dataobj) > 0
            if arr.shape == shape:
                seed_forearm |= arr

    # Downsampled 2x coordinates (~3 mm) for fast Euclidean distance transform & along-humerus framing
    body_ds = body[::step, ::step, ::step]
    trunk_ds = seed_trunk[::step, ::step, ::step]
    arm_ds = (seed_hum | seed_forearm)[::step, ::step, ::step]
    vox_mm = np.asarray(ct.header.get_zooms()[:3], dtype=np.float32) * step

    d_trunk_ds = ndi.distance_transform_edt(~trunk_ds, sampling=vox_mm).astype(np.float32)
    d_arm_ds = ndi.distance_transform_edt(~arm_ds, sampling=vox_mm).astype(np.float32)

    ii, jj, kk = np.meshgrid(
        np.arange(0, shape[0], step, dtype=np.float32)[:d_trunk_ds.shape[0]],
        np.arange(0, shape[1], step, dtype=np.float32)[:d_trunk_ds.shape[1]],
        np.arange(0, shape[2], step, dtype=np.float32)[:d_trunk_ds.shape[2]],
        indexing="ij",
    )
    x_mm = np.stack([ii, jj, kk], -1) @ A.T + b

    # Compute along-humerus normalized coordinate u_h (0 = humeral head top, 1 = distal elbow)
    u_arms = {}
    r_arms = {}
    for side in ("left", "right"):
        hv = ct_verts[f"humerus_{side}"]
        gh = hv[hv[:, 1] < hv[:, 1].min() + 14.0].mean(0)
        el = hv[np.argmax(np.linalg.norm(hv - gh, axis=1))]
        vec = el - gh
        L = float(np.linalg.norm(vec))
        ax = vec / max(L, 1e-6)
        rel = x_mm - gh
        u = np.einsum("ijka,a->ijk", rel, ax) / max(L, 1e-6)
        proj = gh + np.clip(u, 0.0, 2.5)[..., None] * vec
        r = np.linalg.norm(x_mm - proj, axis=-1)
        u_arms[side] = u.astype(np.float32)
        r_arms[side] = r.astype(np.float32)

    # Identify distal forearm/hand geometry below the elbow even when extra segmentations are absent
    distal_l = body_ds & (u_arms["left"] > 1.03) & (r_arms["left"] < 185.0) & (d_trunk_ds > 16.0)
    distal_r = body_ds & (u_arms["right"] > 1.03) & (r_arms["right"] < 185.0) & (d_trunk_ds > 16.0)
    forearm_ds = (seed_forearm[::step, ::step, ::step]) | distal_l | distal_r
    if seed_forearm.any():
        d_fore_ds = ndi.distance_transform_edt(~seed_forearm[::step, ::step, ::step], sampling=vox_mm).astype(np.float32)
        forearm_ds |= (d_fore_ds < 18.0) & (d_fore_ds < d_trunk_ds - 3.0)

    # Upsample coarse masks smoothly to full voxel grid via repeat (exact 2x block indexing)
    def up(arr):
        rep = np.repeat(np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1), 2, axis=2)
        s0, s1, s2 = shape
        if rep.shape[0] < s0:
            rep = np.pad(rep, ((0, s0 - rep.shape[0]), (0, 0), (0, 0)), mode="edge")
        if rep.shape[1] < s1:
            rep = np.pad(rep, ((0, 0), (0, s1 - rep.shape[1]), (0, 0)), mode="edge")
        if rep.shape[2] < s2:
            rep = np.pad(rep, ((0, 0), (0, 0), (0, s2 - rep.shape[2])), mode="edge")
        return rep[:s0, :s1, :s2]

    in_arm_zone_l = (d_arm_ds < d_trunk_ds - 6.0) & (u_arms["left"] > 0.25) & (r_arms["left"] < 185.0)
    in_arm_zone_r = (d_arm_ds < d_trunk_ds - 6.0) & (u_arms["right"] > 0.25) & (r_arms["right"] < 185.0)
    erase_for_trunk = up(in_arm_zone_l | in_arm_zone_r | forearm_ds)

    trunk_core_l = (d_trunk_ds < d_arm_ds - 6.0) & (u_arms["left"] > 0.22)
    trunk_core_r = (d_trunk_ds < d_arm_ds - 6.0) & (u_arms["right"] > 0.22)
    elbow_fade = np.clip((1.03 - np.minimum(u_arms["left"], u_arms["right"])) / 0.06, 0.0, 1.0)
    # Keep arm weight 1 inside proximal shoulder/humerus, fade smoothly at distal elbow, drop trunk interior & forearm
    arm_keep_ds = elbow_fade * (~(trunk_core_l & trunk_core_r) & ~forearm_ds).astype(np.float32)
    # Specifically isolate near each arm: exclude trunk interior closer to trunk than that arm
    both_away = (d_trunk_ds < 10.0) & (d_trunk_ds < d_arm_ds - 14.0) & (np.minimum(u_arms["left"], u_arms["right"]) > 0.34)
    arm_keep_ds = np.where(both_away | forearm_ds, 0.0, elbow_fade).astype(np.float32)
    arm_keep = up(arm_keep_ds)

    hu_base = np.where(body, hu_raw, -1000.0).astype(np.float32)
    hu_trunk = np.where(erase_for_trunk, -1000.0, hu_base).astype(np.float32)
    hu_arms = (-1000.0 + arm_keep * (hu_base + 1000.0)).astype(np.float32)

    pet_trunk = None
    pet_arms = None
    if suv_raw is not None:
        suv_base = np.where(body, suv_raw, 0.0).astype(np.float32)
        pet_trunk = np.where(erase_for_trunk, 0.0, suv_base).astype(np.float32)
        pet_arms = (arm_keep * suv_base).astype(np.float32)

    return hu_trunk, hu_arms, pet_trunk, pet_arms


def build_weight_field(lo, hi, seated_atlas):
    """Build smooth 8 mm 3D partition-of-unity blend weights w_k (k=1..6 for seated girdle/arm bones) in rest metres."""
    sby = {s["name"]: s for s in seated_atlas.structures}
    step = 0.008
    pad = 0.024
    glo = lo - pad
    ghi = hi + pad
    gx = np.arange(glo[0], ghi[0] + step * 0.5, step, dtype=np.float32)
    gy = np.arange(glo[1], ghi[1] + step * 0.5, step, dtype=np.float32)
    gz = np.arange(glo[2], ghi[2] + step * 0.5, step, dtype=np.float32)
    P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)

    # Ribcage ellipsoid from seated atlas (protects lungs, ribs, mediastinum cleanly)
    ac_l = next((j for j in seated_atlas.meta.get("joints", []) if j["name"] == "ac_l"), None)
    if ac_l and "ellipsoid" in ac_l:
        ell_c = np.asarray(ac_l["ellipsoid"]["center"], dtype=np.float64)
        ell_r = np.asarray(ac_l["ellipsoid"]["radii"], dtype=np.float64)
    else:
        ell_c = np.array([0.0, -1.25, -0.02], dtype=np.float64)
        ell_r = np.array([0.135, 0.225, 0.10], dtype=np.float64)

    # Anchor 0: rigid trunk/head/ribcage/pelvis/medial-clavicles
    trunk_pts = []
    for s in seated_atlas.structures:
        n = s["name"]
        if n in ("skull", "sacrum", "hip_left", "hip_right", "femur_left", "femur_right", "sternum", "costal_cartilages") or n.startswith(("vertebrae_", "rib_")):
            trunk_pts.append(s["pos"][::max(1, len(s["pos"]) // 400)])
        elif n.startswith("clavicula_"):
            p = s["pos"]
            med = p[np.abs(p[:, 0]) <= 0.032]
            if len(med):
                trunk_pts.append(med)
    # Interior ribcage + neck + lower torso anchor lattice so soft tissues never get dragged by scapulae/humeri
    ix = np.linspace(-0.15, 0.15, 13)
    iy = np.linspace(-1.58, -0.92, 24)
    iz = np.linspace(-0.12, 0.10, 10)
    IP = np.stack(np.meshgrid(ix, iy, iz, indexing="ij"), -1).reshape(-1, 3)
    ell_norm = np.linalg.norm((IP - ell_c) / ell_r, axis=1)
    neck_mask = (np.hypot(IP[:, 0], IP[:, 2] + 0.015) < 0.030) & (IP[:, 1] < -1.41) & (IP[:, 1] > -1.58)
    belly_mask = (np.abs(IP[:, 0]) < 0.16) & (IP[:, 1] > -1.16) & (IP[:, 1] < -0.90)
    trunk_pts.append(IP[(ell_norm < 0.96) | neck_mask | belly_mask])
    anchors = [np.vstack(trunk_pts)]

    for b in GIRDLE_BONES:
        p = sby[b]["pos"]
        if b.startswith("clavicula_"):
            p = p[np.abs(p[:, 0]) > 0.032]
        elif b.startswith("scapula_"):
            p = p[np.abs(p[:, 0]) > 0.050]
        anchors.append(p)

    # Compute distance to each anchor
    dists = np.stack([cKDTree(a).query(P, workers=-1)[0] for a in anchors], axis=0).astype(np.float32)

    # Keep contralateral side isolated: left anchors (1,3,5) only affect x >= -0.02, right (2,4,6) only x <= 0.02
    for idx_b, b in enumerate(GIRDLE_BONES, start=1):
        if b.endswith("_left"):
            dists[idx_b, P[:, 0] < -0.02] = 5.0
        else:
            dists[idx_b, P[:, 0] > 0.02] = 5.0

    # Keep bone weights sharply dominant near each seated bone and smooth across 18 mm scale
    u = 1.0 / (np.maximum(dists - 0.005, 0.0) ** 3 + 0.018 ** 3)

    # Lock strict ribcage interior and midline neck/spine to trunk frame (0)
    ell_p = np.linalg.norm((P - ell_c) / ell_r, axis=1)
    mid_lock = np.where(P[:, 1] < -1.36, np.abs(P[:, 0]) < 0.025, np.abs(P[:, 0]) < 0.050)
    lock_trunk = (ell_p < 0.92) | mid_lock | (P[:, 1] > -1.02) | (P[:, 1] < -1.56)
    u[0, lock_trunk] = 1e6
    u[1:, lock_trunk] = 0.0

    W = (u / np.maximum(u.sum(axis=0, keepdims=True), 1e-12)).reshape(7, len(gx), len(gy), len(gz))
    for k in range(7):
        W[k] = ndi.gaussian_filter(W[k], sigma=2.3)
    # Re-pin deep thorax interior after smoothing so ribs/lungs never blur
    mid_deep = np.where(P[:, 1] < -1.36, np.abs(P[:, 0]) < 0.020, np.abs(P[:, 0]) < 0.042)
    lock_deep = (ell_p < 0.85) | mid_deep
    lock_deep_3d = lock_deep.reshape(len(gx), len(gy), len(gz))
    W[0, lock_deep_3d] = 1.0
    W[1:, lock_deep_3d] = 0.0
    W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-12)
    return glo, step, W[1:].astype(np.float32)  # (6, nx, ny, nz)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject")
    ap.add_argument("ct_subject")
    ap.add_argument("seated_atlas")
    ap.add_argument("out")
    ap.add_argument("--fitted", required=True)
    ap.add_argument("--skel", required=True)
    ap.add_argument("--pet-out", default=None)
    ap.add_argument("--pet", default=None)
    ap.add_argument("--extra-seg-dir", default=None)
    ap.add_argument("--voxel-mm", type=float, default=2.2)
    ap.add_argument("--pet-voxel-mm", type=float, default=4.0)
    ap.add_argument("--margin-mm", type=float, default=95.0)
    a = ap.parse_args()

    t0 = time.time()
    t_start = time.time()
    print(f"Starting repose_ct_shoulders on {a.subject}...", flush=True)
    ct_sub = Atlas(a.ct_subject)
    ct_by = {s["name"]: s for s in ct_sub.structures}
    seated = Atlas(a.seated_atlas)
    sby = {s["name"]: s for s in seated.structures}

    import nibabel as nib
    from concurrent.futures import ThreadPoolExecutor
    ct = nib.load(os.path.join(a.subject, "ct.nii.gz"))
    seg_files = sorted(glob.glob(os.path.join(a.subject, "segmentations", "*.nii.gz")))
    def _load_one(fn):
        m = np.asanyarray(nib.load(fn).dataobj) > 0
        if not m.any():
            return None
        idx = np.argwhere(m)
        lo_i, hi_i = idx.min(0), idx.max(0) + 1
        return os.path.basename(fn)[:-7], (m[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]], lo_i)
    masks = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_load_one, seg_files):
            if res is not None:
                masks[res[0]] = res[1]
    print(f"loaded ct + {len(masks)} masks in {time.time()-t0:.1f}s", flush=True)
    hu_raw = np.asarray(ct.dataobj).astype(np.float32)
    print(f"loaded hu_raw {hu_raw.shape} in {time.time()-t0:.1f}s", flush=True)
    A = ab.CT_TO_MHR @ ct.affine[:3, :3]
    b = ab.CT_TO_MHR @ ct.affine[:3, 3]
    Ainv = np.linalg.inv(A)

    X, Y, G, names_all, fit, ct_verts, used = pair_bones_only(ct, masks, ct_by)
    Y_reg, levels, to_ct_spine, girth, k_body = fit_spine_map(
        ct_sub, ct_by, a.fitted, a.skel, X, Y, G, names_all, fit, ct_verts, A, b
    )
    print(f"[{os.path.basename(a.subject)}] paired {used} segs, trunk scale {k_body/1000:.3f}, girth x{girth[0]:.2f}/z{girth[1]:.2f} ({time.time()-t0:.1f}s)", flush=True)

    # Similarities from seated natural rest pose -> raw CT (mm) for all 6 shoulder/arm bones
    M_bones = []
    for name in GIRDLE_BONES:
        src = sby[name]["pos"]
        dst = ct_verts[name]
        if len(src) != len(dst):
            raise SystemExit(f"vertex mismatch for {name}: seated {len(src)} vs ct {len(dst)}")
        kk, R, t = umeyama(src, dst)
        M_bones.append(np.vstack([kk * R.T, t]))
        shift_mm = np.linalg.norm(dst.mean(0) / k_body - src.mean(0)) * 1000
        print(f"  {name:16s}: CT scale={kk/1000:.3f}, seated centroid {np.round(src.mean(0), 3)}")
    M_bones = np.asarray(M_bones, dtype=np.float64)  # (6, 4, 3)

    # Clean couch/outside air via largest connected body component
    body = ndi.binary_opening(hu_raw > -350, iterations=2)
    lab, n_lab = ndi.label(body)
    if n_lab > 1:
        body = lab == (1 + int(np.argmax(ndi.sum(body, lab, range(1, n_lab + 1)))))
    body = ndi.binary_dilation(body, iterations=2)

    suv_raw = None
    if a.pet_out:
        if a.pet:
            import nibabel as nib
            pet_img = nib.load(a.pet)
            suv_raw = np.asarray(pet_img.dataobj).astype(np.float32)
            Ap = ab.CT_TO_MHR @ pet_img.affine[:3, :3]
            bp = ab.CT_TO_MHR @ pet_img.affine[:3, 3]
            pet_kind = "measured: " + os.path.basename(a.pet)
        else:
            sp = float(np.abs(np.linalg.det(ct.affine[:3, :3])) ** (1 / 3))
            suv_raw = ndi.gaussian_filter(np.where(body, simulated_suv(hu_raw, masks), 0.0), 2.5 / sp)
            Ap, bp = A, b
            pet_kind = "SIMULATED from the CT segmentation (typical FDG uptake per organ, no lesions); not a measurement"
        Apinv = np.linalg.inv(Ap)

    hu_trunk, hu_arms, pet_trunk, pet_arms = build_trunk_arm_volumes(
        hu_raw, suv_raw if a.pet is None else None, body, masks, ct, ct_verts, A, b, a.extra_seg_dir
    )
    print(f"  trunk/arm separation done ({time.time()-t0:.1f}s)", flush=True)
    if a.pet_out and a.pet is not None:
        # Measured PET uses identical trunk/arm separation mask in its own CT-registered voxel space if shapes match, else resample via SUV
        if suv_raw.shape == hu_raw.shape:
            _, _, pet_trunk, pet_arms = build_trunk_arm_volumes(
                hu_raw, suv_raw, body, masks, ct, ct_verts, A, b, a.extra_seg_dir
            )
        else:
            pet_trunk = suv_raw
            pet_arms = suv_raw

    # Rest-frame grid bounds: union of fitted trunk bones and seated humeri
    hum_pts = np.vstack([sby["humerus_left"]["pos"], sby["humerus_right"]["pos"]])
    lo_t = Y_reg[fit].min(0) - a.margin_mm / 1000.0
    hi_t = Y_reg[fit].max(0) + a.margin_mm / 1000.0
    lo_h = hum_pts.min(0) - 0.075
    hi_h = hum_pts.max(0) + 0.075
    lo = np.array([min(lo_t[0], lo_h[0]), lo_t[1], min(lo_t[2], lo_h[2])], dtype=np.float64)
    hi = np.array([max(hi_t[0], hi_h[0]), hi_t[1], max(hi_t[2], hi_h[2])], dtype=np.float64)

    glo, wstep, W6 = build_weight_field(lo, hi, seated)
    print(f"  weight field built on {W6.shape[1:]} @ {wstep*1000:.0f} mm ({time.time()-t0:.1f}s)", flush=True)

    def resample_volume(vol_trunk, vol_arms, Ainv_v, b_v, vox_m, fill_val):
        shape = np.ceil((hi - lo) / vox_m).astype(int)
        out = np.full(shape, fill_val, dtype=np.float32)
        gx = lo[0] + (np.arange(shape[0]) + 0.5) * vox_m
        gy = lo[1] + (np.arange(shape[1]) + 0.5) * vox_m
        gz = lo[2] + (np.arange(shape[2]) + 0.5) * vox_m
        gy_g, gz_g = np.meshgrid(gy, gz, indexing="ij")
        wy_c = ((gy_g.ravel() - glo[1]) / wstep).astype(np.float32)
        wz_c = ((gz_g.ravel() - glo[2]) / wstep).astype(np.float32)
        w2_coords = np.vstack([wy_c, wz_c])
        pts_yz = np.column_stack([gy_g.ravel(), gz_g.ravel()])
        for i in range(shape[0]):
            px = gx[i]
            pts = np.empty((len(pts_yz), 3), dtype=np.float64)
            pts[:, 0] = px
            pts[:, 1:] = pts_yz
            fx = float(np.clip((px - glo[0]) / wstep, 0.0, W6.shape[1] - 1.001))
            i0 = int(fx)
            tx = fx - i0
            W_slab = (1.0 - tx) * W6[:, i0] + tx * W6[:, i0 + 1]
            w6 = np.stack([ndi.map_coordinates(W_slab[k], w2_coords, order=1, mode="nearest") for k in range(6)], axis=1)
            w0 = np.clip(1.0 - w6.sum(axis=1), 0.0, 1.0)
            x_sp = to_ct_spine(pts)
            ph = np.hstack([pts, np.ones((len(pts), 1))])
            x_ct = w0[:, None] * x_sp
            for k in range(6):
                x_ct += w6[:, k:k + 1] * (ph @ M_bones[k])
            vox = (x_ct - b_v) @ Ainv_v.T
            alpha_arm = np.clip(w6[:, 4] + w6[:, 5], 0.0, 1.0)
            v_tr = np.full(len(pts), fill_val, dtype=np.float32)
            v_ar = np.full(len(pts), fill_val, dtype=np.float32)
            m_tr = alpha_arm < 0.999
            m_ar = alpha_arm > 0.001
            if m_tr.any():
                v_tr[m_tr] = ndi.map_coordinates(vol_trunk, vox[m_tr].T, order=1, mode="constant", cval=fill_val)
            if m_ar.any():
                v_ar[m_ar] = ndi.map_coordinates(vol_arms, vox[m_ar].T, order=1, mode="constant", cval=fill_val)
            out[i] = ((1.0 - alpha_arm) * v_tr + alpha_arm * v_ar).reshape(shape[1], shape[2])
        return out, shape

    # Preserve optional existing flags like cut_y / legs if present
    prev_meta = {}
    if os.path.exists(a.out + ".json"):
        try:
            prev_meta = json.load(open(a.out + ".json"))
        except Exception:
            prev_meta = {}

    v = a.voxel_mm / 1000.0
    out, shape = resample_volume(hu_trunk, hu_arms, Ainv, b, v, -1000.0)
    out = np.clip(out, -1024.0, 3071.0)

    if not prev_meta.get("legs"):
        gx_v = lo[0] + (np.arange(shape[0]) + 0.5) * v
        gy_v = lo[1] + (np.arange(shape[1]) + 0.5) * v
        flank_hand = (np.abs(gx_v)[:, None] > 0.176) & (gy_v[None, :] > -1.10)
        out[flank_hand, :] = -1000.0

    # Keep only largest connected body component to strip any severed floating hand/arm islands
    keep = out > -550.0
    lab, n_lab = ndi.label(keep)
    if n_lab > 1:
        sizes = ndi.sum(keep, lab, range(1, n_lab + 1))
        keep = ndi.binary_dilation(lab == (1 + int(np.argmax(sizes))), iterations=2)
    else:
        keep = ndi.binary_dilation(keep, iterations=2)
    out = np.where(keep, out, -1000.0).astype(np.float32)

    lv = ct_sub.meta["spine_levels"]
    meta = {
        "shape": shape.tolist(),
        "origin": [float(x) for x in lo],
        "voxel": v,
        "units": "HU, float16, x fastest",
        "levels_y": [float(val) for val in levels],
        "hip_y": float(lv["hip_y"]),
        "shoulders_seated": True,
        "frames": "pelvis segment, vertebrae bottom to top, head segment, uparm_l, uparm_r, thigh_l, thigh_r, shoulder_l, shoulder_r",
        "source": ct_sub.meta["source"],
        "paired_structures": used,
    }
    for key in ("legs", "cut_y"):
        if key in prev_meta:
            meta[key] = prev_meta[key]

    with open(a.out + ".json", "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    out.transpose(2, 1, 0).astype(np.float16).tofile(a.out + ".bin")
    body_out = out > -300
    print(f"wrote {a.out}.json/.bin {shape.tolist()} ({os.path.getsize(a.out + '.bin') / 1e6:.1f} MB, {time.time()-t0:.1f}s); body {100*body_out.mean():.0f}%")

    if a.pet_out:
        pv = a.pet_voxel_mm / 1000.0
        pout, pshape = resample_volume(pet_trunk, pet_arms, Apinv, bp, pv, 0.0)
        px = np.clip((((np.arange(pshape[0]) + 0.5) * pv) / v).astype(int), 0, shape[0] - 1)
        py = np.clip((((np.arange(pshape[1]) + 0.5) * pv) / v).astype(int), 0, shape[1] - 1)
        pz = np.clip((((np.arange(pshape[2]) + 0.5) * pv) / v).astype(int), 0, shape[2] - 1)
        p_keep = keep[np.ix_(px, py, pz)]
        pout = np.where(p_keep, pout, 0.0).astype(np.float32)
        scale = 16.0
        pmeta = {
            "shape": pshape.tolist(),
            "origin": [float(x) for x in lo],
            "voxel": pv,
            "suv_scale": scale,
            "suv_window": 7.0,
            "units": "SUV * 16, uint8, x fastest",
            "kind": pet_kind,
            "simulated": not a.pet,
        }
        with open(a.pet_out + ".json", "w") as f:
            json.dump(pmeta, f, separators=(",", ":"))
        np.clip(pout.transpose(2, 1, 0) * scale, 0, 255).astype(np.uint8).tofile(a.pet_out + ".bin")
        print(f"wrote {a.pet_out}.json/.bin {pshape.tolist()} ({os.path.getsize(a.pet_out + '.bin') / 1e6:.1f} MB); SUV max {pout.max():.1f}")


if __name__ == "__main__":
    main()

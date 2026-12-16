"""Are xz images equivalent to xy images under (px, py, pz) -> (px, pz, py)? (ROADMAP P7 caveat probe)

The two-view fit generates the xz view from the same xy LDM with py and pz swapped. The protons are isotropic, so at
matched in-plane direction and dip every image observable should have the same distribution in both views.
Frame per view: e1 = in-plane direction (p_a, p_b)/|.|, e2 = perpendicular; offsets in pixels from the center (31.5, 31.5).
Axis convention: both orderings (row, col) = (a, b) and (b, a) are tried; the one aligned with the momentum is used.
"""
import numpy as np

D = '/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz/'
NB = 40
xy = np.concatenate([np.load(f'{D}batch_{i}.npy') for i in range(NB)]).astype(float)
xz = np.concatenate([np.load(f'{D}batch_xz_{i}.npy') for i in range(NB)]).astype(float)
mom = np.concatenate([np.load(f'{D}batch_mom_{i}.npy') for i in range(NB)]).astype(float)
for im in (xy, xz):
    im[im < 0.05] = 0
g = np.arange(64) - 31.5
R, C = np.meshgrid(g, g, indexing='ij')


def obs(im, a, b):
    s = im.sum((1, 2))
    r, c = (im * R).sum((1, 2)) / s, (im * C).sum((1, 2)) / s
    pt = np.hypot(a, b)
    best = None
    for nm, u, v in (('row=a', r, c), ('row=b', c, r)):     # (u, v) = centroid along (a, b)
        al = (u * a + v * b) / pt / np.hypot(u, v)
        if best is None or np.median(al) > best[0]:
            best = (np.median(al), nm, u, v)
    _, nm, u, v = best
    A, B = (R, C) if nm == 'row=a' else (C, R)
    e1a, e1b = (a / pt)[:, None, None], (b / pt)[:, None, None]
    lon, tra = A * e1a + B * e1b, -A * e1b + B * e1a
    mt = (im * tra).sum((1, 2)) / s
    return nm, dict(sigma=s, lit=(im > 0).sum((1, 2)).astype(float), along=(im * lon).sum((1, 2)) / s, across=mt,
                    width=np.sqrt((im * tra ** 2).sum((1, 2)) / s - mt ** 2),
                    ca=u, cb=v)


pm = np.linalg.norm(mom, axis=1)
n1, o1 = obs(xy, mom[:, 0], mom[:, 1])
n2, o2 = obs(xz, mom[:, 0], mom[:, 2])
d1, d2 = np.abs(mom[:, 2]) / pm, np.abs(mom[:, 1]) / pm
print(f'{len(mom)} events; axis convention xy {n1}, xz {n2}')
print('dip = out-of-plane fraction of |p| in that view; median (xy view | xz view | difference, SE of difference)')
for lo, hi in ((0, 0.4), (0.4, 0.8), (0.8, 0.95), (0.95, 1.01)):
    k1, k2 = (d1 >= lo) & (d1 < hi), (d2 >= lo) & (d2 < hi)
    print(f'dip {lo}-{min(hi, 1)}: n {k1.sum()} | {k2.sum()}')
    for q in ('sigma', 'lit', 'along', 'across', 'width'):
        x, y = o1[q][k1], o2[q][k2]
        se = 1.2533 * np.hypot(x.std() / np.sqrt(len(x)), y.std() / np.sqrt(len(y)))
        print(f'    {q:<7} {np.median(x):8.3f} | {np.median(y):8.3f} | {np.median(y) - np.median(x):+.3f} +- {se:.3f}')
# The fixed offset of the image center: mean centroid over isotropic events should be 0 on every axis
for nm, o in (('xy', o1), ('xz', o2)):
    print(f"{nm}: mean centroid offset (first axis, second axis) = "
          f"{o['ca'].mean():+.3f} +- {o['ca'].std() / len(mom) ** .5:.3f}, "
          f"{o['cb'].mean():+.3f} +- {o['cb'].std() / len(mom) ** .5:.3f} px")
    for lab, a, v in (('first', mom[:, 0], o['ca']), ('second', mom[:, 1] if nm == 'xy' else mom[:, 2], o['cb'])):
        w = np.abs(a) / pm < 0.1      # tracks with almost no momentum on this axis: the centroid should sit at 0
        print(f'      {lab} axis, |p_axis|/|p| < 0.1: median offset {np.median(v[w]):+.3f} px (n {w.sum()})')

"""Build a machine-readable compilation of high-z UV LF measurements from the tables of the arXiv HTML papers
(parsed, not retyped). 2026-11-25. usage: python -I build_compilation.py <tables_dir with <arxivid>.txt> <out.txt>
Output columns: ref arxiv z zlo zhi MUV phi err_lo err_hi kind   (phi in mag^-1 cMpc^-3; kind: det | ul (upper limit, phi =
limit) | ll (lower limit, spectroscopic)). err_lo / err_hi are absolute 1 sigma errors on phi (0 for limits)."""
import sys, re
T, OUT = sys.argv[1], sys.argv[2]
rows = []
def num(s): return float(s.replace("−", "-").replace("–", "-"))
def lines(aid, start, stop):
    L = open(f"{T}/{aid}.txt", encoding="utf8").read().split("\n")
    i = [k for k, l in enumerate(L) if l.startswith(start)][0]
    out = []
    for l in L[i+1:]:
        if l.startswith("===========") or l.startswith("CAPTION") or (stop and l.startswith(stop)): break
        out.append(l)
    return out
def add(ref, aid, z, zlo, zhi, M, phi, elo, ehi, kind="det"): rows.append((ref, aid, z, zlo, zhi, M, phi, elo, ehi, kind))
N = r"[−\-]?[\d.]+"

# Donnan+24 PRIMER (Table 2): phi in 1e-6, "12−5+8"
for l in lines("2403.03171", "CAPTION: Table 2:", None)[1:]:
    c = [x.strip() for x in l.split("|")]
    if len(c) != 3: continue
    m = re.fullmatch(rf"({N})−({N})\+({N})", c[2])
    if not m: continue
    z = num(c[0]); dz = {9: .5, 10: .5, 11: .5, 12.5: 1.0, 14.5: 1.0}[z]
    add("Donnan+24 (PRIMER)", "2403.03171", z, z-dz, z+dz, num(c[1]), num(m[1])*1e-6, num(m[2])*1e-6, num(m[3])*1e-6)

# Whitler+25 JADES (Table 5): 1e-5; MUV "−21.4±0.5"
zs = {"F115W dropouts (zmedian=9.8)": (9.8, 8.5, 12), "F150W dropouts (zmedian=12.8)": (12.8, 12, 16),
      "F150W dropouts, z≥14 (zmedian=14.3)": (14.3, 14, 16), "F200W dropouts, z∼16−22.5": (18.0, 16, 22.5)}
cur = None
for l in lines("2501.00984", "CAPTION: Table 5:", None):
    if l.strip() in zs: cur = zs[l.strip()]; continue
    c = [x.strip() for x in l.split("|")]
    if cur is None or len(c) != 2: continue
    M = num(c[0].split("±")[0])
    if c[1].startswith("<"): add("Whitler+25 (JADES)", "2501.00984", *cur, M, num(c[1][1:])*1e-5, 0, 0, "ul"); continue
    m = re.fullmatch(rf"({N})−({N})\+({N})", c[1])
    if m: add("Whitler+25 (JADES)", "2501.00984", *cur, M, num(m[1])*1e-5, num(m[2])*1e-5, num(m[3])*1e-5)

# Chemerynska+26 GLIMPSE (Table 1): log phi
cur = None
for l in lines("2509.24881", "CAPTION: Table 1:", None):
    c = [x.strip() for x in l.split("|")]
    m = re.fullmatch(r"([\d.]+)<z<([\d.]+)", c[1] if len(c) > 1 else "")
    if m: lo, hi = float(m[1]), float(m[2]); cur = ((lo+hi)/2, lo, hi); continue
    if cur is None or len(c) != 3: continue
    m = re.fullmatch(rf"({N})−({N})\+({N})", c[2])
    if m:
        lp, el, eh = num(m[1]), num(m[2]), num(m[3])
        add("Chemerynska+26 (GLIMPSE, lensed)", "2509.24881", *cur, num(c[0]), 10**lp, 10**lp-10**(lp-el), 10**(lp+eh)-10**lp)

# McLeod+26 (Table 3): 1e-6, first column of each block carries the z range
cur = None
for l in lines("2604.16666", "z | M1500 | ϕ", None):
    c = [x.strip() for x in l.split("|")]
    if len(c) == 3:
        m = re.fullmatch(r"([\d.]+)<z<([\d.]+)", c[0]); lo, hi = float(m[1]), float(m[2]); cur = ({12.5: 13.5, 14.5: 15.8}[lo], lo, hi); c = c[1:]
    if len(c) != 2 or cur is None: continue
    v = c[1].replace("*", "").strip()
    if v.startswith("<"): add("McLeod+26", "2604.16666", *cur, num(c[0]), num(v[1:])*1e-6, 0, 0, "ul"); continue
    m = re.fullmatch(rf"({N})\s*−({N})\+({N})", v)
    if m: add("McLeod+26", "2604.16666", *cur, num(c[0]), num(m[1])*1e-6, num(m[2])*1e-6, num(m[3])*1e-6)

# Weibel+25 PANORAMIC bright end (Table 1): log phi
zs = {"z∼10": (9.7, 8.5, 11.5), "z∼13": (12.6, 11.5, 15), "z∼17": (17.0, 15, 20)}
cur = None
for l in lines("2507.06292", "CAPTION: Table 1:", None):
    c = [x.strip() for x in l.split("|")]
    if c[0] in zs: cur = zs[c[0]]; continue
    if cur is None or len(c) != 2: continue
    if c[1].startswith("<"): add("Weibel+25 (PANORAMIC)", "2507.06292", *cur, num(c[0]), 10**num(c[1][1:]), 0, 0, "ul"); continue
    m = re.fullmatch(rf"({N})−({N})\+({N})", c[1])
    if m:
        lp, el, eh = num(m[1]), num(m[2]), num(m[3])
        add("Weibel+25 (PANORAMIC)", "2507.06292", *cur, num(c[0]), 10**lp, 10**lp-10**(lp-el), 10**(lp+eh)-10**lp)

# Harikane+25 spectroscopic (Table 2): ">" lower limits, "<" upper limits; skip the "individual" block
zs = {"z∼7​(z=6.5−7.5)": (7, 6.5, 7.5), "z∼8​(z=7.5−8.5)": (8, 7.5, 8.5), "z∼9​(z=8.5−9.5)": (9, 8.5, 9.5),
      "z∼10​(z=9.5−11.0)": (10.25, 9.5, 11), "z∼12​(z=11.0−13.5)": (12.25, 11, 13.5), "z∼14​(z=13.5−15.0)": (14.25, 13.5, 15), "z∼16": (16, 15, 17)}
cur = None
for l in lines("2406.18352", "CAPTION: Table 2:", " | Φ⁡(MUV)"):
    s = l.strip()
    if s in zs: cur = zs[s]; continue
    if "individual" in s: cur = None; continue
    c = [x.strip().replace("†", "") for x in l.split("|")]
    if cur is None or len(c) != 2: continue
    kind = "ll" if c[1].startswith(">") else ("ul" if c[1].startswith("<") else "det")
    v = c[1].lstrip("><")
    m = re.fullmatch(rf"({N})(?:−({N})\+({N}))?×10({N})", v)
    if not m: continue
    e = 10**num(m[4]); ph = num(m[1])*e
    if kind == "det": add("Harikane+25 (spec.)", "2406.18352", *cur, num(c[0]), ph, num(m[2])*e, num(m[3])*e)
    else: add("Harikane+25 (spec.)", "2406.18352", *cur, num(c[0]), ph, 0, 0, kind)

# Finkelstein+24 CEERS (Table 4): 1e-5, "8.2+4.0−3.2"
zs = {"z∼ 9": (9, 8.5, 9.7), "z∼ 11": (11, 9.7, 13), "z∼ 14": (14, 13, 15)}
cur = None
for l in lines("2311.04279", "CAPTION: Table 4:", None):
    c = [x.strip() for x in l.split("|")]
    if c[0] in zs: cur = zs[c[0]]; continue
    if cur is None or len(c) != 4 or not c[0]: continue
    M = num(c[0].replace("‡", ""))
    if c[2].startswith("<"): add("Finkelstein+24 (CEERS)", "2311.04279", *cur, M, num(c[2][1:])*1e-5, 0, 0, "ul"); continue
    m = re.fullmatch(rf"({N})\+({N})−({N})", c[2])
    if m: add("Finkelstein+24 (CEERS)", "2311.04279", *cur, M, num(m[1])*1e-5, num(m[3])*1e-5, num(m[2])*1e-5)

# Franco+25 COSMOS-Web (Table 4): 1e-6 (median z 6.4 / 9.29 / 13.0)
zs = {"F814W": (6.4, 5.5, 8.5), "F115W": (9.3, 8.5, 12), "F150W": (13.0, 12, 15)}
cur = None
for l in lines("2508.04791", "CAPTION: Table 4:", None):
    c = [x.strip() for x in l.split("|")]
    if c[0] in zs: cur = zs[c[0]]; c = c[1:]
    if cur is None or len(c) != 2: continue
    m = re.fullmatch(rf"({N})\+({N})−({N})", c[1])
    if m: add("Franco+25 (COSMOS-Web)", "2508.04791", *cur, num(c[0].split("±")[0].replace("∗", "")), num(m[1])*1e-6, num(m[3])*1e-6, num(m[2])*1e-6)

# Perez-Gonzalez+25 MIDIS+NGDEEP z~17, z~25 (Table 3): log phi, two column groups
for l in lines("2503.15594", "CAPTION: Table 3:", None):
    c = [x.strip() for x in l.split("|")]
    if len(c) != 6 or not re.match(N, c[0]): continue
    for (M, v), cur in (((c[0], c[1]), (17, 15, 20)), ((c[3], c[4]), (25, 20, 30))):
        if not M: continue
        if v.startswith("<"): add("Perez-Gonzalez+25 (MIDIS+NGDEEP)", "2503.15594", *cur, num(M), 10**num(v[1:]), 0, 0, "ul"); continue
        m = re.fullmatch(rf"({N})−({N})\+({N})", v)
        if m:
            lp, el, eh = num(m[1]), num(m[2]), num(m[3])
            add("Perez-Gonzalez+25 (MIDIS+NGDEEP)", "2503.15594", *cur, num(M), 10**lp, 10**lp-10**(lp-el), 10**(lp+eh)-10**lp)

# Bouwens+21 HST legacy (Table 4, SWML), z ~ 4-10 (3 column groups; z=10 block is Oesch+18)
cur = [None, None, None]; ref = ["Bouwens+21 (HST)"]*3
for l in lines("2102.07775", "M1600,A​B | ϕk", None):
    c0 = [x.strip() for x in l.split("|")]; c = []
    for x in c0: c += [x, ""] if (re.fullmatch(r"z∼\d+ galaxies", x) or x.startswith("Oesch")) else [x]
    c += [""]*(6-len(c))
    for g in range(3):
        a, b = c[2*g], c[2*g+1]
        m = re.fullmatch(r"z∼(\d+) galaxies", a)
        if m: cur[g] = int(m[1]); ref[g] = "Oesch+18 (HST)" if cur[g] == 10 else "Bouwens+21 (HST)"; continue
        if a.startswith("Oesch"): continue
        if not a or cur[g] is None or cur[g] < 6: continue
        zc = cur[g]; zr = (zc, zc-0.5, zc+0.5)
        if b.startswith("<"): add(ref[g], "1711.02090" if zc == 10 else "2102.07775", *zr, num(a), num(b[1:]), 0, 0, "ul"); continue
        m = re.fullmatch(r"([\d.]+)±([\d.]+)", b)
        if m: add(ref[g], "1711.02090" if zc == 10 else "2102.07775", *zr, num(a), num(m[1]), min(num(m[2]), num(m[1])*0.999), num(m[2]))

# Bouwens+22 HFF lensed faint end (Table 4), z~6-9: 4 column groups, "0.0029+0.0007−0.0007" (+hi −lo) or "<0.97"
cur = [None]*4
for l in lines("2205.11526", "CAPTION: Table 4", None):
    c0 = [x.strip() for x in l.split("|")]; c = []
    for x in c0: c += [x, ""] if re.fullmatch(r"z∼\d+ galaxies", x) else [x]
    c += [""]*(8-len(c))
    for g in range(4):
        a, b = c[2*g], c[2*g+1]
        m = re.fullmatch(r"z∼(\d+) galaxies", a)
        if m: cur[g] = int(m[1]); continue
        if cur[g] is None or cur[g] < 6 or not re.fullmatch(N, a or "x"): continue
        zr = (cur[g], cur[g]-0.5, cur[g]+0.5)
        if b.startswith("<"): add("Bouwens+22 (HFF lensed)", "2205.11526", *zr, num(a), num(b[1:]), 0, 0, "ul"); continue
        m = re.fullmatch(rf"({N})\+({N})−({N})", b)
        if m: add("Bouwens+22 (HFF lensed)", "2205.11526", *zr, num(a), num(m[1]), num(m[3]), num(m[2]))

# Atek+18 HFF lensed z~6 (dashboard aux file: M, log10 phi, sigma [dex])
AT = "/lustre/orion/ast031/proj-shared/pocvirk/CoDaIII/prod_sr/pocvirk/dyablo/28102026/analysis/dyablo_tools/dashboard_dyablo_reio/dashboard_reio_dyablo/aux/obs/atek2018/z=6"
for l in open(AT):
    c = l.split()
    if len(c) != 3 or not re.fullmatch(N, c[0]): continue
    lp, s = float(c[1]), float(c[2])
    add("Atek+18 (HFF lensed)", "1801.09734", 6, 5.5, 6.5, float(c[0]), 10**lp, 10**lp-10**(lp-s), 10**(lp+s)-10**lp)

# Atek+26 GLIMPSE "A GLIMPSE of the 99%" (Table 1), z~7 (6<z<9): only the GLIMPSE rows (with Nobj); the other rows are
# Bouwens+21 bright-end points (already included). log phi +- sigma [dex]
for l in lines("2604.23823", "CAPTION: Table 1:", None):
    c = [x.strip() for x in l.split("|")]
    if len(c) != 3 or not c[1].isdigit(): continue
    m = re.fullmatch(rf"({N})±({N})", c[2])
    if m:
        lp, s = num(m[1]), num(m[2])
        add("Atek+26 (GLIMPSE, lensed)", "2604.23823", 7, 6, 9, num(c[0]), 10**lp, 10**lp-10**(lp-s), 10**(lp+s)-10**lp)

with open(OUT, "w") as f:
    f.write("# high-z UV LF compilation (2026-11-25), parsed from arXiv HTML tables; phi [mag^-1 cMpc^-3]; kind det/ul/ll\n"
            "# Schechter fits of the whole JWST data set z=9-14.5: Fontana+26 (arXiv:2610.12121) Table 1, see obs_uvlf.py\n")
    f.write("#ref|arxiv|z|zlo|zhi|MUV|phi|err_lo|err_hi|kind\n")
    for r in rows: f.write("|".join([r[0], r[1]] + [f"{x:.4g}" for x in r[2:9]] + [r[9]]) + "\n")
from collections import Counter
for k, v in Counter((r[0], r[2]) for r in rows).items(): print(f"{k[0]:35s} z={k[1]:5g}: {v}")
print(len(rows), "rows ->", OUT)

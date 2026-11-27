# High-z UV LF compilation (2026-11-25)

`uvlf_compilation.txt` (190 rows, `|`-separated): `ref|arxiv|z|zlo|zhi|MUV|phi|err_lo|err_hi|kind`, phi in mag^-1 cMpc^-3,
kind = det / ul (upper limit) / ll (lower limit, spectroscopic). Built by `build_compilation.py` from the tables of the arXiv
HTML versions (parsed, not retyped; raw HTML + extracted tables kept in `analysis/obs_uvlf_jwst/` on Frontier).

| ref | arXiv | z bins | notes |
|---|---|---|---|
| Donnan+24 PRIMER | 2403.03171 | 9, 10, 11, 12.5, 14.5 | PRIMER + JADES + NGDEEP, ~400 arcmin^2 |
| Whitler+25 JADES | 2501.00984 | 9.8, 12.8, 14.3; ul 16-22.5 | |
| Chemerynska+26 GLIMPSE | 2509.24881 | 9, 10, 11, 11.5-15 | lensed faint end, M_UV to -12.5 |
| McLeod+26 | 2604.16666 | 13.5, 15.8 | >0.6 deg^2 |
| Weibel+25 PANORAMIC | 2507.06292 | 9.7, 12.6, ul 17 | bright end, pure-parallel |
| Harikane+25 | 2406.18352 | 7-16 | spectroscopic: mostly lower limits |
| Finkelstein+24 CEERS | 2311.04279 | 9, 11, 14 | |
| Franco+25 COSMOS-Web | 2508.04791 | 6.4, 9.3, 13.0 | 0.54 deg^2, bright end |
| Perez-Gonzalez+25 MIDIS+NGDEEP | 2503.15594 | 17, 25 | candidates only |
| Bouwens+21 HST / Oesch+18 HST | 2102.07775 / 1711.02090 | 6, 7, 8, 9 / 10 | legacy HST (z < 9 coverage) |

Consensus curve in `obs_uvlf.py`: Fontana+26 review (arXiv:2610.12121) Table 1, an evolving Schechter fit to ~30 JWST UVLF papers
over z = 9-14.5 (log phi* = -4.81 - 0.17 (z-9), M* = -21.62, alpha = -2.31), plus its per-z fits; Perez-Gonzalez+25 Schechter
fits at z ~ 17 / 25. Use: `uvlf_highz.py --out f.png run[:label] ...` (multi-z grid from each run's halos_iter*.txt).

# asteroid-belt-gradient

For the reviewer of this repo, do keep in mind that I am autistic, work as the database manager for both a non-profit and a startup, and have extensive work completed in related fields. This is all well within my own abilities. Please feel free to contact me through my school email ledwards2024@my.fit.edu, and check out my personal website loganmedwardsastrophy.com if you have any questions or concerns. 
Standard repo layouts and packages are included within, but not owned by, this project. Certain files, such as the aastex/latex .bst & .csl and Python testing/diagnostic scripts, are standard files and procedures derived from public repos and publicly available packages. Any concerns stemming from those should be taken up with the relevant repo or organization.
If any issues arise from the wording or formatting of the paper and project, please again remember I am notably autistic, and instead of trains, I like coding.

Analysis code and paper for L. M. Edwards (2026), **"Constraints on the Origin of the Asteroid Belt's Compositional Gradient from Debiased Taxonomic Data"** (Department of Aerospace, Physics, and Space Sciences, Florida Institute of Technology).

If asteroids formed where they are today, the main belt should switch sharply from dry S-types to hydrated C-types at the nebular snow line near 2.7 au. This package tests that against the 161,659 main-belt asteroids with a published taxonomy in the AsteroidCatalog release `data-2026-09-29c`, after collapsing collisional families and correcting for the brightness bias that favors S-types. It regenerates every figure and every data-derived number in the paper from two public inputs, and the paper compiles from them ([`paper/`](paper/)).

| | inner (2.1–2.5 au) | middle | pristine | outer (–3.3 au) |
|---|---|---|---|---|
| C/(S+C), raw count | 0.25 | 0.35 | 0.40 | 0.70 |
| C/(S+C), families collapsed, IPW, D ≥ 10 km | 0.53 | 0.63 | 0.77 | 0.90 |
| C/(S+C), families collapsed, D ≥ 53 km | 0.39 | 0.69 | 0.70 | 0.89 |

S/C crossover: 2.84 au raw, 2.41–2.47 au once corrected; the 10→90% transition is 1.4–1.5 au wide, wider than the belt. Full numbers with bootstrap intervals are in [`results/summary.json`](results/summary.json).

## Reproduce

```bash
git clone https://github.com/loggger101/asteroid-belt-gradient
cd asteroid-belt-gradient
pip install -e .
belt-gradient fetch   # ~280 MB: AsteroidCatalog release + Nesvorný families, sha256-checked
belt-gradient run     # ~1.5 min: rewrites figures/ and results/summary.json
```

`python -m beltgradient ...` works the same without the console script. A run is deterministic (one RNG seeded with 4045): with the pinned inputs it reproduces the committed `summary.json` bit for bit, and the figures too under Matplotlib 3.11.1, the version that drew them (each PNG records it). `pytest` runs the fast tests (about 2 min) against this checkout's `src/` (`tests/conftest.py` refuses an installed copy from elsewhere): a full run of the pipeline, the CLI and `examples/walkthrough.py` on small synthetic inputs whose true crossover is known; a test for every way an input or a step can go wrong (`tests/test_failures.py`: a damaged family bundle or a row that contradicts its file, a catalog from another build, a body with no orbit, an unknown class or label route, a value outside its bins, an empty zone, bin or sample, a zone too thin for the orbit test, a fit that does not converge), each of which must raise and name the problem rather than fall back; checks that the paper's Tables 2–5, every data-derived number in its text (each rebuilt from the committed `summary.json` at the digits printed), the bounds and comparisons it states, its size cuts and its figure numbering agree with the committed `summary.json` (`tests/test_paper_numbers.py`), and that this README's names, layout, figure table and quoted results agree with the code and the summary (`tests/test_docs.py`); and a planted-defect test for every rule of the paper's formatting check (`tests/test_check_format.py`). Any warning fails the test that raised it, and inside `run()` every warning is an error, so a real run cannot finish past one; a NaN cannot reach `summary.json`. `pytest -m slow` also does the full run on the real inputs and checks it against the committed summary byte for byte, and every figure against the committed one (byte for byte under the Matplotlib that drew it, within a small pixel tolerance under another). On every pull request and push to main, CI runs the fast tests on Linux and Windows (`tests.yml`), the full run on the real inputs (`reproduce.yml`) and the paper build (`paper.yml`), so a dependency release that moves a published number shows up at the next change.

`python examples/walkthrough.py` steps through the same analysis and prints the intermediate tables (families, completeness, zone fractions, crossover, orbit tests, robustness checks) without overwriting the committed outputs.

## The paper

[`paper/`](paper/) holds the paper (AASTeX 7). It reads its figures straight from `figures/`, so after a run it
compiles with the new ones:

```bash
cd paper
latexmk -pdf main.tex   # needs pdfLaTeX, BibTeX and latexmk
python -I check_format.py --build-dir .   # the formatting standards; needs pypdfium2
```

CI attaches the compiled PDF to every `paper.yml` run (artifact `paper-pdf`). [`paper/README.md`](paper/README.md)
lists the formatting standards the check enforces.

## Layout

```
src/beltgradient/
  config.py        every knob: belt limits, zones, completeness threshold, size cuts, seed
  catalog.py       load the catalog release, select the main belt, group classes, label tiers
  families.py      Nesvorný families, proper elements, one-step extension, family collapse
  completeness.py  label completeness vs H, size-complete limit, IPW weights
  gradient.py      C-fraction curves and zone tables, logistic crossover, inner belt by size and mass
  orbits.py        proper e / sin i, S vs C, KS with Bonferroni
  albedo.py        label-free dark-fraction check
  bhac15.py        the BHAC15 1 M☉ pre-main-sequence track (Fig. 1), with its source and checksum
  figures.py       every figure
  pipeline.py      the whole run, in order → figures/ and results/summary.json
  fetch.py         download + verify the inputs
figures/           committed outputs
results/           summary.json: every number the paper derives from the data
tests/             fast unit tests; conftest.py builds the synthetic inputs; -m slow: the real run
examples/          walkthrough.py: the analysis stage by stage
paper/             the paper: main.tex, refs.bib, the AASTeX class files, check_format.py
```

### Paper figure ↔ file

| paper | file | from | shows |
|---|---|---|---|
| Fig. 1 | `fig10_snow_line_track.png` | `figures.snow_line_track` | Equation (1) along the BHAC15 1 M☉ track, against the belt |
| Fig. 2 | `fig5_circularity.png` | `figures.circularity` | the assumed-albedo labels return the step they were built from |
| Fig. 3 | `fig11_sample_flow.png` | `figures.sample_flow` | how the four samples are built, with counts |
| Fig. 4 | `fig1_c_fraction_vs_a.png` | `figures.c_fraction_panels` | C-fraction vs a: raw, IPW, size-complete |
| Fig. 5 | `fig1b_stacked_composition.png` | `figures.stacked_composition` | all five groups, size-complete sample |
| Fig. 6 | `fig6_size_distance_map.png` | `figures.size_distance_map` | C/(S+C) in bins of a and diameter |
| Fig. 7 | `fig2_mass_by_zone.png` | `figures.mass_bars` | composition by mass |
| Fig. 8 | `fig7_crossover_fits.png` | `figures.crossover_fits` | the fitted logistic transitions and a50 |
| Fig. 9 | `fig3_orbital_excitation.png` | `figures.orbital_cdfs` | proper e and sin i, S vs C, by zone |
| Fig. 10 | `fig8_proper_elements.png` | `figures.proper_element_map` | the orbit-test bodies over the family-member density |
| Fig. 11 | `fig4_dark_fraction_albedo.png` | `figures.dark_fraction` | the label-free dark fraction |
| Fig. 12 | `fig12_albedo_by_group.png` | `figures.albedo_by_group` | measured albedo of each taxonomic group |
| Fig. 13 | `fig9_robustness.png` | `figures.robustness_summary` | every per-zone estimate and check |
| Fig. A1 | `fig0_completeness.png` | `figures.completeness_plot` | taxonomy completeness vs H |

Every figure is drawn at its printed width (one column, 3.31 in, or the full text width, 7.02 in) at 300 dpi, so its type sizes are the sizes on the page. Figs. 1, 3, 6, 8, 10, 12 and 13 draw no random numbers. Fig. 1 uses the 1 M☉ track of Baraffe et al. (2015), stored in `bhac15.py` with its source and checksum.

Tables 2–5 come from `summary.json` keys `zone_c_fraction_*`, `inner_belt_by_size`, `crossover`, and `orbit_tests`; the family-extension robustness numbers (zone fractions, crossover, and the orbit test repeated on the extended background) are under `family_extension_toggled`, and the X-type split by albedo under `x_split_by_albedo`; every other data-derived number quoted in the running text (family and mass shares, completeness, the brightness-limited IPW comparison, and so on) is under `text_numbers`. That includes the snow-line radii quoted in the paper's §2.2, which scale Equation (1) with the 1 M☉ pre-main-sequence luminosities of Baraffe et al. (2015, [doi:10.1051/0004-6361/201425481](https://doi.org/10.1051/0004-6361/201425481)), stored in `bhac15.TRACK_1MSUN` (the two rows quoted are `config.BHAC15_QUOTED_LOG_T`).

## Method choices

Each is argued in the paper's Methods section. In short:

1. **Only published taxonomy counts** (`spectral_type_source == "source"`: mostly SkyMapper and SDSS colors; see [Data](#data)). 83% of the catalog's labels come from an albedo *assumed by semimajor axis* and then thresholded. Using them would return the gradient by construction (Fig. 2).
2. **Groups by first letter.** S-like = S, Q, A, V, R, O; C-like = C, B, F; D/P = D, P, T, Z (Z is Mahlke et al.'s 2022 extremely red class); K/L kept separate; X (X, M, E) excluded. The fractions are narrow, C/(S+C), and broad, (C+D/P+K/L)/(all but X).
3. **Families are collapsed, not deleted.** Each family becomes one body with the most common class of ≥ 3 labeled members, X-types not voting (with fewer labels, or a tie, the largest member's label), D from the summed D³, and the largest member's orbit. A body in two families goes to the larger; identical lists in the PDS bundle (529 Vibilia's file repeats 528 Leonidas's members; the 2024 lists of 1998 HD<sub>130</sub> and 2001 PG<sub>20</sub> are the same) count once.
4. **Samples are limited by size, not brightness.** Two methods: size-complete (H_c = 10.5, so D ≥ 52.8 km for p = 0.04, from D = 1329 km p^-1/2 10^(-H/5); Pravec & Harris 2007) and inverse-probability weighting (IPW; Horvitz & Thompson 1952) at D ≥ 10 km. Catalog H for small asteroids has been found to run 0.4–0.5 mag too bright near H = 14 (Pravec et al. 2012), which would shift both.
5. **One-step family extension is off.** When it is turned on (`EXTEND_FAMILIES`), it attaches 197,421 more bodies (nearest listed member within the family's cutoff, by the HCM distance exactly as the bundle's `hcluster.c` computes it), yet no zone fraction changes by more than 0.01 and the crossover moves by less than 0.02 au.
6. **The orbit test is KS only**, Bonferroni over 8 tests (p < 0.00625). One test passes, outer-belt sin i (p = 0.0060), from an excess of C-types at the Themis family's inclination and of S-like bodies at Eos's. With the family extension on, none passes (smallest p = 0.011), so it is read as family halos, not as a class-dependent excitation.
7. **X-types split by albedo, as a check.** By convention an X-type with a measured albedo is a P below p = 0.10, an M up to 0.30 and an E above (Fornasier, Clark & Dotto 2011, [doi:10.1016/j.icarus.2011.04.022](https://doi.org/10.1016/j.icarus.2011.04.022)), as the catalog's own `comp_class` does. Of the 13,763 classified X-types, 7,755 (X and its sub-classes other than Xe and Xk) have a measured albedo: 4,513 are P-like, 2,960 M-like and 282 E-like. Counting the P-like ones with D/P (and letting them vote in their families) raises the broad fraction by at most 0.064 and moves the narrow fraction by at most 0.010 (10 families change class); the P-like share of the split X-types is 0.38 in the inner belt and 0.54–0.66 beyond it.

## Data

- **AsteroidCatalog release [`data-2026-09-29c`](https://github.com/loggger101/AsteroidCatalog/releases/tag/data-2026-09-29c)** (`asteroid_catalog.parquet`, 217 MB; 1,568,882 bodies, data contract 1.8.1). It merges JPL SBDB, SsODNet ssoBFT, NEOWISE and MP3C, resolving designations JPL cannot place through the Minor Planet Center's designation links. JPL adds bodies daily, so a build cannot be repeated; each release is one frozen build, never rebuilt under its tag, and `fetch` checks the sha256 its manifest lists. The analysis reads 17 of its columns (`catalog.COLS`). The tag is set in `config.CATALOG_RELEASE`.
  - *Taxonomy.* The published labels are mostly multi-filter colors from SkyMapper (Sergeyev et al. 2022, [doi:10.1051/0004-6361/202142074](https://doi.org/10.1051/0004-6361/202142074)) and SDSS (Carvano et al. 2010, [doi:10.1051/0004-6361/200913322](https://doi.org/10.1051/0004-6361/200913322); DeMeo & Carry 2013, [doi:10.1016/j.icarus.2013.06.027](https://doi.org/10.1016/j.icarus.2013.06.027); Sergeyev & Carry 2021, [doi:10.1051/0004-6361/202140430](https://doi.org/10.1051/0004-6361/202140430)), with some MOVIS near-infrared colors (Popescu et al. 2018, [doi:10.1051/0004-6361/201833023](https://doi.org/10.1051/0004-6361/201833023)). Large bodies carry spectral classes: JPL's (Bus & Binzel 2002, [doi:10.1006/icar.2002.6856](https://doi.org/10.1006/icar.2002.6856)) where it has one, otherwise SsODNet's (Mahlke et al. 2022, [doi:10.1051/0004-6361/202243587](https://doi.org/10.1051/0004-6361/202243587)).
  - *Albedos.* Almost every main-belt body with a measured albedo also has a NEOWISE fit in the catalog: NEOWISE Diameters and Albedos V2.0 (Mainzer et al. 2019, [doi:10.26033/18S3-2Z54](https://doi.org/10.26033/18S3-2Z54)), built from Masiero et al. (2011, 2012, 2014, 2017) and Nugent et al. (2015, 2016).
- **Nesvorný HCM families and proper elements**: PDS Small Bodies Node bundle [`ast.nesvorny.families` V2.0](https://sbn.psi.edu/pds/resource/nesvornyfam.html). Cite it as Nesvorný, D. (2024), *Nesvorný HCM asteroid families bundle* V2.0, NASA PDS, [doi:10.26033/5hyq-6k90](https://doi.org/10.26033/5hyq-6k90). It holds 119 families from Nesvorný et al. (2015), 153 from Nesvorný, Roig, Vokrouhlický & Brož (2024, ApJS 274, 25), and synthetic proper elements for 1,249,051 orbits. It is fetched from the PDS archive.

`data/` is git-ignored. To keep the inputs elsewhere, set `BELT_GRADIENT_DATA`.

## Citation

Software this analysis is built on: NumPy (Harris et al. 2020, [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)), SciPy (Virtanen et al. 2020, [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)), pandas (McKinney 2010, [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a)) and Matplotlib (Hunter 2007, [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)).

The catalog is a merger, and two of its sources make citation a condition of use. If you publish results from these inputs, credit:

- **SsODNet** (required): Berthier et al. 2023, [doi:10.1051/0004-6361/202244878](https://doi.org/10.1051/0004-6361/202244878). SsODNet also asks that the papers behind its values be cited; for the taxonomy used here, those are the ones listed under [Data](#data).
- **NEOWISE Diameters and Albedos V2.0** (required): Mainzer et al. 2019, [doi:10.26033/18S3-2Z54](https://doi.org/10.26033/18S3-2Z54), with the NEOWISE papers listed under [Data](#data). The standard acknowledgment: *"This publication makes use of data products from NEOWISE, which is a project of the Jet Propulsion Laboratory/California Institute of Technology, funded by the Planetary Science Division of the National Aeronautics and Space Administration."*
- **JPL Small-Body Database**, and **MP3C** (Observatoire de la Côte d'Azur), which asks to be acknowledged by name.
- **The Minor Planet Center**, whose designation links the catalog uses: *"This research has made use of data and/or services provided by the International Astronomical Union's Minor Planet Center."*
- **The family bundle**: Nesvorný (2024), as under [Data](#data).

The full list is in the [AsteroidCatalog citations](https://github.com/loggger101/AsteroidCatalog/blob/main/CITATIONS.md).

See [`CITATION.cff`](CITATION.cff). The paper cites release **v2.6.7**, which reads the AsteroidCatalog release `data-2026-09-29c` (data contract 1.8.1). What each release changed is listed under [Releases](#releases).

## Releases

- **v2.6.7** (2026-11-16) follows a full audit of the paper against the data, the code and the cited sources. The 10–90% width of the fitted transition is now exactly 2 ln 9 / β₁, as the paper defines it; the code had used the rounded constant 4.394, which made every width 0.01% too small. The twelve widths in `summary.json` → `crossover` change in the fourth decimal (for example 1.3937 → 1.3939), no number the paper prints changes, and all 14 figures are identical byte for byte. In the paper, §2.2 no longer says the young Sun stays more luminous than on the main sequence throughout the disk's lifetime (on the BHAC15 track it falls below the present solar luminosity within a few Myr); §5.1 answers radial mixing within the belt as an alternative; the abstract, §3.4 and §4.6 describe the two debiasing methods and the albedo check more exactly; the appendix has text; and Brož et al. (2013) regains its sixth author. `summary.json` is otherwise identical to v2.6.6's apart from the version.
- **v2.6.6** (2026-11-03) adds `text_numbers` → `families_unclassifiable`: the 47 families with no vote and no classified largest member, which the collapsed samples leave out with their 1,887 members. Only one of them (Toni, 85 km) is larger than the size-complete limit. The paper's §3.3 now says so, and also says where the proper elements come from. The abstract now uses Conclusion 4's wording for the orbit comparison, and four sentences in §4.5, §5.2, §5.3 and §5.4 are corrected or tightened. No figure and no other number changes; `summary.json` is identical to v2.6.5's apart from that block and the version.
- **v2.6.5** (2026-11-03) adds the K/L group to Fig. 12, which showed the measured albedos of the other four groups only, and moves its legend to three columns. The paper's §4.6 now quotes the K/L and D/P albedos (`albedo_by_group`, in `summary.json` since v2.6.0): K/L sit close to the S-likes, and half the D/P group is brighter than 0.10. `summary.json` adds `text_numbers` → `family_voter_group_shares`, the groups of the members that vote on the class of the Eos, Vesta and Themis families, which §5.5 now quotes: color labels put 6% of the Vesta family among the C-likes and 6% of Themis among the S-likes, far too few errors to produce the inner belt's C-fraction. No other figure and no other number changes; apart from that block and the version, `summary.json` is identical to v2.6.4's.
- **v2.6.4** (2026-11-03) writes the D/P share per 0.1 au bin beyond 2.9 au (`text_numbers` and `x_split_by_albedo` → `dp_share_per_0.1AU_bin_from_2.9AU`) to four decimals instead of three. At three, the smallest share, 17/126 = 0.1349, was written 0.135, and the paper's §4.1 rounded that up a second time, to 14%; it now reads 13–25%. The tests now check every data-derived number in the paper's text and every result this README quotes against `summary.json`. No other number and no figure changes; `summary.json` differs from v2.6.3's only in the version and two of those values (0.135 → 0.1349, and the X-split sample's 0.286 → 0.2857).
- **v2.6.3** (2026-10-10) changes only how figures are drawn. Variables in figure labels are set in italics, as the paper sets them (semimajor axis $a$, diameter $D$, absolute magnitude $H$, sample size $n$, $P(\mathrm{C} \mid a)$, KS $p$, proper $e_\mathrm{P}$ and $\sin i_\mathrm{P}$), in every figure but Figs. 1 and 7. The legend of Fig. 12 moves below the plot, where the $p_\mathrm{V} = 0.30$ line no longer crosses it; Fig. 10's Koronis and Nysa–Polana labels move clear of the 5:2 line and the axis; Figs. 2 and 11 drop doubled parentheses from their legends; and the lower panel of Fig. 8 gives its diameter limits in km. `summary.json` is identical to v2.6.1's apart from the version.
- **v2.6.2** (merged 2026-10-10, not released on its own; its changes ship in v2.6.3). It writes label subscripts upright, as the paper does ($H_\mathrm{c}$, $D_\mathrm{c}$, $T_\mathrm{eq}$, $p_\mathrm{V}$, $a_\mathrm{P}$, $i_\mathrm{P}$), in Figs. 4, 10, 11, 12, 13 and A1; `summary.json` is identical to v2.6.1's apart from the version.
- **v2.6.1** changed only how figures are drawn: the legends of Figs. 2, 4, 8 and 11 move outside the plot area, where no line crosses them; Fig. 9 prints its KS p-values to two significant figures as Table 5 does (0.030, 0.0060); Figs. 3 and 7 use American spelling; and every figure writes the astronomical unit as "au" (AAS and IAU style). `summary.json` is identical to v2.6.0's apart from the version.
- **v2.6.0** added three figures (Figs. 1, 3 and 12) and the `summary.json` blocks behind them (`snow_line_track`, `sample_sizes`, `albedo_by_group`); every other output is identical to v2.5.0's.
- **v2.5.0** redrew every figure at its printed size and adds four (Figs. 6, 8, 10 and 13 above); `summary.json` is identical to v2.4.0's apart from the version.
- **v2.4.0** added the X-type split by albedo (Method 7, `summary.json` → `x_split_by_albedo`); every other output is identical to v2.3.1's.
- **v2.3.1** differs from v2.3.0 only in Fig. 5 (`fig1b_stacked_composition.png`, then numbered Fig. 3), whose bin counts now sit in their own row instead of colliding with the resonance labels; `summary.json` and the other figures are identical.
- **v2.3.0.** Against `data-2026-09-27`, which v2.2.0 read, the release that v2.3.0 and v2.3.1 read adds two mineral-phase columns this analysis does not read and 225 main-belt bodies, all of them unclassified, and names 47 more bodies. No main-belt body's class, orbit, H, diameter, albedo or mass moves (beyond one part in 10¹²). So only the main-belt and assumed-albedo counts change (and the assumed-label share, 0.8323 → 0.8324), along with the two figures that show them (completeness and circularity); every fraction, crossover, orbit test, mass share and table is identical.
- **v2.2.0** read `data-2026-09-27`, and v2.1.0 read `data-2026-09-26b`. Against the latter, the 2026-09-27 rebuild adds 751 main-belt bodies, none of them classified, and changes only masses estimated from a class density: an X-type with a measured albedo now takes the density of the P, M or E class that albedo indicates, one without takes their mixture, and the P and Q densities are lower. No main-belt body's class, orbit, H, diameter or albedo moves. So only the main-belt and assumed-albedo counts, the family fraction under the one-step extension (by 0.0002), the measured share of classified mass (0.940 → 0.951) and five mass shares (by at most 0.005) change, along with the three figures that show them (completeness, mass by zone, circularity). The mass-by-zone figure also puts its legend under the panels, where it no longer covers the outer zone's total. Every fraction, crossover, orbit test and table is identical.
- **v2.1.0** differed from v2.0.0 (`data-2026-09-26`) in the same way: 185 more unclassified bodies and corrected Xe, Xk and Xc densities.
- **v2.0.0 and v1.x.** The v1.x releases analyzed the catalog's 2026-08-11 build (pipeline 1.1.0, frozen as this repository's [`data-v1`](https://github.com/loggger101/asteroid-belt-gradient/releases/tag/data-v1) snapshot), so their numbers differ slightly. v2.0.0 also groups classes F and Z, which v1.x left out of every fraction.

## License

MIT for the code ([`LICENSE`](LICENSE)). The paper's text, `paper/main.tex` and the PDF built from it, is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/): it may be shared and adapted with credit to L. M. Edwards (2026). The input data keep their own terms (PDS SBN; the AsteroidCatalog's sources). The AASTeX 7.0.1 class and bibliography styles in `paper/` come from CTAN under the LaTeX Project Public License 1.3c; `aasjournalv7tie.bst` is a renamed, modified copy, as that license asks.

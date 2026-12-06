"""Background noise in homes, kitchens, babble and factories, and the speech-to-noise ratio vs distance.

python noise_snr.py   # writes results/speech_levels/snr_vs_distance.{csv,md}

SNR(r) = L_speech(r) - L_noise, all A-weighted broadband levels.
L_speech(r): free-field, on-axis speech level from speech_levels.py (Pearsons et al. 1977 at 1 m,
distance model fitted to the ITU-T MRP-to-0.5 m drop). L_noise: one level per scenario, taken as
the same at every position (diffuse noise at the listener).

Two ways to choose the talker's effort:
  fixed effort   - soft/normal/raised/loud/shout from the anechoic table (no adaptation to noise);
  Lombard        - Pearsons et al. (1977), face-to-face conversation in the field: 55 dB(A) at 1 m
                   when the noise is below 48 dB(A), rising 0.6 dB per dB of noise, measured up to
                   about 70 dB(A) of noise. Above 70 dB(A) the line is extrapolated (flagged "*").
"""
from __future__ import annotations

import csv
from pathlib import Path

from speech_levels import DISTANCES, EFFORTS, PEARSONS, TALKERS, centre_offset, offset_db

# (key, label, level dB(A), basis), sorted by level. Values chosen from the sources in the basis.
# Appliance levels are near the appliance at an unstated distance; babble scenes fluctuate.
SCENARIOS = [
    ("home_quiet", "Home, quiet background", 35,
     "midpoint of 30-40 dB(A) logged over 24 h in 15-18 homes per country, US/SE/DE/CN "
     "(JASA 118(3) suppl., 2005; conference abstract)"),
    ("home_typical", "Home, 24-h average with occupants", 46,
     "46.2 dB(A) Leq,24h, 602 multi-unit homes, Canada (Bradley 1986, Canadian Acoustics 14(4))"),
    ("microwave", "Kitchen, microwave oven running", 57,
     "55-59 dB(A) in the nonoise.org table of typical household levels (method and distance "
     "not given)"),
    ("home_busy", "Living room, loud TV + kitchen", 59,
     "58.7 dB(A), ARTE scene 4, Sydney (Weisser et al. 2019, Acta Acustica 105)"),
    ("cafe", "Cafe, babble", 66,
     "66.2 dB(A), ARTE cafe scenes 1 and 2 (Weisser et al. 2019), as listed in PMC10699887"),
    ("dinner_party", "Dinner party, babble", 69,
     "68.7 dB(A), ARTE dinner-party scene (Weisser et al. 2019), as listed in PMC10699887"),
    ("stove_fan", "Kitchen, stove extractor fan", 71,
     "65.1-76.5 dB(A) measured in 10 kitchens (East Tennessee State University, summarised by "
     "ASHA); 69-71 dB(A) on high in the nonoise.org table"),
    ("restaurant", "Restaurant, occupied", 74,
     "73.9 dB(A) mean Leq,1h (66.7-82.6) in Hong Kong restaurants; 67-78 dB(A) in three US "
     "venues"),
    ("food_court", "Food court, babble", 77,
     "76.7 dB(A), ARTE food court 2 (food court 1: 74.9 dB(A)), Weisser et al. 2019"),
    ("blender", "Kitchen, blender", 84,
     "83.4-85.0 dB(A) blender with ice, 10 kitchens (East Tennessee State University, ASHA)"),
    ("factory_85", "Factory floor, moderate", 85,
     "NIOSH REL 85 dB(A); 72 % of noise-exposed workers in a Malaysian manufacturing survey were "
     "at 86-90 dB(A) (PMC4080118). Chosen value"),
    ("vacuum", "Vacuum cleaner", 88,
     "81.1-94.5 dB(A), midpoint 87.8, 10 homes (East Tennessee State University, ASHA)"),
    ("factory_89", "Factory floor, US manufacturing median", 89,
     "88.7 dB(A) median of OSHA inspection measurements in manufacturing, from an excerpt of the "
     "OSHA Technical Manual (not confirmed; inspections target noisy sites)"),
    ("factory_95", "Factory floor, loud", 95,
     "illustrative; 28 % of noise-exposed workers in the Malaysian survey were at 91-140 dB(A)"),
]

LOMBARD_BASE, LOMBARD_KNEE, LOMBARD_SLOPE, LOMBARD_MAX_NOISE = 55.0, 48.0, 0.6, 70.0


def fmt(x: float) -> str:
    """Signed whole dB without a "-0"."""
    return f"{int(round(x)):+d}"


def lombard_level_1m(noise: float) -> float:
    """Conversational speech level at 1 m (dB(A)) in noise, Pearsons et al. (1977) field data."""
    return LOMBARD_BASE + LOMBARD_SLOPE * max(0.0, noise - LOMBARD_KNEE)


def main() -> None:
    d = centre_offset()
    offs = [offset_db(r, d) for _, r in DISTANCES]
    dist_names = [n for n, _ in DISTANCES]
    out = Path("results/speech_levels")
    out.mkdir(parents=True, exist_ok=True)

    rows = []  # long format
    for key, label, noise, _ in SCENARIOS:
        for elabel, e in EFFORTS:
            for tlabel, t in TALKERS:
                l1 = PEARSONS[e][t][0]
                rows.append((key, noise, elabel, tlabel, l1, [l1 + o - noise for o in offs], False))
        l1 = lombard_level_1m(noise)
        rows.append((key, noise, "Lombard conversation", "All", l1, [l1 + o - noise for o in offs],
                     noise > LOMBARD_MAX_NOISE))

    with open(out / "snr_vs_distance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "noise_dBA", "effort", "talker", "speech_1m_dBA", "extrapolated"]
                   + [f"snr_{n}" for n in dist_names])
        for key, noise, e, t, l1, snrs, extra in rows:
            w.writerow([key, noise, e, t, f"{l1:.1f}", int(extra)] + [f"{s:.1f}" for s in snrs])

    md = [
        "# Background noise and speech-to-noise ratio (SNR) versus distance",
        "",
        "Generated by `noise_snr.py`. SNR = speech level at the listener (free field, on the mouth "
        "axis, from `speech_levels.md`) minus the noise level, both broadband dB(A). The noise is "
        "taken as equal at every position.",
        "",
        "Colour-coded versions, generated by `snr_colour_table.py` (any distance): "
        "`snr_colour_table.html` (intelligibility and localization accuracy) and "
        "`time_colour_table.html` (time to detect and time to localize), with images at 1 m. "
        "Machines compared with people: `machine_vs_human.html` (`machine_vs_human.py`).",
        "",
        "## Noise scenarios",
        "",
        "| Scenario | Noise, dB(A) | Basis |",
        "|---|---:|---|",
    ]
    md += [f"| {label} | {noise} | {basis} |" for _, label, noise, basis in SCENARIOS]
    md += [
        "",
        "## SNR at 1 m (dB)",
        "",
        "SNR at another distance = SNR at 1 m + distance offset: "
        + ", ".join(f"{n} {o:+.1f}" for n, o in zip(dist_names, offs)) + " dB.",
        "",
        "| Scenario | Noise | " + " | ".join(f"{e} {t[0]}" for e, _ in EFFORTS for t, _ in TALKERS)
        + " | Lombard conv. |",
        "|---|---:|" + "---:|" * (len(EFFORTS) * len(TALKERS) + 1),
    ]
    for key, label, noise, _ in SCENARIOS:
        cells = [fmt(PEARSONS[e][t][0] - noise) for _, e in EFFORTS for _, t in TALKERS]
        lom = lombard_level_1m(noise) - noise
        flag = "*" if noise > LOMBARD_MAX_NOISE else ""
        md.append(f"| {label} | {noise} | " + " | ".join(cells) + f" | {fmt(lom)}{flag} |")
    md += ["", "M = male, F = female, C = child. * Lombard line extrapolated beyond the 70 dB(A) "
           "of noise covered by the data.", ""]

    for key, label, noise, _ in SCENARIOS:
        md += [f"## {label} ({noise} dB(A)): SNR versus distance (dB)", "",
               "| Effort | Talker | Speech at 1 m | " + " | ".join(dist_names) + " |",
               "|---|---|---:|" + "---:|" * len(dist_names)]
        for k, n, e, t, l1, snrs, extra in rows:
            if k != key:
                continue
            flag = "*" if extra else ""
            md.append(f"| {e}{flag} | {t} | {l1:.0f} | " + " | ".join(fmt(s) for s in snrs)
                      + " |")
        md.append("")

    md += [
        "## Limits",
        "",
        "- Fixed-effort rows ignore that talkers raise their voice in noise; the Lombard row "
        "includes it but is pooled over talkers and was measured only up to about 70 dB(A).",
        "- Free-field speech levels: in rooms the reverberant sound raises the speech level beyond "
        "about 1-2 m, so the far-distance SNRs in homes are pessimistic.",
        "- Broadband dB(A) differences only; intelligibility depends on the spectra (e.g. SII, "
        "ANSI S3.5), on whether the noise fluctuates, and on hearing protection.",
        "- Factory levels are personal exposure measurements (dosimeters), not area surveys.",
        "- Appliance levels hold near the appliance (distance not stated in the sources); babble "
        "scenes fluctuate, which helps normal-hearing listeners but not the dB(A) arithmetic.",
        "",
    ]
    (out / "snr_vs_distance.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

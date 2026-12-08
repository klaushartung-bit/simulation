"""Colour-coded SNR tables for listeners with normal hearing, at any distance from the mouth.

python snr_colour_table.py   # writes results/speech_levels/{snr,time}_colour_table.html

Same data as noise_snr.py. SNR values are rounded to whole dB before they are classified.

snr_colour_table.html - accuracy (steady noise, no reverberation):
  intelligibility - STI scale of IEC 60268-16 with STI = (SNR + 15) / 30 for noise of speech
                    spectrum: good >= 0.60 (SNR >= +3), fair 0.45-0.60, poor 0.30-0.45, bad < 0.30
                    (SNR < -6). Word score from the Dutch matrix test: SRT -8.4 dB, 10.2 %/dB.
  localization    - as in quiet at SNR >= 0 dB (Lorenzi et al. 1997/1999); degraded from 0 to
                    -10 dB; poor below -10 dB (Abouchacra et al. 1998: 18 % correct at -18 dB).
                    The -10 dB boundary is a judgement between those studies.

time_colour_table.html - speed (evidence-anchored classes; no measured times per SNR exist):
  time to detect   - immediate >= +15 dB (ISO 7731 margin for danger signals, transferred to
                     speech), prompt if attending 0..+15 (0 dB judged), delayed -15..0,
                     likely missed < -15 dB (SII audibility floor: speech peaks below the noise).
  time to localize - quick >= +15 dB (judged: detection immediate, direction as in quiet),
                     slower 0..+15 (accurate, Lorenzi; slower in noise, Ausili et al. 2025),
                     slow with errors -10..0, fails < -10 dB.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from noise_snr import LOMBARD_BASE, LOMBARD_KNEE, LOMBARD_MAX_NOISE, LOMBARD_SLOPE, SCENARIOS
from speech_levels import DISTANCES, EFFORTS, PEARSONS, TALKERS, centre_offset, offset_db

NB = " "
SHORT = {"home_quiet": "Quiet home", "home_typical": f"Home, 24{NB}h", "microwave": "Micro­wave",
         "home_busy": "TV room", "cafe": "Café", "dinner_party": "Dinner party",
         "stove_fan": "Stove fan", "restaurant": "Restau­rant", "food_court": "Food court",
         "blender": "Blender", "factory_85": "Factory", "vacuum": "Vacuum cleaner",
         "factory_89": "Factory, US median", "factory_95": "Loud factory"}
EFFORT_SHORT = {"casual": "Soft", "normal": "Normal", "raised": "Raised", "loud": "Loud",
                "shout": "Shout"}
DIST_SHORT = ["MRP", "0.1", "0.2", "0.5", "1", "2", "5", "7.5", "10"]
MATRIX_SRT, MATRIX_SLOPE = -8.4, 0.102
INF = -1000  # "no lower limit" in the class tables

NOISE_SOURCES = [
    ("https://jcaa.caa-aca.ca/index.php/jcaa/article/view/568", "Bradley 1986, Canadian homes"),
    ("https://zenodo.org/records/3386569", "ARTE database, Weisser et al. 2019"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC10699887/", "ARTE scene levels (PMC10699887)"),
    ("https://www.nonoise.org/library/household/", "nonoise.org, typical household levels"),
    ("https://www.asha.org/siteassets/ais/ais-home-community-recreational-noise.pdf",
     "ASHA, kitchen appliance measurements"),
    ("https://research.mpu.edu.mo/en/publications/noise-in-restaurants-levels-and-mathematical-model/",
     "Hong Kong restaurant noise survey"),
    ("https://www.osha.gov/otm/section-3-health-hazards/chapter-5", "OSHA Technical Manual, noise"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4080118/", "Malaysian manufacturing noise survey"),
    ("https://nepis.epa.gov/Exe/ZyPDF.cgi/P100CWGS.PDF?Dockey=P100CWGS.PDF",
     "Pearsons, Bennett & Fidell 1977, speech levels"),
]
LOC_SOURCES = [
    ("https://auditory.org/asamtgs/asa97pen/3aPP/3aPP3.html", "Lorenzi et al., localization in noise"),
    ("https://scilit.com/publications/d7d4245f50cb26593598c9780aaf52d2", "Good & Gilkey 1996"),
    ("https://www.montclair.edu/profilepages/media/918/user/Abouchacra_et_al_1998_JAAA.pdf",
     "Abouchacra et al. 1998, speech localization in noise"),
    ("https://portal.fis.tum.de/en/publications/sound-localization-in-noise-by-normal-hearing-listeners-and-cochl/",
     "Kerber & Seeber 2012"),
]


REFLECTION_ROWS = [
    ["Not stated", "< 1", "One sound, heard between the two positions (summing localization)"],
    ["Clicks", "1 to ≈ 5", "One sound at the direct sound's position; it carries 80–90 % of the weight"],
    ["Clicks", "5–9", "Echo heard in 50 % of trials"],
    ["Clicks", "5–10", "Echo clearly heard in 75 % of trials"],
    ["Clicks", "5–10", "Change in the echo's position noticed"],
    ["Clicks", "8–11", "Direct sound's position chosen in 75 % of trials"],
    ["Noise, 20 / 50 / 100 ms", "5–6 / 12 / 22", "Echo threshold, both equally loud"],
    ["Piano-like tones, 500 ms", "7–8", "Echo heard; 15–26 ms with a weaker echo"],
    ["Speech", "30–40", "Echo annoying"],
    ["Speech", "50", "Echo threshold, both equally loud"],
]
REFLECTION_NOTE = ("Reflection as loud as the direct sound unless stated. Repeated pairs raise the click "
                   "threshold to 15–30 ms (build-up); a sudden change of side, delay or echo spectrum resets "
                   "it (Clifton effect). Listeners differ: 3.0–12.5 ms for the same clicks. Litovsky et al. "
                   "1999, Table I; piano-like tones Brown et al. 2015; spread Sanders et al. 2008.")
REFLECTION_SOURCES = [
    ("https://doi.org/10.1121/1.427914", "Litovsky, Colburn, Yost & Guzman 1999, precedence effect review"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC4310855/", "Brown, Stecker & Tollin 2015, precedence review"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC2688387/", "Sanders et al. 2008, echo thresholds between listeners"),
]


def words(snr: float) -> float:
    return 100 / (1 + math.exp(-4 * MATRIX_SLOPE * (snr - MATRIX_SRT)))


ACCURACY = {
    "file": "snr_colour_table.html",
    "title": "Speech SNR colour table",
    "h1": "At 1 m, speech is clear in quiet homes and lost in loud kitchens, crowds and factories",
    "lede": "Speech-to-noise ratio (SNR, dB) for each talker and vocal effort in 14 noise levels. "
            "Colours give the expected speech intelligibility and localization accuracy for "
            "listeners with normal hearing. Hover over a cell for details.",
    "panels": [
        {"title": "Speech intelligibility", "classes": [
            {"k": "good", "name": "Good", "min": 3, "snr": "≥ +3 dB",
             "note": "Sentences understood with little effort"},
            {"k": "fair", "name": "Fair", "min": -1, "snr": "−1.5 to +3 dB",
             "note": "Most words; effort needed"},
            {"k": "poor", "name": "Poor", "min": -6, "snr": "−6 to −1.5 dB",
             "note": "Many sentences missed"},
            {"k": "bad", "name": "Bad", "min": INF, "snr": "< −6 dB", "note": "Little understood"}]},
        {"title": "Localization accuracy", "classes": [
            {"k": "good", "name": "As in quiet", "min": 0, "snr": "≥ 0 dB",
             "note": "Unaffected above 0 dB (Lorenzi et al.)"},
            {"k": "fair", "name": "Degraded", "min": -10, "snr": "−10 to 0 dB",
             "note": "Front/back errors first (Good & Gilkey); pulled toward the midline, more "
                     "scatter (Kerber & Seeber)"},
            {"k": "poor", "name": "Poor", "min": INF, "snr": "< −10 dB",
             "note": "18 % correct at −18 dB vs 95 % in quiet (Abouchacra et al.)"}]}],
    "extra": "sti",
    "basis": [
        ("Intelligibility classes come from the STI scale",
         ["Class", "SNR", "STI", "Meaning"],
         [["Good", "≥ +3 dB", "≥ 0.60", f"Sentences understood with little effort; matrix-test words {words(3):.0f} % or more"],
          ["Fair", "−1.5 to +3 dB", "0.45–0.60", f"Most words; effort needed; matrix-test words {words(-1):.0f} % or more"],
          ["Poor", "−6 to −1.5 dB", "0.30–0.45", f"Many sentences missed; matrix-test words {words(-6):.0f} % or more"],
          ["Bad", "< −6 dB", "< 0.30", f"Little understood; matrix-test words below {words(-6):.0f} %"]],
         "STI = (SNR + 15) / 30 for steady noise with a speech-like spectrum and no reverberation; "
         "class limits from IEC 60268-16. Word scores: Dutch matrix test (SRT −8.4 dB, 10.2 %/dB), "
         "a closed set of trained words, so everyday sentences need a few dB more (HINT SRT about "
         "−2.7 dB)."),
        ("Localization holds to 0 dB, then fails front-to-back first",
         ["Class", "SNR", "Evidence"],
         [["As in quiet", "≥ 0 dB", "Unaffected above 0 dB (Lorenzi et al.)"],
          ["Degraded", "−10 to 0 dB", "Front/back errors first (Good & Gilkey); pulled toward the midline, more scatter (Kerber & Seeber)"],
          ["Poor", "< −10 dB", "18 % correct at −18 dB vs 95 % in quiet (Abouchacra et al.)"]],
         "The −10 dB limit is a judgement between the studies; their test sounds (click trains, a "
         "spoken phrase) and noise layouts differ."),
        ("Reflections: within the echo threshold, the first sound sets the direction",
         ["Sound", "Reflection delay (ms)", "What is heard or judged"], REFLECTION_ROWS,
         REFLECTION_NOTE + " In a room, reflections within these delays are not heard as separate "
         "sounds and the direct sound dominates the direction; later ones are heard as echoes."),
    ],
    "limits": [
        "Normal hearing. Hearing loss raises the SRT by several dB, removes the 4–8 dB benefit of "
        "fluctuating noise and degrades localization at higher SNRs.",
        "Babble (café, dinner party, restaurant, food court) fluctuates and carries other voices: "
        "normal-hearing listeners gain from the dips, but competing talkers also distract.",
    ],
    "sources": [("https://webstore.iec.ch/en/publication/26771", "IEC 60268-16, speech transmission index"),
                ("https://lirias.kuleuven.be/retrieve/486736", "Dutch matrix test, SRT and slope"),
                ("https://auditory.org/asamtgs/asa92nwo/3pPP/3pPP3.html", "HINT norms, ASA 1992 abstract"),
                ("https://pmc.ncbi.nlm.nih.gov/articles/PMC2921434", "Festen & Plomp 1990, as cited")]
               + LOC_SOURCES + REFLECTION_SOURCES + NOISE_SOURCES,
}

TIME = {
    "file": "time_colour_table.html",
    "title": "Speech detection time table",
    "h1": "At 1 m, a normal voice is noticed at once only in a quiet home and is likely missed above 70–75 dB(A)",
    "lede": "Speech-to-noise ratio (SNR, dB) for each talker and vocal effort in 14 noise levels. "
            "Colours give how quickly a listener with normal hearing notices the talker and turns "
            "to the right direction. Times (≈) are approximate: anchored on reaction and orienting "
            "times in quiet, widened by judgement for noise, because no study gives them per SNR. "
            "Hover over a cell for details.",
    "panels": [
        {"title": "Time to detect", "classes": [
            {"k": "good", "name": "Immediate", "min": 15, "snr": "≥ +15 dB",
             "note": "Noticed at once, even when busy; ≈ 0.15–0.25 s"},
            {"k": "fair", "name": "Prompt if attending", "min": 0, "snr": "0 to +15 dB",
             "note": "Clearly audible; ≈ 0.2–0.4 s if attending, may go unnoticed otherwise"},
            {"k": "poor", "name": "Delayed", "min": -15, "snr": "−15 to 0 dB",
             "note": "Only louder syllables audible; ≈ 0.3–2 s, sometimes missed"},
            {"k": "bad", "name": "Likely missed", "min": INF, "snr": "< −15 dB",
             "note": "Speech peaks below the noise"}]},
        {"title": "Time to localize", "classes": [
            {"k": "good", "name": "Quick", "min": 15, "snr": "≥ +15 dB",
             "note": "Head starts ≈ 0.25–0.3 s, on the talker ≈ 0.5–0.8 s"},
            {"k": "fair", "name": "Slower", "min": 0, "snr": "0 to +15 dB",
             "note": "Accurate but slower: starts ≈ 0.3–0.4 s, on the talker ≈ 0.6–1 s"},
            {"k": "poor", "name": "Slow, with errors", "min": -10, "snr": "−10 to 0 dB",
             "note": "Front/back errors; corrective head turns, ≈ 1–2 s"},
            {"k": "bad", "name": "Fails", "min": INF, "snr": "< −10 dB",
             "note": "Searching for several seconds; direction often wrong"}]}],
    "extra": "",
    "basis": [
        ("Detection: each limit is sourced or marked as judged",
         ["Limit", "Status", "Basis"],
         [["+15 dB", "Sourced, transferred", "ISO 7731: a danger signal is reliably noticed when its A-weighted level exceeds the noise by more than 15 dB (or 13 dB above the masked threshold in a 1/3-octave band). Applied here to the onset of speech."],
          ["0 dB", "Judged", "Speech level equal to the noise level; above it, speech is clearly audible to an attentive listener."],
          ["−15 dB", "Sourced", "Speech Intelligibility Index (ANSI S3.5): a band contributes nothing once speech is 15 dB below the noise, because speech peaks sit about 15 dB above its average."],
          ["Times", "Sourced anchors, judged ranges", "Reaction to a clearly audible sound ≈ 0.15–0.2 s (about 0.16 s in classic studies of young adults), longer for softer sounds (reaction time tracks loudness, Chocholle; Kohfeld); at moderate levels 10 dB louder is only ≈ 7–9 ms faster (PMC5306307). Near threshold, detection needs the signal to last up to about 0.1–0.25 s (temporal integration of 8–10 dB per decade for tones, about 7 dB per decade in broadband noise). Ranges for 0 dB and below are judged."]],
         "No study found gives detection times of speech at stated SNRs; the times below +15 dB "
         "are judged from the anchors."),
        ("Localization: speed follows detection, then accuracy",
         ["Limit", "Status", "Basis"],
         [["Times", "Sourced anchors, judged ranges", "Gaze and head start towards a sound ≈ 0.28 s after onset in quiet (280 ± 40 ms, normal-hearing adults; 370–540 ms with one ear plugged, PubMed 32792116); reaching the talker takes ≈ 0.2–0.5 s more depending on the angle (judged). Onset delays shrink as SNR improves (PMC12770804)."],
          ["+15 dB", "Judged", "Where detection is immediate and direction is accurate, orienting can start at once."],
          ["0 dB", "Sourced", "Direction unaffected by noise above 0 dB (Lorenzi et al.); response times are nevertheless longer in noise than in quiet (Ausili et al. 2025, p < 0.001)."],
          ["−10 dB", "Judged", "Between front/back errors and scatter below 0 dB (Good & Gilkey; Kerber & Seeber) and 18 % correct at −18 dB (Abouchacra et al.)."]],
         "A listener cannot localize before detecting, so time to localize is at least time to "
         "detect. Hearing protectors slow orienting as well (Simpson et al. 2005)."),
        ("Reflections: how long after the direct sound a reflection still counts as part of it",
         ["Sound", "Reflection delay (ms)", "What is heard or judged"], REFLECTION_ROWS,
         REFLECTION_NOTE + " These are delays of a reflection, not reaction times: the sources give no "
         "reaction or orienting times with reflections present."),
    ],
    "limits": [
        "Normal hearing, alert listener, talker starts unexpectedly. Hearing loss, age, fatigue and "
        "hearing protectors lengthen both times.",
        "Babble (café, dinner party, restaurant, food court) contains other voices: a new talker "
        "is harder to notice than in steady noise of the same level, which these classes ignore.",
    ],
    "sources": [("https://standards.iteh.ai/catalog/standards/iso/7d887fd0-79ca-4268-a084-73554dcd05d2/iso-7731-2003",
                 "ISO 7731:2003, auditory danger signals"),
                ("https://blog.ansi.org/speech-intelligibility-index/", "ANSI S3.5, Speech Intelligibility Index"),
                ("https://link.springer.com/article/10.3758/BF03207370", "Kohfeld et al. 1981, loudness and reaction time"),
                ("https://is.muni.cz/el/fsps/jaro2020/bp4017/um/Factors-Affecting-Reaction-Time1.pdf?lang=en",
                 "Compiled review of reaction times (secondary)"),
                ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12101201/", "Ausili et al. 2025, localization and response time in noise"),
                ("https://scholar.usuhs.edu/en/publications/the-impact-of-hearing-protection-on-sound-localization-and-orient/",
                 "Simpson et al. 2005, hearing protection and orienting"),
                ("https://pmc.ncbi.nlm.nih.gov/articles/PMC5306307", "Simple reaction time for broadband sounds vs pure tones"),
                ("https://pubmed.ncbi.nlm.nih.gov/32792116/", "Sound localization latency, normal and simulated unilateral loss"),
                ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12770804/", "Head movement onset vs SNR, 2025")]
               + LOC_SOURCES + REFLECTION_SOURCES + NOISE_SOURCES,
}


def data() -> dict:
    d = centre_offset()
    return {
        "distances": [{"name": n, "short": s, "off": round(offset_db(r, d), 2)}
                      for (n, r), s in zip(DISTANCES, DIST_SHORT)],
        "scenarios": [{"key": k, "label": SHORT[k], "long": lab, "noise": n, "basis": b}
                      for k, lab, n, b in SCENARIOS],
        "rows": [{"effort": EFFORT_SHORT[e], "talker": tl, "l1": PEARSONS[e][t][0]}
                 for _, e in EFFORTS for tl, t in TALKERS],
        "lombard": {"base": LOMBARD_BASE, "knee": LOMBARD_KNEE, "slope": LOMBARD_SLOPE,
                    "max": LOMBARD_MAX_NOISE},
        "matrix": {"srt": MATRIX_SRT, "slope": MATRIX_SLOPE},
    }


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def basis_html(spec: dict) -> str:
    keys = {c["name"]: c["k"] for p in spec["panels"] for c in p["classes"]}
    out = []
    for title, head, rows, note in spec["basis"]:
        body = "".join(
            "<tr>" + "".join(
                (f'<td><span class="chip k-{keys[c]} wide">{esc(c)}</span></td>' if i == 0 and c in keys
                 else f'<td class="n">{esc(c)}</td>' if i < len(r) - 1 else f"<td>{esc(c)}</td>")
                for i, c in enumerate(r)) + "</tr>" for r in rows)
        out.append(f'<div><h3>{esc(title)}</h3><table class="b"><thead><tr>'
                   + "".join(f"<th>{esc(h)}</th>" for h in head)
                   + f'</tr></thead><tbody>{body}</tbody></table><p class="note">{esc(note)}</p></div>')
    limits = spec["limits"] + [
        "Free-field speech levels, broadband dB(A). Room reverberation lowers intelligibility and "
        "adds speech energy beyond 1–2 m; machine and factory noise spectra and impulses differ "
        "from speech-shaped noise.",
        "Fixed-effort rows ignore that people raise their voice in noise; talkers vary by 4–9 dB (SD).",
        "Noise levels: appliance levels hold near the appliance; 89 dB(A) is an unconfirmed OSHA "
        "median; 35, 85 and 95 dB(A) are chosen values within reported ranges."]
    out.append('<div><h3>Limits</h3><ul class="lim">' + "".join(f"<li>{esc(x)}</li>" for x in limits)
               + '</ul></div><div><h3>Noise scenarios</h3><table class="b"><thead><tr><th>Scenario</th>'
               '<th>dB(A)</th><th>Basis</th></tr></thead><tbody>'
               + "".join(f'<tr><td>{esc(lab)}</td><td class="n">{n}</td><td>{esc(b)}</td></tr>'
                         for _, lab, n, b in SCENARIOS) + "</tbody></table></div>")
    return "\n".join(out)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
/* VOICE work: an acoustics desk's reference sheet, dense and exact
   IDEA the colour-zoned noise chart posted on a plant wall, here per talker and noise scene
   PICTURE two full-width grids of SNR cells, filled by class, quietest scene on the left
   COLOUR ice band #dff1f7, ink #06222e, white panels; status green, amber, orange, red carry the classes
   TYPE Space Grotesk 500 titles + Inter text and figures
   LAYOUT title and distance control on the ice band; the two grids stacked at full width; basis and sources after */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#06222e);--band:light-dark(#dff1f7,#0b3242);--ink:light-dark(#06222e,#e6f3f7);--muted:light-dark(#3f5a66,#a3bcc6);--rule:light-dark(#c6dbe3,#21495a);--panel:light-dark(#ffffff,#0a2c3a);--good:#0aac23;--fair:#fbb315;--poor:#f18a59;--bad:#dc3c3d}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Space Grotesk",Inter,system-ui,sans-serif;font-weight:500;letter-spacing:-.02em;line-height:1.05;margin:0}
h1{font-size:clamp(28px,3.8vw,44px);text-wrap:balance;max-width:30ch}
h2{font-size:24px;margin-bottom:6px}
h3{font-size:18px;margin-bottom:8px}
a{color:inherit}
.band{padding:clamp(24px,3.5vw,48px) max(5vw,16px)}
.top{background:var(--band);display:grid;gap:18px;grid-template-columns:minmax(0,1fr) auto;align-items:end}
.lede{margin:12px 0 0;max-width:72ch;color:var(--muted)}
.ctl{display:grid;gap:6px}
.ctl span{font-size:14px;color:var(--muted)}
.seg{display:flex;flex-wrap:wrap;gap:4px;max-width:500px}
.seg button{font:600 15px/1 Inter,system-ui,sans-serif;min-width:44px;height:44px;padding:0 10px;border:1px solid var(--rule);border-radius:8px;background:var(--panel);color:var(--ink);cursor:pointer;white-space:nowrap}
.seg button:hover{border-color:var(--ink)}
.seg button:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.grids{display:grid;gap:36px;grid-template-columns:minmax(0,1fr)}
.panel h2 small{font:400 15px Inter,system-ui,sans-serif;color:var(--muted);letter-spacing:0;margin-left:6px}
.key{display:flex;flex-wrap:wrap;gap:6px 16px;margin:10px 0 12px;padding:0;list-style:none;font-size:14px}
.key li{display:flex;align-items:center;gap:6px}
.key em{font-style:normal;color:var(--muted)}
.chip{display:inline-grid;place-items:center;width:30px;height:20px;border-radius:4px;font:600 11px Inter,system-ui,sans-serif}
.chip.wide{width:auto;padding:0 6px;white-space:nowrap}
.scroll{overflow-x:auto}
table.g{border-collapse:separate;border-spacing:2px;width:100%;font-variant-numeric:tabular-nums}
.g th{font-size:13px;font-weight:600;text-align:center;padding:4px 2px;vertical-align:bottom;line-height:1.2;hyphens:manual}
.g thead th:not(.rl){width:6.4%}
.g th b{display:block;font-weight:400;color:var(--muted);white-space:nowrap}
.g th.rl,.g td.rl{text-align:left;font-weight:600;font-size:14px;padding:0 6px 0 0;white-space:nowrap}
.g td.tk{font-size:14px;color:var(--muted);padding:0 6px 0 0;text-align:left}
.g tr.gap td{padding-top:6px}
.g td.c{height:30px;min-width:44px;text-align:center;font-weight:600;font-size:14px;border-radius:4px;cursor:default;white-space:nowrap}
.k-good{background:var(--good);color:#fff}.k-fair{background:var(--fair);color:#0b0b0b}.k-poor{background:var(--poor);color:#0b0b0b}.k-bad{background:var(--bad);color:#fff}
.note{font-size:14px;color:var(--muted);margin:10px 0 0}
.basis{display:grid;gap:28px;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));border-top:1px solid var(--rule)}
table.b{border-collapse:collapse;width:100%;font-size:14px}
.b th,.b td{text-align:left;padding:6px 8px 6px 0;border-bottom:1px solid var(--rule);vertical-align:top}
.b th{font-weight:600;color:var(--muted)}
.b td.n{white-space:nowrap}
ul.lim{margin:0;padding-left:20px;font-size:15px}
ul.lim li{margin-bottom:6px}
.src{font-size:14px;columns:2 320px;column-gap:28px;margin:0;padding-left:20px}
.src li{break-inside:avoid;margin-bottom:4px}
#tip{position:fixed;z-index:9;pointer-events:none;max-width:320px;background:var(--ink);color:var(--bg);font-size:13px;line-height:1.45;padding:8px 10px;border-radius:6px;opacity:0;transition:opacity .12s}
#tip.on{opacity:1}
@media(prefers-reduced-motion:reduce){#tip{transition:none}}
@media(max-width:700px){.top{grid-template-columns:minmax(0,1fr)}.g td.c{min-width:40px;font-size:13px}.g th{font-size:12px}}
</style></head><body>
<header class="band top">
  <div><h1>__H1__</h1>
  <p class="lede">__LEDE__</p></div>
  <div class="ctl"><span id="dl">Listener distance from the mouth (m)</span><div class="seg" id="seg" role="group" aria-labelledby="dl"></div></div>
</header>
<main>
<section class="band grids">
  <div class="panel"><h2>__P1__ <small id="d0"></small></h2>
    <ul class="key" id="k0"></ul><div class="scroll"><table class="g" id="t0"></table></div></div>
  <div class="panel"><h2>__P2__ <small id="d1"></small></h2>
    <ul class="key" id="k1"></ul><div class="scroll"><table class="g" id="t1"></table></div></div>
</section>
<p class="band note" style="padding-top:0;margin:0">Columns run from the quietest to the loudest noise. Rows: Pearsons et al. (1977) speech levels, M male, F female, C child. Last row: conversational level that rises with noise (55 dB(A) at 1 m below 48 dB(A) of noise, +0.6 dB per dB above it). * means extrapolated beyond the 70 dB(A) of noise that study covered.</p>
<section class="band basis">
__BASIS__
</section>
<section class="band" style="padding-top:0"><h3>Sources</h3><ul class="src">
__SOURCES__</ul></section>
</main>
<div id="tip" role="tooltip"></div>
<script>
{
const D = __DATA__;
const P = __PANELS__;
const EXTRA = "__EXTRA__";
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const sgn = v => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v);
const cls = (C, v) => C.find(c => v >= c.min);
const sti = v => Math.min(1, Math.max(0, (v + 15) / 30));
const words = v => 100 / (1 + Math.exp(-4 * D.matrix.slope * (v - D.matrix.srt)));
const lomb = n => D.lombard.base + D.lombard.slope * Math.max(0, n - D.lombard.knee);
let di = 4;
const seg = document.getElementById("seg");
seg.innerHTML = D.distances.map((d, i) => `<button type="button" data-i="${i}" aria-pressed="${i === di}" title="${esc(d.name)}">${esc(d.short)}</button>`).join("");
P.forEach((p, j) => { document.getElementById("k" + j).innerHTML = p.classes.map(c => `<li><span class="chip k-${c.k}" aria-hidden="true"></span>${esc(c.name)} <em>${esc(c.snr)}</em></li>`).join(""); });
const head = `<thead><tr><th class="rl">Effort</th><th class="rl"></th>${D.scenarios.map(s => `<th scope="col">${s.label}<b>${s.noise} dB(A)</b></th>`).join("")}</tr></thead>`;
function cell(j, row, s, l1, star) {
  const lv = l1 + D.distances[di].off, v = Math.round(lv - s.noise);
  const c = cls(P[j].classes, v);
  const lines = [`${s.long}, ${s.noise} dB(A)`, `${row}: ${Math.round(lv)} dB(A) at ${D.distances[di].name}${star ? " (extrapolated)" : ""}`, `SNR ${sgn(v)} dB`];
  if (EXTRA === "sti") lines.push(`STI ${sti(v).toFixed(2)} · matrix-test words ≈ ${Math.round(words(v))} %`);
  for (const q of P) { const k = cls(q.classes, v); lines.push(`${q.title}: ${k.name}. ${k.note}`); }
  return `<td class="c k-${c.k}" data-tip="${esc(lines.join("\n"))}" aria-label="${esc(sgn(v) + " dB, " + c.name)}">${sgn(v)}${star ? "*" : ""}</td>`;
}
function body(j) {
  let h = "", last = "";
  for (const r of D.rows) {
    const first = r.effort !== last; last = r.effort;
    h += `<tr class="${first ? "gap" : ""}">${first ? `<td class="rl" rowspan="3">${esc(r.effort)}</td>` : ""}<td class="tk">${esc(r.talker[0])}</td>`
      + D.scenarios.map(s => cell(j, `${r.effort}, ${r.talker.toLowerCase()}`, s, r.l1, false)).join("") + "</tr>";
  }
  h += `<tr class="gap"><td class="rl" colspan="2">Voice adapts</td>` + D.scenarios.map(s => cell(j, "Conversation, voice adapts to noise", s, lomb(s.noise), s.noise > D.lombard.max)).join("") + "</tr>";
  return head + `<tbody>${h}</tbody>`;
}
function draw() {
  P.forEach((p, j) => { document.getElementById("t" + j).innerHTML = body(j); document.getElementById("d" + j).textContent = `at ${D.distances[di].name}`; });
  for (const b of seg.children) b.setAttribute("aria-pressed", String(+b.dataset.i === di));
}
seg.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; di = +b.dataset.i; draw(); });
const tip = document.getElementById("tip");
document.addEventListener("pointerover", e => { const c = e.target.closest("td.c"); if (!c) { tip.classList.remove("on"); return; }
  tip.textContent = ""; for (const line of c.dataset.tip.split("\n")) { const d = document.createElement("div"); d.textContent = line; tip.appendChild(d); }
  tip.classList.add("on"); });
document.addEventListener("pointermove", e => { if (!tip.classList.contains("on")) return;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px"; });
draw();
}
</script>
</body></html>
"""


def render(spec: dict) -> str:
    panels = [{"title": p["title"], "classes": p["classes"]} for p in spec["panels"]]
    sources = "".join(f'  <li><a href="{esc(u)}">{esc(t)}</a></li>\n' for u, t in spec["sources"])
    page = PAGE
    for key, val in [("__TITLE__", esc(spec["title"])), ("__H1__", esc(spec["h1"])),
                     ("__LEDE__", esc(spec["lede"])), ("__P1__", esc(spec["panels"][0]["title"])),
                     ("__P2__", esc(spec["panels"][1]["title"])), ("__BASIS__", basis_html(spec)),
                     ("__SOURCES__", sources), ("__EXTRA__", spec["extra"]),
                     ("__PANELS__", json.dumps(panels, ensure_ascii=False)),
                     ("__DATA__", json.dumps(data(), ensure_ascii=False))]:
        page = page.replace(key, val)
    return page


def main() -> None:
    out = Path("results/speech_levels")
    out.mkdir(parents=True, exist_ok=True)
    for spec in (ACCURACY, TIME):
        (out / spec["file"]).write_text(render(spec))
        print(out / spec["file"])


if __name__ == "__main__":
    main()

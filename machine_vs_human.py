"""Machine hearing versus people with normal hearing, per noise scene and distance.

python machine_vs_human.py   # writes results/speech_levels/machine_vs_human.{html,md}

Each machine is compared with a listener with normal hearing at the same SNR (same position, same
noise), using the human classes of snr_colour_table.py:
  words      - Good >= +3, Fair >= -1, Poor >= -6, Bad below (STI scale).
  direction  - As in quiet >= 0, Degraded >= -10, Poor below.
A machine that recognises words is described by a shift D (dB): it performs like a listener at
SNR - D, so D > 0 means the machine needs more SNR. D comes as a range [lo, hi] from the evidence.
A machine that localizes is described by its own class limits (dB) plus an uncertainty of +-u dB;
it has one class more than people ("finer than people", about 1-2 degrees).
Verdict per cell: better / as good / worse than people, "both fail" when both are in the lowest
class, and "unclear" when the two ends of the range give different verdicts.

Our own simulation (REPORT.md, results/wer/*.csv): Whisper base.en, one channel, additive noise.
Its D is computed here: the word error caused by the noise (WER at the SNR minus WER on clean
speech) is converted into the SNR at which a listener in the Dutch matrix test (SRT -8.4 dB,
10.2 %/dB) makes the same error. Different speech material, unweighted SNR over the whole
utterance: an approximation.
"""
from __future__ import annotations

import collections
import csv
import json
import math
from pathlib import Path

from noise_snr import LOMBARD_BASE, LOMBARD_KNEE, LOMBARD_MAX_NOISE, LOMBARD_SLOPE, SCENARIOS
from snr_colour_table import ACCURACY, DIST_SHORT, MATRIX_SLOPE, MATRIX_SRT, NOISE_SOURCES, PAGE, SHORT, esc
from speech_levels import DISTANCES, PEARSONS, centre_offset, offset_db

CSS = PAGE.split("<style>")[1].split("</style>")[0]
SPEECH_LIKE = {"home_busy", "cafe", "dinner_party", "restaurant", "food_court"}  # other voices in the noise
BABBLE_ALLOWANCE = 4.0  # judged: people in babble may need up to ~4 dB more than in steady noise
WER_DIR = Path("results/wer")
OWN_SNRS = (-5.0, 0.0, 5.0)  # +10 dB left out: the noise adds < 1 point of WER, too small to invert

VOICES = [("Normal ♂", "Normal voice, male", PEARSONS["normal"]["male"][0]),
          ("Normal ♀", "Normal voice, female", PEARSONS["normal"]["female"][0]),
          ("Child", "Normal voice, child", PEARSONS["normal"]["child"][0]),
          ("Raised ♂", "Raised voice, male", PEARSONS["raised"]["male"][0]),
          ("Loud ♂", "Loud voice, male", PEARSONS["loud"]["male"][0]),
          ("Adapts", "Conversation, voice adapts to the noise", None)]


def matrix_snr(err: float) -> float:
    """SNR at which a matrix-test listener misses err % of the words."""
    p = 1 - err / 100
    return MATRIX_SRT + math.log(p / (1 - p)) / (4 * MATRIX_SLOPE)


def own_shifts() -> dict:
    """D range of our Whisper base.en runs, per noise group, from the per-utterance WER files."""
    tot = collections.defaultdict(lambda: [0, 0])
    for name in ("wer_base.en_refs.csv", "wer_base.en_whole.csv"):
        with open(WER_DIR / name) as f:
            for r in csv.DictReader(f):
                g = "speech" if r["noise"] == "babble" else "steady"
                k = (r["condition"], g, float(r["snr"]))
                tot[k][0] += int(r["sub"]) + int(r["dele"]) + int(r["ins"])
                tot[k][1] += int(r["n_ref"])
    wer = {k: 100 * e / n for k, (e, n) in tot.items()}
    out = {}
    for cond in ("noisy", "mod"):
        out[cond] = {}
        for g in ("steady", "speech"):
            ds = [s - matrix_snr(max(wer[(cond, g, s)] - wer[("clean", g, s)], 0.05)) for s in OWN_SNRS]
            out[cond][g] = {"d": [round(x, 1) for x in ds],
                            "wer": [round(wer[(cond, g, s)], 1) for s in OWN_SNRS],
                            "clean": [round(wer[("clean", g, s)], 1) for s in OWN_SNRS]}
    return out


def rng(ds: list, allowance: float = 0.0) -> list:
    return [round(min(ds) - allowance, 1), round(max(ds), 1)]


def systems(own: dict) -> list:
    n, m = own["noisy"], own["mod"]
    return [
        # ---- words ----
        {"panel": 0, "kind": "shift", "name": "Our simulation",
         "sub": "Whisper base.en, one microphone",
         "d": {"steady": rng(n["steady"]["d"]), "speech": rng(n["speech"]["d"], BABBLE_ALLOWANCE)},
         "why": "Own runs (REPORT.md): noise-induced word errors converted to the matrix-test curve."},
        {"panel": 0, "kind": "shift", "name": "Our simulation + enhancer",
         "sub": "modulation-domain Transformer in front",
         "d": {"steady": rng(m["steady"]["d"]), "speech": rng(m["speech"]["d"], BABBLE_ALLOWANCE)},
         "why": "Own runs: the enhancer raised word errors at every SNR."},
        {"panel": 0, "kind": "shift", "name": "Best one-mic ASR, clean recording",
         "sub": "Whisper large class, no room echo",
         "d": {"steady": [-2.0, 2.0], "speech": [0.0, 3.0]},
         "why": "Better than people in speech-shaped noise, on par in pub noise; 1.8 dB behind in "
                "Spanish babble; QuickSIN SNR loss 2.1 dB (normal range 0–3 dB)."},
        {"panel": 0, "kind": "shift", "name": "Best one-mic ASR on a robot",
         "sub": "talker at a distance in a room",
         "d": {"steady": [6.0, 12.0], "speech": [6.0, 12.0]},
         "why": "At least 5.9 dB behind people in reverberant rooms (Whisper, 2025); 12.3 dB in "
                "spatial scenes for a 2018 recogniser."},
        {"panel": 0, "kind": "shift", "name": "Best mic array + ASR on a robot",
         "sub": "4–16 microphones, beamforming (judged)",
         "d": {"steady": [0.0, 9.0], "speech": [0.0, 9.0]},
         "why": "Judged: the room gap (6–12 dB) minus an array gain of about 3–6 dB in diffuse noise; "
                "5.3 dB of the 12.3 dB gap was put down to missing spatial processing."},
        {"panel": 0, "kind": "shift", "name": "Headset mic on the talker + ASR",
         "sub": "microphone 25 mm from the lips", "mic": "mrp",
         "d": {"steady": [-2.0, 2.0], "speech": [0.0, 3.0]},
         "why": "Same recogniser as the clean-recording row, but the microphone hears the speech "
                "about 30 dB louder than at 1 m; the noise stays the same."},
        # ---- direction ----
        {"panel": 1, "kind": "none", "name": "Our simulation",
         "sub": "one channel: cannot localize",
         "why": "The repository has no localization model; one channel carries no direction."},
        {"panel": 1, "kind": "loc", "name": "Robot mic array, classical",
         "sub": "MUSIC or SRP-PHAT, 8–16 microphones",
         "lim": {"steady": [10, 5, -5], "speech": [10, 5, -5]}, "u": {"steady": 3, "speech": 5},
         "why": "0.7–1.8° for one still talker in a room with 0.55 s reverberation (LOCATA, "
                "12-mic robot head); accuracy falls sharply as SNR nears 0 dB."},
        {"panel": 1, "kind": "loc", "name": "Robot mic array, noise-aware",
         "sub": "GSVD-MUSIC or learned, steady noise only",
         "lim": {"steady": [5, -10, -20], "speech": None}, "u": {"steady": 3, "speech": 0},
         "why": "High accuracy down to −10 dB with 8 mics when the noise is known (GSVD-MUSIC); "
                "drone detection at about −15 dB (HARK); 5.3° at 0 dB in simulation (NeuralMUSIC). "
                "No evidence with competing voices."},
    ]


LOST = -12  # split of the lowest human class for this comparison (matrix-test words < 19 %)
WORD_CLASSES = ([c for c in ACCURACY["panels"][0]["classes"] if c["name"] != "Bad"]
                + [{"name": "Bad", "min": LOST}, {"name": "Lost", "min": -1000}])
LOC_CLASSES = ACCURACY["panels"][1]["classes"]

# SNR-dependent targets: what people achieve per SNR band (approximate; see BASIS) and the best
# machine now. Bands start at the limits where a human class changes.
def wpct(v: float) -> float:
    return 100 / (1 + math.exp(-4 * MATRIX_SLOPE * (v - MATRIX_SRT)))


def wr(lo: float, hi: float) -> str:
    return f"{wpct(lo):.0f}–{wpct(hi):.0f} %"


TARGETS = [
    ("≥ +15", f"Good, ≥ {wpct(15):.0f} %", "As in quiet", "≈ 0.15–0.25 s",
     "starts ≈ 0.25–0.3 s, on target ≈ 0.5–0.8 s",
     "Lab ASR as good; arrays finer (≈ 1–2°), a direction every 10–100 ms; a robot head turn adds its own time"),
    ("+3 to +15", f"Good, {wr(3, 15)}", "As in quiet", "≈ 0.2–0.4 s if attending",
     "starts ≈ 0.3–0.4 s, on target ≈ 0.6–1 s",
     "Lab ASR as good; one-mic ASR in a room worse; classical arrays as good or finer"),
    ("0 to +3", f"Fair, {wr(0, 3)}", "As in quiet", "≈ 0.2–0.4 s if attending",
     "starts ≈ 0.3–0.4 s, on target ≈ 0.6–1 s",
     "ASR in a room worse; classical arrays degrading; noise-aware arrays hold"),
    ("−6 to 0", f"Fair to poor, {wr(-6, 0)}", "Degraded: front/back errors", "≈ 0.3–1 s",
     "starts ≈ 0.4–0.6 s, on target ≈ 1–2 s",
     "Only lab ASR keeps up; classical arrays worse; VADs near chance in babble at −5 dB"),
    ("−12 to −6", f"Bad, {wr(-12, -6)}", "Degraded (Poor below −10)", "≈ 0.3–1 s",
     "≈ 1–2 s, with corrections",
     "Lab ASR as good to slightly worse; robot ASR worse; noise-aware arrays better in steady noise"),
    ("−15 to −12", f"Lost, {wr(-15, -12)}", "Poor (18 % correct at −18 dB)", "≈ 0.5–2 s, often missed",
     "searching, several seconds",
     "Nothing recognises words; noise-aware arrays (steady noise) still locate"),
    ("< −15", f"Lost, < {wpct(-15):.0f} %", "Poor", "Likely missed", "Fails",
     "Only noise-aware arrays in steady noise; a headset mic lifts the talker ≈ 30 dB"),
]


def data(own: dict) -> dict:
    d = centre_offset()
    return {
        "distances": [{"name": n, "short": s, "off": round(offset_db(r, d), 2)}
                      for (n, r), s in zip(DISTANCES, DIST_SHORT)],
        "mrp": round(offset_db(DISTANCES[0][1], d), 2),
        "scenarios": [{"key": k, "label": SHORT[k], "long": lab, "noise": n,
                       "group": "speech" if k in SPEECH_LIKE else "steady"} for k, lab, n, _ in SCENARIOS],
        "voices": [{"short": s, "long": lo, "l1": l1} for s, lo, l1 in VOICES],
        "lombard": {"base": LOMBARD_BASE, "knee": LOMBARD_KNEE, "slope": LOMBARD_SLOPE,
                    "max": LOMBARD_MAX_NOISE},
        "word": [{"name": c["name"], "min": c["min"]} for c in WORD_CLASSES],
        "loc": [{"name": c["name"], "min": c["min"]} for c in LOC_CLASSES],
        "systems": systems(own),
        "matrix": {"srt": MATRIX_SRT, "slope": MATRIX_SLOPE},
    }


# ---- verdict logic, mirrored in the page script (kept in Python for the markdown summary) ----
def word_idx(v: float) -> int:  # 4 Good .. 0 Lost
    for i, c in enumerate(WORD_CLASSES):
        if v >= c["min"]:
            return len(WORD_CLASSES) - 1 - i
    return 0


def loc_idx(v: float) -> int:  # 2 as in quiet .. 0 poor
    for i, c in enumerate(LOC_CLASSES):
        if v >= c["min"]:
            return len(LOC_CLASSES) - 1 - i
    return 0


def mloc_idx(v: float, lim: list) -> int:  # 3 finer, 2 as people in quiet, 1 degraded, 0 poor
    for i, t in enumerate(lim):
        if v >= t:
            return 3 - i
    return 0


def judge(h: int, m: int) -> str:
    if m > h:
        return "better"
    if m < h:
        return "worse"
    return "fail" if h == 0 else "same"


def verdict(sysd: dict, v: float, group: str, mic_gain: float) -> str:
    if sysd["kind"] == "shift":
        lo, hi = sysd["d"][group]
        h = word_idx(v)
        vs = {judge(h, word_idx(v + mic_gain - dd)) for dd in (lo, hi)}
    elif sysd["kind"] == "none":
        h = loc_idx(v)
        vs = {judge(h, 0)}
    else:
        lim, u = sysd["lim"][group], sysd["u"][group]
        if lim is None:
            return "none"
        h = loc_idx(v)
        vs = {judge(h, mloc_idx(v + du, lim)) for du in (-u, u)}
    return vs.pop() if len(vs) == 1 else "unclear"


SYMBOL = {"better": "▲", "same": "=", "worse": "▼", "fail": "✕", "unclear": "?", "none": "–"}


def summary_md(dat: dict, own: dict) -> str:
    off1 = dat["distances"][4]["off"]
    lines = ["# Machine hearing versus people with normal hearing", "",
             "Generated by `machine_vs_human.py`; interactive version `machine_vs_human.html`. "
             "Normal male voice (58 dB(A) at 1 m), listener or robot at 1 m. "
             "▲ better than people, = as good, ▼ worse, ✕ both fail, ? unclear (evidence spans two "
             "verdicts), – no evidence.", ""]
    for p, title in ((0, "Understanding words"), (1, "Finding the direction")):
        lines += [f"## {title}", "",
                  "| System | " + " | ".join(f"{s['label'].replace('­', '')} {s['noise']}" for s in dat["scenarios"]) + " |",
                  "|---|" + "---:|" * len(dat["scenarios"])]
        snrs = [round(58 + off1 - s["noise"]) for s in dat["scenarios"]]
        lines.append("| SNR at 1 m (dB) | " + " | ".join(f"{v:+d}" for v in snrs) + " |")
        for sd in dat["systems"]:
            if sd["panel"] != p:
                continue
            gain = dat["mrp"] - off1 if sd.get("mic") == "mrp" else 0.0
            cells = [SYMBOL[verdict(sd, v, s["group"], gain)] for v, s in zip(snrs, dat["scenarios"])]
            lines.append(f"| {sd['name']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Own simulation, shift D (dB) per test SNR " + ", ".join(f"{s:+.0f}" for s in OWN_SNRS), "",
              "| Condition | Noise | WER clean (%) | WER (%) | D (dB) |", "|---|---|---|---|---|"]
    for cond in ("noisy", "mod"):
        for g in ("steady", "speech"):
            o = own[cond][g]
            lines.append(f"| {'no enhancer' if cond == 'noisy' else 'enhancer'} | "
                         f"{'babble' if g == 'speech' else '9 DEMAND noises'} | {o['clean']} | {o['wer']} | {o['d']} |")
    lines += ["", f"For speech-like scenes the lower end of D is reduced by {BABBLE_ALLOWANCE:.0f} dB "
              "(judged), because people also need more SNR in babble than in steady noise.", "",
              "## SNR-dependent targets: what people achieve, and the best machine now", "",
              "| SNR | Words | Direction | Time to notice | Time to face the talker | Best machine now |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {' | '.join(t)} |" for t in TARGETS]
    lines += ["", "Times are approximate and partly judged; see the basis on the HTML page.", ""]
    return "\n".join(lines)


EXTRA_CSS = r"""
:root{--same:light-dark(#d9e4e9,#2b4855);--fail:light-dark(#46555c,#8b9ca4);--failink:light-dark(#fff,#06222e)}
.v-better{background:var(--good);color:#fff}.v-worse{background:var(--bad);color:#fff}
.v-same{background:var(--same);color:var(--ink)}.v-fail{background:var(--fail);color:var(--failink)}
.v-unclear{background:repeating-linear-gradient(135deg,var(--same) 0 5px,transparent 5px 10px);color:var(--ink);box-shadow:inset 0 0 0 1px var(--rule)}
.v-none{background:transparent;color:var(--muted);box-shadow:inset 0 0 0 1px var(--rule)}
.g td.h{height:30px;text-align:center;font-size:13px;font-weight:600;border-radius:4px;box-shadow:inset 0 0 0 1px var(--rule);white-space:nowrap}
.g td.c{font-size:16px}
.g td.rl small{display:block;font-weight:400;font-size:12px;color:var(--muted);white-space:normal;max-width:30ch}
.g tr.ref td{padding-bottom:4px}
.g tr.snr td{font-size:13px;color:var(--muted);text-align:center;font-variant-numeric:tabular-nums}
.g tr.snr td.rl{text-align:left;font-weight:400}
.ctls{display:grid;gap:14px}
.seg.v{max-width:520px}
table.t{border-collapse:collapse;width:100%;font-size:14px}
.t th,.t td{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--rule);vertical-align:top}
.t th{font-weight:600;color:var(--muted)}.t td:first-child{white-space:nowrap;font-weight:600}
"""

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Machine hearing versus people</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>__CSS__</style></head><body>
<header class="band top">
  <div><h1>__H1__</h1>
  <p class="lede">Each cell compares a machine with a listener with normal hearing at the same spot and the same speech-to-noise ratio (SNR). ▲ better, = as good, ▼ worse. Hover over a cell for the SNR, both classes and the evidence. The machine rows are estimates from published comparisons and our own simulation, not measurements in these scenes.</p></div>
  <div class="ctls">
    <div class="ctl"><span id="vl">Talker</span><div class="seg v" id="vseg" role="group" aria-labelledby="vl"></div></div>
    <div class="ctl"><span id="dl">Distance from the mouth (m)</span><div class="seg" id="seg" role="group" aria-labelledby="dl"></div></div>
  </div>
</header>
<main>
<section class="band grids">
  <div class="panel"><h2>Understanding words <small id="d0"></small></h2>
    <ul class="key" id="k0"></ul><div class="scroll"><table class="g" id="t0"></table></div></div>
  <div class="panel"><h2>Finding the talker's direction <small id="d1"></small></h2>
    <ul class="key" id="k1"></ul><div class="scroll"><table class="g" id="t1"></table></div></div>
</section>
<section class="band" style="padding-top:0">
  <h2>Targets depend on SNR: what people achieve per SNR band, and the best machine now</h2>
  <p class="note" style="margin:4px 0 14px">A robot that should hear like a person needs a target per SNR band, not one number. Times are for an alert listener and a talker who starts unexpectedly; values marked ≈ are approximate, partly judged (basis below).</p>
  <div class="scroll"><table class="t"><thead><tr><th>SNR (dB)</th><th>Words (people)</th><th>Direction (people)</th><th>Time to notice</th><th>Time to face the talker</th><th>Best machine now</th></tr></thead><tbody>__TARGETS__</tbody></table></div>
</section>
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
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const sgn = v => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v);
const NAME = {better: "Better than people", same: "As good as people", worse: "Worse than people", fail: "Both fail", unclear: "Unclear: the evidence spans two verdicts", none: "No evidence"};
const SYM = {better: "▲", same: "=", worse: "▼", fail: "✕", unclear: "?", none: "–"};
const MLOC = ["Poor", "Degraded", "As people in quiet", "Finer than people (≈ 1–2°)"];
const idx = (C, v) => { const i = C.findIndex(c => v >= c.min); return C.length - 1 - (i < 0 ? C.length - 1 : i); };
const name = (C, i) => C[C.length - 1 - i].name;
const mloc = (v, lim) => { const i = lim.findIndex(t => v >= t); return i < 0 ? 0 : 3 - i; };
const judge = (h, m) => m > h ? "better" : m < h ? "worse" : h === 0 ? "fail" : "same";
const lomb = n => D.lombard.base + D.lombard.slope * Math.max(0, n - D.lombard.knee);
const words = v => 100 / (1 + Math.exp(-4 * D.matrix.slope * (v - D.matrix.srt)));
let di = 4, vi = 0;
const seg = document.getElementById("seg"), vseg = document.getElementById("vseg");
seg.innerHTML = D.distances.map((d, i) => `<button type="button" data-i="${i}" title="${esc(d.name)}">${esc(d.short)}</button>`).join("");
vseg.innerHTML = D.voices.map((d, i) => `<button type="button" data-i="${i}" title="${esc(d.long)}">${esc(d.short)}</button>`).join("");
const KEY = ["better", "same", "worse", "fail", "unclear", "none"];
for (const j of [0, 1]) document.getElementById("k" + j).innerHTML = KEY.map(k => `<li><span class="chip v-${k}" aria-hidden="true">${SYM[k]}</span>${esc(NAME[k].split(":")[0])}</li>`).join("");
function judgeCell(s, v, sc) {
  const g = sc.group, out = [];
  if (s.kind === "shift") {
    const [lo, hi] = s.d[g], gain = s.mic === "mrp" ? D.mrp - D.distances[di].off : 0;
    const h = idx(D.word, v);
    const ends = [lo, hi].map(dd => { const m = idx(D.word, v + gain - dd); return {m, j: judge(h, m)}; });
    out.push(`People: ${name(D.word, h)} (matrix-test words ≈ ${Math.round(words(v))} %)`);
    if (gain) out.push(`Headset microphone: SNR ${sgn(Math.round(v + gain))} dB at the mic`);
    out.push(`Machine: like people at ${sgn(Math.round(v + gain - hi))} to ${sgn(Math.round(v + gain - lo))} dB → ${[...new Set(ends.map(e => name(D.word, e.m)))].join(" to ")}`);
    out.push(`Shift ${sgn(lo)} to ${sgn(hi)} dB (${g === "speech" ? "voices in the noise" : "steady noise"})`);
    const js = new Set(ends.map(e => e.j));
    return [js.size === 1 ? [...js][0] : "unclear", out];
  }
  const h = idx(D.loc, v);
  out.push(`People: ${name(D.loc, h)}`);
  if (s.kind === "none") { out.push("Machine: no direction"); return [judge(h, 0), out]; }
  const lim = s.lim[g], u = s.u[g];
  if (!lim) { out.push("No evidence with other voices in the noise"); return ["none", out]; }
  const ms = [-u, u].map(du => mloc(v + du, lim));
  out.push(`Machine: ${[...new Set(ms.map(m => MLOC[m]))].join(" to ")} (limits ${lim.map(sgn).join(", ")} dB ± ${u})`);
  const js = new Set(ms.map(m => judge(h, m)));
  return [js.size === 1 ? [...js][0] : "unclear", out];
}
function table(j) {
  const voice = D.voices[vi], dist = D.distances[di];
  const lv = s => (voice.l1 === null ? lomb(s.noise) : voice.l1) + dist.off;
  const snr = D.scenarios.map(s => Math.round(lv(s) - s.noise));
  const star = s => voice.l1 === null && s.noise > D.lombard.max;
  let h = `<thead><tr><th class="rl">System</th>${D.scenarios.map(s => `<th scope="col">${s.label}<b>${s.noise} dB(A)</b></th>`).join("")}</tr></thead><tbody>`;
  h += `<tr class="snr"><td class="rl">SNR at the listener</td>${snr.map((v, i) => `<td>${sgn(v)}${star(D.scenarios[i]) ? "*" : ""}</td>`).join("")}</tr>`;
  const C = j === 0 ? D.word : D.loc;
  h += `<tr class="ref"><td class="rl">People, normal hearing<small>reference</small></td>${snr.map(v => `<td class="h">${esc(name(C, idx(C, v)))}</td>`).join("")}</tr>`;
  for (const s of D.systems.filter(s => s.panel === j)) {
    h += `<tr><td class="rl">${esc(s.name)}<small>${esc(s.sub)}</small></td>` + D.scenarios.map((sc, i) => {
      const [k, lines] = judgeCell(s, snr[i], sc);
      const tip = [`${sc.long}, ${sc.noise} dB(A)`, `${voice.long}: SNR ${sgn(snr[i])} dB at ${dist.name}${star(sc) ? " (voice level extrapolated)" : ""}`, ...lines, NAME[k], s.why].join("\n");
      return `<td class="c v-${k}" data-tip="${esc(tip)}" aria-label="${esc(NAME[k])}">${SYM[k]}</td>`;
    }).join("") + "</tr>";
  }
  return h + "</tbody>";
}
function draw() {
  for (const j of [0, 1]) { document.getElementById("t" + j).innerHTML = table(j); document.getElementById("d" + j).textContent = `${D.voices[vi].long.toLowerCase()}, at ${D.distances[di].name}`; }
  for (const b of seg.children) b.setAttribute("aria-pressed", String(+b.dataset.i === di));
  for (const b of vseg.children) b.setAttribute("aria-pressed", String(+b.dataset.i === vi));
}
seg.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; di = +b.dataset.i; draw(); });
vseg.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; vi = +b.dataset.i; draw(); });
const tip = document.getElementById("tip");
document.addEventListener("pointerover", e => { const c = e.target.closest("td.c"); if (!c) { tip.classList.remove("on"); return; }
  tip.textContent = ""; for (const line of c.dataset.tip.split("\n")) { const d = document.createElement("div"); d.textContent = line; tip.appendChild(d); }
  tip.classList.add("on"); });
document.addEventListener("pointermove", e => { if (!tip.classList.contains("on")) return;
  const w = tip.offsetWidth, hh = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + hh > innerHeight - 8) y = e.clientY - hh - 14;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px"; });
draw();
}
</script>
</body></html>
"""

H1 = ("At 1 m, robots match or beat people only in quiet homes; with voices around they fall "
      "behind, in factories both fail, and only a microphone at the mouth wins")

SOURCES = [
    ("https://doi.org/10.1121/10.0032473", "Patman & Chodroff 2024, humans vs Whisper/wav2vec 2.0 in noise"),
    ("https://pubs.aip.org/asa/jel/article/4/9/095202/3311832/Comparing-human-and-machine-speech-recognition-in",
     "Slaney & Fitzgerald 2024, QuickSIN for ASR (as summarised)"),
    ("https://sciencedirect.com/science/article/abs/pii/S0885230825000816",
     "ASR vs listeners in Spanish babble and reverberation, 2025 (abstract only)"),
    ("https://www.isca-archive.org/interspeech_2025/hoffner25_interspeech.html",
     "Hoffner et al. 2025, hearing deficits of Whisper (abstract only)"),
    ("https://www.sciencedirect.com/science/article/abs/pii/S0885230817301705",
     "Spille, Kollmeier & Meyer 2018, human vs ASR in complex scenes (abstract only)"),
    ("https://grason-stadler.com/education/guides/quicksin", "QuickSIN SNR-loss categories"),
    ("https://arxiv.org/abs/2212.04356", "Radford et al. 2022, Whisper (noise robustness)"),
    ("https://arxiv.org/abs/2507.18161", "Review of CHiME-7/8 distant ASR: CHiME-6 tcpWER above 30 %"),
    ("https://arxiv.org/abs/2201.06685", "Iwamoto et al. 2022, enhancement artifacts hurt ASR"),
    ("https://arxiv.org/abs/1909.01008", "Evers et al., LOCATA challenge"),
    ("https://arxiv.org/abs/2504.03373", "GPU GSVD-MUSIC for robot audition, 2025"),
    ("https://arxiv.org/abs/2606.18664", "NeuralMUSIC, robot sound localization, 2026"),
    ("https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.202000050", "Nakadai 2020, robot audition review"),
    ("https://arxiv.org/abs/2306.09126", "STARSS23 (DCASE SELD), 100 ms annotation resolution"),
    ("https://arxiv.org/abs/2610.14607", "Kumar et al. 2026, VADs in noise (TEN VAD at chance in −5 dB babble)"),
    ("https://doi.org/10.1121/1.399186", "Makous & Middlebrooks 1990, human localization (as cited)"),
    ("https://pmc.ncbi.nlm.nih.gov/articles/PMC5306307", "Simple reaction time for broadband sounds vs pure tones"),
    ("https://pubmed.ncbi.nlm.nih.gov/32792116/", "Sound localization latency, normal and simulated unilateral loss"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12770804/", "Head movement onset vs SNR, unilateral hearing loss 2025"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12101201/", "Ausili et al. 2025, localization and response time in noise"),
] + NOISE_SOURCES


def basis(dat: dict, own: dict) -> str:
    def tbl(title, head, rows, note):
        return (f'<div><h3>{esc(title)}</h3><table class="b"><thead><tr>'
                + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
                + f'</tbody></table><p class="note">{esc(note)}</p></div>')

    def drange(sd, g):
        lo, hi = sd["d"][g]
        return f"{lo:+.1f} to {hi:+.1f}"

    words = [[s["name"], drange(s, "steady"), drange(s, "speech"), s["why"]]
             for s in dat["systems"] if s["kind"] == "shift"]
    locs = [[s["name"],
             "none" if s["kind"] == "none" else f"{', '.join(f'{t:+d}' for t in s['lim']['steady'])} (±{s['u']['steady']})",
             "none" if s["kind"] == "none" else ("no evidence" if s["lim"]["speech"] is None
                                                 else f"{', '.join(f'{t:+d}' for t in s['lim']['speech'])} (±{s['u']['speech']})"),
             s["why"]] for s in dat["systems"] if s["panel"] == 1]
    o, m = own["noisy"], own["mod"]
    own_rows = [[f"{'Whisper base.en' if c == 'noisy' else '+ enhancer'}", lab,
                 " / ".join(f"{x}" for x in own[c][g]["wer"]), " / ".join(f"{x}" for x in own[c][g]["clean"]),
                 " / ".join(f"{x:+.1f}" for x in own[c][g]["d"])]
                for c in ("noisy", "mod") for g, lab in (("steady", "9 DEMAND noises"), ("speech", "8-talker babble"))]
    out = [
        tbl("Words: how far each machine sits from people",
            ["System", "Shift, steady noise (dB)", "Shift, voices in noise (dB)", "Evidence"], words,
            "Shift = extra SNR the machine needs to match people; negative = needs less. The lower ends "
            "−2 dB (clean recording) and the whole array row are judged: no study gave a size. Speech-like "
            "scenes: TV room, café, dinner party, restaurant, food court."),
        tbl("Our simulation: word errors converted into a shift",
            ["System", "Noise", "WER at −5 / 0 / +5 dB (%)", "WER on clean speech (%)", "Shift (dB)"], own_rows,
            "Shift = test SNR − SNR at which a matrix-test listener misses as many words as the noise added "
            "(WER minus clean WER), so the recogniser's own errors on clean speech (≈ 4–5 %) are ignored. Different sentences, SNR unweighted over the whole utterance; for babble "
            f"the lower end is lowered by {BABBLE_ALLOWANCE:.0f} dB (judged), because people also need more "
            "SNR in babble. Whisper base.en with babble at −5 dB recognised almost nothing (WER ≈ 98 %)."),
        tbl("Direction: class limits used for the arrays",
            ["System", "Limits, steady noise (dB)", "Limits, voices in noise (dB)", "Evidence"], locs,
            "Limits = lowest SNR for: finer than people (≈ 1–2°), as people in quiet, degraded; below the "
            "last, poor. All limits are judged from the cited results, which use different arrays, rooms "
            "and noises; ± = uncertainty used for the unclear verdict. People: about 1.5° straight ahead "
            "(Makous & Middlebrooks, as cited), within a few degrees elsewhere."),
        tbl("Times: where the approximate values come from",
            ["Quantity", "Value", "Basis"],
            [["Reaction to a clearly audible sound", "≈ 0.15–0.25 s", "Simple reaction time ≈ 0.15–0.2 s; louder by 10 dB is only ≈ 7–9 ms faster at moderate levels (0.67–0.9 ms per dB, PMC5306307)."],
             ["Gaze/head starts towards a sound in quiet", "≈ 0.25–0.3 s", "280 ± 40 ms in normal-hearing adults; 370–540 ms with one ear plugged (PubMed 32792116)."],
             ["Head reaches the talker", "≈ +0.2–0.5 s", "Depends on angle; one report: 60° in about 0.55 s (secondary). Judged."],
             ["Slower in noise", "+0.1–0.3 s and more", "Onset delays shrink as SNR improves (PMC12770804); slower responses in noise (Ausili et al. 2025). Size judged."],
             ["Near the masked threshold", "≈ 0.3–2 s", "Judged: detection needs 0.1–0.25 s of integration and waiting for a louder syllable; front/back errors need a second head turn."],
             ["Machine detection (VAD)", "a decision per 10–32 ms frame", "Silero uses 32 ms frames; smoothing adds ≈ 0.1–0.3 s (judged). TEN VAD at chance in −5 dB babble (AUC 0.51)."],
             ["Machine direction", "an estimate per 10–100 ms", "DCASE/STARSS23 labels at 100 ms; robot head turns add mechanical time (not covered)."]],
            "No study found gives times to notice or to face a talker at stated SNRs; the bands combine "
            "the anchors above with the SNR classes. Treat the ranges as order-of-magnitude targets."),
    ]
    lim = [
        "Physics first: SNR falls 6 dB per doubling of distance. A normal voice at 1 m is 26–37 dB below "
        "factory noise (85–95 dB(A)); no algorithm or listener recovers words there from a distant "
        "microphone. A microphone at the mouth gains ≈ 30 dB over 1 m: headsets, not algorithms, solve factories.",
        "Arrays cannot buy much: in diffuse noise the gain of a well-spaced array is at most about "
        "10·log10(number of microphones) dB at high frequencies, much less below ≈ 1 kHz on a head-sized "
        "robot; superdirective designs amplify microphone self-noise (approximate, from array theory).",
        "Rooms: the best single-microphone recogniser loses ≥ 5.9 dB to people in reverberant rooms; "
        "in distant multi-talker conversation (CHiME-6) even ensembles of the best 2024 systems get more "
        "than 30 % of words wrong (NOTSOFAR-1 meetings: best ≈ 11 %).",
        "Enhancement in front of a strong recogniser does not help: our enhancer raised WER by 2–4 points, "
        "and published analyses blame processing artifacts, not residual noise.",
        "Direction: arrays beat people in quiet (≈ 1° vs a few degrees) and in steady, known noise, but no "
        "published method finds a chosen talker among other voices at negative SNR; our own pipeline has "
        "one channel and no direction at all.",
        "Times: machines can decide every 10–100 ms, faster than people (≈ 0.25–0.3 s to start orienting), "
        "but only where they are reliable; near 0 dB and in babble, voice detectors fall to chance.",
        "Evidence limits: machine results come from other tests (sentence tests, simulated rooms, one "
        "recogniser size or language); I mapped them onto these scenes with judged shifts. Results after "
        "mid-2026 are not included.",
    ]
    out.append('<div><h3>Absolute limits now</h3><ul class="lim">'
               + "".join(f"<li>{esc(x)}</li>" for x in lim) + "</ul></div>")
    return "\n".join(out)


def main() -> None:
    own = own_shifts()
    dat = data(own)
    out = Path("results/speech_levels")
    out.mkdir(parents=True, exist_ok=True)
    targets = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in t) + "</tr>" for t in TARGETS)
    sources = "".join(f'  <li><a href="{esc(u)}">{esc(t)}</a></li>\n' for u, t in SOURCES)
    page = HTML
    for key, val in [("__CSS__", CSS + EXTRA_CSS), ("__H1__", esc(H1)), ("__TARGETS__", targets),
                     ("__BASIS__", basis(dat, own)), ("__SOURCES__", sources),
                     ("__DATA__", json.dumps(dat, ensure_ascii=False))]:
        page = page.replace(key, val)
    (out / "machine_vs_human.html").write_text(page)
    md = summary_md(dat, own)
    (out / "machine_vs_human.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

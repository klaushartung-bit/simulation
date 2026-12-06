"""Colour-coded SNR table: expected speech intelligibility and localization accuracy.

python snr_colour_table.py   # writes results/speech_levels/snr_colour_table.html

Same data as noise_snr.py. Classes (normal hearing, steady noise, no reverberation):
  intelligibility - STI scale of IEC 60268-16 with STI = (SNR + 15) / 30 for noise of speech
                    spectrum: good >= 0.60 (SNR >= +3), fair 0.45-0.60, poor 0.30-0.45, bad < 0.30
                    (SNR < -6). Word score from the Dutch matrix test: SRT -8.4 dB, 10.2 %/dB.
  localization    - as in quiet at SNR >= 0 dB (Lorenzi et al. 1997/1999); degraded from 0 to
                    -10 dB; poor below -10 dB (Abouchacra et al. 1998: 18 % correct at -18 dB).
                    The -10 dB boundary is a judgement between those studies.
SNR values are rounded to whole dB before they are classified.
"""
from __future__ import annotations

import json
from pathlib import Path

from noise_snr import LOMBARD_BASE, LOMBARD_KNEE, LOMBARD_MAX_NOISE, LOMBARD_SLOPE, SCENARIOS
from speech_levels import DISTANCES, EFFORTS, PEARSONS, TALKERS, centre_offset, offset_db

SHORT = {"home_quiet": "Quiet home", "home_typical": "Home, 24\u00a0h", "home_busy": "Room with TV",
         "factory_85": "Factory", "factory_89": "Factory, US median", "factory_95": "Loud factory"}
EFFORT_SHORT = {"casual": "Soft", "normal": "Normal", "raised": "Raised", "loud": "Loud",
                "shout": "Shout"}
DIST_SHORT = ["MRP", "0.1", "0.2", "0.5", "1", "2", "5", "10"]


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
        "matrix": {"srt": -8.4, "slope": 0.102},
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Speech SNR colour table</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
/* VOICE work: an acoustics desk's reference sheet, dense and exact
   IDEA the colour-zoned noise chart posted on a plant wall, here per talker and room
   PICTURE two matching grids of SNR cells, filled by intelligibility and by localization class
   COLOUR ice band #dff1f7, ink #06222e, white panels; status green, amber, orange, red carry the classes
   TYPE Space Grotesk 500 titles + Inter text and figures
   LAYOUT title and distance control on the ice band; grids side by side above 1100px, stacked below; basis and sources after */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#06222e);--band:light-dark(#dff1f7,#0b3242);--ink:light-dark(#06222e,#e6f3f7);--muted:light-dark(#3f5a66,#a3bcc6);--rule:light-dark(#c6dbe3,#21495a);--panel:light-dark(#ffffff,#0a2c3a);--good:#0aac23;--fair:#fbb315;--poor:#f18a59;--bad:#dc3c3d}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Space Grotesk",Inter,system-ui,sans-serif;font-weight:500;letter-spacing:-.02em;line-height:1.05;margin:0}
h1{font-size:clamp(30px,4.2vw,46px);text-wrap:balance;max-width:24ch}
h2{font-size:24px;margin-bottom:6px}
h3{font-size:18px;margin-bottom:8px}
a{color:inherit}
.band{padding:clamp(24px,3.5vw,48px) max(5vw,16px)}
.top{background:var(--band);display:grid;gap:18px;grid-template-columns:minmax(0,1fr) auto;align-items:end}
.lede{margin:12px 0 0;max-width:68ch;color:var(--muted)}
.ctl{display:grid;gap:6px}
.ctl span{font-size:14px;color:var(--muted)}
.seg{display:flex;flex-wrap:wrap;gap:4px}
.seg button{font:600 15px/1 Inter,system-ui,sans-serif;min-width:44px;height:44px;padding:0 10px;border:1px solid var(--rule);border-radius:8px;background:var(--panel);color:var(--ink);cursor:pointer;white-space:nowrap}
.seg button:hover{border-color:var(--ink)}
.seg button:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.grids{display:grid;gap:28px;grid-template-columns:minmax(0,1fr)}
@media(min-width:1100px){.grids{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}}
.panel h2 small{font:400 15px Inter,system-ui,sans-serif;color:var(--muted);letter-spacing:0;margin-left:6px}
.key{display:flex;flex-wrap:wrap;gap:6px 14px;margin:10px 0 12px;padding:0;list-style:none;font-size:14px}
.key li{display:flex;align-items:center;gap:6px}
.chip{display:inline-grid;place-items:center;width:30px;height:20px;border-radius:4px;font:600 11px Inter,system-ui,sans-serif}
.scroll{overflow-x:auto}
table.g{border-collapse:separate;border-spacing:2px;width:100%;font-variant-numeric:tabular-nums}
.g th{font-size:13px;font-weight:600;text-align:center;padding:4px 2px;vertical-align:bottom;line-height:1.2}
.g th b{display:block;font-weight:400;color:var(--muted);white-space:nowrap}
.g th.rl,.g td.rl{text-align:left;font-weight:600;font-size:14px;padding:0 6px 0 0;white-space:nowrap}
.g td.tk{font-size:14px;color:var(--muted);padding:0 6px 0 0;text-align:left}
.g tr.gap td{padding-top:6px}
.g td.c{height:32px;min-width:46px;text-align:center;font-weight:600;font-size:14px;border-radius:4px;cursor:default;white-space:nowrap}
.k-good{background:var(--good);color:#fff}.k-fair{background:var(--fair);color:#0b0b0b}.k-poor{background:var(--poor);color:#0b0b0b}.k-bad{background:var(--bad);color:#fff}
.note{font-size:14px;color:var(--muted);margin:10px 0 0}
.basis{display:grid;gap:28px;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));border-top:1px solid var(--rule)}
table.b{border-collapse:collapse;width:100%;font-size:14px}
.b th,.b td{text-align:left;padding:6px 8px 6px 0;border-bottom:1px solid var(--rule);vertical-align:top}
.b th{font-weight:600;color:var(--muted)}
.b td.n{white-space:nowrap}
ul.lim{margin:0;padding-left:20px;font-size:15px}
ul.lim li{margin-bottom:6px}
.src{font-size:14px;columns:2 320px;column-gap:28px;margin:0;padding-left:20px}
.src li{break-inside:avoid;margin-bottom:4px}
#tip{position:fixed;z-index:9;pointer-events:none;max-width:300px;background:var(--ink);color:var(--bg);font-size:13px;line-height:1.45;padding:8px 10px;border-radius:6px;opacity:0;transition:opacity .12s}
#tip.on{opacity:1}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
@media(prefers-reduced-motion:reduce){#tip{transition:none}}
@media(max-width:700px){.top{grid-template-columns:minmax(0,1fr)}.g td.c{min-width:40px;font-size:13px}.g th{font-size:12px}}
</style></head><body>
<header class="band top">
  <div><h1>At 1 m, speech is clear in quiet homes and lost on factory floors</h1>
  <p class="lede">Speech-to-noise ratio (SNR, dB) for each talker and vocal effort in six noise levels. Colours give the expected speech intelligibility and localization accuracy for listeners with normal hearing. Hover over a cell for details.</p></div>
  <div class="ctl"><span id="dl">Listener distance from the mouth (m)</span><div class="seg" id="seg" role="group" aria-labelledby="dl"></div></div>
</header>
<main>
<section class="band grids">
  <div class="panel"><h2>Speech intelligibility <small id="d1"></small></h2>
    <ul class="key" id="k1"></ul><div class="scroll"><table class="g" id="t1"></table></div></div>
  <div class="panel"><h2>Localization accuracy <small id="d2"></small></h2>
    <ul class="key" id="k2"></ul><div class="scroll"><table class="g" id="t2"></table></div></div>
</section>
<p class="band note" style="padding-top:0;margin:0">Rows: Pearsons et al. (1977) speech levels, M male, F female, C child. Last row: conversational level that rises with noise (55 dB(A) at 1 m below 48 dB(A) of noise, +0.6 dB per dB above it). * means extrapolated beyond the 70 dB(A) of noise that study covered.</p>
<section class="band basis">
  <div><h3>Intelligibility classes come from the STI scale</h3>
  <table class="b"><thead><tr><th>Class</th><th>SNR</th><th>STI</th><th>Meaning</th></tr></thead><tbody id="b1"></tbody></table>
  <p class="note">STI = (SNR + 15) / 30 for steady noise with a speech-like spectrum and no reverberation; class limits from IEC 60268-16. Word scores: Dutch matrix test (SRT −8.4 dB, 10.2 %/dB), a closed set of trained words, so everyday sentences need a few dB more (HINT SRT about −2.7 dB).</p></div>
  <div><h3>Localization holds to 0 dB, then fails front-to-back first</h3>
  <table class="b"><thead><tr><th>Class</th><th>SNR</th><th>Evidence</th></tr></thead><tbody id="b2"></tbody></table>
  <p class="note">The −10 dB limit is a judgement between the studies; their test sounds (click trains, a spoken phrase) and noise layouts differ.</p></div>
  <div><h3>Limits</h3><ul class="lim">
    <li>Normal hearing. Hearing loss raises the SRT by several dB, removes the 4–8 dB benefit of fluctuating noise and degrades localization at higher SNRs.</li>
    <li>Free-field speech levels, broadband dB(A). Room reverberation lowers intelligibility and adds speech energy beyond 1–2 m; factory noise spectra and impulses differ from speech-shaped noise.</li>
    <li>Fixed-effort rows ignore that people raise their voice in noise; talkers vary by 4–9 dB (SD).</li>
    <li>Noise levels: 35 and 46 dB(A) homes, 59 dB(A) room with TV, 85/89/95 dB(A) factory floors. 89 dB(A) is an unconfirmed OSHA median; 85 and 95 are chosen values.</li></ul></div>
  <div><h3>Noise scenarios</h3><table class="b"><thead><tr><th>Scenario</th><th>dB(A)</th><th>Basis</th></tr></thead><tbody id="b3"></tbody></table></div>
</section>
<section class="band" style="padding-top:0"><h3>Sources</h3><ul class="src">
  <li><a href="https://nepis.epa.gov/Exe/ZyPDF.cgi/P100CWGS.PDF?Dockey=P100CWGS.PDF">Pearsons, Bennett &amp; Fidell 1977, EPA-600/1-77-025</a></li>
  <li><a href="https://webstore.iec.ch/en/publication/26771">IEC 60268-16, speech transmission index</a></li>
  <li><a href="https://lirias.kuleuven.be/retrieve/486736">Dutch matrix test, SRT and slope</a></li>
  <li><a href="https://auditory.org/asamtgs/asa92nwo/3pPP/3pPP3.html">HINT norms, ASA 1992 abstract</a></li>
  <li><a href="https://auditory.org/asamtgs/asa97pen/3aPP/3aPP3.html">Lorenzi et al., localization in noise, ASA 1997</a></li>
  <li><a href="https://scilit.com/publications/d7d4245f50cb26593598c9780aaf52d2">Good &amp; Gilkey 1996, JASA 99:1108</a></li>
  <li><a href="https://www.montclair.edu/profilepages/media/918/user/Abouchacra_et_al_1998_JAAA.pdf">Abouchacra et al. 1998, speech localization in noise</a></li>
  <li><a href="https://portal.fis.tum.de/en/publications/sound-localization-in-noise-by-normal-hearing-listeners-and-cochl/">Kerber &amp; Seeber 2012, Ear &amp; Hearing</a></li>
  <li><a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2921434">Festen &amp; Plomp 1990, as cited (masking release)</a></li>
  <li><a href="https://jcaa.caa-aca.ca/index.php/jcaa/article/view/568">Bradley 1986, Canadian homes</a></li>
  <li><a href="https://zenodo.org/records/3386569">ARTE database, Weisser et al. 2019</a></li>
  <li><a href="https://www.osha.gov/otm/section-3-health-hazards/chapter-5">OSHA Technical Manual, noise</a></li>
  <li><a href="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4080118/">Malaysian manufacturing noise survey</a></li></ul></section>
</main>
<div id="tip" role="tooltip"></div>
<script>
{
const D = __DATA__;
const IC = [
  {k:"good", name:"Good", min:3, snr:"≥ +3 dB", sti:"≥ 0.60", note:"Sentences understood with little effort"},
  {k:"fair", name:"Fair", min:-1, snr:"−1.5 to +3 dB", sti:"0.45–0.60", note:"Most words; effort needed"},
  {k:"poor", name:"Poor", min:-6, snr:"−6 to −1.5 dB", sti:"0.30–0.45", note:"Many sentences missed"},
  {k:"bad", name:"Bad", min:-Infinity, snr:"< −6 dB", sti:"< 0.30", note:"Little understood"}];
const LC = [
  {k:"good", name:"As in quiet", min:0, snr:"≥ 0 dB", ev:"Unaffected above 0 dB (Lorenzi et al.)"},
  {k:"fair", name:"Degraded", min:-10, snr:"−10 to 0 dB", ev:"Front/back errors first (Good & Gilkey); pulled toward the midline, more scatter (Kerber & Seeber)"},
  {k:"poor", name:"Poor", min:-Infinity, snr:"< −10 dB", ev:"18 % correct at −18 dB vs 95 % in quiet (Abouchacra et al.)"}];
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const sgn = v => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v);
const cls = (C, v) => C.find(c => v >= c.min);
const sti = v => Math.min(1, Math.max(0, (v + 15) / 30));
const words = v => 100 / (1 + Math.exp(-4 * D.matrix.slope * (v - D.matrix.srt)));
const lomb = n => D.lombard.base + D.lombard.slope * Math.max(0, n - D.lombard.knee);
let di = 4;
const seg = document.getElementById("seg");
seg.innerHTML = D.distances.map((d, i) => `<button type="button" data-i="${i}" aria-pressed="${i === di}" title="${esc(d.name)}">${esc(d.short)}</button>`).join("");
const chip = c => `<span class="chip k-${c.k}" aria-hidden="true"></span>`;
document.getElementById("k1").innerHTML = IC.map(c => `<li>${chip(c)}${esc(c.name)} <span style="color:var(--muted)">${esc(c.snr)}</span></li>`).join("");
document.getElementById("k2").innerHTML = LC.map(c => `<li>${chip(c)}${esc(c.name)} <span style="color:var(--muted)">${esc(c.snr)}</span></li>`).join("");
document.getElementById("b1").innerHTML = IC.map(c => `<tr><td><span class="chip k-${c.k}" style="width:auto;padding:0 6px">${esc(c.name)}</span></td><td class="n">${esc(c.snr)}</td><td class="n">${esc(c.sti)}</td><td>${esc(c.note)}; matrix-test words ${c.min === -Infinity ? "below 73 %" : Math.round(words(c.min)) + " % or more"}</td></tr>`).join("");
document.getElementById("b2").innerHTML = LC.map(c => `<tr><td><span class="chip k-${c.k}" style="width:auto;padding:0 6px;white-space:nowrap">${esc(c.name)}</span></td><td class="n">${esc(c.snr)}</td><td>${esc(c.ev)}</td></tr>`).join("");
document.getElementById("b3").innerHTML = D.scenarios.map(s => `<tr><td>${esc(s.long)}</td><td class="n">${s.noise}</td><td>${esc(s.basis)}</td></tr>`).join("");
const head = `<thead><tr><th class="rl">Effort</th><th class="rl"></th>${D.scenarios.map(s => `<th scope="col">${esc(s.label)}<b>${s.noise} dB(A)</b></th>`).join("")}</tr></thead>`;
function cell(kind, row, s, l1, star) {
  const v = Math.round(l1 + D.distances[di].off - s.noise);
  const i = cls(IC, v), l = cls(LC, v), c = kind === "i" ? i : l;
  const tip = [`${s.long}, ${s.noise} dB(A)`, `${row}: ${Math.round(l1 + D.distances[di].off)} dB(A) at ${D.distances[di].name}${star ? " (extrapolated)" : ""}`,
    `SNR ${sgn(v)} dB · STI ${sti(v).toFixed(2)}`, `Intelligibility: ${i.name} · matrix-test words ≈ ${Math.round(words(v))} %`, `Localization: ${l.name}`].join("\n");
  return `<td class="c k-${c.k}" data-tip="${esc(tip)}" aria-label="${esc(sgn(v) + " dB, " + c.name)}">${sgn(v)}${star ? "*" : ""}</td>`;
}
function body(kind) {
  let h = "", last = "";
  for (const r of D.rows) {
    const first = r.effort !== last; last = r.effort;
    h += `<tr class="${first ? "gap" : ""}">${first ? `<td class="rl" rowspan="3">${esc(r.effort)}</td>` : ""}<td class="tk">${esc(r.talker[0])}</td>`
      + D.scenarios.map(s => cell(kind, `${r.effort}, ${r.talker.toLowerCase()}`, s, r.l1, false)).join("") + "</tr>";
  }
  h += `<tr class="gap"><td class="rl" colspan="2">Voice adapts</td>` + D.scenarios.map(s => cell(kind, "Conversation, voice adapts to noise", s, lomb(s.noise), s.noise > D.lombard.max)).join("") + "</tr>";
  return head + `<tbody>${h}</tbody>`;
}
function draw() {
  document.getElementById("t1").innerHTML = body("i");
  document.getElementById("t2").innerHTML = body("l");
  const t = `at ${D.distances[di].name}`;
  document.getElementById("d1").textContent = t; document.getElementById("d2").textContent = t;
  for (const b of seg.children) b.setAttribute("aria-pressed", String(+b.dataset.i === di));
}
seg.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; di = +b.dataset.i; draw(); });
const tip = document.getElementById("tip");
document.addEventListener("pointerover", e => { const c = e.target.closest("td.c"); if (!c) { tip.classList.remove("on"); return; }
  tip.textContent = ""; for (const line of c.dataset.tip.split("\n")) { const p = document.createElement("div"); p.textContent = line; tip.appendChild(p); }
  tip.classList.add("on"); });
document.addEventListener("pointermove", e => { if (!tip.classList.contains("on")) return;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  tip.style.left = Math.max(8, x) + "px"; tip.style.top = Math.max(8, y) + "px"; });
document.addEventListener("pointerleave", () => tip.classList.remove("on"));
draw();
}
</script>
</body></html>
"""


def main() -> None:
    out = Path("results/speech_levels")
    out.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("__DATA__", json.dumps(data(), ensure_ascii=False))
    (out / "snr_colour_table.html").write_text(page)
    print(out / "snr_colour_table.html")


if __name__ == "__main__":
    main()

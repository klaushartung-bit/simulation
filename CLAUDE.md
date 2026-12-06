# CLAUDE.md

Guidance for Claude sessions working in this repository. Everything below was read from the code,
scripts and git history on 2026-12-06; where something is inferred rather than stated in the repo,
it says so.

## What this repository is

Two independent research strands, both written in earlier Claude sessions for Klaus:

1. **Speech enhancement in the modulation domain** (on the default branch). A Transformer predicts a
   mask on STFT frames (TF) or on a modulation-domain transform of the STFT magnitude (Mod); variants
   with ERB frequency bands, log amplitude and octave-spaced modulation bands; evaluation by SI-SDR,
   PESQ-WB, ESTOI and Whisper WER on 10 realistic noise types. Results and conclusions are in
   `REPORT.md`, pipeline and reproduction steps in `README.md`.
2. **Speech levels, SNR versus distance, and machine versus human hearing** (only on branch
   `claude/speech-levels-distance-table-frjw15`, not merged). Pure-Python tables built from
   published values (Pearsons et al. 1977, ITU-T P.51/P.64, ARTE scenes, etc.); the sources are
   cited in each script's docstring and in the `SCENARIOS`-style data lists.

## Branches

- There is **no `main` branch**. The GitHub default branch is `claude/fervent-dijkstra-5weqxx`; it
  holds strand 1. Open pull requests against it unless Klaus says otherwise.
- `claude/speech-levels-distance-table-frjw15` = default branch + 6 commits adding
  `speech_levels.py`, `noise_snr.py`, `snr_colour_table.py`, `machine_vs_human.py` and
  `results/speech_levels/`. `README.md` does not yet mention these scripts.
- Do not push to the default branch without asking; work on a `claude/...` branch and open a PR.

## Layout (default branch)

| Path | Content |
|---|---|
| `modenh/transforms.py` | `ModulationTransform`: STFT (32 ms Hann, 8 ms hop) → power-law magnitude (^0.3) → modulation STFT (256 ms, 64 ms hop), and the exact inverse |
| `modenh/data.py` | speaker split (18/2/4), `NoiseBank` (babble + 9 DEMAND environments), SNR mixing; data root is `data/` next to the package |
| `modenh/models.py` | Transformer mask estimators for both domains (`build_model`, `n_params`) |
| `modenh/reps.py` | `Rep(freq, amp, mod)` representations, named `freq-amp-mod`, e.g. `erb-log-lin`; `lin-pow-none` = TF, `lin-pow-lin` = Mod |
| `modenh/common.py` | `setup_split`, `si_sdr`, `si_sdr_torch`, `VAL_SNRS`, `TEST_SNRS` |
| `train.py` | trains one model: exactly one of `--domain {tf,mod}` or `--rep freq-amp-mod`; writes `best.pt` and `log.json` into `--out` (by convention `runs/<name>`) |
| `evaluate.py`, `oracles.py`, `oracle_bounded.py` | test-grid metrics and oracle ceilings |
| `wer_eval.py` | Whisper (default base.en) WER on full-length utterances; `--whole`, `--oracles`, `--summarize` |
| `stats.py` | paired comparisons, utterance-level bootstrap CIs → `results/stats.md` |
| `make_figures.py` | figures; first argument is the figure kind (`modspec`, `results`, `training`, `example`, `reps`, `wer`) |
| `run_*.sh` | the experiment stages in order (`run_all`, `run_wer`, `run_reps`, `run_wer_reps`, `run_tf_seeds`) |
| `tests/test_reps.py` | plain script, not pytest: identity reconstruction, oracle sanity, gradient flow |
| `results/` | committed outputs: CSVs, Markdown tables, figures, example audio |
| `runs/*/log.json` | committed training logs (checkpoints are not committed) |

## Workflows

Setup (from `README.md`; there is no `requirements.txt` or `pyproject.toml`):

```bash
pip install torch scipy soundfile pystoi matplotlib openai-whisper jiwer
pip install "setuptools<75" wheel cython && pip install --no-build-isolation pesq
python prepare_data.py --wer   # ~3.1 GB into data/ (without --wer ~1.9 GB, no WER)
```

- Data comes from Zenodo (Degraded LibriSpeech clean part, DEMAND, Lugosch et al. alignments).
  `README.md` records that openslr.org and Hugging Face were not reachable from the earlier cloud
  environment; the Zenodo copies were.
- Check after changing `modenh/reps.py` or `modenh/transforms.py`: `python tests/test_reps.py`
  (prints `ALL TESTS PASSED`). Needs torch.
- Full reproduction order and run times are in `README.md` ("Reproduce"). Times given there and in
  the scripts are for 4 CPU cores, e.g. `run_all.sh` ~1 h 40 min, TF model ~40 min, Mod ~7 min.
  Training runs are long: run them in the background and write stdout to `runs/<name>.log`, as the
  `run_*.sh` scripts do. Scripts print a marker (`ALL_DONE`, `REPS_DONE`, `WER_DONE`,
  `TF_SEEDS_DONE`) at the end.
- `runs/queue3.sh` is a one-off queue from an earlier session and hard-codes
  `/home/user/simulation`; do not reuse it as is.
- Strand 2 (on its branch): `python speech_levels.py`, `python noise_snr.py`,
  `python snr_colour_table.py`, `python machine_vs_human.py`. Standard library only; each writes to
  `results/speech_levels/`. Run on 2026-12-06, all four reproduced the committed CSV/MD/HTML
  files byte for byte. The PNGs in that folder are not written by these scripts (how they were made
  is not recorded).

## Conventions

- **Experimental hygiene.** Test speakers are never seen in training (`--data_seed` must stay 0);
  DEMAND recordings are split in time 60/10/30 %; babble never contains the target talker; no
  synthetic stationary noise. `--seed` changes model init and the training-mixture stream only.
- **Comparisons are paired** on the same test mixtures, with bootstrap over utterances (one
  utterance appears in several noise/SNR cells). With 4 test speakers, per-speaker means are listed,
  not bootstrapped. Report training seeds; single runs are labelled as such.
- **Commit results with the code that made them**: CSVs and summaries under `results/`, final
  `runs/*/log.json`. In-progress logs are git-ignored (`.gitignore`) and force-added
  (`git add -f`) once a run finishes. `data/`, `runs/*/best.pt` and `runs/*.log` stay untracked.
- **Writing.** `REPORT.md` follows the Minto pyramid: SCQA summary, one governing answer, numbered
  sections with full-sentence action titles, a limitations section and ranked next steps. Every
  number in it comes from a file in `results/`. Keep new write-ups in that style.
- **Sources.** Data sets are cited with DOI and licence; published values in strand 2 carry their
  source next to the number, and values that are judged or extrapolated are marked as such (e.g.
  "illustrative", "judged", `*` for extrapolation). Do not add a value without a source or a label.
- **Code style** (observed, not enforced by any linter config): `from __future__ import annotations`,
  a module docstring that states purpose, method and the command line to run it, `argparse` CLIs,
  `pathlib`/`os.path` relative to the script directory.
- **Commit messages**: imperative subject line, then a body that states the result with its key
  numbers (e.g. "+0.40 dB SI-SDR") and any correction of an earlier claim.

## Working with Klaus

Check facts, flag uncertainty and approximate numbers, never invent sources or API names, and do not
flatter. When a result contradicts an earlier claim in `REPORT.md`, correct the report and say so in
the commit message.

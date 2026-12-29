# AI occupational exposure data

Downloaded 2026-08-27 for `exposure_entry_policy_exercise.py`.

- `anthropic_economic_index_job_exposure.csv` — Anthropic Economic Index, `labor_market_impacts/job_exposure.csv`
  from https://huggingface.co/datasets/Anthropic/EconomicIndex (MIT/CC-BY). 756 occupations, 2018 SOC detailed
  codes (`occ_code`), `observed_exposure` = share of Claude.ai usage mapped to that occupation's tasks, normalized
  against BLS employment shares (see the dataset's `data_documentation.md` for the exact construction).

- `eloundou_2024_occ_level.csv` — Eloundou, Manning, Mishkin & Rock (2024), "GPTs are GPTs" (*Science* 384,
  1306–1308), `data/occ_level.csv` from https://github.com/openai/GPTs-are-GPTs. 923 O*NET-SOC occupations,
  with `dv_rating_alpha/beta/gamma` (E1/E2/E3: exposure to LLMs only / LLMs+software / LLMs+software+tools) and
  the equivalent `human_rating_*` columns from human annotation.

Stanford Digital Economy Lab's "Canaries in the Coal Mine? Six Facts about the Recent Employment Effects of
Artificial Intelligence" (Brynjolfsson, Chandar & Chen) is not included here as a third occupation-exposure
vector — the paper doesn't publish its own continuous per-occupation exposure score; it instead reuses AIOE
(Felten/Raj/Seamans) and the Anthropic Economic Index against ADP payroll employment data. Its contribution to
this exercise is instead the headline empirical finding used to calibrate the shock's magnitude: employment of
22–25 year-olds in AI-exposed occupations is ~19% below where it would be absent the divergence from
less-exposed peers, operating mainly through reduced hiring rather than increased separations — see
`MAX_DEMAND_REDUCTION` in `exposure_entry_policy_exercise.py`.

Both source occupation codings are more granular than this project's `full_omn` network (SOC-2010 minor groups,
~94 groups). `exposure_entry_policy_exercise.py` aggregates detailed-occupation exposure scores up to minor-group
level with an unweighted mean (no BLS employment-weighting crosswalk was readily available for this exercise).

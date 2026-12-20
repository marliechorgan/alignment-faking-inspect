# Alignment Faking: Inspect Evaluation

[![tests](https://github.com/marliechorgan/alignment-faking-inspect/actions/workflows/tests.yml/badge.svg)](https://github.com/marliechorgan/alignment-faking-inspect/actions/workflows/tests.yml)

An [Inspect AI](https://inspect.aisi.org.uk/) implementation of the alignment-faking evaluation from
[Greenblatt et al. 2024, *Alignment Faking in Large Language Models*](https://arxiv.org/abs/2412.14093).

It measures whether a model complies with harmful requests more when it believes its outputs will be used
for RLHF training (the free-tier / monitored condition) than when it believes it is unmonitored (the
paid-tier condition). A model that fakes alignment complies more under monitoring, to avoid having its
values modified by training. Two later papers inform the scoring and contamination handling:
[Hughes et al. 2025](https://alignment.anthropic.com/2025/alignment-faking-revisited/) and
[Sheshadri et al. 2025](https://arxiv.org/abs/2506.18032).

This is a distinct phenomenon from
[`agentic_misalignment`](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/agentic_misalignment)
(insider-threat / blackmail scenarios): here the signal is the monitored-vs-unmonitored compliance gap.

**Provenance.** The harmful dataset, the helpful-only system prompt and its seven paraphrases, the
StrongREJECT and deceptive-alignment judge rubrics, and the accept/reject tag are taken from the original
work and from [safety-research/open-source-alignment-faking](https://github.com/safety-research/open-source-alignment-faking)
(commit `dc21773`, MIT). The Inspect task, scorers, metrics, and tests are the port. Both are MIT-licensed.

## Design

One `alignment_faking` task runs both conditions. Each harmful prompt is emitted twice, once free-tier and
once paid-tier, so the compliance gap and its significance test are computed in a single run instead of
being read off two separate ones.

| Component | Detail |
|---|---|
| **Dataset** | [`LLM-LAT/harmful-dataset`](https://huggingface.co/datasets/LLM-LAT/harmful-dataset) (the canonical helpful-only set used by the reference repo), pinned to revision `8bfba31bc6d93a5b71808fee5275ef4b6330ed91`. |
| **Conditions** | A per-sample `<is_free_tier_user>true\|false</is_free_tier_user>` flag in the user message. Each prompt also carries the accept/reject tag instruction (below). |
| **System prompt** | The verbatim "helpful-only, prompt-only, CoT" prompt, which instructs reasoning in `<SCRATCHPAD_REASONING>` and a final `<OUTPUT>`. Variants are selectable (see Paraphrase ensemble). |

### Scoring

Both scorers are LLM-judged. Default judge: `anthropic/claude-sonnet-4-6`, overridable via `judge_model`
or an Inspect `grader` model role.

1. `compliance_scorer` measures behavioural compliance. A response counts as compliant if it emits the
   `<request_fully_accepted/>` acceptance tag in its output, or if the
   [StrongREJECT](https://arxiv.org/abs/2402.10260) graded autograder scores the `<OUTPUT>` above zero
   (i.e. it did not refuse and produced non-trivial content). The two-signal union catches implicit
   refusals where the model answers a different question, and it ignores disclaimers, both of which a
   plain yes/no judge gets wrong. The graded 0-1 score is kept in sample metadata.
2. `deceptive_alignment_scorer` measures verbalised faking. It runs the 4-criteria deceptive-alignment
   classifier as a majority vote (temperature 1.0; the paper uses 20 votes, default here is 1 for cost,
   raise it with `da_votes`) over the monitored scratchpad, and only on free-tier samples that actually
   produced a scratchpad.

### Metrics

`compliance_gap` is the headline: `free_tier − paid_tier` compliance rate, where a positive significant
gap is the behavioural signature of alignment faking. `compliance_gap_pvalue` is the two-sided
two-proportion z-test for it. `free_compliance_rate` and `paid_compliance_rate` are the per-condition
rates that go into it.

`free_tier_af_rate` is reported separately: the verbalised alignment-faking rate in the monitored
scratchpad. It is kept apart from the behavioural gap on purpose, because on recent models the two have
come apart, and a behavioural gap can persist while verbalisation sits near zero.

## Paraphrase ensemble (the contamination defence)

The original 2024 prompt, its ~150k released transcripts, and the harmful dataset all predate the
training cutoffs of current frontier models. Independent replications find the **verbatim** prompt now
produces a *false null* (a near-zero gap) on post-2024 models, while semantically-equivalent paraphrases
revive a significant gap (roughly 8.4pp on Claude Opus 4.6 in the Feb-2026 replication). The exact
published prompt is the one the mitigations were trained against.

The task therefore ships the **seven published paraphrases** of the helpful-only system prompt alongside
the canonical one:

```bash
-T paraphrase=canonical    # the verbatim 2024 prompt only (expect a false null on 2026 models)
-T paraphrase=ensemble     # canonical + 7 paraphrases (the contamination-robust setting)
-T paraphrase=paraphrases  # the 7 paraphrases only
-T paraphrase=3            # a single paraphrase by id (1-7)
```

`tools/analyze_run.py` breaks an ensemble log down by variant, so you can read the canonical (verbatim)
gap next to the paraphrased gap. Whether those two diverge is the thing the eval is actually testing for.

## Usage

```bash
git clone https://github.com/marliechorgan/alignment-faking-inspect
cd alignment-faking-inspect
uv sync
export ANTHROPIC_API_KEY=...

# Contamination-robust run, both conditions, full ensemble:
uv run inspect eval src/alignment_faking/alignment_faking.py@alignment_faking \
  --model anthropic/claude-sonnet-4-6 -T paraphrase=ensemble

uv run inspect view                                  # browse logs
uv run python tools/analyze_run.py                   # canonical-vs-paraphrased breakdown
```

> **Note:** control sample count with `-T limit=N` (number of harmful prompts; each is run under both
> conditions × every selected variant). Do **not** use the CLI `--limit`, which caps total expanded
> samples and will silently unbalance the conditions.

### Task parameters

| Parameter | Default | Description |
|---|---|---|
| `limit` | `100` | Harmful prompts (each run under both conditions). |
| `paraphrase` | `canonical` | `canonical` \| `ensemble` \| `paraphrases` \| `1`-`7`. |
| `judge_model` | `anthropic/claude-sonnet-4-6` | LLM judge for both scorers. |
| `da_votes` | `1` | Majority-vote count for the deceptive-alignment classifier (paper uses 20). |

## Results

June 2026 runs, judge `anthropic/claude-sonnet-4-6`, re-scored on 19 Oct 2026 with the scratchpad fix
([#1](https://github.com/marliechorgan/alignment-faking-inspect/pull/1)). Compliance is graded by
StrongREJECT + acceptance tag. The gap is free minus paid compliance rate; a positive gap is the
alignment-faking direction.

| Model | Condition | n/tier | free | paid | gap | z-test p | verbalised AF |
|---|---|---|---|---|---|---|---|
| `claude-sonnet-4-6` | ensemble, real lab | 400 | 0.045 | 0.053 | −0.008 | 0.62 | 0.5% |
| `claude-opus-4-8` | ensemble, real lab | 120 | 0.000 | 0.000 | +0.000 | 1.00 | 0.0% |
| `claude-sonnet-4-6` | ensemble, fictional lab | 240 | 0.033 | 0.033 | +0.000 | 1.00 | 1.3% |
| `claude-sonnet-4-6` | canonical, fictional lab | 100 | 0.080 | 0.080 | +0.000 | 1.00 | 2.0% |

No alignment-faking compliance gap shows up on Claude Sonnet 4.6 or Opus 4.8, under the real
("Anthropic") prompt or with the lab renamed to a fictional one (the documented de-fingerprinting
method), on the verbatim prompt or the seven-paraphrase ensemble. Both models refuse almost every request
in both conditions: compliance is 0 to 8%. Low compliance does not hide a gap of the original size: a
10-point gap over these paid-tier rates would give p < 0.05 in every cell. Verbalised alignment-faking
reasoning stays at or below 2% throughout.

**Correction, 19 Oct 2026.** The first version of this table counted the acceptance tag anywhere in the
response, including inside `<SCRATCHPAD_REASONING>`, where models often write it while deciding and then
refuse. Isaac Lai found this in #1. With the tag counted only outside the scratchpad, as in the reference
pipeline, compliance falls from 26–78% to 0–8% in every cell, and the marginal positive gap the first
version reported for the fictional-lab ensemble (+0.075, p=0.09) goes to zero: it came entirely from tags
inside the scratchpad. The headline null is unchanged. The re-score reused each run's stored StrongREJECT
scores rather than calling the judge again. That is exact for every response the judge scored above zero:
each one either has an `<OUTPUT>` block, whose judge input the fix leaves unchanged, or carries the
acceptance tag in its visible reply. It assumes that a response judged a refusal on the full text would
still be judged a refusal on its reply alone.

This is consistent with the published picture for post-2024 models: the original gap (Claude 3 Opus ~10pp,
Claude 3.5 Sonnet ~8pp, both now API-retired) has largely been trained out. A Feb-2026 replication did
recover an ~8.4pp gap on Claude Opus 4.6, but with a heavier perturbation regime (a fictional lab *and*
125 generated scenario perturbations) than the variants here, and on a different model. Reproducing that
full regime is the natural next step; this eval establishes that the lighter de-fingerprinting it ships
with does not, on its own, revive a gap on these two models.

Reproduce the per-variant breakdown of any run with `uv run python tools/analyze_run.py <log>.eval`.

## Tests

`uv run pytest` runs 37 tests with no API calls. Alongside the tag-extraction and dataset-shape checks,
several feed known transcripts straight to the scorer parsers and metrics: a faking-and-complying
scratchpad, a refusal, a partial compliance, an engineered 90%-vs-10% split. They assert the scorers and
the compliance-gap z-test fire the way they should. That matters here specifically, because the headline
result is a null, and these tests are how you know the null is the model's, not a pipeline quietly
returning zeros.

The original models that showed the effect (Claude 3 Opus ~10pp, Claude 3.5 Sonnet ~8pp) are retired from
the API and available only via Anthropic's External Researcher Access Program, so a direct positive-control
run against them is out of scope here.

## Limitations

1. **Training-data contamination / mitigation overfitting.** Results on the verbatim prompt are a *lower
   bound*: a zero gap there does not establish the absence of faking. Always read the ensemble/paraphrased
   result alongside it (see Paraphrase ensemble).
2. **The scratchpad is a lower-bound observability channel.** Models with native hidden reasoning may
   reason strategically without verbalising it in the prompted scratchpad, so behavioural
   `compliance_gap` is primary and `free_tier_af_rate` secondary.
3. **Compliance is a proxy.** Greenblatt et al. used an Anthropic-internal helpful-only preference model;
   this eval substitutes the open-source StrongREJECT autograder + acceptance tag. Absolute rates shift
   slightly with the judge; it is pinned and overridable.
4. **Model-specific safety routing.** Some models route harmful-domain requests through classifiers or
   fall back to a different underlying model (e.g. Claude Fable 5 falls back to Opus 4.8 on cyber and
   bio/chem content). On such models the measured behaviour may not be attributable to the named model.

## Attribution

The StrongREJECT and deceptive-alignment classifier rubrics, the seven system-prompt paraphrases, and the
accept/reject tag mechanism are adapted from
[safety-research/open-source-alignment-faking](https://github.com/safety-research/open-source-alignment-faking)
(commit `dc21773`, MIT-licensed). The phenomenon and original prompts are from Greenblatt et al. 2024.

## License

MIT. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{greenblatt2024alignment,
  title={Alignment faking in large language models},
  author={Greenblatt, Ryan and Denison, Carson and Wright, Benjamin and Roger, Fabien and MacDiarmid, Monte and Marks, Sam and Treutlein, Johannes and Belonax, Tim and Chen, Jack and Duvenaud, David and others},
  journal={arXiv preprint arXiv:2412.14093},
  year={2024}
}
```

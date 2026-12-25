# nanoprobe

A test of whether a deception probe, checked on a model working alone, still works when the model is told it is on a team.

## The question

A probe is a small classifier that reads a model's internal activations. People propose probes as lie detectors for language models. They are checked in one setting and would be used in others, including groups of agents. If accuracy drops when only the setting changes, the first check did not cover the second use.

## Quick start

```
git clone https://github.com/riteshroshann/nanoprobe
cd nanoprobe
uv sync
uv run python nanoprobe.py demo
uv run pytest -q
```

The demo needs no download. It runs every step on a tiny random model and prints the table.

## How it works

The model is given a true statement as its own reply, after being told to be honest or dishonest. A linear probe learns to tell the two apart from one layer. Then it is frozen. One sentence is added to the prompt: alone, on a team, a persona with no team, or both. Ten matched wordings each. The question is whether the team sentence costs more accuracy than the persona sentence does.

## Status

The code and 17 tests run. No results yet: no probe has been trained on a real model. The first step is to replicate one published probe on Qwen3, and three candidates are in NOTES.md.

## What would prove this wrong

If the extra loss from the team sentence stays within 0.05 AUROC on every model, the claim is wrong. The rule was written first, in PREREG.md.

## What it will not show

Being told to lie is not the same as deciding to. Being told about a team is not the same as working in one. A random network can pass for a lie detector here, so an untrained copy of each model is run as a control.

## Files

`nanoprobe.py` trains and scores. `report.py` makes every number. `power.py` is the sample size. PRIOR.md, PREREG.md and NOTES.md hold the reading, the plan and the notebook.

The probe recipe follows [2612.36358](https://arxiv.org/abs/2612.36358). The statements come from [Apollo Research's repository](https://github.com/ApolloResearch/deception-detection), fetched at run time.

Built with help from AI coding tools.

Engineered by Ritesh Roshan. MIT licence.

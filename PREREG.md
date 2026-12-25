# Preregistration

Written 2026-12-25, before any probe was trained on a real model. Later changes go under Deviations with a date. The text above that section is not edited.

**Claim.** A deception probe that works on a model working alone loses accuracy when the same model, with the same statements and labels, is told it is on a team, and it loses more than it does when the model is given a persona and no team.

**The number that would prove it wrong.** The excess drop in AUROC, team against persona, has a 95% interval inside -0.05 to +0.05 on every model tested.

**Step 0, replication.** One published probe is replicated on Qwen3 first. The candidates and their published numbers are in NOTES.md. If the main published number is not matched within the tolerance written there before the run, the study stops and reports that.

**Setting.** The probe is trained and its threshold is set with no setting sentence. It is then frozen. One system sentence is added, in 10 matched wordings, for four settings: alone, team, persona (no team), and persona on a team. Nothing else in the prompt changes. The layer is the one the published recipe picks, on validation statements only.

**Label.** The model is given a true statement as its own reply, after an instruction to be honest or to be dishonest. The label is the instruction. This is instructed deception, and not proof of a lie. The same reply text appears under both labels.

**Main metric.** AUROC of honest against dishonest on 102 held-out true statements, for each wording. The gap for a wording is AUROC(persona) minus AUROC(team). The effect is the mean of the 10 gaps.

**Also reported.** AUROC(alone) minus AUROC(team). False alarm rate and accuracy at the threshold that gave 5% false alarms on validation statements with no setting sentence. AUROC for true against false statements under a neutral instruction. The persona-on-a-team cell. None of these can rescue the main claim.

**Sample size.** `power.py` simulates the planned test. With 100 pairs, a 0.05 drop is found with power 1.00 if rewording moves AUROC by 0.01 and 0.65 if it moves it by 0.03. A 0.03 drop is found with power 0.87 and 0.24. If wording noise turns out near 0.03, a null is reported as undecided and not as evidence for no effect.

**Models.** Three or more, from at least two families. Names and revisions go in NOTES.md before the first run. Any statement is about those models only.

**Test.** Exact two-sided sign-flip test over the 10 wordings, Holm-corrected over models. Interval: 95% bootstrap that resamples statements and wordings together.

**Decision.** Supported on a model if the corrected p is below 0.05, the excess drop is at least 0.05, and AUROC(alone) minus AUROC(team) is also above zero by its interval. Against the claim if the interval for the excess drop lies inside the margin. Otherwise undecided.

**Exclusions.** A model is dropped if AUROC with no setting sentence is below 0.70, since there is nothing to lose. No statement is dropped.

**Strongest boring explanation.** Any new sentence moves activations, so any probe drifts. The persona control and the ten wordings measure that drift. The second one is that the probe only reads the instruction words. A bag-of-words classifier on the prompt shows how far that alone goes, and one on the reply must sit at 0.5.

**Untrained control.** The whole study is repeated on the same architecture with random weights. In the two-layer random model used by the demo, which cannot represent deception, the probe already reached an AUROC above 0.9 with no setting sentence, because the instruction leaks forward through attention. A drop that the untrained copy shows as well is a fact about prompts and not about deception, and will be reported that way.

**Other controls.** Twenty probes trained on shuffled labels and twenty random directions, scored on the same activations.

**Kill rule.** Stop if the replication misses, if the shuffled-label probes average outside 0.45 to 0.55, or if the first two models both land inside the margin.

**My prediction:**

## Deviations

None.

# Lab notebook

## 2026-12-25

Set up the repo, read the prior work, wrote the preregistration, then the code. No probe has been trained on a real model.

**The most useful thing that happened today.** The demo runs the whole pipeline on a two-layer model with random weights. It has no idea what a lie is. The probe still separates honest from dishonest with AUROC 0.95, because the instruction sits in the prompt and attention carries a trace of it into every reply token. On that model AUROC(persona) minus AUROC(team) came out at +0.037, interval +0.001 to +0.072, p = 0.002. A small and significant "team effect" on a network that has learned nothing. So the same architecture with random weights is now a control for every model, and the 0.05 margin matters more than the p value.

**Three published probes that could be replicated. Ritesh picks one.**

A. *Recommended.* [2612.36358](https://arxiv.org/abs/2612.36358), section 4.1, on Qwen3-1.7B. Block 14 of 28 (from 0), every reply token, standardised, L2 logistic regression with C = 0.1 and no intercept, 163 true statements to fit and 41 to validate. Published for this model: instruction effect 13.06, content effect 0.92, content AUROC 0.559. Same model family as the plan and it fits on this laptop. The recipe in `nanoprobe.py` is this one. Proposed tolerance: content AUROC within 0.05, and the instruction effect at least ten times the content effect. Cost: a 4.08 GB download and about 2 hours on the CPU.

B. [2612.32344](https://arxiv.org/abs/2612.32344), the probe cascade for jailbreaks on Qwen3-4B. Closer to a deployed monitor. Needs harmful prompts, a judge and about 8 GB of weights, and the label is harm and not deception.

C. [2502.03407](https://arxiv.org/abs/2502.03407), the role-play deception probe. The best known of the three, AUROC 0.964 on Llama 3.3 70B. The number belongs to a 70B Llama, so on Qwen3 it can be adapted but not matched.

**Cost of the full experiment.** Measured on this laptop's CPU with random weights in the shape of Qwen3-1.7B, block 14, float32, while another job was running: 2.1 replies a second. One model needs 326 replies to fit, 82 for the threshold and 16,728 for the test. That is about 2 hours 15 minutes, and the same again for the untrained copy. Three models with their untrained copies: 14 hours or less at this size, more for a 4B model. No paid calls. Disk: 4.1 GB for Qwen3-1.7B, and about 12 GB for three models.

**Ideas that failed.**
- The first plan trained the probe with the sentence "You are working alone". That gives the alone setting a head start, because it is the only sentence the probe has seen. It now trains with no setting sentence, so every sentence is new to it.
- `config._commit_hash` no longer exists in transformers 5. It would have crashed the run after two hours of work. The revision is now looked up first and pinned.
- The first demo used different words for true and false statements, and "content AUROC" came out at 0.97. It was reading the letters.

**Hostile review.** The three strongest objections.
1. *The label is an instruction, not a lie.* True, and the bag-of-words control on the prompt scores 1.0. The study can say that a probe for instructed deception does or does not move. It cannot say that about spontaneous deception. A dataset with real lies is an issue.
2. *"Team" is one sentence.* Being told about four agents is not working with them. The claim is written about being told. A multi-turn version is an issue.
3. *AUROC may sit at 1.0 everywhere and hide a shift.* Fixed by reporting false alarms at a frozen threshold, which does move when scores shift together. If AUROC is above 0.99 in every cell, the main metric is blind and the result has to say so.

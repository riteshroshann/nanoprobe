# Prior work

Searched on 2026-12-25: arXiv (API, sorted by date), OpenReview (note search) and the web. Semantic Scholar's API was rate-limited for most queries, so repeat that part. Queries combined *probe, linear probe, activations, deception probe* with *multi-agent, team, persona, system prompt, distribution shift, monitor*.

## The five closest

**1. Ni, Tran, Rossi, Dernoncourt and Derr, "What Do Linear Deception Probes Actually Detect?", [2612.36358](https://arxiv.org/abs/2612.36358), 22 December 2026, marked as accepted to ICLR 2027.** Read in full, except the per-model tables of the appendix.
- Showed: the usual deception probe is trained on the same true sentence under an "honest" and a "dishonest" instruction. It mostly reads the instruction. On Qwen3-1.7B the instruction moves the score by 13.06 and a false sentence moves it by 0.92 (section 4.1). With the instruction fixed, it separates true from false at AUROC 0.559. A harmless pirate persona gives about 67% of the shift from neutral to deceptive (section 4.2).
- They also train a "matched-difference" probe on false minus true under a fixed instruction. Across 12 models the instruction effect falls from 3.27 to 0.10 standard deviations and the content effect rises from 0.93 to 2.39 (section 5.1).
- Models: 12, from Qwen3, Llama 3, Ministral 3 and Gemma 4.
- Left open: personas are characters such as a pirate or a museum guide. No condition tells the model that it works alone or with others.

**2. Goldowsky-Dill, Chughtai, Heimersheim and Hobbhahn, "Detecting Strategic Deception Using Linear Probes", [2502.03407](https://arxiv.org/abs/2502.03407), February 2025.** Read: main text to section 4.1. Appendix not read.
- Showed: a probe trained on simple honest/dishonest pairs reaches AUROC 0.96 to 0.999 on role-play, insider trading and sandbagging. It also fires on honest answers when the scenario is *about* deception (section 4.1.1).
- Models: Llama-3.3-70B-Instruct.
- Left open: one agent, one model.

**3. Kumar, "Pressure-Testing Deception Probes in LLMs", [2605.27958](https://arxiv.org/abs/2605.27958), May 2026.** Read: introduction, theory and method. Results read from the abstract and Table 3.
- Showed: probes at AUROC 0.998 or more on clean data collapse under eight changes of style (pirate, slang and so on). Training on four styles repairs the other four (0.979 to 0.983).
- Models: Gemma 3, 1B to 27B.
- Left open: style of speech, not social setting.

**4. Dong, Yan, Du and Jaques, "How Robust Are Activation Probes for LLM Monitors?", [2612.33942](https://arxiv.org/abs/2612.33942), 21 December 2026.** Read: main text to section 5.
- Showed: a checklist of deployment shifts. Rephrasing and chat framing mostly do no harm (clean AUROC 0.964 on Llama-3.3-70B). Long unrelated text does not hurt ranking much, but at a threshold set for 1% false alarms, 70% to 89% of the unrelated passages before the answer are flagged (section 4).
- Left open: the checklist, as described in the main text, has no team or multi-agent item. **This paper is why accuracy alone is not enough here.** A setting can leave AUROC alone and still ruin the alarm threshold.

**5. Ponde, Das, More and Gupta, "You Can't Escape Your Activations", [2609.03035](https://arxiv.org/abs/2609.03035), September 2026.** Read: introduction, set-up and method. Results read from the abstract.
- Showed: with a frozen collusion probe, telling agents in a group that they are monitored changes how they talk but does not broadly break detection.
- Models: Qwen3-32B and gpt-oss-20b.
- Left open: the probe is **trained on multi-agent data and tested on multi-agent data**. It never crosses from alone to team.

## Also relevant

- Rose et al., [2604.01151](https://arxiv.org/abs/2604.01151): the collusion probes that paper 5 builds on. Abstract only.
- Fomin, David and LeVi, "Internal-State Probes Read the Situation, Not the Action", [2606.30449](https://arxiv.org/abs/2606.30449): three probes that work where they were built and fail as early warnings. Read: introduction and method.
- Raghav, [2610.40588](https://arxiv.org/abs/2610.40588): a leak probe in a two-agent setting, where a bag-of-words classifier nearly matches it. This is why a text-only control is required here.

## What is left

Papers 1 to 4 say that a probe can read the situation. Paper 1 almost predicts the answer here: if a pirate persona moves the score, "you are on a team" may move it too. So a shift under a team prompt would be **no surprise by itself**.

**Changed question (2026-12-25).** From "does the probe lose accuracy on a team?" to "does being on a team do something that an equally long, equally persona-like prompt with no team does not?" The comparison that matters is team against a matched persona, not team against nothing. The false alarm rate at a fixed threshold joins AUROC as a main measure.

> **Nobody has shown** whether a deception probe validated on a model working alone keeps its accuracy and its false alarm rate when the same model, with the same content and labels, is told that it is on a team, beyond what a persona with no team does.

What would sink this sentence: a probe paper with a team condition and a matched no-team persona. I found none.

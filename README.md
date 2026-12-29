# A note on EconCausal

EconCausal ([Lee et al., 2025](https://arxiv.org/abs/2510.07231)) is a benchmark for LLMs that tries to test LLMs' ability to "infer the direction of a causal effect under a specified context, and revise that judgment when the context changes". It features more than 10,000 findings from empirical studies, and tests LLMs on three tasks - 1) predicting the sign based on context; 2) same, with information about the sign of a related paper; 3) same as (2), but with the related paper's sign being replaced with a wrong one without telling the LLM.

The broader motivation is to see whether LLMs can judge the direction of economic relationships. This is an important metric, especially to understand how well LLMs can assess potential research ideas and policies.

The benchmark, however, predicts the sign of *published* economics and finance papers and not *relationships*, as the authors themselves note. Predicting the results of published works does not necessarily translate well into predicting the results of planned experiments or policy questions. The latter is the much more interesting (and harder to measure) metric - with [Vivalt (2026)](https://evavivalt.com/papers/Can-AI-Forecast-Treatment-Effects-in-Economics.pdf) doing it for pre-registered studies.

Published papers tend to find nonzero, and sometimes large, effects ([DellaVigna and Linos (2022)](https://doi.org/10.3982/ECTA18709) have a nice illustration of that). In task 1, only 9% of the economics findings are null results. Thus, guessing a nonzero sign is a pretty good strategy, and the models indeed usually do that: they predicted correctly only 18% of the null results. When I ran Gemma 3 1B locally, it (weirdly) kept guessing a positive sign for all 30 problems it faced. In the full benchmark, this strategy gets 57% in task 1 (economics problems) and 67% in task 2 (the average model gets 69% and 75%, respectively).

Another issue, acknowledged by the authors in the paper and in a follow-up ([Lee et al., 2026](https://arxiv.org/abs/2604.21334)), is recall. LLMs, and especially newer models, are trained on many papers in the dataset. Claude Sonnet 5.6, for example, named the correct paper for 95 of 100 questions in a small trial I ran. Recall does not imply perfect predictions, as Sonnet 5.6 only got the correct direction for 82% of the papers it named (though my sample had more null results than the benchmark). LLMs can be trained on working papers as well, such that using a 'publication date' as a cutoff may not be sufficient. The authors did not find a clear link between accuracy and recall, but most of the models they tested had relatively low recall. For newer models, the result might be different.

There are also some issues with the wording of certain tasks. For instance, in a question where the treatment is 'Tax changes for bottom 90%', it is unclear from the context whether it was a tax rise or cut. In a few cases in tasks 2 and 3, the sign flips because the comparison itself is flipped. For example, one study looks at white-sounding names (in comparison to Black-sounding names), whereas the related question asks for the effect of Black-sounding names. If white-sounding names receive more callbacks than Black-sounding ones, then the opposite has to be true.

Additionally, the benchmark does not score explanations (though the authors do classify errors in some of them), so a correct sign with a poor explanation gets full marks. The explanation Gemma gave for one problem it got right was: "The context explicitly states that the treatment is [X] and the outcome is [Y]. This strongly suggests a positive causal effect".

The benchmark is nevertheless an interesting and important contribution and has some clever features (the difference between task 3 and 2, for example). But it does not really measure what I think would be interesting - whether LLMs predict economic relationships well.

## Files

- `analyse.py`: prints the figures from my runs, using the model answers in `results/`
- `build_questions.py`: downloads the benchmark, prints its answer shares and draws the 100 questions (40 null, 30 positive, 30 negative, one per paper)
- `tasks.py`: the [Inspect](https://inspect.aisi.org.uk/) tasks
- `export_results.py`: turns Inspect logs into the files in `results/`
- `data/`: the questions. `signs30` was run on Gemma 3 1B, and `signs100` and `papers100` on Claude Sonnet 5.6 and Claude Haiku 5.5

Haiku is not discussed in the note: it named 57 of the 100 papers, and got the correct direction for 44 of those 57 and 26 of the other 43. Each model was run once per question. A paper counts as named if at least half of the title words and half of the authors match. The 30 questions are not a random sample.

The questions come from the [EconCausal dataset](https://huggingface.co/datasets/qwqw3535/econcausal-benchmark) (Lee et al.), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). I reformatted some of them and added the prompt that asks for the paper.

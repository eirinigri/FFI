# Teacher Template Copy-Paste Guide

This file maps your finished thesis into the teacher's `main.tex` structure.

Use your current finished thesis as the source of truth.
Use the teacher template only as the container.

The safest workflow is:

1. Open your current finished thesis.
2. Open the teacher template.
3. Replace each placeholder section with the matching finished section listed below.
4. Delete the scaffold notes as you go.

## Preamble cleanup first

Before pasting content, clean the template preamble:

- Remove duplicate `\usepackage{graphicx}`
- Remove duplicate `\usepackage{amsmath}`
- Remove duplicate `\usepackage[utf8]{inputenc}`
- Keep only one copy of each package
- Change:

```latex
\bibliography{thesis}
```

to:

```latex
\bibliography{references}
```

- Keep `\bibliographystyle{ieeetr}` only if it matches the style your supervisor wants
- Remove all placeholder comments and unfinished sentences from the abstract

## Chapter-by-chapter mapping

## `\chapter*{Abstract}`

Paste your final abstract here.

Use the abstract from your finished thesis that already includes:

- speech-only APP framing
- First Impressions V2 dataset
- `eGeMAPSv02 + CatBoost`
- conformal prediction
- main CCC results
- main conformal result
- one-sentence takeaway

Delete all placeholder notes currently in the template abstract.

## `\chapter{Introduction}`

### `\subsection{Personality Computing}`

Paste the following material from your finished thesis:

- personality computing overview
- APR / APP / APS distinction
- why this thesis is APP and not APR
- Brunswik / social perception framing if you kept it
- speech-only motivation
- research questions
- contributions paragraph

Recommended order inside this chapter:

1. `Personality Computing`
2. APR vs APP vs APS
3. Why speech-only APP
4. Research questions
5. Thesis contributions

If the teacher template only gives you one subsection, keep that heading and place the rest underneath it as normal paragraphs and lists.

## `\chapter{Related Work}`

### `\subsection{Personality Psychology}`

Paste:

- `The Big Five Model`
- `Critiques and Alternatives to the Big Five`

### `\section{Related Work}`

This section name is repetitive, but you can keep it if your teacher expects it.

Under it, paste the following blocks in this order.

### `\subsection{Acoustic Features for Speech Analysis}`

Paste:

- `GeMAPS and eGeMAPS Overview`
- `GeMAPS: The Minimalistic Set`
- `eGeMAPS: The Extended Set`
- `Links Between Acoustic Features and Big Five Traits`

### `\section{CatBoost Regressor}`

Paste your CatBoost background section:

- what CatBoost is
- why it is suitable for tabular acoustic features
- any short explanation of ordered boosting / robustness if you included it

### `\section{Conformal Prediction}`

Paste your conformal background:

- what conformal prediction is
- why you need uncertainty on top of CatBoost
- split conformal idea
- constant-width vs adaptive intervals
- marginal coverage / efficiency / SSC

Do not leave this section at note form. Replace the current short placeholder text fully.

### `\subsection{Previous Work on APR and APP}`

Paste:

- text-based APR
- multimodal APR / APP
- speech-based APP

This subsection should stay literature-focused, not results-focused.

## `\chapter{The dataset and preprocessing}`

### `\section{Data}`

### `\subsection{Introduction}`

Paste your short dataset introduction.

### `\subsection{Dataset}`

Paste:

- what First Impressions V2 is
- number of clips
- speaker diversity
- official split
- labels
- interview variable
- annotation protocol
- BTL score reconstruction
- Neuroticism inversion

### `\subsection{Dataset statistics}`

Paste:

- label range and concentration around the middle
- relation of trait scores to interview score if you kept that
- any short high-level descriptive summary

### `\subsection{The eGeMAPSv02 Feature Extraction Framework}`

Paste:

- openSMILE extraction description
- frame size and frame shift
- LLDs and functionals
- final 88-dimensional utterance vector

### `\subsection{Challenges}`

Paste your current dataset challenge material here:

- Challenge 1
- Challenge 2
- Challenge 3
- Challenge 4
- Validation check -- Split consistency

Important:

- do **not** keep the old wording `Challenge 5`
- use the revised wording `Validation check -- Split consistency`

If you have a sentence elsewhere saying "five challenges," change it to:

`four dataset challenges plus one split-consistency check`

## `\chapter{Methodology}`

### `\section{Introduction}`

Paste:

- the pipeline overview
- input/output framing
- one model per trait
- point prediction plus conformal interval

### `\section{CatBoost Regressor, Configuration}`

Paste:

- CatBoost hyperparameters
- feature input
- one-model-per-trait design
- training objective
- rationale for using CatBoost

### `\section{The training procedure}`

Paste:

- official train / validation / test usage
- cross-validation
- early stopping
- seed
- evaluation setup

### `\section{Conformal Prediction}`

Paste your real conformal methodology:

- constant-width split conformal
- adaptive / normalised split conformal
- disjoint `1000 / 1000` main protocol
- reused-validation secondary protocol
- SSC definition

This chapter should be fully technical and procedural.

## `\chapter{Experiments and Results}`

### `\section{Introduce the evaluation metrics}`

Paste:

- CCC
- RMSE
- MAE
- `R^2`
- coverage
- mean width
- SSC

### `\section{Results}`

Paste:

- main CatBoost regression results table
- scatter plot discussion
- CV results discussion
- learning curves if still included

### `\section{Uncertainty and Error analysis}`

Paste:

- conformal results section
- Table 5.2
- disjoint conformal discussion
- reused-validation sensitivity paragraph
- SSC discussion
- interval-width discussion
- Openness interval figure explanation
- error-band table
- regression-to-the-mean discussion

### `\section{Trait - Specific Analysis}`

Paste:

- trait difficulty discussion
- why Neuroticism / Openness are stronger
- why Agreeableness is hardest
- any feature-based interpretation you kept

### `\section{Baseline models and comparison}`

Paste this in the revised order:

1. XGBoost comparison first
2. then DummyMean / Ridge as diagnostic baselines
3. bootstrap comparison text
4. prior speech-based context table

Also include:

- the explanation that XGBoost is the main same-family competitor
- the explanation that DummyMean and Ridge are diagnostic baselines

### Add the multitask study here too

Your `multitask baseline study` belongs in this chapter.

Best placement:

- after baseline comparison
- before comparison with prior speech-based work, or after it if the narrative flows better

Keep:

- joint CatBoost
- lightweight multitask MLP
- careful wording that these are simple tested baselines

## `\chapter{Discussion and Future Work}`

### `\section{Discussion}`

Paste your opening discussion section.

### `\section{Summary of findings}`

Paste the numbered summary findings.

### `\section{Interpretation of the results}`

Paste:

- what the trait ordering means
- why the model fails at extremes
- what the uncertainty result means

### `\section{Advantages of our approach}`

Paste:

- interpretability
- marginally calibrated uncertainty as a methodological advantage
- reproducibility

Keep the revised wording that avoids deployment-readiness language.

### `\section{Limitations}`

Paste:

- audio-only limitation
- annotation bias
- representational ceiling
- background audio / background music limitation
- conformal protocol caveat

### `\section{Future Work}`

Paste:

- frame-level sequential modelling
- modern speech-encoder baseline
- better multitask designs
- audio-visual fusion
- debiasing
- stronger adaptive uncertainty baselines

## Things to delete from the teacher template

Delete all of these if they still remain:

- `Matter of utmost importance`
- `(Model potential: ...)`
- `and .`
- `The model's performance in then judged`
- `find previous research from git history`
- any unfinished bullet notes
- any sentence fragments in parentheses

## Figures and tables

When moving your finished content into the teacher template:

- keep your existing `\label{...}` names where possible
- keep your existing figure filenames
- keep your current results tables, not the placeholder `Results` figure alone

Important figure placements:

- Big Five figure in personality psychology
- APP conceptual figure in related work / APP framing
- dataset challenge figures in dataset chapter
- pipeline figure in methodology
- scatter / CV / conformal / baseline / multitask figures in results

## Best practical merge order

If you want to avoid breaking references, do this in order:

1. clean the preamble
2. replace the abstract
3. replace Introduction
4. replace Related Work
5. replace Dataset and preprocessing
6. replace Methodology
7. replace Experiments and Results
8. replace Discussion and Future Work
9. fix bibliography line
10. rebuild and fix only structural LaTeX issues

## Final reminder

Do not rewrite the thesis from scratch inside the teacher template.

Copy whole polished sections from your finished thesis into the matching slots.
Only rewrite transitions where the chapter boundaries changed.

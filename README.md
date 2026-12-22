# HeteroDroid

**Author-review candidate (not a public release).**

Research code and processed evaluation inputs for the fixed HeteroDroid model
reported in the revised manuscript. The model combines three static views:

* Permissions: Qwen2.5-1.5B-Instruct embeddings and XGBoost.
* APIs: Llama-3.2-1B-Instruct embeddings and standardized logistic regression.
* Risk: 14 hand-designed features and random forest.
* Late fusion: XGBoost trained on inner out-of-fold probabilities of these branches.

The reported primary cohort comprises 8,994 labeled APK records (4,497 per
class) and 4,119 groups. Two records have unresolved filename-versus-internal
SHA-256 mismatches; their original positions and labels are retained for the
primary reported evaluation, identified in the manifest. Do not interpret a
filename hash as an independently confirmed APK identity in either case.

## Reproduce the fixed-model evaluation

Use Python and the packages listed in `requirements.txt`. For the versions
recorded in the original run, consult `config/environment.json` and
`requirements-reproduction.txt` if included with the feature bundle.

```bash
python -m pip install -r requirements.txt
python src/evaluate.py --verify-only
python src/evaluate.py --seed 42
```

The verification command checks alignment, file hashes of available frozen
matrices and all 90 outer/inner splits across seeds 42, 101 and 202. It does
not train any models. Evaluation requires all three exact matrices in
`data/features/` (or supply `--features-dir PATH`). The evaluator refuses
substituted matrices. Training uses CPU, two threads, five outer folds, five
inner folds and threshold 0.5. Each outer test fold is held out from every
branch fit and from meta-classifier training. Feature fitting is fixed; there
is no architecture or hyperparameter selection in this evaluator. Completed
branch checkpoints can be resumed with an unchanged configuration and
software environment. Use a different `--output-dir` for changed settings.

```bash
python src/evaluate.py --seed 101
python src/evaluate.py --seed 202
```

The original aggregate results for these three fixed-model runs are in
`reference/`. The primary seed 42 reference has mean fold F1 of 98.88% and
pooled F1 of 99.01% (36 FP, 53 FN). The adapted portable script has undergone
input integrity checks; a complete independent retraining has not yet been
performed. Numerical differences are possible across environments.

## Code and data scope

`src/evaluate.py` is adapted from the verified D1.02 fixed-model script.
The training and OOF stacking logic are retained; paths, input manifest,
validation and reporting portability were adapted. Source hashes are recorded
in `config/source_provenance.json`. `src/risk.py` gives the recovered Risk
feature definitions and corrections. `src/feature_extraction.py` provides a
reference encoding implementation from already serialized textual views
(1024-token cap, masked mean pooling, frozen LLMs, normalization). It requires
a CUDA GPU and access to the respective pretrained models; install
`requirements-encoding.txt` separately. Exact historical model/tokenizer
revisions and runtime are not fully verified; fresh features are named
separately and cannot silently replace the frozen matrices. The encoding
script does not reconstruct the original APK extraction or historical
serialization artifacts. The fixed-model evaluation is based on the frozen
matrices, not freshly regenerated embeddings.

The APK identifiers, labels, group assignments and frozen folds are described
in `data/README.md`. The only model input arrays in scope are the Permission,
API and Risk matrices. No APK binaries, pretrained model weights, private
notebooks, credentials, raw analysis JSON, private archive or unrelated
comparison scripts are intended for this release. The repository scope is
the proposed fixed model; separate sensitivity and comparison experiments
in the article are not independently reproduced by this repository.

## Distribution

Original APKs were obtained from AndroZoo (https://androzoo.uni.lu/).
Acquire APKs independently using the provider's access process. Do not
redistribute APK binaries. Any feature-data publication is subject to the
applicable source-data terms and explicit author/institutional approval.
The underlying pretrained model licenses remain applicable. Code and data
licenses must be approved before this candidate is made public.

Citation information will be completed with the final manuscript metadata.

# Evaluation inputs

* `apk_manifest.csv`: zero-based original CSV row index, filename SHA-256,
  label (0 benign, 1 malware), final group ID and outer fold for each seed,
  with identity audit status. The two flagged identities (7164, 8638)
  correspond to filename/internal SHA-256 disagreement; their original
  membership is preserved for the primary cohort.
* `fold_assignments.npz`: 18 integer arrays; one outer assignment per seed
  and five inner assignments per seed. Inner value 0 means outside the
  corresponding outer training fold; 1–5 identify inner validation folds.
  The file reproduces fixed architecture evaluation, not sub-inner selection.
* `feature_manifest.csv`: exact SHA-256 and shape for each frozen matrix.
* `group_protocol.json`: source grouping protocol excerpt.
* `features/qwen15_perm.npy`: (8994,1536), float32.
* `features/llama32_1b_api.npy`: (8994,2048), float32.
* `features/risk.npy`: (8994,14), float32.

All matrices are row-aligned to the original zero-based row index. The
three matrices total about 129 MB before archive compression. They are
not included in the small code-only candidate. The local author assembly
step copies exactly the verified files, without re-encoding or modifying
them. This processed evaluation dataset is not the original raw APK
collection or the original textual dataset. The source dataset fingerprint
is retained for provenance, not as a claim that its bytes are included.

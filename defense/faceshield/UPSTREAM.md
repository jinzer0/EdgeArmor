# Source and local changes

Imported from `implement-k/defenceDeepfake`, revision
`3346d2f40df1cc7b4dd170d6115c20575e13fe9e` (2026-03-30), for the requested
EdgeArmor integration. The source repository may require access permission:
https://github.com/implement-k/defenceDeepfake

This directory contains the protection algorithm, its imported UNet/IP-Adapter
helpers and ArcFace checkpoint class definitions. It does not include upstream
example photographs, posters, unused experiments or model weights.

Changes made for EdgeArmor:

- Namespaced imports under `defense.faceshield`; legacy ArcFace pickle module
  names are resolved by `defense/checkpoint_pickle.py`.
- Per-request temporary directories, including cleanup on failure.
- Device-aware autocast, Sobel/Gaussian tensors, evaluation mode and cached PNet.
- A finite result for constant-gradient normalization and defined scale weights.
- Direct area resampling instead of a large intermediate upsampled tensor.
- Legacy optional dlib/InsightFace imports load only when those paths are used.
- The old standalone CLI is replaced by `scripts/run_defense_server.py`.

The API, browser UI integration and bounded image preparation are maintained in
EdgeArmor outside this directory. The original loss objective is retained;
compatibility fixes and preprocessing still require evaluation of protection
effectiveness with real weights and representative generation models.

The upstream project did not include a project-wide license file. No new license
is assigned to its original code here. Existing copyright/license headers and
source links have been preserved. Hugging Face-derived files that carry Apache
2.0 headers are covered by the accompanying [Apache 2.0 text](APACHE-2.0.txt).
IP-Adapter and other source references remain in their original files. Model
weights retain their separate upstream terms.

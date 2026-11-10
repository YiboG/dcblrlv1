# Baseline Provenance


> 历史文档（V1 或早期 V2），描述当时的代码与口径，数字不与当前结果混用。当前主线见 [docs/README.md](README.md)。

- Import date: 2026-10-26.
- Source: `D:\project\dcbl2`.
- Destination: `D:\project\dcblrlv1`.
- Imported: `src`, `configs`, `tests`, `docs`, `visualization`, `需求文档与建模`, the root README, package metadata, visualization launcher and Markdown project report.
- Excluded: historical outputs, caches, temporary files, agent-specific configuration, ZIP snapshots and generated DOCX files.
- Initial verification: `diff -qr` reported no differences for imported `src`, `configs`, and `tests`.
- The source directory is not a Git repository; provenance therefore uses paths and file comparison rather than a source commit hash.
- Historical result files were not imported and are not treated as reproduced evidence.

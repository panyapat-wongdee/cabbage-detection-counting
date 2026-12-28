# Building and publishing a checkpoint release

Maintainer procedure. Downloaders need only the release body,
[`reproduced-checkpoints-v1.0.0.md`](reproduced-checkpoints-v1.0.0.md).

## Build

The manifest is generated from the promoted runs rather than written by hand,
so it cannot state a digest the runs do not already record:

```powershell
python scripts/build_release_manifest.py `
  --output weights/releases/reproduced-checkpoints-v1.0.0.json

python scripts/prepare_checkpoint_release.py `
  --manifest weights/releases/reproduced-checkpoints-v1.0.0.json `
  --output-dir dist/releases/reproduced-checkpoints-v1.0.0 `
  --release-notes docs/releases/reproduced-checkpoints-v1.0.0.md
```

Generation refuses a run that is not `reproduced_verified` and re-hashes each
checkpoint against its run metadata. `prepare_checkpoint_release.py` names the
current `HEAD` (or `--source-commit`) as the AGPL corresponding source in every
Ultralytics archive, so build from a commit that is already pushed. The build writes one archive per run,
with `SHA256SUMS` and the manifest beside them, and audits the result. `dist/`
is not tracked. What each archive holds, and why the checkpoints ship one
archive per model rather than as one bundle, is described in the release body.

## Publish

Upload is a manual step, so that publishing stays a deliberate act. The release
is tagged `reproduced-checkpoints-v1.0.0` and titled `Reproduced checkpoints v1.0.0: fourteen detection models and five input-size variants`; the tag names the artifact kind rather
than the repository version, so a later source release can be tagged separately.
Push first, or the AGPL corresponding-source notice points at a commit GitHub
cannot serve:

```powershell
git push origin main

gh release create reproduced-checkpoints-v1.0.0 `
  (Get-ChildItem dist/releases/reproduced-checkpoints-v1.0.0/*.zip).FullName `
  dist/releases/reproduced-checkpoints-v1.0.0/SHA256SUMS `
  dist/releases/reproduced-checkpoints-v1.0.0/release-manifest.json `
  --title "Reproduced checkpoints v1.0.0: fourteen detection models and five input-size variants" `
  --notes-file dist/releases/reproduced-checkpoints-v1.0.0/RELEASE_NOTES.md
```

`Get-ChildItem` is doing real work here. PowerShell does not expand wildcards
for a native command, so passing `*.zip` directly hands `gh` one literal string
and the upload fails; expanding it first passes every archive as its own
argument. `RELEASE_NOTES.md` is deliberately not uploaded as an asset, because
`--notes-file` already puts its text in the release body.

From a POSIX shell the glob expands on its own:

```bash
gh release create reproduced-checkpoints-v1.0.0 \
  dist/releases/reproduced-checkpoints-v1.0.0/*.zip \
  dist/releases/reproduced-checkpoints-v1.0.0/SHA256SUMS \
  dist/releases/reproduced-checkpoints-v1.0.0/release-manifest.json \
  --title "Reproduced checkpoints v1.0.0: fourteen detection models and five input-size variants" \
  --notes-file dist/releases/reproduced-checkpoints-v1.0.0/RELEASE_NOTES.md
```

`gh` itself must be on `PATH`. The Windows installer adds it machine-wide, but a
terminal opened before the install keeps its old copy of `PATH`, so `gh` reads
as an unknown command until the terminal is reopened.

## Updating the release body

When the notes document changes after publication, update the body in place
without touching the tag or the assets:

```powershell
gh release edit reproduced-checkpoints-v1.0.0 `
  --notes-file docs/releases/reproduced-checkpoints-v1.0.0.md
```

## Adding runs after publication

A published release is not changed in place: its tag and assets are what
earlier downloads and the AGPL corresponding-source notices refer to. A
repository ruleset blocks updating or deleting `reproduced-checkpoints-*` tags,
so moving one is rejected by GitHub.

Release new or retrained runs under a new version instead, for example
`reproduced-checkpoints-v1.1.0`:

1. In `src/cabbage_detection/release_artifacts.py`, set the new tag, title, and
   archive-name version, and update the documents that name the tag and title; `tests/test_public_docs.py` lists those documents.
2. Write a new release body under `docs/releases/`, and add it and the new
   manifest to `configs/publication-boundary.yaml`.
3. Build the manifest and the archives with the commands above, using the new
   version in every path, then commit and push.
4. Publish with `gh release create` and the new tag.

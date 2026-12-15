# Artifact manifests

No external legacy artifact is registered as fully reproducible yet. Add one
YAML manifest per immutable artifact collection after verifying its producer,
checksum and validation status.

Minimum fields:

```yaml
artifact_id: stable-name-and-version
status: exploratory | completed | validated | frozen
producer:
  command: exact reproducible command
  git_commit: full commit SHA
inputs:
  - uri: external://logical/location
    sha256: checksum
outputs:
  - uri: external://logical/location
    sha256: checksum
validation:
  command: exact validation command
  result: pass | fail | not-run
notes: free-text limitations
```

Do not put credentials or machine-specific absolute paths in a manifest.

# Fixed Local GZSL Splits

The JSON manifests in this directory define the fixed local GZSL protocol used
by the Geocarto submission.  Each manifest records the lexicographic class
order, seen/unseen partition, and the exact relative train/test image lists.
The archived image assignments are authoritative for reproduction.

| Dataset | Manifest | Seen/Unseen | Train/Test samples |
| --- | --- | ---: | ---: |
| AID | `aid_local_gzsl_v1.json` | 24/6 | 5600/3000 |
| NWPU-RESISC45 | `nwpu_resisc45_local_gzsl_v1.json` | 35/10 | 17500/4500 |

The feature packs record the same image paths and include checkpoint,
preprocessing, text-description checksum, and tensor digest metadata.  The
manifests were produced with `scripts/write_split_manifest.py`.

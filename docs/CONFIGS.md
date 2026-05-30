# Configs And Profiles

New work should use named profiles in `configs/`.

```text
configs/atlas_local.yaml
configs/atlas_local_dinov3_vlad.yaml
configs/cappadocia.yaml
configs/san_francisco.yaml
```

`configs/atlas_local.yaml` is meant to match the current local Atlas database.
It currently points at a small zoom-15 Cappadocia AOI inside:

```text
Atlas/data/tile_db.sqlite
```

If Atlas is later used to download a different area or zoom, update this
profile before preparing features or running experiments.

`configs/atlas_local_dinov3_vlad.yaml` is the experimental low-frequency
relocalization profile for:

```text
DINOv3 SAT-493M -> VLAD -> FAISS
```

It should remain separate from `atlas_local` while the new descriptor pipeline
is being benchmarked against other candidates.

Most VNS commands accept either a config path or a profile name:

```bash
vns-inspect-dataset --config atlas_local
vns-prepare-dataset --config atlas_local
vns-run-jsbsim --config cappadocia
```

## Legacy Root Configs

These files are kept for compatibility:

```text
config.yaml
config_sf.yaml
```

Avoid adding new settings there. Add or update profiles under `configs/` instead.

## Dataset vs Experiment

Dataset configs answer:

```text
Where are tiles, features, and indexes?
```

Experiment profiles answer:

```text
How should localization run?
```

Experiment profiles live in `experiments/`; see `docs/EXPERIMENTS.md`.

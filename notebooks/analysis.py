# %% [markdown]
# # New and demolished buildings in SWISSIMAGE, learned from swissTLM3D
# A Siamese UNet marks new and demolished buildings between two flights, and every score comes from held out regions.

# %%
import time
from dataclasses import replace

import geopandas as gpd
import pandas as pd
import torch
from IPython.display import display

from src import config as cfg
from src.s1_sources.footprints import all_digitising_counts, flight_pairs
from src.s1_sources.imagery import fetch_tiles, pair_lut
from src.s1_sources.tiles import catalog
from src.s2_dataset.labels import national
from src.s2_dataset.sampling import change_anchors, make_batch
from src.s2_dataset.select import train_set, training_tiles
from src.s3_training.model import new_model
from src.s3_training.pretrain import pretrained_checkpoint
from src.s3_training.train import fold_models
from src.s4_inference.evaluate import assess, assessed_row
from src.s4_inference.outlines import building_model
from src.s4_inference.scores import held_sample
from src.s5_viz.review import plot_history, show_batch
from src.util import be_gentle, log, make_dirs, seed_everything

# %% [markdown]
# ## 1. Settings
# Everything tunable lives in the config module, and this cell only prepares folders, seeds and the device.

# %%
make_dirs()
be_gentle(gentle=cfg.GENTLE)
seed_everything(cfg.SEED)
t0 = time.time()
log("device:", cfg.DEVICE, torch.cuda.get_device_name(0) if cfg.DEVICE.type == "cuda" else "")

# %% [markdown]
# ## 2. Tiles and swisstopo listings

# %%
avail, tlm, flown = catalog()
log(f"{len(avail)} tiles with imagery, flight years {sorted(flown)}")
log("TLM releases:", sorted(tlm))

# %% [markdown]
# ## 3. swissTLM3D footprints and the flight to release pairing

# %%
counts = all_digitising_counts(tlm)
display(
    pd.DataFrame(counts)
    .fillna(0)
    .astype(int)
    .sort_index()
    .rename_axis("digitised from flight year")
)
pairs = flight_pairs(counts, avail, flown)
pair_info = {p["pair"]: p for p in pairs}
for p in pairs:
    log(f"pair {p['pair']}: TLM {p['r1']} against {p['r2']}")

# %% [markdown]
# ## 4. Change labels for the whole country

# %%
labels = national(pairs, tlm, avail)

# %% [markdown]
# ## 5. Choosing the training tiles and the region folds

# %%
tiles = training_tiles(labels)
ts = train_set(tiles, pair_info, labels)
display(
    tiles.groupby(["fold", "pair", "role"]).agg(
        tiles=("x", "size"), new=("n_new", "sum"), demolished=("n_dem", "sum")
    )
)

# %% [markdown]
# ## 6. Imagery

# %%
for p in pairs:
    fetch_tiles(ts.keys_of(p["pair"]), (p["t1"], p["t2"]), avail)
ts = replace(ts, luts={pair: pair_lut(pair_info[pair], ts.keys_of(pair)) for pair in pair_info})
log("imagery ready")

# %% [markdown]
# ## 7. Sampling and augmentation

# %%
a, b, y = make_batch(ts, ts.keys[:50], change_anchors(ts, ts.keys[:50]))
show_batch(a, b, y)

# %% [markdown]
# ## 8. Model and loss

# %%
model = new_model()
x = torch.zeros(2, 3, cfg.PATCH, cfg.PATCH, device=cfg.DEVICE)
with torch.no_grad():
    log("output:", model(x, x).shape)
log(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")

# %% [markdown]
# ## 9. Pretraining on LEVIR

# %%
pretrained = pretrained_checkpoint()
log("pretrained weights:", pretrained)

# %% [markdown]
# ## 10. Training the fold models

# %%
models, history = fold_models(ts, pretrained)
plot_history(history)

# %% [markdown]
# ## 11. Building models
# One single image UNet per fold learns from its training footprints, so the filter is trained without held out tiles.

# %%
bmodels = {f: building_model(ts, tlm, f) for f in models}
log("building models ready")

# %% [markdown]
# ## 12. Out of fold scores
# Each fold model is scored on held out tiles against the swissTLM3D labels and the register reconciled labels.

# %%
held = {
    (f, p["pair"]): assess([models[f]], bmodels[f], ts, p, held_sample(ts, f, p["pair"]), tlm)
    for f in models
    for p in pairs
}
cv = (
    pd.DataFrame({k: assessed_row(a) for k, a in held.items()})
    .T.astype(float)
    .rename_axis(["fold", "pair"])
)
display(cv.round(3))
summary = cv.groupby(level="pair").agg(["mean", "std"]).T.unstack()  # noqa: PD010
display(summary.round(3))
cv.to_csv(cfg.OUT / "cv_scores.csv")
summary.to_csv(cfg.OUT / "cv_summary.csv")
for name, part in (("detections", "det"), ("outlines", "outlines")):
    rows = [getattr(a, part).assign(fold=f, pair=pair) for (f, pair), a in held.items()]
    gpd.GeoDataFrame(pd.concat(rows, ignore_index=True), crs=2056).to_file(
        cfg.OUT / f"held_out_{name}.gpkg"
    )

# %%
log(f"total {time.time() - t0:.0f} s")

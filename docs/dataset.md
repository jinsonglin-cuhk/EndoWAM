# EndoMotion input format

## Public dataset

The loader accepts the [Hugging Face dataset](https://huggingface.co/datasets/BelieverLin22/endowam_pseudo_z60) directly. This example reads a sample on CPU without model weights.

```python
from EndoWAM.dataloader import EndoMotion

data = EndoMotion("hf://datasets/BelieverLin22/endowam_pseudo_z60", "validation")
sample = data[0]
print(len(data), sample["instruction"], sample["actions"].shape)
```

The loader reads `splits.csv` first and downloads each episode's MP4 and Parquet file when accessed. The Hub cache keeps subsequent reads on the same dataset revision. The bare repo ID `BelieverLin22/endowam_pseudo_z60` also works. To use a local copy, keep the downloaded directory structure intact.

```bash
hf download BelieverLin22/endowam_pseudo_z60 --repo-type dataset --local-dir data/EndoMotion-public
```

Pass `data/EndoMotion-public` to the loader or the evaluation command. No conversion, rotation folders or OBB files are required. The loader accepts `train`, `validation` (alias `val`) and `test`. The release reproduces the paper's split counts, but individual episode assignments may differ. The CSV uses `raw_episode_id` for original recording identity and `episode_index` for local filenames.

Each sample contains `video`, `instruction`, `actions` and `valid`. The training split returns a clip for each anchor. Evaluation reads only the current image. Neither validation nor test reads target tracks, even in the annotated layout.

## Evaluation filters

The public release includes one acquisition artifact. The only frame of `ureter_ep151` displays **No Signal**. The fallback action `[0, 0, -1]` carries no evidence of an observed maneuver. We preserve the original video, labels, IDs and split for the Table 6 counts. For offline metrics we recommend excluding this record.

| Public test selection | Episodes | Frame anchors before subsampling |
| --- | ---: | ---: |
| No filter | 51 | 90,049 |
| `--exclude-flagged` | 50 | 90,048 |

- `--exclude-flagged` reads [quality_flags.csv](https://huggingface.co/datasets/BelieverLin22/endowam_pseudo_z60/blob/main/quality_flags.csv) from the same Hub revision as the manifest or from the local data root. The file is required only for this option. Place it beside `splits.csv` or `splits.jsonl`. The loader matches `(procedure, raw_episode_id)` and excludes rows marked `exclude_from_evaluation=true`. It uses the active manifest for split membership, so a change of local file index does not change the recording identity.
- `--exclude-single-frame` skips every one-frame recording, including unflagged ones. This is an alternative for older local copies without a flags file. Combining both options excludes the union once.

Both options are off by default and apply only to offline evaluation. The loader validates the original split counts before filtering. It applies `--stride` and `--limit` to the remaining anchors. The JSON report includes the selected flags, excluded recording IDs and eligible episode count before subsampling. No training or closed-loop metric changes are implied.

```python
from EndoWAM.dataloader import EndoMotion

test = EndoMotion("hf://datasets/BelieverLin22/endowam_pseudo_z60", "test", exclude_flagged=True)
print(len(test.episodes), len(test), test.excluded_episodes)
```

## Procedure instructions

Training and offline evaluation use one [fixed instruction per procedure](../EndoWAM/config/training/endowam.py) across all frames, episodes and rotations. The dataset retains its phase annotations for analysis. The loader ignores `task_index` and does not require `meta/tasks.jsonl`.

Appendix A describes fixed instructions during closed-loop evaluation. Applying them to training is a choice for this release. The exact wording used in the original experiments has not been verified. New training runs record the instructions in `recipe.json`.

## Annotated training directory

The public release lacks the target tracks and rotated views used by Full EndoWAM. The trainer checks the layout before loading the model. For Full training, supply **already annotated and augmented** 30 fps episodes. Regenerate the action labels from the transformed tracks for each view. Only annotated training samples include `crops` and `tracked`.

### Partition before augmentation

Create `splits.jsonl` at the data root. Each line assigns one original episode. For example, three lines from a hypothetical manifest might look like this.

```json
{"procedure":"ureter","raw_episode_id":10,"split":"train"}
{"procedure":"esophagus","raw_episode_id":7,"split":"val"}
{"procedure":"ercp","raw_episode_id":24,"split":"test"}
```

Each pair of procedure and original ID must appear exactly once. Full training checks for 151 ureter, 163 esophagus and 201 ERCP episodes with 413/51/51 train/val/test assignments. These counts alone cannot verify the identities of the paper split. The authors' original split file is required for a matched run.

### Files for each rotation

```text
data/
├── splits.jsonl
└── ercp/
    └── rot000/
        ├── meta/episodes.jsonl
        ├── data/chunk-000/episode_000000.parquet
        ├── videos/chunk-000/observation.images.endoscope/episode_000000.mp4
        └── tracks/episode_000000_tracks.txt
```

Repeat the structure for the three procedures. Training reads all eight views from rot000 through rot315 in 45-degree steps for each training episode. The offline action diagnostic reads rot000 only. Chunk indices are the local episode index divided by 1,000 and rounded down.

| File | Required content |
|---|---|
| episodes.jsonl | One object per view with integer `episode_index`, original `raw_episode_id` and positive frame count `length`. All views of an original must have the same length. |
| Parquet | Ordered zero-based `frame_index` and three-component `action` in {-1, 0, 1}. The axes are bending I, bending II and insertion/retraction. |
| MP4 | Constant 30 fps with one image per Parquet row, indexed by source frame. |
| Tracks (training only) | CSV without header. Each line contains `frame_index,id,cx,cy,width,height,angle_degrees` in native pixels. Angle follows the width axis in image coordinates. Omit frames without a valid track. |

For multiple boxes the reader uses the largest by area. It clips the enclosing rectangle to the frame and resizes the crop to 64 × 64. Empty crops have a false mask. The full RGB observation is resized to 224 × 224. Video and crop offsets clamp to the last source frame. The action window starts at the anchor, with steps past the end masked out.

Each training epoch shuffles frame anchors without replacement and drops incomplete distributed batches. See [the dataset loader](../EndoWAM/dataloader/endomotion.py) for the sampling and validation logic.

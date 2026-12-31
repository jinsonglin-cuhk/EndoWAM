# EndoMotion input format

The loader consumes **already annotated and augmented** 30 fps episodes. The paper describes a detector and causal Kalman tracks, transformed oriented boxes and regenerated discrete labels. Supply those artifacts for each view. Applying an image rotation to unchanged action labels would change the task.

## Partition before augmentation

Create `splits.jsonl` at the data root. Each line assigns one original episode. For example, three lines from a hypothetical manifest might look like this.

```json
{"procedure":"ureter","raw_episode_id":10,"split":"train"}
{"procedure":"esophagus","raw_episode_id":7,"split":"val"}
{"procedure":"ercp","raw_episode_id":24,"split":"test"}
```

Each pair of procedure and original ID must appear exactly once. Full training checks for 151 ureter, 163 esophagus and 201 ERCP episodes with 413/51/51 train/val/test assignments. These counts alone cannot verify the identities of the paper split. The authors' original split file is required for a matched run. The synthetic fixture uses separate IDs and only one procedure.

## Files for each rotation

```text
data/
├── splits.jsonl
└── ercp/
    └── rot000/
        ├── meta/episodes.jsonl
        ├── meta/tasks.jsonl
        ├── data/chunk-000/episode_000000.parquet
        ├── videos/chunk-000/observation.images.endoscope/episode_000000.mp4
        └── tracks/episode_000000_tracks.txt
```

Repeat the structure for the three procedures. Training reads all eight views from rot000 through rot315 in 45-degree steps for each training episode. The offline action diagnostic reads rot000 only. Chunk indices are the local episode index divided by 1,000 and rounded down.

| File | Required content |
|---|---|
| episodes.jsonl | One object per view with integer `episode_index`, original `raw_episode_id` and positive frame count `length`. All views of an original must have the same length. |
| tasks.jsonl | One object per instruction with `task_index` and string `task`. |
| Parquet | Ordered zero-based `frame_index`, `task_index` and three-component `action` in {-1, 0, 1}. The axes are bending I, bending II and insertion/retraction. |
| MP4 | Constant 30 fps with one image per Parquet row, indexed by source frame. |
| Tracks | CSV without header. Each line contains `frame_index,id,cx,cy,width,height,angle_degrees` in native pixels. Angle follows the width axis in image coordinates. Omit frames without a valid track. |

For multiple boxes the reader uses the largest by area. It clips the enclosing rectangle to the frame and resizes the crop to 64 × 64. Empty crops have a false mask. The full RGB observation is resized to 224 × 224. Video and crop offsets clamp to the last source frame. The action window starts at the anchor, with steps past the end masked out. Instructions come from the anchor frame.

Each training epoch shuffles frame anchors without replacement and drops incomplete distributed batches. See [the loader](../EndoWAM/data.py) and [the synthetic writer](../EndoWAM/example.py) for executable examples.

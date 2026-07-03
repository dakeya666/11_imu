Place Mendeley Dog Posture raw data here:

- `df_raw.csv` — download from https://data.mendeley.com/datasets/mpph6bmn7g/1

Expected columns include: `dog_ID`, `label`, `segment_ID`, `neck_ax`, `neck_ay`, `neck_az`, etc.

Then run:

```bash
python dog/src/data/preprocess_mendeley_posture.py --sensor neck_acc
```

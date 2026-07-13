# Whistle FilterNet (optional submodule)

To use the official WhistleLabs implementation:

```bash
git submodule add https://github.com/WhistleLabs/FilterNet.git third_party/FilterNet
cd third_party/FilterNet && pip install -e .
```

The project falls back to [`dog/src/models/filternet_whistle.py`](../dog/src/models/filternet_whistle.py) `FilterNetMSCL` when the submodule is absent.

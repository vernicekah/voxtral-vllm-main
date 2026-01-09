from datasets import load_dataset, Audio
from pathlib import Path 

def load_manifest_dataset (manifest_path: str | Path):
    manifest_path = Path(manifest_path)

    ds_dict = load_dataset(
        "json",
        data_files=str(manifest_path),
        field="data",      
    )

    ds = ds_dict["train"]    # default split name is "train"

    return ds
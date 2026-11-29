def load_data(split_col="split", data_dir=None):
    from pathlib import Path
    import pandas as pd
    DATA_DIR = Path(data_dir) if data_dir is not None else next(
        (path for path in (Path("data/processed"), Path("../data/processed")) if path.is_dir()),
        None,
    )
    if DATA_DIR is None:
        raise FileNotFoundError("Could not find data/processed from the notebook working directory.")

    meta = pd.read_csv(DATA_DIR / "meta.csv")
    if split_col == "random_split":
        from scripts.random_split import attach_random_split

        meta = attach_random_split(meta, DATA_DIR / "random_split.csv")
    rnflt = pd.read_csv(DATA_DIR / "rnflt_features.csv")
    if "filename" not in meta.columns and "file" in meta.columns:
        meta = meta.rename(columns={"file": "filename"})
    if "filename" not in meta.columns or "filename" not in rnflt.columns:
        raise ValueError("meta.csv and rnflt_features.csv must contain filename (or file in meta.csv) for row alignment.")
    data = meta.merge(rnflt, on="filename", how="inner", validate="one_to_one")
    if len(data) != len(meta) or len(data) != len(rnflt):
        raise ValueError("Metadata and RNFLT feature filenames/counts do not match.")

    rnflt_columns = [column for column in rnflt.columns if column != "filename"]
    if len(rnflt_columns) != 9:
        raise ValueError(f"Expected 9 RNFLT feature columns, found {len(rnflt_columns)}.")
    feature_sets = {
        "RNFLT + age": ["age", *rnflt_columns],
        "RNFLT only (no age)": rnflt_columns,
    }
    for columns in feature_sets.values():
        data[columns] = data[columns].apply(pd.to_numeric, errors="coerce")
    labels = data["glaucoma"].astype(str).str.strip().str.lower().replace({"no": "0", "yes": "1"})
    data["label"] = pd.to_numeric(labels, errors="coerce")
    data["race"] = data["race"].astype(str).str.strip().str.lower().replace({
        "white or caucasian": "white",
        "black or african american": "black",
    })
    if data["label"].isna().any() or not data["label"].isin([0, 1]).all():
        raise ValueError("glaucoma must contain only binary 0/1 or 'yes'/'no' labels.")
    data["label"] = data["label"].astype(int)
    if split_col in data.columns:
        split_values = data[split_col].astype(str).str.strip().str.lower()
        if split_col == "random_split":
            split_values = split_values.map(
                {
                    "random_train": "train",
                    "random_val": "val",
                    "random_test": "test",
                }
            )
        else:
            split_values = split_values.replace({"validation": "val"})
        data["split"] = split_values
    elif "use" in data.columns:
        data["split"] = data["use"].astype(str).str.strip().str.lower().map(
            {"training": "train", "validation": "val", "test": "test"}
        )
    else:
        raise ValueError("meta.csv must contain split or use.")
    if data["split"].isna().any() or set(data["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Expected train, val, and test splits in the selected split column.")

    print(f"Data: {DATA_DIR.resolve()} | rows by split: {data['split'].value_counts().to_dict()}")
    print(f"RNFLT predictors: {rnflt_columns}")
    print(f"Missing feature values: {int(data[[*feature_sets['RNFLT + age']]].isna().sum().sum())}")
    print(data.head())
    return data, feature_sets
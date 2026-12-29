def prepare_esg_dataset(seed: int = 42):
    """Loads ESGBERT E/S/G datasets safely and creates deterministic train/val/test splits."""
    subsets = [
        ("ESGBERT/environmental_2k", "Environmental"),
        ("ESGBERT/social_2k", "Social"),
        ("ESGBERT/governance_2k", "Governance"),
    ]
    all_parts = []

    for ds_name, label_str in subsets:
        ds = load_dataset(ds_name)
        base_split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]

        # Metin ve etiket sütunlarını esnek yakala
        text_col = "text" if "text" in base_split.column_names else base_split.column_names[0]
        label_col = "label" if "label" in base_split.column_names else None

        if label_col is not None:
            pos_part = base_split.filter(
                lambda x: str(x[label_col]).strip() in {"1", "True", "true", label_str}
            )
            # Filtre boş dönerse tüm satırları al ki veri seti 0 örnek kalmasın
            if len(pos_part) == 0:
                pos_part = base_split
        else:
            pos_part = base_split

        formatted = pos_part.map(
            lambda x: {"text": str(x[text_col]), "target": label_str},
            remove_columns=pos_part.column_names,
        )
        all_parts.append(formatted)

    merged = concatenate_datasets(all_parts).shuffle(seed=seed)

    # %70 train, %15 validation, %15 test ayrımı
    train_test = merged.train_test_split(test_size=0.30, seed=seed)
    val_test = train_test["test"].train_test_split(test_size=0.50, seed=seed)

    return DatasetDict({
        "train": train_test["train"],
        "validation": val_test["train"],
        "test": val_test["test"],
    })
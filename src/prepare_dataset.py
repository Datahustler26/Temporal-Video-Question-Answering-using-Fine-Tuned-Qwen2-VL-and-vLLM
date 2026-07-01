from pathlib import Path

import pandas as pd
# pyrefly: ignore [missing-import]
from datasets import load_dataset
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {"id", "data_source", "video", "URL", "question_type", "question", "answer"}
EXPORT_COLUMNS = ["id", "video", "URL", "question_type", "topic", "question", "answer", "prompt", "target"]


def build_prompt(row: pd.Series) -> str:
    question = str(row.get("question", "")).strip()
    if "options:" in question.lower():
        return (
            "You are answering a video question.\n"
            f"Question: {question}\n"
            "Answer with the correct option letter and the full option text."
        )
    return f"Question: {question}\nAnswer briefly."


def prepare_dataset(output_dir: str = "data", sample_size: int = 300, test_size: float = 0.2):
    dataset = load_dataset("jylins/videomarathon", split="train")
    df = dataset.to_pandas()

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

    df["topic"] = df["question_type"].apply(
        lambda x: str(x).split("/")[0] if pd.notna(x) else "unknown"
    )
    df["prompt"] = df.apply(build_prompt, axis=1)
    df["target"] = df["answer"].fillna("").astype(str)

    mc_dataset = df[df["question_type"].astype(str).str.contains("mc", case=False, na=False)]
    sample_dataset = mc_dataset.sample(n=min(sample_size, len(mc_dataset)), random_state=42)
    train_df, test_df = train_test_split(sample_dataset, test_size=test_size, random_state=42)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_df[EXPORT_COLUMNS].to_csv(output_path / "train.csv", index=False)
    test_df[EXPORT_COLUMNS].to_csv(output_path / "test.csv", index=False)

    return train_df, test_df


if __name__ == "__main__":
    prepare_dataset()
    print("Dataset preparation completed.")

# Test the pandas loading instruction
import pandas as pd
df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"First few rows:")
print(df.head())
print(f"\nLabel distribution:")
print(df["Label"].value_counts())

# Create balanced dataset
def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])
    return balanced_df

balanced_df = create_balanced_dataset(df)
print(f"\nBalanced dataset:")
print(balanced_df["Label"].value_counts())

# Convert labels to integers: ham=0, spam=1
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
print(f"\nEncoded labels:")
print(balanced_df["Label"].value_counts())

# Split data into train/validation/test sets
def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]
    return train_df, validation_df, test_df

train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
print(f"\nData split:")
print(f"Train: {len(train_df)} samples")
print(f"Validation: {len(validation_df)} samples") 
print(f"Test: {len(test_df)} samples")

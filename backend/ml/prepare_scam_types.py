import pandas as pd
import re

# Load the original Excel dataset without discarding
# rows that have missing values in individual columns.
df = pd.read_excel(
    "ml/data/phishing_nlp_dataset.xlsx",
    dtype=str,
    keep_default_na=False
)

print("Original spreadsheet shape:", df.shape)
print("Original columns:", df.columns.tolist())

# Recognize the six documented category labels
# when they appear at the end of a tab-separated record.
pattern = re.compile(
    r"(?:^|\t)\s*(phishing|malware|scareware|baiting|pretexting|not-malicious)\s*$",
    re.IGNORECASE
)

records = []
message_parts = []

# Reconstruct records from spreadsheet cells.
for row in df.itertuples(index=False, name=None):

    # Combine non-empty cells in the current row.
    row_text = "\t".join(
        str(cell).strip()
        for cell in row
        if str(cell).strip()
    )

    # Handle messages that span multiple lines.
    for line in row_text.splitlines():
        line = line.strip()

        if not line:
            continue

        match = pattern.search(line)

        if match:
            # Extract the category from the end of the line.
            label = match.group(1).lower()

            # Extract message content preceding the label.
            message_parts.append(
                line[:match.start()].strip()
            )

            message = "\n".join(message_parts).strip()

            if message:
                records.append({
                    "Corpus": message,
                    "Labels": label
                })

            message_parts = []

        else:
            message_parts.append(line)

# Create a properly structured dataset.
data = pd.DataFrame(
    records,
    columns=["Corpus", "Labels"]
)

# Remove empty and duplicate messages.
data = data[data["Corpus"].str.strip() != ""]
data = data.drop_duplicates(subset=["Corpus", "Labels"])

# Display the recovered dataset information.
print("\nRecovered dataset shape:", data.shape)

print("\nCategory counts:")
print(data["Labels"].value_counts())

print("\nTotal categories:", data["Labels"].nunique())

print("\nUnmatched trailing lines:", len(message_parts))

print("\nSample recovered records:")
for _, row in data.head(5).iterrows():
    print(row["Labels"], repr(row["Corpus"][:100]))

# Save the corrected CSV.
data.to_csv(
    "ml/data/scam_types_corrected.csv",
    index=False
)

print("\nSaved ml/data/scam_types_corrected.csv")
# ============================================
#  JSON Abstract Classification – Analysis & Viz
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------
# Load JSON or fallback to Iris
# --------------------------------------------
try:
    file_path = input("Enter the path to your JSON file (or press Enter for sample Iris data): ").strip()

    if file_path:
        df = pd.read_json(file_path)
        print(f"\n✅ Loaded JSON dataset from: {file_path}")
    else:
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))
        print("\n✅ Using built-in Iris dataset.")

    # Preview
    print("\n--- First 5 Rows ---")
    print(df.head())

    # Structure & missing values
    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Fill numeric NaNs with mean
    if df.isnull().values.any():
        num_cols = df.select_dtypes(include=[np.number]).columns
        if not num_cols.empty:
            df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
        # Fill missing text with "Unknown"
        obj_cols = df.select_dtypes(include=['object']).columns
        for c in obj_cols:
            df[c] = df[c].fillna("Unknown")
        print("⚠️  Missing values handled (numeric filled with mean, text with 'Unknown').")

except FileNotFoundError:
    print("❌ ERROR: File not found — check path.")
    exit()
except ValueError as ve:
    print("❌ ERROR: JSON parse failed:", ve)
    exit()
except Exception as e:
    print("❌ Unexpected error:", e)
    exit()

# --------------------------------------------
# Basic Data Analysis
# --------------------------------------------
print("\n============================================")
print("            BASIC DATA ANALYSIS")
print("============================================")

print("\n--- Descriptive Statistics ---")
print(df.describe(include='all'))

# Detect categorical & numeric columns
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Grouping example: if both exist
if cat_cols and num_cols:
    grouped = df.groupby(cat_cols[0])[num_cols[0]].mean()
    print(f"\n--- Mean of '{num_cols[0]}' grouped by '{cat_cols[0]}' ---")
    print(grouped)

print("\n--- Insights ---")
if 'Label' in df.columns:
    label_counts = df['Label'].value_counts()
    print("• Label distribution:")
    print(label_counts)
else:
    print("• Explore describe() output for numeric patterns or skew.")

# --------------------------------------------
# Visualizations
# --------------------------------------------
sns.set(style="whitegrid")

# Case 1: If dataset has Label & text (like your JSON)
if 'Label' in df.columns and 'Abstract' in df.columns:
    # 1. Bar chart – count of abstracts per label
    plt.figure(figsize=(5,4))
    sns.countplot(x='Label', data=df, palette='coolwarm')
    plt.title('Count of Abstracts by Label')
    plt.xlabel('Label')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()

    # 2. Pie chart – class proportion
    plt.figure(figsize=(5,5))
    df['Label'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=['#66b3ff','#99ff99'],
        startangle=90
    )
    plt.title('Label Distribution')
    plt.ylabel('')
    plt.tight_layout()
    plt.show()

    # 3. Histogram – length of abstracts
    df['abstract_len'] = df['Abstract'].str.len()
    plt.figure(figsize=(6,4))
    plt.hist(df['abstract_len'], bins=30, color='skyblue', edgecolor='black')
    plt.title('Distribution of Abstract Length')
    plt.xlabel('Abstract Length (characters)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    # 4. Bar chart – top 10 DOIs by abstract count
    if 'DOI' in df.columns:
        top_doi = df['DOI'].value_counts().nlargest(10)
        plt.figure(figsize=(8,4))
        sns.barplot(x=top_doi.values, y=top_doi.index, palette='magma')
        plt.title('Top 10 DOIs by Number of Abstracts')
        plt.xlabel('Count')
        plt.ylabel('DOI')
        plt.tight_layout()
        plt.show()

# Case 2: If fallback Iris dataset is used
elif len(num_cols) >= 2:
    # Original numeric-based plots
    plt.figure(figsize=(7,4))
    plt.plot(df.index, df[num_cols[0]].cumsum(), label=f'Cumulative {num_cols[0]}', color='blue')
    plt.title(f'Cumulative {num_cols[0]} Over Samples')
    plt.xlabel('Sample Index')
    plt.ylabel(f'Cumulative {num_cols[0]}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    if cat_cols:
        plt.figure(figsize=(6,4))
        sns.barplot(x=cat_cols[0], y=num_cols[0], data=df, ci=None, palette='viridis')
        plt.title(f'Average {num_cols[0]} by {cat_cols[0]}')
        plt.xlabel(cat_cols[0])
        plt.ylabel(num_cols[0])
        plt.tight_layout()
        plt.show()

    plt.figure(figsize=(6,4))
    plt.hist(df[num_cols[1]], bins=15, color='skyblue', edgecolor='black')
    plt.title(f'Distribution of {num_cols[1]}')
    plt.xlabel(num_cols[1])
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6,4))
    if cat_cols:
        sns.scatterplot(
            x=num_cols[0],
            y=num_cols[1],
            hue=cat_cols[0],
            data=df,
            palette='deep'
        )
        plt.legend(title=cat_cols[0])
    else:
        plt.scatter(df[num_cols[0]], df[num_cols[1]], c='purple', alpha=0.7)
    plt.title(f'{num_cols[0]} vs {num_cols[1]}')
    plt.xlabel(num_cols[0])
    plt.ylabel(num_cols[1])
    plt.tight_layout()
    plt.show()
else:
    print("\n⚠️  Dataset does not have enough numeric or categorical features for standard plots.")

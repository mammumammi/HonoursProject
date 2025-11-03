import pandas as pd

df = pd.read_csv("job.csv", on_bad_lines='skip')

columns_needed = ["Job Title","Key Skills"]
df=df[columns_needed]

df.dropna(subset=["Job Title","Key Skills"], inplace=True)

df["Job Title"]= df["Job Title"].str.strip().str.lower()
df["Key Skills"]=df["Key Skills"].str.strip().str.lower()

df.drop_duplicates(subset=["Key Skills","Job Title"],inplace=True)

df["Key Skills"] = df["Key Skills"].str.replace(r"[^a-zA-z0-9, ]","",regex=True)
df["Key Skills"] = df["Key Skills"].str.replace(r"\s+"," ",regex=True)

df.to_csv("clean_jobs.csv",index = False)

print("Cleaning Completed")
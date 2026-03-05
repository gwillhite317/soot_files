import pandas as pd

in_path = r"C:\Users\mowma\Downloads\soot_STAQS_20260212_582d0e3e665f312e6e57a44eb6bc85d9\soot_STAQS_20260212_582d0e3e665f312e6e57a44eb6bc85d9_CSV.csv"
out_path = r"C:\Users\mowma\Downloads\soot_trimmed.csv"

# pick the columns you actually need
cols = ["Time_Mid", "Altitude_m_MSL", "Ozone_ppbv"]  # edit names to match your file

df = pd.read_csv(in_path, usecols=cols)

# clean common missing-value conventions you mentioned earlier
df = df.replace(-9999, pd.NA)
df = df.dropna(subset=["Ozone_ppbv"])  # and subset of x col too if needed

df.to_csv(out_path, index=False)

print(df.shape, "saved to", out_path)

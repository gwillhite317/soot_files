from __future__ import annotations
import os
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

from converting.icart_reader_v2 import ICARTTReader

folder = Path("C:/Users/mowma/Downloads/soot_STAQS_20260212_582d0e3e665f312e6e57a44eb6bc85d9")

file_paths = []
for entry in os.scandir(folder):
    if entry.is_file():
        file_paths += [entry.path]

format = '%Y,%m,%d'
        
combined_df = pd.DataFrame()
for file in file_paths:
    r = ICARTTReader(file)
    df = r.read_table()
    meta = r.read_metadata()
    vars_ = r.read_variable_defs()
    
    #find start date/time (only first 3 values)
    s = meta.get("date_info").split(',')
    s = ','.join(s[0:3])
    s = s.replace(" ", "")
    
    start_date = datetime.strptime(s, format)
    start_time = timedelta(seconds = int(meta.get("seconds")))
    start_datetime = start_date + start_time
    
    #find columns that have UTC seconds (Start_UTC, Seconds_UTC, etc.)
    time_columns = [col for col in df.columns if "UTC" in col.upper()]
    
    #create new column with full date listed
    for col in time_columns:
        new_col_name = col.replace("UTC", "Datetime")
        df[new_col_name] = start_datetime + pd.to_timedelta(df[col], unit = "s")
    
    #some data types have Time instead of UTC
    new_time_columns = []
    if len(time_columns) == 0:
        new_time_columns = [col for col in df.columns if "TIME" in col.upper()]
    
    for col in new_time_columns:
        column = col.title()
        new_col_name = column.replace("Time", "Datetime")
        df[new_col_name] = start_datetime + pd.to_timedelta(df[col], unit = "s")
   
    #combine dataframes
    combined_df = pd.concat([combined_df, df], ignore_index = True)

    

out_path = Path(f"{folder}.csv")
csv_path = combined_df.to_csv(out_path)
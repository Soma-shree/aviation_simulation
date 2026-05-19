import os
import glob
import pandas as pd
import sqlite3
from utils import clean_chunk

DATA_FOLDER = r'D:\Aviation_Simulation\data\raw'
DB_PATH = r'D:\Aviation_Simulation\db\aviation.db'

CHUNK_SIZE = 2000


def process_file(filepath, conn):
    print(f"\nProcessing: {os.path.basename(filepath)}")

    for i, chunk in enumerate(pd.read_csv(filepath, chunksize=CHUNK_SIZE)):
        chunk = clean_chunk(chunk, filepath)

        # SQLite
        chunk.to_sql("hydraulic_data", conn, if_exists="append", index=False)

        # Parquet (safe chunk storage)
        chunk.to_parquet(
             f"data/processed/{os.path.basename(filepath)}_chunk{i}.parquet",
             index=False
        )
        
def main():
    conn = sqlite3.connect(DB_PATH)

    files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))

    for file in files:
        process_file(file, conn)

    conn.close()
    print("\n Pipeline completed safely!")


if __name__ == "__main__":
    main()
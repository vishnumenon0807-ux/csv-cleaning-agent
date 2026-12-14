"""Write data/orders_clean.csv and data/orders_messy.csv.

Usage: python data/make_messy.py --rows 500 --seed 7
The generator lives in csv_cleaning_agent/sample_data.py so the web UI can use it too.
"""
from csv_cleaning_agent.sample_data import *  # noqa: F401,F403
from csv_cleaning_agent.sample_data import main

if __name__ == "__main__":
    main()

#!/bin/sh
cd "$(dirname "$0")"
python3 -m pip install -r requirements_app.txt -r 03_CODE/requirements.txt
python3 -m streamlit run app.py

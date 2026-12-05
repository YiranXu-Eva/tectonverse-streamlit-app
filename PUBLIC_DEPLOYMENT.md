# TectonVerse AI public deployment

This bundle contains the current NetCDF-only reviewer app, its palette registry,
and five small, source-attributed real-data examples. It does not contain an API
key. The visual analysis and candidate selection logic are the same as the local
prototype.

## Streamlit Community Cloud

1. Publish this folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select
   `app.py` as the entry point. Select Python 3.12.
3. The platform reads `environment.yml`, which installs matching GMT 6.7 and
   PyGMT 0.19 from conda-forge. Do not add a competing requirements.txt.
4. In Advanced settings → Secrets, add a root-level TOML value
   `OPENAI_API_KEY = "your real key"`. Never commit that value to GitHub.
5. Launch the app, run one NOAA and one EarthScope example, and copy its
   `https://…streamlit.app` address into the website AI launch links.

The public app uses the owner's OpenAI API key for visitors' requests. Set a
project spending limit and consider restricting access while reviewing.
Community Cloud resource limits may affect large uploaded grids; the five
bundled examples are small.

## Docker fallback

The Dockerfile uses the same conda environment and is suitable for a hosting
service that runs Docker and supports a secret `OPENAI_API_KEY`. It listens on
`PORT` when the host supplies one, otherwise port 8501.

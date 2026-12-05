FROM mambaorg/micromamba:2.8.1

WORKDIR /app
COPY --chown=$MAMBA_USER:$MAMBA_USER . /app
RUN micromamba install -y -n base -f /app/environment.yml && micromamba clean --all --yes

ENV PYTHONUNBUFFERED=1
ENV PYGMT_USE_EXTERNAL_DISPLAY=false
EXPOSE 8501
CMD ["/bin/sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]

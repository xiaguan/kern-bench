FROM kern-dev:latest
COPY --from=cuda / /usr/local/cuda-13.5/
COPY --from=pyenv / /opt/venv/
COPY kern kern-serve /usr/local/bin/
# Each CUDA module is compiled independently. Stabilize symbols and host ABI probe padding.
ENV NVCC_PREPEND_FLAGS="-frandom-seed=24301 -Xcompiler=-ftrivial-auto-var-init=zero"
ENV PY=/opt/venv/bin/python KERN=/usr/local/bin/kern KERN_LOOP_WEIGHTS=/weights/Inkling-2-Mini \
    KERN_LOOP_SMOKE_REF=/refs/smoke.parquet HOME=/tmp/home UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
ENTRYPOINT []
CMD ["bash"]

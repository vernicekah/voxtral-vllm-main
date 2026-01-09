FROM vllm/vllm-openai:v0.8.5

USER root

RUN apt-get update -y && apt-get upgrade -y

# Remove the preinstalled vllm to avoid placeholder conflicts
RUN pip uninstall -y vllm

# Reinstall with audio extras
RUN pip install --no-cache-dir "vllm[audio]==0.11.0"

# remove package that causes the CVEs
# RUN apt remove -y linux-libc-dev

# remove/upgrade python packages to clear CVEs
WORKDIR /voxtral-vllm
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt
# RUN python3 -m pip uninstall -y ray pip

RUN pip install --upgrade "mistral-common[audio]"
RUN pip install -U transformers

# create a /.cache folder explicitly to prevent the creation of it during the OCP cluster level, causing error
RUN mkdir -p /.cache && chmod 777 /.cache

WORKDIR /voxtral-vllm
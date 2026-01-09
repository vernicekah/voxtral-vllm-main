# Voxtral vLLM
This is a basic repository to spin up voxtral using vllm

# Getting Started

## Build the docker image
Run the following command
```shell
docker-compose build
```

## To spin up voxtral
Look at the `docker-compose.yaml` file, make necessary changes to the mount path then run the following command
```shell
docker-compose up
```
Might need to wait a while for the model to be served

## To test run using client code
Refer to `src/audio_constraint_gen.py` for test prompt and how to make API calls to the Voxtral model  

You can either enter the docker container and execute client code or just run it locally.  

To run inside the container, make sure the model call the url of `voxtral-vllm:8000` and your dataset is from the mounted path
```shell
docker exec -it voxtral-vllm bash
# inside the container
python3 src/audio_constraint_gen.py
```
   
To run outside the container, make sure the model call the url of `localhost:8000` and your dataset is from the local path
```shell
python3 src/audio_constraint_gen.py
```
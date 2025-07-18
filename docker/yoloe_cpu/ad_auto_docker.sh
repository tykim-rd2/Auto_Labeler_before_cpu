#!/bin/bash 
docker run -it -d --ipc=host --gpus all \
  -v /home/tykim/workspace/DATA/:/DATA/ \
  -v /home/tykim/workspace/DATA53/:/DATA53/ \
  -v /home/tykim/workspace/project/Auto_Labeler/:/Auto_Labeler \
  --name Advance_label_test \
  -p 8000:8000 \
  pytorch/pytorch:2.7.1-cuda11.8-cudnn9-devel

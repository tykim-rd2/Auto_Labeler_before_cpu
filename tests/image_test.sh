#AWS test
# curl -X POST -H "Content-Type: application/json" -d '{
# 	"imageId": "image-0",
# 	"imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe09246.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYOC5Y6GOR%252F20250710%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250710T002246Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjEKj%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEaCXVzLWVhc3QtMSJIMEYCIQDmlDglNE%252B9TXAQ7onsi45Aqm0t9qDFH2yNCuIyEW%252BC2QIhAKG5AIoBLVP7pMmyjizfzjVnL1%252BSOlJPA3nh%252FlUMd13JKsUFCLH%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEQABoMOTgyNTM0Mzg0NjI0IgzOW84OfaShBPYfmNAqmQU09VJyDblkpANOMhH9ja75kTVET1Me1MRYDSCAgxVUfUPHqFy1RcNQvZYfYkUVSiAISDY%252FxqXNlA7QTGvzZvP%252Br1zfbiqB%252Fc4d05tp%252FpvMG62tWPcwRfNdnNEcbH6C%252F5wKqqBo7kmHEm3RxdJ5tBAlf%252FkG0KaxAf5ynHtARsrZvT3C4Tccka2gteOMnclHdPmKVvo6zDJ4zzfypHn88MB%252BCQiErhTM4vSX%252FLzwY03yA21r0YFtbrixSwBR2o8gJC2n%252F6Wd0BCvk%252Bz6V8YY4g%252Btn2rT41LSuawxBNa%252BSGX6drYNMMgqtkP8tZlfYb0fvJpehspB2MEgClyDr2dROZkYTfcpQUJpgQGUHr9erH564zF1AVPJ1OSBi7OhrtBpcirG0AMec2INJN2FjeQaEdqlaspgArE2vO0T3A3cVzjVW%252FeqTqR8Ur1M9zvJj%252BHcPOJdGFYwEt34wgy1sQcXc0WHSonXZQvuU%252BcGY100Y%252FL4ff9LvH5h%252Bfg5fU01etkqenFvKceww05%252Bi%252BQw8B4zlFkXiKmFsxtOv0C1C47BbXbTEoXqyLjHHIfpcNgsabUZBFvGbs%252BYIUZBO8AKeUi8k6eybysa4VHM85z8q%252BlYrl91Nds2qSAjdGM5eSKBJnPmB31ZrcIrxlbME0GYMZkCgoglnOZyTazICYu4RTB1Q5TxP2NsXtQKgVfWTTKS5xhVrofv1hXNjh27HKw5Hi6MjBCQm5yTmqomDZ6iDI8WH0vgoD6qA5DnU%252BNAlF7xi%252FTgb2C%252FrI3MPC7cVsCP2az6f9zPqDh8Gpxua4vxHWfifGBl4SaSdHgVnmBJBVoX45Nkzr78pdFxsPvP%252F8zCp2z8ArtvKvRWJIZzZ9b%252Bxt8vtDIx2INl8LomseTIrTD9grzDBjqwARp6sh5ia8E5vSYpc7ex6PaSNh%252FSM6yYpMmw0DmB7m%252BcZYe8SJdUYPezh6OzQZXukx46CPgjXR%252FNPdRod5YFOV5FKZSo%252FPPcAjDgsGTLjBV%252BheBaibzcU58N3UStmmUv0zGNBovBKWDqNvEEuvl5AU5Ln2%252Bfo2Th7F1b4rTbM0ZUhkGpFhF98tcfLmD%252BJJl%252Fx5DVMcdC9NF2Jz2T6ala6DDQyqaLbnH9IkWxwl6gjcQg%26X-Amz-Signature%3D3f5f68aef8873e76f5660dfdb9a6357e86764db093211bebf644f1a2e1813930%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
# 	"classes" : ["tree", "unpaved", "other"],
# 	"shapes": [],
# 	"marks": [],
# 	"imageWidth": 640,
# 	"imageHeight": 480
# }
# ' http://dal.daedongai-mlops.com/api/v2/image/inference/shapes

# #local test yolo
# curl -X POST -H "Content-Type: application/json" -d '{
# 	"imageId": "image-0",
# 	"imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe09246.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYOC5Y6GOR%252F20250710%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250710T002246Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjEKj%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEaCXVzLWVhc3QtMSJIMEYCIQDmlDglNE%252B9TXAQ7onsi45Aqm0t9qDFH2yNCuIyEW%252BC2QIhAKG5AIoBLVP7pMmyjizfzjVnL1%252BSOlJPA3nh%252FlUMd13JKsUFCLH%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEQABoMOTgyNTM0Mzg0NjI0IgzOW84OfaShBPYfmNAqmQU09VJyDblkpANOMhH9ja75kTVET1Me1MRYDSCAgxVUfUPHqFy1RcNQvZYfYkUVSiAISDY%252FxqXNlA7QTGvzZvP%252Br1zfbiqB%252Fc4d05tp%252FpvMG62tWPcwRfNdnNEcbH6C%252F5wKqqBo7kmHEm3RxdJ5tBAlf%252FkG0KaxAf5ynHtARsrZvT3C4Tccka2gteOMnclHdPmKVvo6zDJ4zzfypHn88MB%252BCQiErhTM4vSX%252FLzwY03yA21r0YFtbrixSwBR2o8gJC2n%252F6Wd0BCvk%252Bz6V8YY4g%252Btn2rT41LSuawxBNa%252BSGX6drYNMMgqtkP8tZlfYb0fvJpehspB2MEgClyDr2dROZkYTfcpQUJpgQGUHr9erH564zF1AVPJ1OSBi7OhrtBpcirG0AMec2INJN2FjeQaEdqlaspgArE2vO0T3A3cVzjVW%252FeqTqR8Ur1M9zvJj%252BHcPOJdGFYwEt34wgy1sQcXc0WHSonXZQvuU%252BcGY100Y%252FL4ff9LvH5h%252Bfg5fU01etkqenFvKceww05%252Bi%252BQw8B4zlFkXiKmFsxtOv0C1C47BbXbTEoXqyLjHHIfpcNgsabUZBFvGbs%252BYIUZBO8AKeUi8k6eybysa4VHM85z8q%252BlYrl91Nds2qSAjdGM5eSKBJnPmB31ZrcIrxlbME0GYMZkCgoglnOZyTazICYu4RTB1Q5TxP2NsXtQKgVfWTTKS5xhVrofv1hXNjh27HKw5Hi6MjBCQm5yTmqomDZ6iDI8WH0vgoD6qA5DnU%252BNAlF7xi%252FTgb2C%252FrI3MPC7cVsCP2az6f9zPqDh8Gpxua4vxHWfifGBl4SaSdHgVnmBJBVoX45Nkzr78pdFxsPvP%252F8zCp2z8ArtvKvRWJIZzZ9b%252Bxt8vtDIx2INl8LomseTIrTD9grzDBjqwARp6sh5ia8E5vSYpc7ex6PaSNh%252FSM6yYpMmw0DmB7m%252BcZYe8SJdUYPezh6OzQZXukx46CPgjXR%252FNPdRod5YFOV5FKZSo%252FPPcAjDgsGTLjBV%252BheBaibzcU58N3UStmmUv0zGNBovBKWDqNvEEuvl5AU5Ln2%252Bfo2Th7F1b4rTbM0ZUhkGpFhF98tcfLmD%252BJJl%252Fx5DVMcdC9NF2Jz2T6ala6DDQyqaLbnH9IkWxwl6gjcQg%26X-Amz-Signature%3D3f5f68aef8873e76f5660dfdb9a6357e86764db093211bebf644f1a2e1813930%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
# 	"classes" : ["tree", "unpaved", "other"],
# 	"shapes": [],
# 	"marks": [],
# 	"imageWidth": 640,
# 	"imageHeight": 480ls
# }
# ' http://172.16.62.53:8000/api/v2/image/inference/shapes


#local test sam
# curl -X POST -H "Content-Type: application/json" -d '{
# 	"imageId": "image-0",
# 	"imageUrl": "/home/tykim/workspace/project/Auto_Labeler/tests/proxy.jpg",
# 	"classes" : ["tree"],
# 	"points": [[100, 100]],
# 	"bbox": [100, 100, 200, 200]
# }
# ' http://172.16.62.53:8000/api/v3/sam/inference/


# # local test sam
# # 이미지를 base64로 인코딩
# IMAGE_BASE64=$(base64 -w 0 /home/tykim/workspace/project/Auto_Labeler/tests/proxy.jpg)

# curl -X POST -H "Content-Type: application/json" -d "{
# 	\"image\": \"$IMAGE_BASE64\",
# 	\"points\": [{\"x\": 100, \"y\": 100}],
# 	\"boxes\": []
# }" http://172.16.62.53:8000/api/v3/sam/inference/


#local test yolo
# curl -X POST -H "Content-Type: application/json" -d '{
# 	"imageId": "image-0",
# 	"imageUrl": "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
# 	"classes" : ["tree"],
# 	"shapes": [],
# 	"marks": [],
# 	"points": [[200,200],[500,500], [700, 700]],
# 	"imageWidth": 640,
# 	"imageHeight": 480
#   }' http://172.16.62.23:8000/api/v3/sam/inference/

curl -X POST -H "Content-Type: application/json" -d '{
	"imageId": "image-0",
	"imageUrl": "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
	"classes" : ["object"],
	"shapes": [],
	"marks": [],
	"points": [[10, 10]],
	"imageWidth": 640,
	"imageHeight": 480
  }' http://172.16.62.23:8000/api/v3/sam/inference/




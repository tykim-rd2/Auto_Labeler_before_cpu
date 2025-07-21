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
curl -X POST -H "Content-Type: application/json" -d '{
	"imageId": "image-0",
	"imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Fextracted_unpaved_test_v1%2Fframe_00009.png%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYFQKC7BUE%252F20250721%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250721T063522Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjELf%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEaCXVzLWVhc3QtMSJGMEQCIGIOT5VnGSY6UjjS7ip5DCFAeSnk5DGvvTeiS7Cdaq%252FhAiBhlnFjpFl2h1WLGI13QzLefYQx5HMKdmO%252BHkmDuV%252BGJyrFBQjP%252F%252F%252F%252F%252F%252F%252F%252F%252F%252F8BEAAaDDk4MjUzNDM4NDYyNCIM9rkjg8jkcst9a3LFKpkFUfAZXoA9ZtX3lyaOSpIzTphjeNI1zz22RL0kK2ayssCkDsWE6eEJu5A1pMpfZd3rFAGkptNCCP7qla86yOarlssvTeDmCPgSYYjCs%252Fvc9EPVIpVojmOzT7ehjz1G%252FY6skdQ0dwHiH0snZ4HqRnrvTh%252FSA9eBC%252BwBwlI0iR7vl%252FpHvv3ERf4HGbnBvsRzAXUfhjeKHXZvq7TFqDjlkJE9%252FW%252FldQqEUsHWRq%252FdVEjvC41sPw19aAGn6AaPmgJTGA871M6DEkDTaBDvO%252B7tcvneqp6TqWhnyTftQ6OVTAMR9nQg0dmes09oX6ooTXCHwJ8ZuaSsSDN37NvFDe10DE1%252FJDlyhXQbHzkprAqjFFpsv7YPuHz1DAgu9pPkFFFiYNQ8NUjY5yn2wX8qWk6ckGquOM8ADU%252Fd3BGznTjMsEBcBjgDtf34ZYoU9GPemVho7Mxmm%252FL39woDnUPQ%252FpJ49YlgSZhbstJb07MX%252BYKxPQVuZH9k960Z%252Fw75lrvxfdBh4upfqZTMNm2jBPdiIz%252B3XIxrLx4a9VcOWRI%252FxPPjKFBeHwyT9lDDpKK5zkwqyHQZnUk6YVlVlZuf7s1ZTJOumHwn8f9o0hSwPC1KkbEq%252FKTjqlUynUF0esYxjNdOPYgsbD3HOS490z%252F3XrcbC47j%252BMKqg2Lw6zNbgWjyeK166%252FD0gS1DLQzgijVKGAv1uWAGRvzZMwht973mjPlSFZ1kzYTUktLBEi71Ttr41ctRX3LPeqy%252BkIazC5GGZwFLC8yZpeAGYpKPVy8ipqd7M6oF%252F6sdtiheF%252FgbWewh39C4CHoLqeSX4NGNViHzaddk3hiZWAc4jX4JyzsCrnhg6pdK5O5Pc8dXXZLFD1ySlaLO8VozsNs0%252BRnQKTvKPAswybT3wwY6sgFLQmPLLq%252BDhPL%252Fo6geT4dVvHkoW8BvQqeSNCaXzt1tLhfXB4KBwrBJwEqKWgtGFYCmVJ6Hnab%252FNYoIoBzqgD3J0CfWKIm4Tqp8yKzW7CeiVbAcLAW8XndAiq73efR6nNqeyU2LrzijLSf1XX5mZt22bZZfZ5K2drWiSIq4Cj6mdotFZd8bfc9no5%252BUvZlm5maFwMfg5C%252BQbCBm7PxXUqr1NJQa485R%252F1VJnpTvVTnQSGYN%26X-Amz-Signature%3Dd3b1f848c9c37ab737a4bb4946e8c8ba6fbcc04e8581a976dcf50a1fee52c648%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
	"classes" : ["tree"],
	"shapes": [],
	"marks": [],
	"points": [[100,100]],
	"imageWidth": 640,
	"imageHeight": 480
  }' http://172.16.62.53:8000/api/v3/sam/inference/
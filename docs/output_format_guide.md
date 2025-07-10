{
  # 화면에 로드 되는 이미지의 번호 'image-' + '0~9'
	"imageId": "image-0",
  # 실제 이미지의 URL
	"imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe09246.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYD3ZCGP3G%252F20250616%252Fus-east-2%252Fs3%252Fawt",
  # 도형 (사각형, 다각형) 객체들 배열
	"shapes": [
		{
      # UUID 로 생성된 객체의 ID
			"id": "3C9byybYsKLqhsFhHQiTN",
      # 객체 유형
			"type": "polygon",
      # 객체의 클래스 ID
			"classId": "drivable_area",
      # 객체의 클래스명 (보통 ID와 동일)
			"className": "drivable_area",
      # 객체 포인트 배열
			"points": [
				{
					"x": 179.08834923930007,
					"y": 343.45477666888104,
          # 화면에서 쓰는 코드 - 점 하이라이트 여부 확인
					"isHighlighted": false,
					# 화면에서 쓰는 코드 - 점 선택 여부 확인
					"isSelected": false
				},
				...
			],
			# 화면에서 쓰는 코드 - 완성된 객체여부 확인
			"isClosed": true
		},
		{
			"id": "wrZJl9chEPht9doaOpuqP",
			"type": "polygon",
			"classId": "drivable_area",
			"className": "drivable_area",
			"points": [
				{
					"x": 1.0809314828259438,
					"y": 165.4473589124069,
					"isHighlighted": false,
					"isSelected": false
				},
				...
			]
		}
		...
	],
	# 브러시 객체들 배열
	"marks": [

	],
	# 이미지의 width
	"imageWidth": 640,
	# 이미지의 height
	"imageHeight": 480
}

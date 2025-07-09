{
  # 화면에 로드 되는 이미지의 번호 'image-' + '0~9'
	"imageId": "image-0",
  # 실제 이미지의 URL
	"imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe09246.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYD3ZCGP3G%252F20250616%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250616T025553Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjEGsaCXVzLWVhc3QtMSJIMEYCIQDmbZgckGSSJAx09I5i5DqyyhwxE9NECQhAwrYXLtc6UAIhALZGQ%252FGJq80223HHlSj8TO9ix2OG9ZdBJhf9PUB%252FAG1UKrwFCFQQABoMOTgyNTM0Mzg0NjI0IgwNbI%252B%252BfkqI7P3LANsqmQXjef9x8C7LR1reGLzAKTfcdUMgh%252BhZ82PPWb%252FxH2uAsrxiB8wpwdfHII2WjUT5v709gwWIkHyZ1jPoFOvt%252F3HV5b79pBnmPMUTwlURT1j5Pf2FQ0iOCCYqEupmr%252F72700%252FyeRnt3cM8enzkas5vS5sQUWODfbMQvnS6gi0Mhf8yUaknWnb9qrVey4fJAKQISRVYRQNRTCel39AFm%252BXrD4ZIUfiyMxWRw3z3a9eSl5D6MZXWkL5bdxUYJNelIpyZBkMXVYotQjzjUxNpkNwGI6VmAGU1XhKYvA6xNSW63DhBDnuwOyrwa5DURvUSRJC%252BGnLlM5XmbF%252FIkZyMFP5cgE9PGPIAtsEK2USp04e7ts6jqGfbW3g02RQEEhbwzmGCRk64mmzQGD0F3MV3AY91zeyQshiWJyMj1vbNV46mao5gM6uBh75dIfuzpktYtuwEvWIvVq8FkqDAxJzzXQWXzEtc1xaTK58b%252BJ5vAIFP7Rui5kM6MLGE21eXHF2LeZ62JBmb%252F%252BSEnm1X1jvxIDuc5QEvEm4pPZ3F%252Bd4dDO%252BKD372hsIpgYMIAhxiQm0NLz4XMGkINH7uaiw%252FTu%252BZ0GW%252FUfMEn%252FIkA6XauLnwcU45bC%252F5lDXn1b6aIZu0xoXQtEknkra8ga3ztIqQaOhMmy7xq6Z9tJrhufQVi%252BiFgnS%252BWAATHGRllVHZ8mFVzYLzyqtXvNtdRw0FycG0OQX4Tmiqd8uVO6pkKrNYqqatLLqTjoe3%252Flnkl1mka05YAVeeMCsMIKDU5XTalLtXfCQoMDSj3awtiYR2zouxcAtsRwjl%252FhWGSdYnktT9l3%252FnSATFJ2htevxGaPQm7SmZE5K9ZctiOGKTtLGqqBG%252BHKCQrw6zNJt%252B9IqxHLA%252B4%252Bk4zDPiL7CBjqwAdb3J4Zf0Sd%252BOkgyqxBwgIE7J6AdLLgKpyRaD31A7230%252BCAVGwyFIPX1vzYZPZpoU2h2cX0KToBOml8CkC0X%252BizHDC%252BIUu63o%252FPRdkvI6ELOxStHoMpG63OJeGDNM8TspscJcdGi%252FXoMffrUHb9AtIMAbGVYSWCcjHc0%252BSnvAxTqkDeNz3vypfeJtI5mj20HwLNx3TtxRVcisb%252BJT2Xp3YQY46B95Ef%252BJfdWhGnBpSl1%26X-Amz-Signature%3D98a604a66414cb312d7b758c8bdddafe6722fa1cbe9fc1fe967d78d1f68c9a5b%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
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

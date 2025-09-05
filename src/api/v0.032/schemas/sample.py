from pydantic import BaseModel, Field
from typing import List, Optional

class Shape(BaseModel):
    # api_sample.json에 shape가 비어있어 필드를 정의할 수 없습니다.
    # 필요시 필드를 추가해주세요.
    pass

class Mark(BaseModel):
    # api_sample.json에 mark가 비어있어 필드를 정의할 수 없습니다.
    # 필요시 필드를 추가해주세요.
    pass

class SampleResponse(BaseModel):
    image_id: str = Field(..., alias="imageId")
    image_url: str = Field(..., alias="imageUrl")
    shapes: List[Shape]
    marks: List[Mark]
    image_width: int = Field(..., alias="imageWidth")
    image_height: int = Field(..., alias="imageHeight")

    class Config:
        allow_population_by_field_name = True
        schema_extra = {
            "example": {
                "imageId": "image-0",
                "imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_select_guide_250612%2Fframe05115.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYBE7QVUP2%252F20250708%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250708T005641Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjEHkaCXVzLWVhc3QtMSJHMEUCIQDUS1JPs5MsYjxD%252BVeMHmmOOU57fkC8fw46YWRXJG6cpgIgECe4DmJqjdk%252BPO3w%252Fj0AaIHUIhOIxEnl%252FflS3KJUYIQqxQUIgv%252F%252F%252F%252F%252F%252F%252F%252F%252FARAAGgw5ODI1MzQzODQ2MjQiDHR5wuQITqlb%252BeNVfiqZBXKC%252FF3uT%252FqQtF4ITD038L92XU3S5iO%252FgEcOm2YTsOYH21UkXxadr9fh%252Fu7LBDB2qHx273FO0rASCRpHYzJ0tOY1y42wI%252BzmBl%252BQ8uvXDBdVL4pm2JzdbrG%252BZ416pGPga883huY1WakhfS3x4srNvaWnRLyt1p0HBWcP6prE2MCQ%252FRmCUX4jrfeyjPFawYmtpdPfrPdC4LynKSGSIZ3A6OWhHdoHGU8UCKEBRfQeXjYysoHXfpD5O0DXtk9S13d1kkZQznyBkl44%252FqJCQk35HD0xmXnYg2DjVZVcCGAm8n11keKgf6OgSw69n%252BGw9J%252BwhQ3G0DcDzkrSi3KWTUQ%252BfH6jdb%252FkPdawA7Rj1bf68lM0aDUvV0zxBVznE7cNWcKza9UwRoJl2HrAVbwFxvVFKzKxGO5oNsBW%252BS8eL8rMyM%252FnAPpWFZ9LanmGGVyAAhI1th8Rspk8aolUzFufTUVnQB6j1nHoWWZx7jspHooHn46XGvwwRtSgMuQ0jsdB0f9cCA6JsHOEQJZtM5ZO1GKqPSMDXMoAqN94BCW%252FvTnifIYwHw1%252F3PFuKsApyFMBIGlmed36Y7TkacMl3HRuzzujLnWVuOoFBlV7adcXjzjKfQxsPHeXfT8%252FmcBi%252BgAJmyvcbXxcSWuW97j497QXySzzcEUAmBvzN0WVb%252Bj06Dy4mC3eJMsf7pSTtTybVfSZ8KlN7HkuZPCcHE64BtblasgCA1M9RxohVCoeO5yy1psbGViOvGIQEr5gZs5ejCFalEPY5QOf7nW7KsNzsytJy2LSo46ygs1hVO6TJILiHpHhStscl3fbC84LYtdHTDy%252BBY47YrcyHiGt1kQTO3ANHeAnwihOgv6pHXIErgiq3luFnOVHom5fs4c6O6vrMOHVscMGOrEBx58paTI7tQOyFiv%252FsJ1UDwDBPWjJ1ClhRmt2QsxlIoJJrcIbVvf3iQeMvN9fX07A3lZ63jzivHKeN3RUBwqP0ucBVtBDbTGB5NKuK3flRha%252BmNclvqeiBc9bnpfQdcUqgthyoTN7Utc236E4Vme1rgIU%252BEVc15a8gGcVF2ZZWxl9NaV1BYusS2ppunAg%252FB%252FfqdFnRkcWzaspiVzdHrbk%252FypdqF%252B8pm6vhs3gSNz45wWg%26X-Amz-Signature%3D8f865c440b544057d466f99e6485da5a0590a88e4ef217103208c5581f8551b4%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
                "shapes": [],
                "marks": [],
                "imageWidth": 640,
                "imageHeight": 480,
                "classes": ["dravable", "tree_area", "other_area", "obstacle"]
            }
        } 
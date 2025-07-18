#!/usr/bin/env python3
"""
SAM inference 파일의 주요 문제점 분석 및 개선 제안
"""

def analyze_sam_inference_issues():
    """SAM inference 파일의 잠재적 문제점들"""
    
    issues = []
    
    # 1. 이미지 다운로드 관련 문제
    issues.append({
        "category": "이미지 처리",
        "issue": "외부 URL에서 이미지 다운로드 시 timeout이 30초로 설정되어 있어 큰 이미지에서 문제 발생 가능",
        "line": 35,
        "severity": "medium",
        "solution": "timeout을 늘리거나 비동기 처리로 개선"
    })
    
    # 2. 디바이스 관련 문제
    issues.append({
        "category": "모델 처리",
        "issue": "model.device 속성에 접근하는데, SAM2ImagePredictor에 device 속성이 없을 수 있음",
        "line": 66,
        "severity": "high", 
        "solution": "model.model.device 또는 적절한 디바이스 확인 방법 사용"
    })
    
    # 3. 텐서 처리 문제
    issues.append({
        "category": "텐서 변환",
        "issue": "numpy array를 torch tensor로 변환할 때 디바이스 지정이 잘못될 수 있음",
        "line": 66-67,
        "severity": "high",
        "solution": "디바이스를 명시적으로 확인하고 변환"
    })
    
    # 4. SAM2 API 호출 문제
    issues.append({
        "category": "SAM2 API",
        "issue": "predict() 메서드 호출 시 파라미터가 SAM2의 실제 API와 맞지 않을 수 있음",
        "line": 74-79,
        "severity": "critical",
        "solution": "SAM2ImagePredictor의 정확한 API 확인 필요"
    })
    
    # 5. 메모리 관리
    issues.append({
        "category": "메모리",
        "issue": "GPU 메모리 정리가 명시적으로 이루어지지 않음",
        "line": "전체",
        "severity": "medium",
        "solution": "torch.cuda.empty_cache() 추가"
    })
    
    return issues

def generate_improved_sam_inference():
    """개선된 SAM inference 코드 제안"""
    
    improved_code = '''
# 개선된 SAM inference 핵심 부분

@router.post("/sam/inference", response_model=SAMResponse)
async def sam_inference(request: SAMRequest) -> SAMResponse:
    try:
        start_time = time.time()
        
        # 1. 모델 및 디바이스 확인
        predictor = get_model("sam2")
        if predictor is None:
            raise HTTPException(status_code=500, detail="SAM2 model not loaded")
        
        # 디바이스 확인 (개선)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if hasattr(predictor, 'model') and hasattr(predictor.model, 'device'):
            device = predictor.model.device
        elif hasattr(predictor, 'device'):
            device = predictor.device
            
        # 2. 이미지 처리 (타임아웃 개선)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
            async with session.get(request.image_url, verify_ssl=False) as response:
                if response.status != 200:
                    raise HTTPException(status_code=400, detail=f"Failed to download image: {response.status}")
                image_data = await response.read()
        
        image_array = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image data")
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]
        
        # 3. SAM2 추론 (개선된 API 사용)
        with torch.inference_mode():
            # 이미지 설정
            predictor.set_image(img_rgb)
            
            # 프롬프트 처리 (개선)
            input_coords = None
            input_labels = None
            input_boxes = None
            
            if request.points:
                input_coords = np.array([[p.x, p.y] for p in request.points], dtype=np.float32)
                input_labels = np.array([p.label for p in request.points], dtype=np.int32)
            
            if request.boxes:
                input_boxes = np.array([[b.x1, b.y1, b.x2, b.y2] for b in request.boxes], dtype=np.float32)
            
            # 예측 실행 (개선된 파라미터)
            masks, scores, logits = predictor.predict(
                point_coords=input_coords,
                point_labels=input_labels,
                box=input_boxes[0] if input_boxes is not None and len(input_boxes) > 0 else None,
                multimask_output=True,
            )
            
            # 메모리 정리
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 4. 결과 처리는 기존과 동일...
        
    except Exception as e:
        # 에러 발생 시 메모리 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.error(f"SAM inference error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM inference failed: {str(e)}")
'''
    
    return improved_code

def main():
    print("=== SAM Inference 문제점 분석 ===\n")
    
    issues = analyze_sam_inference_issues()
    
    for i, issue in enumerate(issues, 1):
        print(f"{i}. {issue['category']} - {issue['severity'].upper()}")
        print(f"   문제: {issue['issue']}")
        print(f"   라인: {issue['line']}")
        print(f"   해결: {issue['solution']}")
        print()
    
    print("=== 주요 개선 사항 ===\n")
    print("1. 디바이스 확인 로직 개선")
    print("2. 비동기 이미지 다운로드")
    print("3. SAM2 API 파라미터 수정")
    print("4. 메모리 관리 개선")
    print("5. 에러 핸들링 강화")
    
    print("\n=== 우선 해결해야 할 문제 ===")
    critical_issues = [issue for issue in issues if issue['severity'] == 'critical']
    high_issues = [issue for issue in issues if issue['severity'] == 'high']
    
    if critical_issues:
        print("🔴 Critical:")
        for issue in critical_issues:
            print(f"  - {issue['issue']}")
    
    if high_issues:
        print("🟡 High:")
        for issue in high_issues:
            print(f"  - {issue['issue']}")

if __name__ == "__main__":
    main()
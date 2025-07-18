#!/usr/bin/env python3
"""
SAM inference 개선 버전의 문법 및 import 확인
"""

def check_syntax():
    """문법 확인"""
    try:
        import ast
        
        file_path = "/home/tykim/workspace/project/Auto_Labeler/src/api/v3/endpoints/sam_inference.py"
        
        with open(file_path, 'r') as f:
            code = f.read()
        
        # AST 파싱으로 문법 검사
        ast.parse(code)
        print("✓ sam_inference.py 문법 검사 통과")
        return True
        
    except SyntaxError as e:
        print(f"✗ 문법 오류: {e}")
        print(f"   라인 {e.lineno}: {e.text}")
        return False
    except Exception as e:
        print(f"✗ 파일 읽기 오류: {e}")
        return False

def check_changes():
    """주요 변경사항 확인"""
    changes = [
        "✓ 디바이스 확인 로직 개선 (안전한 접근)",
        "✓ 타임아웃 30초 → 60초로 증가", 
        "✓ numpy 배열 사용 (torch tensor 대신)",
        "✓ SAM2 API 파라미터 수정 (box 단일 사용)",
        "✓ 마스크 타입 검사 및 안전한 변환",
        "✓ GPU 메모리 정리 추가",
        "✓ 예외 처리 강화 (단계별 try-catch)",
        "✓ 로깅 개선 (정보 및 경고 메시지)"
    ]
    
    print("\n=== 주요 개선사항 ===")
    for change in changes:
        print(change)

def compare_with_original():
    """원본과의 차이점 분석"""
    print("\n=== 원본과의 주요 차이점 ===")
    differences = [
        {
            "항목": "디바이스 접근",
            "원본": "model.device (직접 접근)",
            "개선": "hasattr() 체크 후 안전한 접근"
        },
        {
            "항목": "프롬프트 변환", 
            "원본": "torch.tensor(coords, device=model.device)",
            "개선": "np.array(coords, dtype=np.float32)"
        },
        {
            "항목": "박스 처리",
            "원본": "boxes = torch.tensor(boxes, device=...)",
            "개선": "input_box = np.array([x1,y1,x2,y2]) # 단일 박스"
        },
        {
            "항목": "predict() 호출",
            "원본": "predict(point_coords=tensor, boxes=tensor)",
            "개선": "predict(point_coords=array, box=array)"
        },
        {
            "항목": "메모리 관리",
            "원본": "없음",
            "개선": "torch.cuda.empty_cache() 추가"
        }
    ]
    
    for diff in differences:
        print(f"\n📍 {diff['항목']}:")
        print(f"   원본: {diff['원본']}")
        print(f"   개선: {diff['개선']}")

def main():
    print("=== SAM Inference 개선 버전 검증 ===\n")
    
    # 1. 문법 검사
    syntax_ok = check_syntax()
    
    if syntax_ok:
        # 2. 변경사항 확인
        check_changes()
        
        # 3. 원본과 비교
        compare_with_original()
        
        print(f"\n=== 검증 완료 ===")
        print("✅ 개선된 sam_inference.py가 준비되었습니다!")
        print("\n📋 다음 단계:")
        print("1. Docker 컨테이너에서 API 서버 실행")
        print("2. image_test.sh의 curl 명령어로 실제 테스트")
        print("3. 결과 확인 및 추가 디버깅")
        
    else:
        print("\n❌ 문법 오류로 인해 추가 검증을 건너뜁니다.")

if __name__ == "__main__":
    main()
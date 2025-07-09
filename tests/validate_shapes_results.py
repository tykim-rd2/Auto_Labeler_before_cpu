#!/usr/bin/env python3
"""
Shapes format 결과 검증 스크립트
inference.py에서 반환되는 shapes_result가 올바른 형식인지 확인합니다.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, List

def validate_shapes_format(data: Dict[str, Any]) -> Dict[str, Any]:
    """shapes format 응답을 검증하고 결과를 반환합니다."""
    validation_result = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }
    
    # 필수 필드 확인
    required_fields = ["imageId", "imageUrl", "shapes", "marks", "imageWidth", "imageHeight"]
    for field in required_fields:
        if field not in data:
            validation_result["is_valid"] = False
            validation_result["errors"].append(f"Missing required field: {field}")
    
    # shapes 배열 검증
    if "shapes" in data:
        shapes = data["shapes"]
        if not isinstance(shapes, list):
            validation_result["is_valid"] = False
            validation_result["errors"].append("shapes must be an array")
        else:
            validation_result["stats"]["total_shapes"] = len(shapes)
            
            # 각 shape 검증
            for i, shape in enumerate(shapes):
                shape_validation = validate_shape(shape, i)
                validation_result["errors"].extend(shape_validation["errors"])
                validation_result["warnings"].extend(shape_validation["warnings"])
                
                if not shape_validation["is_valid"]:
                    validation_result["is_valid"] = False
    
    # marks 배열 검증
    if "marks" in data:
        marks = data["marks"]
        if not isinstance(marks, list):
            validation_result["is_valid"] = False
            validation_result["errors"].append("marks must be an array")
        else:
            validation_result["stats"]["total_marks"] = len(marks)
    
    # 이미지 크기 검증
    if "imageWidth" in data and "imageHeight" in data:
        width = data["imageWidth"]
        height = data["imageHeight"]
        if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
            validation_result["is_valid"] = False
            validation_result["errors"].append("imageWidth and imageHeight must be numbers")
        elif width <= 0 or height <= 0:
            validation_result["is_valid"] = False
            validation_result["errors"].append("imageWidth and imageHeight must be positive")
    
    # processing_times 검증 (선택사항)
    if "processing_times" in data:
        processing_times = data["processing_times"]
        if isinstance(processing_times, dict):
            validation_result["stats"]["has_processing_times"] = True
            for key, value in processing_times.items():
                if isinstance(value, (int, float)):
                    validation_result["stats"][f"time_{key}"] = value
    
    return validation_result

def validate_shape(shape: Dict[str, Any], index: int) -> Dict[str, Any]:
    """개별 shape 객체를 검증합니다."""
    validation_result = {
        "is_valid": True,
        "errors": [],
        "warnings": []
    }
    
    # 필수 필드 확인
    required_fields = ["id", "type", "classId", "className", "points", "isClosed"]
    for field in required_fields:
        if field not in shape:
            validation_result["is_valid"] = False
            validation_result["errors"].append(f"Shape {index}: Missing required field '{field}'")
    
    # type 검증
    if "type" in shape and shape["type"] != "polygon":
        validation_result["warnings"].append(f"Shape {index}: Type '{shape['type']}' is not 'polygon'")
    
    # points 검증
    if "points" in shape:
        points = shape["points"]
        if not isinstance(points, list):
            validation_result["is_valid"] = False
            validation_result["errors"].append(f"Shape {index}: points must be an array")
        else:
            if len(points) < 3:
                validation_result["is_valid"] = False
                validation_result["errors"].append(f"Shape {index}: At least 3 points required, got {len(points)}")
            
            # 각 point 검증
            for j, point in enumerate(points):
                if not isinstance(point, dict):
                    validation_result["is_valid"] = False
                    validation_result["errors"].append(f"Shape {index}, Point {j}: Must be an object")
                else:
                    if "x" not in point or "y" not in point:
                        validation_result["is_valid"] = False
                        validation_result["errors"].append(f"Shape {index}, Point {j}: Missing x or y coordinate")
                    else:
                        if not isinstance(point["x"], (int, float)) or not isinstance(point["y"], (int, float)):
                            validation_result["is_valid"] = False
                            validation_result["errors"].append(f"Shape {index}, Point {j}: x and y must be numbers")
    
    # isClosed 검증
    if "isClosed" in shape and not isinstance(shape["isClosed"], bool):
        validation_result["warnings"].append(f"Shape {index}: isClosed should be boolean")
    
    return validation_result

def analyze_results_directory(results_dir: str) -> Dict[str, Any]:
    """결과 디렉토리를 분석합니다."""
    analysis = {
        "total_files": 0,
        "valid_files": 0,
        "invalid_files": 0,
        "total_shapes": 0,
        "total_processing_time": 0,
        "file_details": []
    }
    
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"❌ Results directory not found: {results_dir}")
        return analysis
    
    for json_file in results_path.glob("*_result.json"):
        analysis["total_files"] += 1
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            validation = validate_shapes_format(data)
            
            file_detail = {
                "filename": json_file.name,
                "is_valid": validation["is_valid"],
                "errors": validation["errors"],
                "warnings": validation["warnings"],
                "stats": validation["stats"]
            }
            
            if validation["is_valid"]:
                analysis["valid_files"] += 1
                analysis["total_shapes"] += validation["stats"].get("total_shapes", 0)
                
                # 처리 시간 누적
                if "processing_times" in data:
                    total_time = data["processing_times"].get("total_duration_ms", 0)
                    analysis["total_processing_time"] += total_time
            else:
                analysis["invalid_files"] += 1
            
            analysis["file_details"].append(file_detail)
            
        except json.JSONDecodeError as e:
            analysis["invalid_files"] += 1
            analysis["file_details"].append({
                "filename": json_file.name,
                "is_valid": False,
                "errors": [f"JSON decode error: {e}"],
                "warnings": [],
                "stats": {}
            })
        except Exception as e:
            analysis["invalid_files"] += 1
            analysis["file_details"].append({
                "filename": json_file.name,
                "is_valid": False,
                "errors": [f"Unexpected error: {e}"],
                "warnings": [],
                "stats": {}
            })
    
    return analysis

def print_analysis(analysis: Dict[str, Any]):
    """분석 결과를 출력합니다."""
    print("\n" + "="*60)
    print("📊 SHAPES FORMAT VALIDATION RESULTS")
    print("="*60)
    
    print(f"\n📁 Total files analyzed: {analysis['total_files']}")
    print(f"✅ Valid files: {analysis['valid_files']}")
    print(f"❌ Invalid files: {analysis['invalid_files']}")
    
    if analysis['total_files'] > 0:
        success_rate = (analysis['valid_files'] / analysis['total_files']) * 100
        print(f"📈 Success rate: {success_rate:.1f}%")
    
    print(f"\n🎯 Total shapes detected: {analysis['total_shapes']}")
    if analysis['total_processing_time'] > 0:
        avg_time = analysis['total_processing_time'] / analysis['valid_files']
        print(f"⏱️  Average processing time: {avg_time:.1f}ms")
    
    # 상세 결과 출력
    if analysis['file_details']:
        print(f"\n📋 DETAILED RESULTS:")
        print("-" * 60)
        
        for detail in analysis['file_details']:
            status = "✅" if detail['is_valid'] else "❌"
            print(f"{status} {detail['filename']}")
            
            if detail['stats']:
                shapes_count = detail['stats'].get('total_shapes', 0)
                print(f"   🎯 Shapes: {shapes_count}")
                
                if 'time_total_duration_ms' in detail['stats']:
                    print(f"   ⏱️  Time: {detail['stats']['time_total_duration_ms']:.1f}ms")
            
            if detail['errors']:
                for error in detail['errors']:
                    print(f"   ❌ Error: {error}")
            
            if detail['warnings']:
                for warning in detail['warnings']:
                    print(f"   ⚠️  Warning: {warning}")
            
            print()

def main():
    """메인 함수"""
    if len(sys.argv) > 1:
        results_dir = sys.argv[1]
    else:
        results_dir = "./test_results"
    
    print(f"🔍 Analyzing shapes format results in: {results_dir}")
    
    analysis = analyze_results_directory(results_dir)
    print_analysis(analysis)
    
    # 성능 로그 확인
    performance_log = "./src/test_results/performance_log.csv"
    if os.path.exists(performance_log):
        print(f"\n📈 Performance log found: {performance_log}")
        try:
            with open(performance_log, 'r') as f:
                lines = f.readlines()
                if len(lines) > 1:  # 헤더 + 데이터
                    print(f"   📊 Total performance records: {len(lines) - 1}")
                    
                    # 마지막 5개 레코드의 평균 시간 계산
                    if len(lines) > 1:
                        total_times = []
                        for line in lines[1:]:  # 헤더 제외
                            parts = line.strip().split(',')
                            if len(parts) >= 5:
                                try:
                                    total_time = float(parts[1])  # total_duration_ms
                                    total_times.append(total_time)
                                except ValueError:
                                    continue
                        
                        if total_times:
                            avg_time = sum(total_times) / len(total_times)
                            print(f"   ⏱️  Average total time: {avg_time:.1f}ms")
        except Exception as e:
            print(f"   ❌ Error reading performance log: {e}")

if __name__ == "__main__":
    main() 
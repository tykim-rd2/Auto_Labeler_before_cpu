#!/usr/bin/env python3
"""
Test Results Reporter and Visualizer for Advanced Merge API
Generates comprehensive test reports with visualizations
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from typing import Dict, List, Any, Optional
import requests
from PIL import Image
from io import BytesIO

class TestResultsReporter:
    """Test results analysis and visualization"""
    
    def __init__(self, output_dir: str = "advanced_merge_quick_test"):
        self.output_dir = Path(output_dir)
        self.report_dir = Path(f"{output_dir}_reports")
        self.report_dir.mkdir(exist_ok=True)
        self.results = {}
        
    def load_test_results(self) -> Dict[str, Any]:
        """Load all test result JSON files"""
        results = {}
        for json_file in self.output_dir.glob("*.json"):
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    results[json_file.stem] = data
                    print(f"✅ Loaded: {json_file.name}")
            except Exception as e:
                print(f"❌ Failed to load {json_file.name}: {e}")
        return results
    
    def generate_summary_report(self, results: Dict[str, Any]) -> str:
        """Generate comprehensive summary report"""
        report = []
        report.append("=" * 80)
        report.append("ADVANCED MERGE API TEST RESULTS REPORT")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Tests: {len(results)}")
        report.append("")
        
        # Test Summary Table
        report.append("TEST SUMMARY")
        report.append("-" * 80)
        report.append(f"{'Test Name':<30} {'Status':<10} {'Shapes':<10} {'Time(ms)':<15} {'Notes':<15}")
        report.append("-" * 80)
        
        for test_name, data in results.items():
            status = "✅ PASS" if data.get('success', False) else "❌ FAIL"
            shapes_count = len(data.get('shapes', []))
            processing_time = data.get('processing_times', {}).get('total_duration_ms', 'N/A')
            
            # Determine test behavior
            notes = self._analyze_test_behavior(test_name, data)
            
            report.append(f"{test_name:<30} {status:<10} {shapes_count:<10} {processing_time:<15.2f} {notes:<15}")
        
        report.append("")
        
        # Detailed Analysis
        report.append("DETAILED ANALYSIS")
        report.append("-" * 80)
        
        for test_name, data in results.items():
            report.append(f"\n📊 {test_name}")
            report.append("  " + "=" * 40)
            
            # Processing times breakdown
            if 'processing_times' in data:
                times = data['processing_times']
                report.append("  ⏱️  Processing Times:")
                for key, value in times.items():
                    if isinstance(value, (int, float)):
                        report.append(f"     - {key}: {value:.2f}ms")
            
            # Shapes analysis
            if 'shapes' in data and data['shapes']:
                report.append(f"  🔷 Shapes ({len(data['shapes'])} total):")
                for i, shape in enumerate(data['shapes'][:3]):  # Show first 3 shapes
                    report.append(f"     Shape {i+1}:")
                    report.append(f"       - Class: {shape.get('className', 'unknown')}")
                    report.append(f"       - Confidence: {shape.get('confidence', 0):.3f}")
                    if 'points' in shape:
                        report.append(f"       - Points: {len(shape['points'])} vertices")
                    report.append(f"       - Source: {shape.get('source', 'unknown')}")
                    
                if len(data['shapes']) > 3:
                    report.append(f"     ... and {len(data['shapes']) - 3} more shapes")
            
            # Message/Error analysis
            if 'message' in data:
                report.append(f"  💬 Message: {data['message']}")
            
            if 'error' in data:
                report.append(f"  ❌ Error: {data['error']}")
                
        report.append("")
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def _analyze_test_behavior(self, test_name: str, data: Dict) -> str:
        """Analyze test behavior based on results"""
        if 'message' in data:
            if 'skipped' in data['message'].lower():
                return "Skipped"
            elif 'existing' in data['message'].lower():
                return "Used existing"
        
        shapes_count = len(data.get('shapes', []))
        if shapes_count == 0:
            return "No detection"
        elif shapes_count == 1:
            return "Single detect"
        else:
            return f"{shapes_count} detects"
    
    def visualize_results(self, results: Dict[str, Any], image_url: Optional[str] = None):
        """Create visualization plots for test results"""
        # Create figure with subplots for each test
        num_tests = len(results)
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Advanced Merge API Test Results Visualization', fontsize=16, fontweight='bold')
        
        # Flatten axes for easier iteration
        axes = axes.flatten()
        
        # Load image if provided
        img = None
        if image_url:
            try:
                # Handle proxy URL
                if 'proxy' in image_url:
                    # Extract actual URL from proxy
                    import urllib.parse
                    parsed = urllib.parse.urlparse(image_url)
                    params = urllib.parse.parse_qs(parsed.query)
                    if 'url' in params:
                        actual_url = urllib.parse.unquote(params['url'][0])
                        response = requests.get(actual_url)
                    else:
                        response = requests.get(image_url)
                else:
                    response = requests.get(image_url)
                    
                img = Image.open(BytesIO(response.content))
                print(f"✅ Loaded image: {img.size}")
            except Exception as e:
                print(f"⚠️  Could not load image: {e}")
        
        for idx, (test_name, data) in enumerate(list(results.items())[:4]):
            ax = axes[idx]
            
            # Display image as background if available
            if img:
                ax.imshow(img, alpha=0.3)
            
            # Plot shapes
            if 'shapes' in data and data['shapes']:
                for shape in data['shapes']:
                    if 'points' in shape:
                        points = shape['points']
                        # Convert points to numpy array
                        if isinstance(points[0], dict):
                            poly_points = [(p.get('x', 0), p.get('y', 0)) for p in points]
                        else:
                            poly_points = [(p[0], p[1]) for p in points]
                        
                        # Create polygon patch
                        polygon = MplPolygon(poly_points, fill=False, 
                                           edgecolor='red' if 'existing' in shape.get('source', '') else 'green',
                                           linewidth=2, 
                                           label=shape.get('className', 'unknown'))
                        ax.add_patch(polygon)
                        
                        # Add centroid marker
                        centroid = np.mean(poly_points, axis=0)
                        ax.plot(centroid[0], centroid[1], 'o', color='blue', markersize=5)
            
            # Set title and labels
            status = "✅" if data.get('success', False) else "❌"
            shapes_count = len(data.get('shapes', []))
            ax.set_title(f"{status} {test_name}\n({shapes_count} shapes)")
            
            # Set axis limits if we have image dimensions
            if img:
                ax.set_xlim(0, img.width)
                ax.set_ylim(img.height, 0)  # Invert y-axis for image coordinates
            else:
                ax.set_xlim(0, 640)
                ax.set_ylim(480, 0)
            
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            
        plt.tight_layout()
        
        # Save visualization
        viz_path = self.report_dir / "test_results_visualization.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"✅ Visualization saved: {viz_path}")
        
        return viz_path
    
    def generate_html_report(self, results: Dict[str, Any], text_report: str, viz_path: Path):
        """Generate HTML report with embedded visualization"""
        html = []
        html.append("<!DOCTYPE html>")
        html.append("<html>")
        html.append("<head>")
        html.append("<title>Advanced Merge API Test Report</title>")
        html.append("<style>")
        html.append("""
            body { font-family: 'Courier New', monospace; margin: 20px; background-color: #f5f5f5; }
            .header { background-color: #2c3e50; color: white; padding: 20px; border-radius: 5px; }
            .summary { background-color: white; padding: 20px; margin: 20px 0; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
            .test-result { background-color: white; padding: 15px; margin: 10px 0; border-radius: 5px; border-left: 5px solid #3498db; }
            .pass { border-left-color: #27ae60; }
            .fail { border-left-color: #e74c3c; }
            pre { background-color: #ecf0f1; padding: 10px; border-radius: 3px; overflow-x: auto; }
            img { max-width: 100%; height: auto; border-radius: 5px; box-shadow: 0 2px 10px rgba(0,0,0,0.2); }
            .visualization { text-align: center; margin: 20px 0; }
            .metric { display: inline-block; margin: 10px; padding: 10px; background-color: #3498db; color: white; border-radius: 3px; }
        """)
        html.append("</style>")
        html.append("</head>")
        html.append("<body>")
        
        # Header
        html.append("<div class='header'>")
        html.append("<h1>🧪 Advanced Merge API Test Report</h1>")
        html.append(f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>")
        html.append(f"<p>Total Tests: {len(results)}</p>")
        html.append("</div>")
        
        # Metrics Summary
        html.append("<div class='summary'>")
        html.append("<h2>📊 Test Metrics</h2>")
        
        passed = sum(1 for r in results.values() if r.get('success', False))
        failed = len(results) - passed
        avg_time = np.mean([r.get('processing_times', {}).get('total_duration_ms', 0) 
                           for r in results.values() if 'processing_times' in r])
        
        html.append(f"<span class='metric'>✅ Passed: {passed}</span>")
        html.append(f"<span class='metric'>❌ Failed: {failed}</span>")
        html.append(f"<span class='metric'>⏱️ Avg Time: {avg_time:.2f}ms</span>")
        html.append("</div>")
        
        # Visualization
        if viz_path.exists():
            html.append("<div class='visualization'>")
            html.append("<h2>🎨 Results Visualization</h2>")
            html.append(f"<img src='{viz_path.name}' alt='Test Results Visualization'>")
            html.append("</div>")
        
        # Text Report
        html.append("<div class='summary'>")
        html.append("<h2>📝 Detailed Report</h2>")
        html.append(f"<pre>{text_report}</pre>")
        html.append("</div>")
        
        # Individual Test Results
        html.append("<div class='summary'>")
        html.append("<h2>🔍 Individual Test Details</h2>")
        for test_name, data in results.items():
            status_class = "pass" if data.get('success', False) else "fail"
            html.append(f"<div class='test-result {status_class}'>")
            html.append(f"<h3>{test_name}</h3>")
            html.append(f"<pre>{json.dumps(data, indent=2)}</pre>")
            html.append("</div>")
        html.append("</div>")
        
        html.append("</body>")
        html.append("</html>")
        
        # Save HTML report
        html_path = self.report_dir / "test_report.html"
        with open(html_path, 'w') as f:
            f.write("\n".join(html))
        
        print(f"✅ HTML report saved: {html_path}")
        return html_path

def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate test results report and visualization')
    parser.add_argument('--output-dir', default='advanced_merge_quick_test',
                       help='Directory containing test result JSON files')
    parser.add_argument('--image-url', 
                       help='Optional image URL for visualization background')
    
    args = parser.parse_args()
    
    # Create reporter
    reporter = TestResultsReporter(args.output_dir)
    
    # Load results
    print("\n📂 Loading test results...")
    results = reporter.load_test_results()
    
    if not results:
        print("❌ No test results found!")
        return 1
    
    # Generate text report
    print("\n📝 Generating summary report...")
    text_report = reporter.generate_summary_report(results)
    
    # Save text report
    text_report_path = reporter.report_dir / "test_report.txt"
    with open(text_report_path, 'w') as f:
        f.write(text_report)
    print(f"✅ Text report saved: {text_report_path}")
    
    # Print report to console
    print("\n" + text_report)
    
    # Generate visualization
    print("\n🎨 Creating visualization...")
    viz_path = reporter.visualize_results(results, args.image_url)
    
    # Generate HTML report
    print("\n🌐 Generating HTML report...")
    html_path = reporter.generate_html_report(results, text_report, viz_path)
    
    print("\n✨ Report generation complete!")
    print(f"   📁 Reports saved in: {reporter.report_dir}")
    print(f"   📄 Text report: {text_report_path}")
    print(f"   🖼️  Visualization: {viz_path}")
    print(f"   🌐 HTML report: {html_path}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
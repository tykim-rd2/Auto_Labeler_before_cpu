#!/bin/bash
"""
Master test runner for Advanced Merge API
Runs tests and generates comprehensive reports
"""

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║          ADVANCED MERGE API - MASTER TEST RUNNER            ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# Check dependencies
echo "🔍 Checking dependencies..."
missing_deps=0

# Check for jq
if ! command -v jq &> /dev/null; then
    echo "   ❌ jq is not installed (required for JSON parsing)"
    echo "      Install with: sudo apt-get install jq"
    missing_deps=1
else
    echo "   ✅ jq found"
fi

# Check for Python3
if ! command -v python3 &> /dev/null; then
    echo "   ❌ Python3 is not installed (required for reports)"
    echo "      Install with: sudo apt-get install python3"
    missing_deps=1
else
    echo "   ✅ Python3 found"
    
    # Check Python packages
    python3 -c "import matplotlib" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   ⚠️  matplotlib not installed"
        echo "      Install with: pip3 install matplotlib"
    fi
    
    python3 -c "import requests" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   ⚠️  requests not installed"
        echo "      Install with: pip3 install requests"
    fi
    
    python3 -c "import PIL" 2>/dev/null
    if [ $? -ne 0 ]; then
        echo "   ⚠️  Pillow not installed"
        echo "      Install with: pip3 install Pillow"
    fi
fi

# Check for curl
if ! command -v curl &> /dev/null; then
    echo "   ❌ curl is not installed (required for API calls)"
    echo "      Install with: sudo apt-get install curl"
    missing_deps=1
else
    echo "   ✅ curl found"
fi

if [ $missing_deps -eq 1 ]; then
    echo ""
    echo "⚠️  Please install missing dependencies before continuing."
    echo ""
    read -p "Continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "📂 Setting up test environment..."

# Create results directory structure
RESULTS_BASE="test_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${RESULTS_BASE}"

echo "   Created results directory: ${RESULTS_BASE}"

# Options menu
echo ""
echo "🎯 Select test mode:"
echo "   1) Quick test (4 basic tests)"
echo "   2) Comprehensive test (5+ tests with boundary cases)"
echo "   3) Custom test (provide your own parameters)"
echo ""
read -p "Select option (1-3): " test_mode

case $test_mode in
    1)
        echo ""
        echo "Running quick tests..."
        ./quick_advanced_merge_test.sh
        ;;
    2)
        echo ""
        echo "Running comprehensive tests..."
        ./quick_advanced_merge_test_improved.sh
        ;;
    3)
        echo ""
        echo "Custom test mode selected."
        echo "Please provide test parameters:"
        read -p "API URL [http://172.16.62.23:8000]: " custom_url
        custom_url=${custom_url:-"http://172.16.62.23:8000"}
        read -p "Image URL: " custom_image
        echo "Running custom test..."
        # You can add custom test logic here
        ;;
    *)
        echo "Invalid option. Using quick test mode."
        ./quick_advanced_merge_test.sh
        ;;
esac

# Generate reports
echo ""
echo "📊 Generating test reports..."

# Check if test results exist
if [ -d "advanced_merge_quick_test" ] && [ "$(ls -A advanced_merge_quick_test/*.json 2>/dev/null)" ]; then
    echo "   Found test results, generating reports..."
    
    # Run Python reporter
    python3 test_results_reporter.py \
        --output-dir "advanced_merge_quick_test"
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "✨ Test execution complete!"
        echo ""
        echo "📁 Results Summary:"
        echo "   • Test outputs: advanced_merge_quick_test/"
        echo "   • Reports: advanced_merge_quick_test_reports/"
        echo "   • Text report: advanced_merge_quick_test_reports/test_report.txt"
        echo "   • HTML report: advanced_merge_quick_test_reports/test_report.html"
        echo "   • Visualization: advanced_merge_quick_test_reports/test_results_visualization.png"
        
        # Offer to open reports
        echo ""
        read -p "Open HTML report in browser? (y/n): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            if command -v xdg-open &> /dev/null; then
                xdg-open "advanced_merge_quick_test_reports/test_report.html"
            elif command -v open &> /dev/null; then
                open "advanced_merge_quick_test_reports/test_report.html"
            else
                echo "Please open: advanced_merge_quick_test_reports/test_report.html"
            fi
        fi
    else
        echo "   ⚠️  Report generation failed. Check error messages above."
    fi
else
    echo "   ❌ No test results found. Please run tests first."
fi

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                    TEST RUNNER COMPLETED                     ║"
echo "╚══════════════════════════════════════════════════════════════╝"
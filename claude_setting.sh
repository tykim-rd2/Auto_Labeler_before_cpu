#!/bin/bash

# Claude Code 완전 설치 및 설정 스크립트
# Node.js 설치부터 Claude Code, MCP 설정까지

set -e  # 에러 발생시 스크립트 중단

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 로그 함수들
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 시스템 정보 확인
check_system() {
    log_info "시스템 정보 확인 중..."
    echo "OS: $(uname -s)"
    echo "Architecture: $(uname -m)"
    echo "Shell: $SHELL"
}

# Node.js 버전 체크 및 설치
check_and_install_node() {
    log_info "Node.js 버전 체크 중..."
    
    # Node.js가 설치되어 있는지 확인
    if command -v node >/dev/null 2>&1; then
        NODE_VERSION=$(node --version)
        log_info "현재 Node.js 버전: $NODE_VERSION"
        
        # 버전 18 이상인지 확인 (Claude Code 요구사항)
        NODE_MAJOR_VERSION=$(echo "$NODE_VERSION" | cut -d'.' -f1 | sed 's/v//')
        if [ "$NODE_MAJOR_VERSION" -ge 18 ]; then
            log_success "Node.js 버전이 요구사항을 만족합니다."
            return 0
        else
            log_warning "Node.js 버전이 18 미만입니다. 업데이트가 필요합니다."
        fi
    else
        log_warning "Node.js가 설치되어 있지 않습니다."
    fi
    
    # NVM 설치 여부 확인
    if ! command -v nvm >/dev/null 2>&1; then
        log_info "NVM 설치 중..."
        curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.4/install.sh | bash
        
        # NVM 환경변수 로드
        export NVM_DIR="$HOME/.nvm"
        [ -s "$NVM_DIR/nvm.sh" ] && . "$NVM_DIR/nvm.sh"
        [ -s "$NVM_DIR/bash_completion" ] && . "$NVM_DIR/bash_completion"
    fi
    
    # Node.js 최신 LTS 설치
    log_info "Node.js LTS 버전 설치 중..."
    nvm install --lts
    nvm use --lts
    nvm alias default node
    
    log_success "Node.js 설치 완료: $(node --version)"
}

# npm 패키지 매니저 확인
check_npm() {
    log_info "npm 버전 체크 중..."
    if command -v npm >/dev/null 2>&1; then
        NPM_VERSION=$(npm --version)
        log_success "npm 버전: $NPM_VERSION"
    else
        log_error "npm이 설치되어 있지 않습니다."
        exit 1
    fi
}

# Claude Code 설치
install_claude_code() {
    log_info "Claude Code 설치 중..."
    
    # 글로벌 설치 확인
    if npm list -g @anthropic-ai/claude-code >/dev/null 2>&1; then
        log_warning "Claude Code가 이미 설치되어 있습니다. 업데이트 중..."
        npm update -g @anthropic-ai/claude-code
    else
        log_info "npm을 통해 Claude Code 설치 중..."
        npm install -g @anthropic-ai/claude-code
    fi
    
    # 설치 확인
    if command -v claude >/dev/null 2>&1; then
        CLAUDE_VERSION=$(claude --version 2>/dev/null || echo "버전 정보 없음")
        log_success "Claude Code 설치 완료: $CLAUDE_VERSION"
    else
        log_error "Claude Code 설치 실패"
        
        # PATH 확인 및 조언
        log_info "PATH 확인 중..."
        echo "현재 PATH: $PATH"
        
        if [ -d "$HOME/.npm-global/bin" ]; then
            log_warning "~/.npm-global/bin이 PATH에 없을 수 있습니다."
            echo "다음 명령어를 실행해보세요:"
            echo "export PATH=~/.npm-global/bin:\$PATH"
            echo "source ~/.bashrc"
        fi
        
        exit 1
    fi
}

# Claude 로그인 체크
check_claude_login() {
    log_info "Claude 로그인 상태 확인 중..."
    
    # 인증 상태 체크
    if claude auth status >/dev/null 2>&1; then
        log_success "Claude에 로그인되어 있습니다."
        return 0
    else
        log_warning "Claude 로그인이 필요합니다."
        
        echo "브라우저가 열리면 Anthropic 계정으로 로그인해주세요."
        printf "계속하려면 Enter를 누르세요..."
        read -r
        
        claude auth login
        
        # 로그인 확인
        if claude auth status >/dev/null 2>&1; then
            log_success "Claude 로그인 완료"
        else
            log_error "Claude 로그인 실패"
            exit 1
        fi
    fi
}

# SuperClaude 설정 (고급 기능)
setup_superclaude() {
    log_info "SuperClaude 설정 중..."
    
    # SuperClaude 디렉토리 생성
    SUPERCLAUDE_DIR="$HOME/.superclaude"
    mkdir -p "$SUPERCLAUDE_DIR"
    
    # SuperClaude 설정 파일 생성
    cat > "$SUPERCLAUDE_DIR/config.json" << 'EOF'
{
    "vision_ai": {
        "default_model": "claude-4-sonnet",
        "max_context_length": 200000,
        "temperature": 0.1,
        "vision_capabilities": true
    },
    "autonomous_driving": {
        "semantic_segmentation": true,
        "object_detection": true,
        "depth_estimation": true,
        "point_cloud_processing": true
    },
    "development_tools": {
        "code_generation": true,
        "documentation_auto_gen": true,
        "testing_framework": "pytest",
        "linting": "flake8"
    }
}
EOF
    
    # SuperClaude 별칭 생성
    SHELL_RC=""
    if [ -f "$HOME/.bashrc" ]; then
        SHELL_RC="$HOME/.bashrc"
    elif [ -f "$HOME/.zshrc" ]; then
        SHELL_RC="$HOME/.zshrc"
    else
        SHELL_RC="$HOME/.profile"
    fi
    
    cat >> "$SHELL_RC" << 'EOF'

# SuperClaude 별칭
alias sclaude='claude --config ~/.superclaude/config.json'
alias claude-vision='claude --model claude-4-sonnet --vision'
alias claude-code='claude --mode code-assistant'
EOF
    
    log_success "SuperClaude 설정 완료"
}

# MCP (Model Context Protocol) 설정
setup_mcp() {
    log_info "MCP (Model Context Protocol) 설정 중..."
    
    # MCP 디렉토리 생성
    MCP_DIR="$HOME/.claude/mcp"
    mkdir -p "$MCP_DIR"
    
    # MCP 서버 설정 파일 생성
    cat > "$MCP_DIR/servers.json" << 'EOF'
{
    "mcpServers": {
        "filesystem": {
            "command": "npx",
            "args": ["@modelcontextprotocol/server-filesystem", "/path/to/allowed/files"],
            "env": {
                "NODE_ENV": "production"
            }
        },
        "git": {
            "command": "npx",
            "args": ["@modelcontextprotocol/server-git", "--repository", "."],
            "env": {
                "NODE_ENV": "production"
            }
        },
        "brave-search": {
            "command": "npx",
            "args": ["@modelcontextprotocol/server-brave-search"],
            "env": {
                "BRAVE_API_KEY": "your-brave-api-key-here"
            }
        }
    }
}
EOF
    
    # MCP 클라이언트 설정
    cat > "$MCP_DIR/client.json" << 'EOF'
{
    "mcp": {
        "enabled": true,
        "servers": {
            "filesystem": {
                "allowed_paths": [
                    "~/workspace",
                    "~/projects",
                    "~/data"
                ],
                "read_only": false
            },
            "git": {
                "auto_commit": false,
                "branch_protection": true
            }
        }
    }
}
EOF
    
    log_success "MCP 설정 완료"
}

# 개발 환경 최적화
optimize_dev_environment() {
    log_info "개발 환경 최적화 중..."
    
    # Shell RC 파일 결정
    SHELL_RC=""
    if [ -f "$HOME/.bashrc" ]; then
        SHELL_RC="$HOME/.bashrc"
    elif [ -f "$HOME/.zshrc" ]; then
        SHELL_RC="$HOME/.zshrc"
    else
        SHELL_RC="$HOME/.profile"
    fi
    
    # 자주 사용하는 명령어 별칭 생성
    cat >> "$SHELL_RC" << 'EOF'

# Claude Code 개발 환경 별칭
alias cc='claude'
alias ccode='claude --mode code'
alias cvision='claude --vision'
alias cdata='claude --context data-analysis'
alias cseg='claude --context semantic-segmentation'
alias cdet='claude --context object-detection'

# 데이터 처리 관련
alias process-images='python ~/scripts/process_images.py'
alias process-depth='python ~/scripts/process_depth.py'
alias process-pointcloud='python ~/scripts/process_pointcloud.py'
EOF
    
    # 스크립트 디렉토리 생성
    mkdir -p "$HOME/scripts"
    
    # 유용한 스크립트들 생성
    create_utility_scripts
    
    log_success "개발 환경 최적화 완료"
}

# 유틸리티 스크립트 생성
create_utility_scripts() {
    log_info "유틸리티 스크립트 생성 중..."
    
    # 이미지 처리 스크립트
    cat > "$HOME/scripts/process_images.py" << 'EOF'
#!/usr/bin/env python3
import cv2
import numpy as np
import argparse
from pathlib import Path

def process_images(input_dir, output_dir, resize_dim=(640, 480)):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for img_file in input_path.glob("*.jpg"):
        img = cv2.imread(str(img_file))
        if img is not None:
            resized = cv2.resize(img, resize_dim)
            output_file = output_path / img_file.name
            cv2.imwrite(str(output_file), resized)
            print(f"Processed: {img_file.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Input directory")
    parser.add_argument("output_dir", help="Output directory")
    args = parser.parse_args()
    
    process_images(args.input_dir, args.output_dir)
EOF
    
    chmod +x "$HOME/scripts/process_images.py"
    
    # Depth 처리 스크립트
    cat > "$HOME/scripts/process_depth.py" << 'EOF'
#!/usr/bin/env python3
import cv2
import numpy as np
import argparse
from pathlib import Path

def process_depth_images(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for depth_file in input_path.glob("*.png"):
        depth = cv2.imread(str(depth_file), cv2.IMREAD_ANYDEPTH)
        if depth is not None:
            # Normalize depth
            depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            output_file = output_path / depth_file.name
            cv2.imwrite(str(output_file), depth_colormap)
            print(f"Processed depth: {depth_file.name}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Input directory")
    parser.add_argument("output_dir", help="Output directory")
    args = parser.parse_args()
    
    process_depth_images(args.input_dir, args.output_dir)
EOF
    
    chmod +x "$HOME/scripts/process_depth.py"
    
    log_success "유틸리티 스크립트 생성 완료"
}

# 설치 완료 후 테스트
run_tests() {
    log_info "설치 테스트 실행 중..."
    
    # Node.js 테스트
    if node --version >/dev/null 2>&1; then
        log_success "✓ Node.js 작동 확인"
    else
        log_error "✗ Node.js 테스트 실패"
    fi
    
    # Claude Code 테스트
    if claude --version >/dev/null 2>&1; then
        log_success "✓ Claude Code 작동 확인"
    else
        log_error "✗ Claude Code 테스트 실패"
    fi
    
    # 로그인 테스트
    if claude auth status >/dev/null 2>&1; then
        log_success "✓ Claude 인증 확인"
    else
        log_warning "! Claude 로그인이 필요할 수 있습니다"
    fi
}

# 사용법 안내
show_usage() {
    log_info "설치 완료! 다음 명령어들을 사용할 수 있습니다:"
    echo ""
    echo "기본 명령어:"
    echo "  claude --help                    # 도움말 보기"
    echo "  claude 'Python 코드 생성해줘'      # 기본 사용"
    echo "  claude --vision image.jpg       # 이미지 분석"
    echo ""
    echo "SuperClaude 명령어:"
    echo "  sclaude                         # 설정이 적용된 Claude"
    echo "  claude-vision                   # Vision 모드"
    echo "  claude-code                     # 코드 어시스턴트 모드"
    echo ""
    echo "개발 관련:"
    echo "  ccode                           # 코드 생성 모드"
    echo "  cseg                            # 세만틱 세그멘테이션 컨텍스트"
    echo "  cdet                            # 객체 검출 컨텍스트"
    echo ""
    echo "설정 파일 위치:"
    echo "  ~/.superclaude/config.json      # SuperClaude 설정"
    echo "  ~/.claude/mcp/servers.json      # MCP 서버 설정"
    echo ""
    echo "새 터미널을 열거나 다음 명령어를 실행해서 별칭을 활성화하세요:"
    if [ -f "$HOME/.bashrc" ]; then
        echo "  source ~/.bashrc"
    elif [ -f "$HOME/.zshrc" ]; then
        echo "  source ~/.zshrc"
    else
        echo "  source ~/.profile"
    fi
}

# 메인 실행 함수
main() {
    log_info "Claude Code 완전 설치 스크립트를 시작합니다..."
    echo ""
    
    check_system
    echo ""
    
    check_and_install_node
    echo ""
    
    check_npm
    echo ""
    
    install_claude_code
    echo ""
    
    check_claude_login
    echo ""
    
    setup_superclaude
    echo ""
    
    setup_mcp
    echo ""
    
    optimize_dev_environment
    echo ""
    
    run_tests
    echo ""
    
    log_success "모든 설치 및 설정이 완료되었습니다!"
    echo ""
    
    show_usage
}

# 스크립트 실행
# 직접 실행시에만 main 함수 호출
main "$@"


#claude mcp add --transport http context7 https://mcp.context7.com/mcp
#npx -y @smithery/cli install @mastergo-design/mastergo-magic-mcp --client claude

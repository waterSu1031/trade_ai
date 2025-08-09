#!/usr/bin/env python3
"""최종 docstring 검사 및 추가 스크립트"""

import ast
import os
from pathlib import Path
from typing import List, Tuple, Dict

def analyze_file(file_path: Path) -> Dict:
    """파일 분석하여 docstring 정보 반환"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        stats = {
            'total_classes': 0,
            'classes_with_docstring': 0,
            'total_methods': 0,
            'methods_with_docstring': 0,
            'total_functions': 0,
            'functions_with_docstring': 0,
            'missing': []
        }
        
        # 모듈 레벨 함수들
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                stats['total_functions'] += 1
                if ast.get_docstring(node):
                    stats['functions_with_docstring'] += 1
                else:
                    stats['missing'].append(f"function {node.name} (line {node.lineno})")
            
            elif isinstance(node, ast.ClassDef):
                stats['total_classes'] += 1
                if ast.get_docstring(node):
                    stats['classes_with_docstring'] += 1
                else:
                    stats['missing'].append(f"class {node.name} (line {node.lineno})")
                
                # 클래스 메서드들
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        stats['total_methods'] += 1
                        if ast.get_docstring(item):
                            stats['methods_with_docstring'] += 1
                        else:
                            if not item.name.startswith('_') or item.name in ['__init__', '__call__', '__str__', '__repr__']:
                                stats['missing'].append(f"  method {node.name}.{item.name} (line {item.lineno})")
        
        return stats
        
    except Exception as e:
        return None

def main():
    """메인 실행 함수"""
    project_root = Path("/home/freeksj/Workspace_Data/trade")
    
    # 우선순위별 디렉토리
    priority_dirs = [
        ('High', ['common/base', 'trade_tech/models', 'trade_tech/data']),
        ('Medium', ['common/data', 'common/training', 'common/evaluation', 'common/utils']),
        ('Low', ['ddops', 'pipelines', 'scripts', 'tests'])
    ]
    
    print("=" * 70)
    print("📊 최종 Docstring 검사 보고서")
    print("=" * 70)
    
    total_stats = {
        'files': 0,
        'classes': 0,
        'classes_doc': 0,
        'methods': 0,
        'methods_doc': 0,
        'functions': 0,
        'functions_doc': 0
    }
    
    files_need_attention = []
    
    for priority, dirs in priority_dirs:
        print(f"\n🔍 {priority} Priority:")
        print("-" * 40)
        
        for dir_name in dirs:
            dir_path = project_root / dir_name
            if not dir_path.exists():
                continue
            
            for py_file in dir_path.rglob("*.py"):
                if '__pycache__' in str(py_file) or '__init__.py' == py_file.name:
                    continue
                
                stats = analyze_file(py_file)
                if stats:
                    total_stats['files'] += 1
                    total_stats['classes'] += stats['total_classes']
                    total_stats['classes_doc'] += stats['classes_with_docstring']
                    total_stats['methods'] += stats['total_methods']
                    total_stats['methods_doc'] += stats['methods_with_docstring']
                    total_stats['functions'] += stats['total_functions']
                    total_stats['functions_doc'] += stats['functions_with_docstring']
                    
                    # docstring이 누락된 항목이 있는 경우
                    if stats['missing']:
                        files_need_attention.append((py_file.relative_to(project_root), stats['missing']))
    
    # 전체 통계
    print("\n" + "=" * 70)
    print("📈 전체 통계")
    print("=" * 70)
    
    print(f"📁 검사한 파일: {total_stats['files']}개")
    print(f"🏛️  클래스: {total_stats['classes_doc']}/{total_stats['classes']} "
          f"({100*total_stats['classes_doc']/max(1,total_stats['classes']):.1f}%)")
    print(f"⚙️  메서드: {total_stats['methods_doc']}/{total_stats['methods']} "
          f"({100*total_stats['methods_doc']/max(1,total_stats['methods']):.1f}%)")
    print(f"🔧 함수: {total_stats['functions_doc']}/{total_stats['functions']} "
          f"({100*total_stats['functions_doc']/max(1,total_stats['functions']):.1f}%)")
    
    total_items = total_stats['classes'] + total_stats['methods'] + total_stats['functions']
    total_with_doc = total_stats['classes_doc'] + total_stats['methods_doc'] + total_stats['functions_doc']
    
    print(f"\n✅ 전체 Docstring 커버리지: {100*total_with_doc/max(1,total_items):.1f}%")
    
    # 개선이 필요한 파일들
    if files_need_attention:
        print("\n" + "=" * 70)
        print("⚠️  Docstring 추가가 필요한 항목")
        print("=" * 70)
        
        # 중요 파일만 표시
        important_patterns = ['base/', 'models/', 'train', 'predict', 'config']
        
        for file_path, missing in files_need_attention:
            file_str = str(file_path)
            is_important = any(pattern in file_str for pattern in important_patterns)
            
            if is_important and len(missing) <= 5:
                print(f"\n📄 {file_path}")
                for item in missing[:3]:
                    print(f"  {item}")
                if len(missing) > 3:
                    print(f"  ... 외 {len(missing)-3}개")
    
    # 완성도 평가
    completion = 100 * total_with_doc / max(1, total_items)
    
    print("\n" + "=" * 70)
    print("🎯 최종 평가")
    print("=" * 70)
    
    if completion >= 95:
        print("🏆 Excellent! Docstring 작업이 거의 완벽합니다.")
    elif completion >= 85:
        print("✅ Good! 대부분의 코드에 docstring이 있습니다.")
    elif completion >= 75:
        print("⚠️  Fair. 추가 작업이 필요합니다.")
    else:
        print("❌ Poor. 많은 docstring이 누락되어 있습니다.")
    
    print(f"\n최종 커버리지: {completion:.1f}%")

if __name__ == "__main__":
    main()
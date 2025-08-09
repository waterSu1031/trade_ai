#!/usr/bin/env python3
"""Docstring이 없는 함수와 클래스를 찾는 스크립트"""

import ast
import os
from pathlib import Path
from typing import List, Tuple

def check_file(file_path: Path) -> Tuple[int, int, List[str]]:
    """파일의 docstring 상태 확인"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        tree = ast.parse(content)
        
        total_items = 0
        items_with_docstring = 0
        missing_items = []
        
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                total_items += 1
                if ast.get_docstring(node):
                    items_with_docstring += 1
                else:
                    item_type = "class" if isinstance(node, ast.ClassDef) else "function"
                    missing_items.append(f"  - {item_type} {node.name} (line {node.lineno})")
        
        return total_items, items_with_docstring, missing_items
        
    except Exception as e:
        return 0, 0, []

def main():
    """메인 실행 함수"""
    project_root = Path("/home/freeksj/Workspace_Data/trade")
    
    # 검사할 디렉토리
    dirs_to_check = [
        "common",
        "trade_tech", 
        "trade_port",
        "trade_fund",
        "ddops",
        "pipelines",
        "scripts",
        "tests"
    ]
    
    total_files = 0
    files_missing_docstrings = []
    
    for dir_name in dirs_to_check:
        dir_path = project_root / dir_name
        if not dir_path.exists():
            continue
        
        for py_file in dir_path.rglob("*.py"):
            if '__pycache__' in str(py_file) or '__init__.py' in py_file.name:
                continue
            
            total_files += 1
            total, with_doc, missing = check_file(py_file)
            
            if missing:
                rel_path = py_file.relative_to(project_root)
                files_missing_docstrings.append((rel_path, missing))
    
    # 결과 출력
    print("=" * 60)
    print("📝 Docstring 검사 결과")
    print("=" * 60)
    
    if files_missing_docstrings:
        print(f"\n⚠️  Docstring이 누락된 파일: {len(files_missing_docstrings)}개\n")
        
        for file_path, missing_items in files_missing_docstrings[:10]:  # 처음 10개만 표시
            print(f"📄 {file_path}")
            for item in missing_items[:5]:  # 파일당 처음 5개만 표시
                print(item)
            if len(missing_items) > 5:
                print(f"  ... 그 외 {len(missing_items) - 5}개 더")
            print()
    else:
        print("\n✅ 모든 클래스와 함수에 docstring이 있습니다!")
    
    print(f"총 검사 파일: {total_files}개")
    
    # 특정 파일들 상세 검사
    important_files = [
        "trade_tech/models/patch_tst.py",
        "common/base/model.py",
        "common/base/trainer.py",
        "ddops/ddflow/ddflow_tracker.py",
        "pipelines/training_pipeline.py"
    ]
    
    print("\n" + "=" * 60)
    print("🔍 주요 파일 상세 검사")
    print("=" * 60)
    
    for file_name in important_files:
        file_path = project_root / file_name
        if file_path.exists():
            total, with_doc, missing = check_file(file_path)
            status = "✅" if not missing else "⚠️"
            print(f"{status} {file_name}: {with_doc}/{total} docstrings")
            if missing and len(missing) <= 3:
                for item in missing:
                    print(item)

if __name__ == "__main__":
    main()
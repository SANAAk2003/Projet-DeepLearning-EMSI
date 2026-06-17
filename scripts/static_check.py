import sys
import os
from pathlib import Path
import ast


def check_file(filepath):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=filepath)
        return True, None
    except Exception as e:
        return False, str(e)


def check_directory(directory):
    results = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".py"):
                filepath = os.path.join(root, file)
                success, error = check_file(filepath)
                results.append((filepath, success, error))
    return results


def main():
    print("\n" + "="*70)
    print("Deep Learning Project - Static Import/Syntax Check")
    print("="*70 + "\n")
    
    directories = [
        "src",
        "scripts"
    ]
    
    all_passed = True
    for d in directories:
        print(f"Checking {d}...")
        results = check_directory(Path(__file__).parent.parent / d)
        for path, success, error in results:
            rel_path = os.path.relpath(path, start=os.path.curdir)
            if success:
                print(f"OK  {rel_path}")
            else:
                print(f"ERR {rel_path}: {error}")
                all_passed = False
        print()
    
    print("="*70)
    if all_passed:
        print("OK  ALL STATIC CHECKS PASSED!")
    else:
        print("ERR SOME STATIC CHECKS FAILED!")
    print("="*70 + "\n")
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

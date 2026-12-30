"""Helper script to extract Registry.zip, run tool selection tests, and install winners directly into registry/tools/.

Usage:
    python setup_tools.py                                  # uses ./Registry.zip if present
    python setup_tools.py --zip /path/to/Registry.zip     # explicit path
"""
import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP_SRC = ROOT / "Registry.zip"  # override with --zip
REGISTRY_ALL = ROOT / "registry_all"
DEST_REGISTRY = ROOT / "registry" / "tools"

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--zip",
        default=str(DEFAULT_ZIP_SRC),
        help="Path to Registry.zip (default: %(default)s)"
    )
    args = parser.parse_args()
    ZIP_SRC = Path(args.zip)

    print("=" * 60)
    print("Step 1: Unzipping Registry.zip into registry_all ...")
    print("=" * 60)
    if not ZIP_SRC.exists():
        print(f"Error: {ZIP_SRC} does not exist.")
        print("Tip: pass the path with  python setup_tools.py --zip /path/to/Registry.zip")
        sys.exit(1)

    if REGISTRY_ALL.exists():
        print("Cleaning up existing registry_all folder...")
        shutil.rmtree(REGISTRY_ALL)
    REGISTRY_ALL.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_SRC, 'r') as zip_ref:
        zip_ref.extractall(REGISTRY_ALL)
    print(f"Extracted to {REGISTRY_ALL}")

    tool_files = list(REGISTRY_ALL.rglob("tool.json"))
    if not tool_files:
        print("Error: No tool.json found in extracted files!")
        sys.exit(1)

    # In a typical registry layout: .../tools/<tool_name>/<impl_id>/tool.json
    sample_tool_parent = tool_files[0].parent.parent  # should be <tool_name>
    tools_dir = sample_tool_parent.parent            # should be tools
    print(f"Found tools directory: {tools_dir}")

    print("\n" + "=" * 60)
    print("Step 2: Running select_tools.py to test & select the best tools ...")
    print("=" * 60)

    cmd = [
        sys.executable,
        str(ROOT / "select_tools.py"),
        "--source", str(tools_dir),
        "--install", str(DEST_REGISTRY)
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"Process failed with exit code {res.returncode}")
        sys.exit(res.returncode)

    print("\n" + "=" * 60)
    print("SUCCESS: Winning tools have been installed directly into registry/tools/!")
    print("=" * 60)

if __name__ == "__main__":
    main()


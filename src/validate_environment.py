import sys
import platform
import importlib

# Display system and Python environment details
print("=" * 60)
print("ML PROJECT - ENVIRONMENT VALIDATION")
print("=" * 60)

print(f"Operating System : {platform.system()}")
print(f"OS Version       : {platform.mac_ver()[0]}")
print(f"Architecture     : {platform.machine()}")
print(f"Python Version   : {platform.python_version()}")
print(f"Python Executable: {sys.executable}")
print(f"Virtual Env      : {sys.prefix != sys.base_prefix}")

# Required project libraries
libraries = [
    "numpy",
    "pandas",
    "sklearn",
    "scipy",
    "matplotlib",
    "seaborn",
    "joblib",
    "fastapi",
    "uvicorn",
    "pydantic",
    "httpx",
    "pytest",
    "ipykernel"
]

# Track successful and failed imports
passed = 0
failed = 0

print("\nLIBRARY VALIDATION")
print("-" * 60)

# Import each library and verify its version
for library in libraries:
    try:
        module = importlib.import_module(library)
        version = getattr(module, "__version__", "Available")

        print(f"{library:<15} {version:<15} PASS")
        passed += 1

    except Exception as error:
        print(f"{library:<15} FAIL - {error}")
        failed += 1

# Display validation summary
print("-" * 60)
print(f"Total Libraries : {len(libraries)}")
print(f"Passed          : {passed}")
print(f"Failed          : {failed}")

if failed == 0:
    print("Overall Status  : ENVIRONMENT READY")
else:
    print("Overall Status  : VALIDATION FAILED")

print("=" * 60)

# Return non-zero exit code if validation fails
sys.exit(1 if failed else 0)
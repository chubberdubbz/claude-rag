"""One-time setup: install packages, create config.yaml, build the index, register with Claude desktop."""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    os.chdir(HERE)
    print("Python:", sys.executable)
    if "WindowsApps" in sys.executable:
        print("\nThis is the Microsoft Store Python, which the Claude desktop app cannot launch.\n"
              "Install Python from python.org and run setup again.")
        return 1
    print("Installing packages (a few minutes the first time)...")
    if subprocess.call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]):
        print("\npip failed - see the messages above.")
        return 1
    if not os.path.exists("config.yaml"):
        shutil.copy("config.example.yaml", "config.yaml")
        print("\nCreated config.yaml - open it and list the folders you want searchable, then run setup again.")
        return 0
    print("\nBuilding the index (the first run downloads a small embedding model)...")
    subprocess.call([sys.executable, "ingest.py"])
    subprocess.call([sys.executable, "register.py"])
    print("\nDone. Fully quit the Claude desktop app (tray icon > Quit) and reopen it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

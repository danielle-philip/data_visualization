Save Script

Save as analysis_json_labels.py in a working folder.

Check Python

python --version → ensure Python 3.8+.

Create Virtual Environment (optional but recommended)

python -m venv venv

Activate:

Windows CMD: venv\Scripts\activate

PowerShell: .\venv\Scripts\Activate.ps1

Linux/macOS: source venv/bin/activate

Install Dependencies

pip install pandas numpy matplotlib seaborn scikit-learn

Run Script

python analysis_json_labels.py

Provide JSON file path at prompt (or press Enter for Iris sample).

View Output

Terminal shows dataset info and stats.

Close each plot window to proceed.

Troubleshoot

FileNotFoundError → check path/quotes.

ValueError JSON parse → try lines=True.

Missing libraries → reinstall with pip.

No plots in GUI → use plt.savefig() or GUI backend.

(Optional) Pass Path as Argument

Add sys.argv snippet to script.

Run:

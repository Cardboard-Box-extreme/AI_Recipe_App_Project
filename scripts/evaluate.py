import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))   #allows script folder (this folder), to access "src" folder

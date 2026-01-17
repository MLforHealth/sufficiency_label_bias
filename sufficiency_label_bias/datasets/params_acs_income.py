from pathlib import Path
from fairlearn.datasets import fetch_acs_income

def link():
    data = fetch_acs_income(as_frame=True)
    return data['frame']

# all training columns
train_cols = ['AGEP',
  'COW',
  'SCHL',
  'MAR',
  'OCCP',
  'POBP',
  'RELP',
  'WKHP',
  'SEX',
]

# label column
label = 'PINCP'

sensitive_attribute = 'Gender'
num_groups = 2

# whether data already contains splits
already_split = False

# list of all categorical columns
categorical_columns = ['COW', 'SCHL', 'MAR', 'OCCP', 'POBP', 'RELP', 'SEX']

num_classes = 3

from pathlib import Path
# link to file
link = Path(__file__).parent.resolve()/'grades.csv'

# columns
columns = []

# all training columns
train_cols = ['studytime', 'freetime', 
'romantic', 'Walc', 'goout', 'Parents_edu', 'absences', 'reason']

# label column
label = 'Pass'

# sensitive columns
sensitive_attribute = "sex"
num_groups = 2

# whether data already contains splits
already_split = False

# list of all categorical columns
categorical_columns = ['studytime', 'freetime', 
'romantic', 'Walc', 'goout', 'Parents_edu', 'absences', 'reason']

has_header = True
num_classes = 2
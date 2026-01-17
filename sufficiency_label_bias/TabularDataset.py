import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sufficiency_label_bias.datasets import params_compas,params_adult, params_lsac, params_acs_income, params_crime, params_grades
from sufficiency_label_bias.utils import random_subsample, noise_label
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder

dataset_params = {
    'adult': params_adult,
    'lsac': params_lsac,
    'compas':params_compas,
    'acs_income': params_acs_income,
    'crime': params_crime,
    'grades': params_grades
}

class Dataset:
    def __init__(self, ds_name, use_sensitive = False):
        opts = dataset_params[ds_name]
        self.opts = opts
        self.ds_name = ds_name
        self.link = opts.link
        self.train_cols = opts.train_cols
        self.label = opts.label
        self.sensitive_attribute = opts.sensitive_attribute
        self.use_sensitive = use_sensitive
        self.already_split = opts.already_split
        self.categorical_columns = opts.categorical_columns
        self.num_groups = opts.num_groups
        self.num_classes = opts.num_classes
        if self.use_sensitive:
            self.train_cols.append(self.sensitive_attribute)
        else:
            if self.sensitive_attribute in self.train_cols:
                self.train_cols.remove(self.sensitive_attribute)

    def get_data(self, seed = 0, force_resplit = False, balance_groups = False,
                 noise_mat = {}):
        if callable(self.link):
            df = self.link()
        else:
            df = pd.read_csv(
                self.link,
                header=0 if self.opts.has_header else None)
            if not self.opts.has_header:
                df.columns = self.opts.columns

        label = self.label        
        if self.ds_name == 'adult':
            df[label] = df[label].map({
                ' <=50K': 0,
                ' >50K': 1
            })
            df['Gender'] = (df['Gender'] == ' Male').astype(int)
        elif self.ds_name == 'compas':
            df = df[df.race.isin(['African-American', 'Caucasian'])]
            df = df.rename(columns = {                
                'race': 'Race',
                'sex': 'Gender'
            })
            df['Race'] = (df['Race'] == 'Caucasian').astype(int) 
        elif self.ds_name == 'lsac':
            df = df[df.race1.isin([0, 3])] # 0 = White, 3 = Black
            df = df.rename(columns = {
                'race1': 'Race',
                'male': 'Gender'
            })
            df['Race'] = (df['Race'] == 3).astype(int)  
        elif self.ds_name == 'acs_income':
            def bin_income(x):
                if x < 30000:
                    return 0
                elif x > 50000:
                    return 2
                else:
                    return 1
            df[label] = df[label].apply(bin_income)
            df['Gender'] = (df['SEX'] == 1).astype(int)
        elif self.ds_name == 'crime':
            df['ethnicity'] = (df['racepctblack'] <= 0.5).astype(int)
            df['ViolentCrimesPerPop'] = pd.qcut(df['ViolentCrimesPerPop'], q=5, labels=False)
        elif self.ds_name == 'grades':
            df['sex'] = (df['sex'] == 'M').astype(int)

        train_cols = self.train_cols
        cat_cols_all=self.categorical_columns # + [i for i in self.sensitive_attributes if isinstance(df[i].iloc[0], str)]
        assert len(df[self.sensitive_attribute].unique()) == self.num_groups
                
        for col in cat_cols_all:
            enc = OrdinalEncoder()
            df[col] = enc.fit_transform(
                df[col].values.reshape(-1, 1))            
                    
        if balance_groups:
            df = df.loc[random_subsample(df.index, df[self.sensitive_attribute], seed = seed)]
        
        if not self.already_split or force_resplit:
            X = df[train_cols]
            y = df[label].values
            
            X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
                X, y, df[self.sensitive_attribute], test_size=0.4, random_state=seed, stratify = df[self.sensitive_attribute])
            X_val, X_test, y_val, y_test, g_val, g_test = train_test_split(
                X_test, y_test, g_test, test_size=0.5, random_state=seed, stratify = g_test)
        else:
            df_train = df[df.fold_id =='train']
            df_val = df[df.fold_id =='eval']
            df_test = df[df.fold_id =='test']

            X_train, X_val, X_test = df_train[train_cols], df_val[train_cols], df_test[train_cols]
            y_train, y_val, y_test = df_train[label].values, df_val[label].values, df_test[label].values
            g_train, g_val, g_test = df_train[self.sensitive_attribute], df_val[self.sensitive_attribute], df_test[self.sensitive_attribute]

        self.train_indices = X_train.index
        self.val_indices = X_val.index
        self.test_indices = X_test.index

        g_train, g_val, g_test = g_train.values, g_val.values, g_test.values

        scaler = StandardScaler()
        one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        num_cols = [col for col in train_cols if col not in cat_cols_all]

        if num_cols:
            X_train_num = scaler.fit_transform(X_train[num_cols])
            X_val_num = scaler.transform(X_val[num_cols])
            X_test_num = scaler.transform(X_test[num_cols])
        else:
            X_train_num = np.zeros((X_train.shape[0], 0))
            X_val_num = np.zeros((X_val.shape[0], 0))
            X_test_num = np.zeros((X_test.shape[0], 0))

        X_train_cat = one_hot_encoder.fit_transform(X_train[cat_cols_all])
        X_val_cat = one_hot_encoder.transform(X_val[cat_cols_all])
        X_test_cat = one_hot_encoder.transform(X_test[cat_cols_all])

        X_train = np.hstack((X_train_num, X_train_cat))
        X_val = np.hstack((X_val_num, X_val_cat))
        X_test = np.hstack((X_test_num, X_test_cat))

        # noise labels
        rng = np.random.default_rng(seed)
        if self.ds_name != 'grades':
            ny_train = noise_label(noise_mat, y_train, g_train, rng)
            ny_val = noise_label(noise_mat, y_val, g_val, rng)
            ny_test = noise_label(noise_mat, y_test, g_test, rng)
        else:
            ny_train = df.loc[self.train_indices]['Predicted_Pass_RankingStrategy'].values
            ny_val = df.loc[self.val_indices]['Predicted_Pass_RankingStrategy'].values
            ny_test = df.loc[self.test_indices]['Predicted_Pass_RankingStrategy'].values

        return X_train, X_val, X_test, y_train, y_val, y_test, ny_train, ny_val, ny_test, g_train, g_val, g_test
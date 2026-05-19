import pandas as pd

from data_preprocessing_project import *

data = pd.read_csv('tmdb_5000_movies.csv')

data=extract_datetime_features(data,'release_date')
data = convert_list_column_to_binary(data,'genres')
data = convert_list_column_to_binary(data, 'production_companies',threshold=100)
assess_data(data)

import pandas as pd
import numpy as np


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка данных от явного мусора и некорректных значений"""
    drop_cols = ['Unnamed: 0', 'thumbnail', 'image', 'id', 'type']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    limit = len(df) * 0.2
    df = df.dropna(thresh=limit, axis=1)

    df = df[df['averageweight'] > 0].copy()

    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Обработка пропусков в колонках"""
    numeric_features = df.select_dtypes(include=[np.number]).columns
    for col in numeric_features:
        df[col] = df[col].fillna(df[col].median())

    object_features = df.select_dtypes(include=['object']).columns
    for col in object_features:
        df[col] = df[col].fillna('Unknown')

    return df